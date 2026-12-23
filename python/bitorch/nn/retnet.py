"""
BiTorch RetNet 2.0 Architecture (Sun et al., 2023 + Delta-Rule Memory + Short Conv):
  - BinaryMultiScaleRetention (parallel, recurrent O(1), chunkwise modes;
    memory="none" or memory="delta" with beta_max; optional causal short_conv;
    absolute RoPE with offset for exact streaming equivalence!)
  - BinaryRetNetBlock
  - BinaryRetNetLM (with chunkwise prefill + O(1) recurrent generate())

All linear projections (q_proj, k_proj, v_proj, g_proj, o_proj, FFN up/down)
are accelerated by BiTorch's C++/CUDA 1-bit packed kernels in W1A1 (XNOR-POPCNT)
or W1A32 (BitNet / BayesBiNN2) mode, with up to 32x weight compression.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .transformer import _make_linear

Tensor = torch.Tensor


# --------------------------------------------------------------------------
# Rotary Position Embedding & Multi-Scale Decay
# --------------------------------------------------------------------------
def rotary_cos_sin(
    offset: Union[int, Tensor],
    length: int,
    dim: int,
    base: float,
    device,
    dtype,
) -> Tuple[Tensor, Tensor]:
    """Absolute-position RoPE cos/sin tables for positions offset..offset+length-1."""
    calc_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    inv_freq = 1.0 / (
        base ** (torch.arange(0, dim, 2, device=device, dtype=calc_dtype) / dim)
    )
    steps = torch.arange(length, device=device, dtype=calc_dtype)
    if isinstance(offset, Tensor):
        pos = offset.to(device=device, dtype=calc_dtype)[:, None, None] + steps
    else:
        pos = steps + offset
    freqs = pos[..., None] * inv_freq
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def apply_rotary(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    rotated = torch.cat([-x2, x1], dim=-1)
    return x * cos + rotated * sin


def retnet_log_gamma(n_heads: int) -> Tensor:
    """log(g_h) where g_h = 1 - 2^(-5 - h)."""
    h = torch.arange(n_heads, dtype=torch.float64)
    return torch.log1p(-torch.pow(2.0, -5.0 - h))


# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
@dataclass
class BinaryRetNetConfig:
    vocab_size: int = 4096
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 4
    value_factor: int = 2
    ffn_mult: int = 2
    dropout: float = 0.0
    norm_eps: float = 1e-5
    rope_base: float = 10000.0
    tie_embeddings: bool = True
    # RetNet 2.0 memory & short conv
    memory: str = "none"      # "none" | "delta"
    beta_max: float = 1.0     # 2.0 enables negative eigenvalues (state tracking)
    short_conv: int = 0       # >0 enables causal depthwise conv feeding q, k, v
    # BiTorch binarization config
    layer_type: str = "bitorch"  # "bitorch" | "bayes" | "ste" | "fp32"
    binary_activations: bool = True
    ste: str = "approx_sign"
    tau: float = 8.0
    lam_init: float = 6.0
    lrt: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------
# Binary Multi-Scale Retention (RetNet 2.0)
# --------------------------------------------------------------------------
class BinaryMultiScaleRetention(nn.Module):
    MODES = ("parallel", "recurrent", "chunkwise")

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        value_factor: int = 2,
        rope_base: float = 10000.0,
        norm_eps: float = 1e-6,
        memory: str = "none",
        beta_max: float = 1.0,
        short_conv: int = 0,
        layer_type: str = "bitorch",
        binary_activations: bool = True,
        ste: str = "approx_sign",
        tau: float = 8.0,
        lam_init: float = 6.0,
        lrt: bool = False,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        if memory not in ("none", "delta"):
            raise ValueError(f"memory must be 'none' or 'delta', got {memory!r}")

        self.memory = memory
        self.beta_max = beta_max
        self.n_heads = n_heads
        self.head_k = d_model // n_heads
        assert self.head_k % 2 == 0, "head dim must be even for RoPE"
        self.head_v = self.head_k * value_factor
        self.rope_base = rope_base
        self.norm_eps = norm_eps
        self.scale = self.head_k ** -0.5

        d_v = self.head_v * n_heads
        kw = dict(
            bias=False,
            layer_type=layer_type,
            binary_activations=binary_activations,
            ste=ste,
            tau=tau,
            lam_init=lam_init,
            lrt=lrt,
        )
        self.q_proj = _make_linear(d_model, d_model, **kw)
        self.k_proj = _make_linear(d_model, d_model, **kw)
        self.v_proj = _make_linear(d_model, d_v, **kw)
        self.g_proj = _make_linear(d_model, d_v, **kw)
        self.o_proj = _make_linear(d_v, d_model, **kw)

        if memory == "delta":
            # Small control head (d_model -> n_heads) kept in FP32 for write-strength precision
            self.b_proj = nn.Linear(d_model, n_heads, bias=True)

        self.short_conv = short_conv
        if short_conv > 0:
            self.conv = nn.Conv1d(d_model, d_model, short_conv, groups=d_model, bias=False)

        self.register_buffer("log_gamma", retnet_log_gamma(n_heads), persistent=False)

    def _log_gamma(self, dtype) -> Tensor:
        return self.log_gamma.to(dtype).view(-1, 1, 1)

    def _split_heads(self, x: Tensor, head_dim: int) -> Tensor:
        B, T, _ = x.shape
        return x.view(B, T, self.n_heads, head_dim).transpose(1, 2)

    def _mix(self, x: Tensor, cache: Optional[Tensor]) -> Tuple[Tensor, Optional[Tensor]]:
        if self.short_conv == 0:
            return x, None
        K = self.short_conv
        if cache is None:
            cache = x.new_zeros(x.shape[0], K - 1, x.shape[2])
        inp = torch.cat([cache.to(x.dtype), x], dim=1)
        mixed = self.conv(inp.transpose(1, 2)).transpose(1, 2)
        return F.silu(mixed), inp[:, inp.shape[1] - (K - 1):]

    def _project(self, x: Tensor, offset: Union[int, Tensor], mixed: Tensor):
        q = self._split_heads(self.q_proj(mixed), self.head_k)
        k = self._split_heads(self.k_proj(mixed), self.head_k)
        v = self._split_heads(self.v_proj(mixed), self.head_v)
        cos, sin = rotary_cos_sin(
            offset, x.shape[1], self.head_k, self.rope_base, x.device, x.dtype
        )
        q, k = apply_rotary(q, cos, sin), apply_rotary(k, cos, sin)
        if self.memory == "none":
            return q, k * self.scale, v, None
        q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
        beta = torch.sigmoid(self.b_proj(x)).transpose(1, 2) * self.beta_max
        return q, k, v, beta

    def _output(self, x: Tensor, o: Tensor) -> Tensor:
        o = F.layer_norm(o, (self.head_v,), eps=self.norm_eps)
        B, H, T, dv = o.shape
        o = o.transpose(1, 2).reshape(B, T, H * dv)
        return self.o_proj(F.silu(self.g_proj(x)) * o)

    def _delta_values(self, k, v, state, beta, decay, diff, lg, pos):
        A = (k @ k.transpose(-1, -2)) * decay.masked_fill(diff == 0, 0.0)
        rhs = v
        if state is not None:
            xi = torch.exp((pos + 1) * lg.squeeze(-1))
            rhs = v - xi[..., None] * (k @ state)
        rhs = beta[..., None] * rhs
        M = torch.eye(A.shape[-1], dtype=A.dtype, device=A.device) + beta[..., None] * A
        return torch.linalg.solve_triangular(M, rhs, upper=False, unitriangular=True)

    def _chunk(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        state: Optional[Tensor],
        need_state: bool,
        beta: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Optional[Tensor]]:
        T = q.shape[-2]
        lg = self._log_gamma(q.dtype)
        idx = torch.arange(T, device=q.device)
        diff = (idx[:, None] - idx[None, :]).to(q.dtype)
        decay = torch.exp(diff.clamp(min=0) * lg).masked_fill(diff < 0, 0.0)
        pos = idx.to(q.dtype)

        if beta is not None:
            v = self._delta_values(k, v, state, beta, decay, diff, lg, pos)

        o = (q @ k.transpose(-1, -2) * decay) @ v
        if state is not None:
            q_decay = torch.exp((pos + 1) * lg.squeeze(-1))
            o = o + (q @ state) * q_decay[..., None]

        new_state = None
        if need_state:
            k_decay = torch.exp((T - 1 - pos) * lg.squeeze(-1))
            new_state = (k * k_decay[..., None]).transpose(-1, -2) @ v
            if state is not None:
                new_state = new_state + state * torch.exp(T * lg)
        return o, new_state

    def _recurrent(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        state: Optional[Tensor],
        beta: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        B, H, T, _ = q.shape
        if state is None:
            state = q.new_zeros(B, H, self.head_k, self.head_v)
        gamma = torch.exp(self._log_gamma(q.dtype))
        outs = []
        for t in range(T):
            vt = v[:, :, t, None, :]
            if beta is not None:
                stored = k[:, :, t, None, :] @ state
                vt = beta[:, :, t, None, None] * (vt - gamma * stored)
            state = gamma * state + k[:, :, t, :, None] * vt
            outs.append(q[:, :, t, None, :] @ state)
        return torch.cat(outs, dim=2), state

    def _retention(self, q, k, v, beta, state, mode, chunk_size, return_state):
        if mode == "parallel":
            return self._chunk(q, k, v, state, need_state=return_state, beta=beta)
        if mode == "recurrent":
            return self._recurrent(q, k, v, state, beta=beta)
        outs, new_state = [], state
        for s in range(0, q.shape[2], chunk_size):
            sl = slice(s, s + chunk_size)
            o_c, new_state = self._chunk(
                q[:, :, sl],
                k[:, :, sl],
                v[:, :, sl],
                new_state,
                need_state=True,
                beta=beta[:, :, sl] if beta is not None else None,
            )
            outs.append(o_c)
        return torch.cat(outs, dim=2), new_state

    def forward(
        self,
        x: Tensor,
        state=None,
        offset: Union[int, Tensor] = 0,
        mode: str = "parallel",
        chunk_size: int = 64,
        return_state: bool = False,
    ):
        if mode not in self.MODES:
            raise ValueError(f"mode must be one of {self.MODES}, got {mode!r}")
        S, cache = state if isinstance(state, tuple) else (state, None)
        mixed, new_cache = self._mix(x, cache)
        q, k, v, beta = self._project(x, offset, mixed)

        low = (torch.float16, torch.bfloat16)
        if q.dtype in low or k.dtype in low or v.dtype in low:
            q, k, v = q.float(), k.float(), v.float()
            beta = beta.float() if beta is not None else None
            S = S.float() if S is not None else None

        with torch.autocast(device_type=x.device.type, enabled=False):
            o, new_state = self._retention(q, k, v, beta, S, mode, chunk_size, return_state)

        if new_state is not None and new_cache is not None:
            new_state = (new_state, new_cache)
        return self._output(x, o.to(x.dtype)), new_state


# --------------------------------------------------------------------------
# RetNet 2.0 FeedForward, Block & LM
# --------------------------------------------------------------------------
class BinaryRetNetFFN(nn.Module):
    def __init__(self, cfg: BinaryRetNetConfig) -> None:
        super().__init__()
        hidden = cfg.ffn_mult * cfg.d_model
        kw = dict(
            bias=False,
            layer_type=cfg.layer_type,
            binary_activations=cfg.binary_activations,
            ste=cfg.ste,
            tau=cfg.tau,
            lam_init=cfg.lam_init,
            lrt=cfg.lrt,
        )
        self.up = _make_linear(cfg.d_model, hidden, **kw)
        self.down = _make_linear(hidden, cfg.d_model, **kw)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: Tensor) -> Tensor:
        return self.dropout(self.down(F.gelu(self.up(x))))


class BinaryRetNetBlock(nn.Module):
    def __init__(self, cfg: BinaryRetNetConfig) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.d_model, eps=cfg.norm_eps)
        self.retention = BinaryMultiScaleRetention(
            cfg.d_model,
            cfg.n_heads,
            cfg.value_factor,
            cfg.rope_base,
            memory=cfg.memory,
            beta_max=cfg.beta_max,
            short_conv=cfg.short_conv,
            layer_type=cfg.layer_type,
            binary_activations=cfg.binary_activations,
            ste=cfg.ste,
            tau=cfg.tau,
            lam_init=cfg.lam_init,
            lrt=cfg.lrt,
        )
        self.norm2 = nn.LayerNorm(cfg.d_model, eps=cfg.norm_eps)
        self.ffn = BinaryRetNetFFN(cfg)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(
        self,
        x: Tensor,
        state=None,
        offset: Union[int, Tensor] = 0,
        mode: str = "parallel",
        chunk_size: int = 64,
        return_state: bool = False,
    ):
        y, new_state = self.retention(
            self.norm1(x), state, offset, mode, chunk_size, return_state
        )
        x = x + self.dropout(y)
        x = x + self.ffn(self.norm2(x))
        return x, new_state


class BinaryRetNetLM(nn.Module):
    """
    Full RetNet 2.0 Decoder-Only Language Model accelerated by BiTorch.

    Supports parallel training, chunkwise prefill, O(1) recurrent decoding
    (no KV cache!), Delta-Rule overwritable memory, short_conv, and all
    BiTorch quantization & optimizer modes (W1A1, W1A32, BayesBiNN2, STE, Bop).
    """

    def __init__(self, cfg: BinaryRetNetConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(BinaryRetNetBlock(cfg) for _ in range(cfg.n_layers))
        self.norm_f = nn.LayerNorm(cfg.d_model, eps=cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.embed.weight

        nn.init.normal_(self.embed.weight, std=0.02)

    def forward(
        self,
        input_ids: Tensor,
        targets: Optional[Tensor] = None,
        state: Optional[List] = None,
        offset: Union[int, Tensor] = 0,
        mode: str = "parallel",
        chunk_size: int = 64,
        return_state: bool = False,
    ):
        x = self.embed(input_ids)
        states = state if state is not None else [None] * len(self.blocks)
        new_states = []
        for block, s in zip(self.blocks, states):
            x, ns = block(x, s, offset, mode, chunk_size, return_state)
            new_states.append(ns)
        logits = self.lm_head(self.norm_f(x))

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-1
            )
        keep_state = return_state or mode != "parallel"
        return logits, loss, (new_states if keep_state else None)

    @torch.no_grad()
    def generate(
        self,
        prompt: Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        eos_id: Optional[int] = None,
        prefill_chunk: int = 256,
    ) -> Tensor:
        """Chunkwise prefill + O(1) recurrent token-by-token decoding (no KV cache)."""
        logits, _, state = self.forward(prompt, mode="chunkwise", chunk_size=prefill_chunk)
        pos = prompt.shape[1]
        out = [prompt]
        next_logits = logits[:, -1]
        for i in range(max_new_tokens):
            tok = _sample_token(next_logits, temperature, top_k)
            out.append(tok)
            if i == max_new_tokens - 1 or (eos_id is not None and bool((tok == eos_id).all())):
                break
            logits, _, state = self.forward(tok, state=state, offset=pos, mode="recurrent")
            pos += 1
            next_logits = logits[:, -1]
        return torch.cat(out, dim=1)


def _sample_token(logits: Tensor, temperature: float, top_k: Optional[int]) -> Tensor:
    if temperature <= 0.0:
        return logits.argmax(dim=-1, keepdim=True)
    logits = logits / temperature
    if top_k is not None:
        kth = torch.topk(logits, min(top_k, logits.size(-1))).values[:, -1, None]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    return torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
