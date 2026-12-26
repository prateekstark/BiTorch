"""Native 1-bit Llama / SmolLM / Qwen2 / Mistral causal LM backed by BiTorch.

Loads standard Hugging Face checkpoints (config.json + *.safetensors +
tokenizer.json) directly with streaming layer-by-layer 1-bit packing — no
transformers dependency required and no full FP16 weight copy kept in VRAM.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import glob
import json
import math
import os
from typing import Dict, Iterator, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import functional as BF
from ..nn._packed import tensor_version
from ..nn.bayes import BayesBinaryLinear
from ..nn.lora import BinaryLoRALinear
from .packed_linear import PackedBitLinear


@dataclass
class BitLlamaConfig:
    vocab_size: int = 49152
    hidden_size: int = 576
    intermediate_size: int = 1536
    num_hidden_layers: int = 30
    num_attention_heads: int = 9
    num_key_value_heads: int = 3
    head_dim: int = 0         # 0 => hidden_size // num_attention_heads
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    max_position_embeddings: int = 2048
    tie_word_embeddings: bool = True
    attention_bias: bool = False
    qk_norm: bool = False     # True for Qwen3 (per-head q_norm & k_norm)
    bos_token_id: int = 1
    eos_token_id: int = 2
    model_type: str = "llama"
    quant_mode: str = "w1a8"  # "w1a8" | "w1a32" | "w1a1" | "w158a8" | "w1x2a8"
    svid: bool = False        # OneBit / ARB-LLM row-column decomposition for 1-bit modes
    lora_rank: int = 0        # 0 = PackedBitLinear, >0 = BinaryLoRALinear
    lora_alpha: float = 16.0

    def resolved_head_dim(self) -> int:
        return self.head_dim if self.head_dim > 0 else (self.hidden_size // self.num_attention_heads)

    @classmethod
    def from_hf_dict(
        cls, d: dict, quant_mode: str = "w1a8", lora_rank: int = 0, svid: bool = False
    ) -> "BitLlamaConfig":
        # Newer configs nest RoPE settings under "rope_parameters"; older ones use "rope_scaling".
        rope = d.get("rope_parameters") or d.get("rope_scaling") or {}
        rope_type = rope.get("rope_type", rope.get("type", "default"))
        if rope_type != "default":
            raise ValueError(f"RoPE scaling type '{rope_type}' is not supported")
        eos = d.get("eos_token_id", 2)
        if isinstance(eos, list):
            eos = eos[0] if eos else 2
        bos = d.get("bos_token_id", 1)
        if isinstance(bos, list):
            bos = bos[0] if bos else 1
        n_heads = int(d.get("num_attention_heads", 8))
        h_size = int(d.get("hidden_size", 576))
        m_type = str(d.get("model_type", "llama"))
        return cls(
            vocab_size=int(d.get("vocab_size", 32000)),
            hidden_size=h_size,
            intermediate_size=int(d.get("intermediate_size", 1536)),
            num_hidden_layers=int(d.get("num_hidden_layers", 12)),
            num_attention_heads=n_heads,
            num_key_value_heads=int(d.get("num_key_value_heads") or n_heads),
            head_dim=int(d.get("head_dim") or h_size // n_heads),
            rms_norm_eps=float(d.get("rms_norm_eps", 1e-5)),
            rope_theta=float(d.get("rope_theta") or rope.get("rope_theta") or 10000.0),
            max_position_embeddings=int(d.get("max_position_embeddings", 2048)),
            tie_word_embeddings=bool(d.get("tie_word_embeddings", True)),
            attention_bias=bool(d.get("attention_bias", m_type == "qwen2")),
            qk_norm=bool(d.get("qk_norm", m_type == "qwen3")),
            bos_token_id=int(bos) if bos is not None else 1,
            eos_token_id=int(eos) if eos is not None else 2,
            model_type=m_type,
            quant_mode=quant_mode,
            svid=svid,
            lora_rank=lora_rank,
        )


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        rms = x_f.pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x_f * rms).to(x.dtype) * self.weight


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


def _rope_cos_sin(
    seq_len: int,
    offset: int,
    head_dim: int,
    theta: float,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    pos = torch.arange(offset, offset + seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos().to(dtype)[None, None, :, :], emb.sin().to(dtype)[None, None, :, :]


def _make_bit_linear(
    in_features: int,
    out_features: int,
    bias: bool,
    cfg: BitLlamaConfig,
    weight: Optional[torch.Tensor] = None,
    bias_tensor: Optional[torch.Tensor] = None,
    device=None,
) -> nn.Module:
    if cfg.lora_rank > 0:
        if cfg.quant_mode not in ("w1a8", "w1a32", "w1a1"):
            raise ValueError(
                f"BinaryLoRALinear requires a 1-bit mode ('w1a8', 'w1a32', 'w1a1'), got '{cfg.quant_mode}'"
            )
        return BinaryLoRALinear(
            in_features,
            out_features,
            rank=cfg.lora_rank,
            lora_alpha=cfg.lora_alpha,
            bias=bias,
            mode=cfg.quant_mode,
            base_weight=weight,
            base_bias=bias_tensor,
            device=device,
        )
    return PackedBitLinear(
        in_features,
        out_features,
        bias=bias,
        mode=cfg.quant_mode,
        weight=weight,
        bias_tensor=bias_tensor,
        device=device,
        svid=cfg.svid,
    )


class BitLlamaAttention(nn.Module):
    def __init__(self, cfg: BitLlamaConfig, device=None):
        super().__init__()
        self.n_heads = cfg.num_attention_heads
        self.n_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.resolved_head_dim()
        self.kv_groups = self.n_heads // self.n_kv_heads

        self.q_proj = _make_bit_linear(cfg.hidden_size, self.n_heads * self.head_dim, cfg.attention_bias, cfg, device=device)
        self.k_proj = _make_bit_linear(cfg.hidden_size, self.n_kv_heads * self.head_dim, cfg.attention_bias, cfg, device=device)
        self.v_proj = _make_bit_linear(cfg.hidden_size, self.n_kv_heads * self.head_dim, cfg.attention_bias, cfg, device=device)
        self.o_proj = _make_bit_linear(self.n_heads * self.head_dim, cfg.hidden_size, False, cfg, device=device)
        if cfg.qk_norm:
            self.q_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
            self.k_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        else:
            self.q_norm = None
            self.k_norm = None

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)

        q = q * cos + _rotate_half(q) * sin
        k = k * cos + _rotate_half(k) * sin

        if kv_cache is not None:
            if len(kv_cache) == 3:
                k_buf, v_buf, pos = kv_cache
                k_buf[:, :, pos : pos + T, :] = k
                v_buf[:, :, pos : pos + T, :] = v
                new_pos = pos + T
                k = k_buf[:, :, :new_pos, :]
                v = v_buf[:, :, :new_pos, :]
                new_cache = (k_buf, v_buf, new_pos)
            else:
                k = torch.cat([kv_cache[0], k], dim=2)
                v = torch.cat([kv_cache[1], v], dim=2)
                new_cache = (k, v)
        else:
            new_cache = (k, v)

        if self.kv_groups > 1:
            k_exp = k.repeat_interleave(self.kv_groups, dim=1)
            v_exp = v.repeat_interleave(self.kv_groups, dim=1)
        else:
            k_exp, v_exp = k, v

        past_len = (kv_cache[2] if len(kv_cache) == 3 else kv_cache[0].shape[2]) if kv_cache is not None else 0
        if past_len == 0:
            out = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=(T > 1))
        elif T == 1:
            out = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=False)
        else:
            S = k_exp.shape[2]
            past = S - T
            q_pos = torch.arange(past, S, device=q.device)[:, None]
            k_pos = torch.arange(S, device=q.device)[None, :]
            attn_mask = (k_pos <= q_pos)
            out = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=attn_mask)
        out = out.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.head_dim)
        return self.o_proj(out), new_cache


class BitLlamaMLP(nn.Module):
    def __init__(self, cfg: BitLlamaConfig, device=None):
        super().__init__()
        self.gate_proj = _make_bit_linear(cfg.hidden_size, cfg.intermediate_size, False, cfg, device=device)
        self.up_proj = _make_bit_linear(cfg.hidden_size, cfg.intermediate_size, False, cfg, device=device)
        self.down_proj = _make_bit_linear(cfg.intermediate_size, cfg.hidden_size, False, cfg, device=device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class BitLlamaLayer(nn.Module):
    def __init__(self, cfg: BitLlamaConfig, device=None):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.self_attn = BitLlamaAttention(cfg, device=device)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.mlp = BitLlamaMLP(cfg, device=device)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        h, new_cache = self.self_attn(self.input_layernorm(x), cos, sin, kv_cache)
        x = x + h
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x, new_cache


class BitLlamaForCausalLM(nn.Module):
    """1-bit packed Llama / SmolLM / Qwen2 / Mistral causal language model."""

    def __init__(self, config: BitLlamaConfig, device=None):
        super().__init__()
        self.config = config
        embed_dtype = torch.float16 if config.vocab_size >= 65536 else torch.float32
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, dtype=embed_dtype)
        self.layers = nn.ModuleList(
            [BitLlamaLayer(config, device=device) for _ in range(config.num_hidden_layers)]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        if config.tie_word_embeddings:
            self.lm_head = None
        else:
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False, dtype=embed_dtype)
        self.tokenizer_json: Optional[str] = None
        self.gradient_checkpointing: bool = False
        self._drop_int8_head()
        self._rope_cache: Optional[Tuple[int, torch.device, torch.dtype, torch.Tensor, torch.Tensor]] = None
        if device is not None:
            self.to(device)

    def _get_rope(self, seq_len: int, offset: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        need = offset + seq_len
        if (
            self._rope_cache is None
            or self._rope_cache[0] < need
            or self._rope_cache[1] != device
            or self._rope_cache[2] != dtype
        ):
            cap = max(need, min(self.config.max_position_embeddings, 4096))
            cos_full, sin_full = _rope_cos_sin(
                cap, 0, self.config.resolved_head_dim(), self.config.rope_theta, device, dtype
            )
            self._rope_cache = (cap, device, dtype, cos_full, sin_full)
        _, _, _, cos_full, sin_full = self._rope_cache
        return cos_full[:, :, offset : offset + seq_len, :], sin_full[:, :, offset : offset + seq_len, :]

    def _drop_int8_head(self) -> None:
        self._int8_head: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        self._int8_head_from: Optional[tuple] = None

    def _int8_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Vocabulary projection with an INT8 copy of the head, rebuilt when the head changes."""
        weight = self.embed_tokens.weight if self.lm_head is None else self.lm_head.weight
        version = tensor_version(weight)
        if self._int8_head is None or self._int8_head_from != version:
            self._int8_head = BF.quantize_int8(weight)
            self._int8_head_from = version
        return BF.int8_linear(x, *self._int8_head, weight.size(1))

    def train(self, mode: bool = True):
        if mode:
            self._drop_int8_head()
        return super().train(mode)

    def _apply(self, fn, *args, **kwargs):
        self._drop_int8_head()
        self._rope_cache = None
        return super()._apply(fn, *args, **kwargs)

    def forward(
        self,
        input_ids: torch.Tensor,
        kv_caches: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        last_logits_only: bool = False,
        int8_head: bool = False,
    ) -> Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor]]]:
        """Returns (logits [B, T, V] or [B, 1, V] with `last_logits_only`, new KV caches).

        `int8_head` computes the logits with an INT8 copy of the vocabulary projection:
        faster and slightly approximate, without gradients.
        """
        _, T = input_ids.shape
        if kv_caches is not None and len(kv_caches) > 0:
            offset = kv_caches[0][2] if len(kv_caches[0]) == 3 else kv_caches[0][0].shape[2]
        else:
            offset = 0
        x = self.embed_tokens(input_ids).float()
        if self.gradient_checkpointing and self.training and torch.is_grad_enabled() and not x.requires_grad:
            x = x.detach().requires_grad_(True)
        cos, sin = self._get_rope(T, offset, x.device, x.dtype)

        new_caches: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for i, layer in enumerate(self.layers):
            cache_i = kv_caches[i] if kv_caches is not None else None
            if self.gradient_checkpointing and self.training and cache_i is None and torch.is_grad_enabled():
                x = torch.utils.checkpoint.checkpoint(
                    lambda h, _l=layer: _l(h, cos, sin, None)[0],
                    x,
                    use_reentrant=False,
                )
            else:
                x, c_i = layer(x, cos, sin, cache_i)
                new_caches.append(c_i)

        if last_logits_only:  # the vocabulary projection is the costliest layer
            x = x[:, -1:]
        x = self.norm(x)
        if int8_head:
            logits = self._int8_logits(x)
        elif self.lm_head is None:
            w = self.embed_tokens.weight
            logits = F.linear(x.to(w.dtype), w).float()
        else:
            logits = self.lm_head(x.to(self.lm_head.weight.dtype)).float()
        return logits, new_caches

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 128,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 40,
        repetition_penalty: float = 1.1,
        eos_token_id: Optional[int] = None,
        int8_head: bool = True,
    ) -> torch.Tensor:
        """Autoregressive generation with KV caching.

        `int8_head` uses an INT8 copy of the vocabulary projection (built on first use, one extra
        byte per weight). Set it to False for logits identical to `forward()`.
        """
        self.eval()
        if eos_token_id is None:
            eos_token_id = self.config.eos_token_id
        generated = input_ids
        B, T0 = generated.shape
        max_len = T0 + max_new_tokens
        head_dim = self.config.resolved_head_dim()
        kv_caches = [
            (
                torch.empty((B, self.config.num_key_value_heads, max_len, head_dim), dtype=torch.float32, device=generated.device),
                torch.empty((B, self.config.num_key_value_heads, max_len, head_dim), dtype=torch.float32, device=generated.device),
                0,
            )
            for _ in range(len(self.layers))
        ]
        logits, kv_caches = self.forward(
            generated, kv_caches=kv_caches, last_logits_only=True, int8_head=int8_head
        )

        for step in range(max_new_tokens):
            next_logits = logits[:, -1, :].float()
            if repetition_penalty != 1.0:
                for b in range(generated.size(0)):
                    seen = generated[b].unique()
                    scores = next_logits[b, seen]
                    next_logits[b, seen] = torch.where(
                        scores > 0, scores / repetition_penalty, scores * repetition_penalty
                    )

            if temperature <= 0.0:
                next_tok = next_logits.argmax(dim=-1, keepdim=True)
            else:
                next_logits = next_logits / temperature
                if top_k > 0 and top_k < next_logits.size(-1):
                    v, _ = torch.topk(next_logits, top_k)
                    next_logits[next_logits < v[:, [-1]]] = float("-inf")
                if 0.0 < top_p < 1.0:
                    sorted_logits, sorted_idx = torch.sort(next_logits, descending=True)
                    cum_probs = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
                    remove = cum_probs > top_p
                    remove[..., 1:] = remove[..., :-1].clone()
                    remove[..., 0] = False
                    sorted_logits[remove] = float("-inf")
                    next_logits = torch.zeros_like(next_logits).scatter(-1, sorted_idx, sorted_logits)
                probs = torch.softmax(next_logits, dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1)

            generated = torch.cat([generated, next_tok], dim=1)
            if step == max_new_tokens - 1 or (
                generated.size(0) == 1 and int(next_tok.item()) == eos_token_id
            ):
                break
            logits, kv_caches = self.forward(next_tok, kv_caches=kv_caches, int8_head=int8_head)

        return generated

    def memory_stats(self) -> Dict[str, float]:
        bit_bytes = 0
        fp_bytes = 0
        base_params = 0
        for m in self.modules():
            if isinstance(m, (PackedBitLinear, BinaryLoRALinear)):
                bit_bytes += m.memory_bytes()
                base_params += m.in_features * m.out_features
        fp_bytes += self.embed_tokens.weight.numel() * self.embed_tokens.weight.element_size()
        base_params += self.embed_tokens.weight.numel()
        if self.lm_head is not None:
            fp_bytes += self.lm_head.weight.numel() * self.lm_head.weight.element_size()
            base_params += self.lm_head.weight.numel()
        for n, p in self.named_parameters():
            if "norm" in n:
                fp_bytes += p.numel() * p.element_size()
                base_params += p.numel()
        total_bytes = bit_bytes + fp_bytes
        fp16_bytes = base_params * 2
        fp32_bytes = base_params * 4
        return {
            "total_params": float(base_params),
            "packed_linear_mb": bit_bytes / (1024 ** 2),
            "fp_embed_norm_mb": fp_bytes / (1024 ** 2),
            "total_mb": total_bytes / (1024 ** 2),
            "fp16_baseline_mb": fp16_bytes / (1024 ** 2),
            "fp32_baseline_mb": fp32_bytes / (1024 ** 2),
            "compression_vs_fp16": fp16_bytes / max(total_bytes, 1),
            "compression_vs_fp32": fp32_bytes / max(total_bytes, 1),
        }

    def save_bitorch(self, path: str) -> None:
        """Export model + config + tokenizer to a single portable .bitorch file."""
        sd = {}
        for name, mod in self.named_modules():
            if isinstance(mod, (PackedBitLinear, BinaryLoRALinear, BayesBinaryLinear)):
                # Normalize w_packed to CPU int64 so file is portable across CPU & CUDA
                bits = BF.pack_bits(mod.lam) if isinstance(mod, BayesBinaryLinear) else mod.w_packed
                sd[f"{name}.w_packed"] = BF.repack_bits(bits.detach(), mod.in_features, "cpu")
                sd[f"{name}.alpha"] = mod.alpha.detach().cpu().half()
                if isinstance(mod, PackedBitLinear):
                    if mod.w_packed2 is not None:
                        sd[f"{name}.w_packed2"] = BF.repack_bits(mod.w_packed2.detach(), mod.in_features, "cpu")
                    if mod.alpha2 is not None:
                        sd[f"{name}.alpha2"] = mod.alpha2.detach().cpu().half()
                    if mod.col_scale is not None:
                        sd[f"{name}.col_scale"] = mod.col_scale.detach().cpu().half()
                if mod.bias is not None:
                    sd[f"{name}.bias"] = mod.bias.detach().cpu().half()
                if isinstance(mod, BinaryLoRALinear):
                    sd[f"{name}.lora_A"] = mod.lora_A.detach().cpu().half()
                    sd[f"{name}.lora_B"] = mod.lora_B.detach().cpu().half()

        sd["embed_tokens.weight"] = self.embed_tokens.weight.detach().cpu().half()
        sd["norm.weight"] = self.norm.weight.detach().cpu().half()
        if self.lm_head is not None:
            sd["lm_head.weight"] = self.lm_head.weight.detach().cpu().half()
        for i, layer in enumerate(self.layers):
            sd[f"layers.{i}.input_layernorm.weight"] = layer.input_layernorm.weight.detach().cpu().half()
            sd[f"layers.{i}.post_attention_layernorm.weight"] = layer.post_attention_layernorm.weight.detach().cpu().half()
            if layer.self_attn.q_norm is not None:
                sd[f"layers.{i}.self_attn.q_norm.weight"] = layer.self_attn.q_norm.weight.detach().cpu().half()
                sd[f"layers.{i}.self_attn.k_norm.weight"] = layer.self_attn.k_norm.weight.detach().cpu().half()

        payload = {
            "format": "bitorch-hf-v1",
            "config": asdict(self.config),
            "tokenizer_json": self.tokenizer_json,
            "state_dict": sd,
        }
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        torch.save(payload, path)

    @classmethod
    def from_bitorch(cls, path: str, device: Union[str, torch.device] = "cpu") -> "BitLlamaForCausalLM":
        """Load a portable .bitorch model file directly onto CPU or CUDA."""
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload.get("format") != "bitorch-hf-v1":
            raise ValueError(f"Unsupported .bitorch format: {payload.get('format')}")
        cfg = BitLlamaConfig(**payload["config"])
        sd = payload["state_dict"]
        target_dev = torch.device(device)

        model = cls(cfg, device="cpu")
        model.tokenizer_json = payload.get("tokenizer_json")

        with torch.no_grad():
            model.embed_tokens.weight.copy_(sd["embed_tokens.weight"].to(model.embed_tokens.weight.dtype))
            model.norm.weight.copy_(sd["norm.weight"].float())
            if model.lm_head is not None and "lm_head.weight" in sd:
                model.lm_head.weight.copy_(sd["lm_head.weight"].to(model.lm_head.weight.dtype))
            for i, layer in enumerate(model.layers):
                layer.input_layernorm.weight.copy_(sd[f"layers.{i}.input_layernorm.weight"].float())
                layer.post_attention_layernorm.weight.copy_(sd[f"layers.{i}.post_attention_layernorm.weight"].float())
                if layer.self_attn.q_norm is not None:
                    layer.self_attn.q_norm.weight.copy_(sd[f"layers.{i}.self_attn.q_norm.weight"].float())
                    layer.self_attn.k_norm.weight.copy_(sd[f"layers.{i}.self_attn.k_norm.weight"].float())

            for name, mod in model.named_modules():
                if isinstance(mod, (PackedBitLinear, BinaryLoRALinear)):
                    mod._buffers["w_packed"] = sd[f"{name}.w_packed"].contiguous()
                    mod._buffers["alpha"] = sd[f"{name}.alpha"].float().contiguous()
                    if isinstance(mod, PackedBitLinear):
                        if f"{name}.w_packed2" in sd:
                            mod._buffers["w_packed2"] = sd[f"{name}.w_packed2"].contiguous()
                        if f"{name}.alpha2" in sd:
                            mod._buffers["alpha2"] = sd[f"{name}.alpha2"].float().contiguous()
                        if f"{name}.col_scale" in sd:
                            mod._buffers["col_scale"] = sd[f"{name}.col_scale"].float().contiguous()
                    if f"{name}.bias" in sd:
                        mod._buffers["bias"] = sd[f"{name}.bias"].float().contiguous()
                    if isinstance(mod, BinaryLoRALinear):
                        mod.lora_A.copy_(sd[f"{name}.lora_A"].float())
                        mod.lora_B.copy_(sd[f"{name}.lora_B"].float())

        if target_dev.type != "cpu":
            model = model.to(target_dev)
        return model

    @classmethod
    def from_pretrained(
        cls,
        repo_or_dir: str,
        mode: str = "w1a8",
        lora_rank: int = 0,
        device: Union[str, torch.device] = "cpu",
        revision: Optional[str] = None,
        svid: bool = False,
    ) -> "BitLlamaForCausalLM":
        """Download/load a Hugging Face Llama/SmolLM/Qwen2/Mistral model and
        stream-pack all linear projections directly to 1-bit / 1.58-bit / dual-basis weights."""
        if os.path.isdir(repo_or_dir):
            local_dir = repo_or_dir
        else:
            from huggingface_hub import snapshot_download
            local_dir = snapshot_download(
                repo_id=repo_or_dir,
                revision=revision,
                allow_patterns=["config.json", "tokenizer.json", "*.safetensors", "*.safetensors.index.json"],
            )

        with open(os.path.join(local_dir, "config.json"), "r", encoding="utf-8") as f:
            hf_cfg = json.load(f)

        cfg = BitLlamaConfig.from_hf_dict(hf_cfg, quant_mode=mode, lora_rank=lora_rank, svid=svid)
        target_dev = torch.device(device)

        from safetensors import safe_open
        st_files = sorted(glob.glob(os.path.join(local_dir, "*.safetensors")))
        if not st_files:
            raise FileNotFoundError(f"No .safetensors files found in {local_dir}")

        # Build key -> safetensor file index without loading weights into RAM
        key_to_file: Dict[str, str] = {}
        for sf in st_files:
            with safe_open(sf, framework="pt", device="cpu") as f:
                for k in f.keys():
                    key_to_file[k] = sf

        # Detect attention bias & Qwen3 qk_norm automatically if present in checkpoint
        if "model.layers.0.self_attn.q_proj.bias" in key_to_file:
            cfg.attention_bias = True
        if "model.layers.0.self_attn.q_norm.weight" in key_to_file:
            cfg.qk_norm = True
        # Configs omit tie_word_embeddings when it equals the architecture's own default.
        if "tie_word_embeddings" not in hf_cfg:
            cfg.tie_word_embeddings = "lm_head.weight" not in key_to_file

        # Construct model shell on CPU first, then stream-pack each weight tensor
        model = cls(cfg, device="cpu")
        tok_path = os.path.join(local_dir, "tokenizer.json")
        if os.path.exists(tok_path):
            with open(tok_path, "r", encoding="utf-8") as f:
                model.tokenizer_json = f.read()

        handles = {sf: safe_open(sf, framework="pt", device="cpu") for sf in st_files}
        try:
            def get_tensor(key: str) -> torch.Tensor:
                return handles[key_to_file[key]].get_tensor(key).float()

            with torch.no_grad():
                model.embed_tokens.weight.copy_(get_tensor("model.embed_tokens.weight").to(model.embed_tokens.weight.dtype))
                model.norm.weight.copy_(get_tensor("model.norm.weight"))
                if model.lm_head is not None and "lm_head.weight" in key_to_file:
                    model.lm_head.weight.copy_(get_tensor("lm_head.weight").to(model.lm_head.weight.dtype))

                proj_map = [
                    ("self_attn.q_proj", lambda l: l.self_attn.q_proj),
                    ("self_attn.k_proj", lambda l: l.self_attn.k_proj),
                    ("self_attn.v_proj", lambda l: l.self_attn.v_proj),
                    ("self_attn.o_proj", lambda l: l.self_attn.o_proj),
                    ("mlp.gate_proj", lambda l: l.mlp.gate_proj),
                    ("mlp.up_proj", lambda l: l.mlp.up_proj),
                    ("mlp.down_proj", lambda l: l.mlp.down_proj),
                ]

                for i, layer in enumerate(model.layers):
                    prefix = f"model.layers.{i}"
                    layer.input_layernorm.weight.copy_(get_tensor(f"{prefix}.input_layernorm.weight"))
                    layer.post_attention_layernorm.weight.copy_(get_tensor(f"{prefix}.post_attention_layernorm.weight"))
                    if layer.self_attn.q_norm is not None:
                        layer.self_attn.q_norm.weight.copy_(get_tensor(f"{prefix}.self_attn.q_norm.weight"))
                        layer.self_attn.k_norm.weight.copy_(get_tensor(f"{prefix}.self_attn.k_norm.weight"))

                    for suffix, getter in proj_map:
                        mod = getter(layer)
                        w = get_tensor(f"{prefix}.{suffix}.weight")
                        if isinstance(mod, PackedBitLinear):
                            mod.pack_from_weight(w)
                        else:
                            wp, alpha = BF.pack_bits_with_alpha(w)
                            mod._buffers["w_packed"] = wp
                            mod._buffers["alpha"] = alpha
                        b_key = f"{prefix}.{suffix}.bias"
                        if b_key in key_to_file:
                            mod._buffers["bias"] = get_tensor(b_key)
                        del w
        finally:
            handles.clear()

        if target_dev.type != "cpu":
            model = model.to(target_dev)
        return model
