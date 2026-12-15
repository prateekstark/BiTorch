"""
High-Performance Binary Transformer modules for BiTorch:
  - RMSNorm
  - BinaryMultiheadAttention
  - BinaryTransformerBlock (Pre-RMSNorm, residual, binary QKV/Out/FFN)
  - BinaryTransformerEncoder (sequence classification / ViT / encoder)
  - BinaryGPT (causal autoregressive Transformer LM)

Supports all 4 backend layer modes cleanly for direct apples-to-apples comparison:
  - 'bitorch' : BiTorch W1A1 XNOR-POPCNT BinaryLinear (fastest!)
  - 'bayes'   : BayesBiNN 2.0 BayesBinaryLinear (Gumbel-Sigmoid / LRT + packed MAP inference)
  - 'ste'     : STEBinaryLinear (clipped / approx_sign / tanh / identity + packed inference)
  - 'fp32'    : Standard PyTorch nn.Linear baseline
"""

from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from .linear import BinaryLinear
from .bayes import BayesBinaryLinear
from .ste_layers import STEBinaryLinear


def _make_linear(
    in_features: int,
    out_features: int,
    bias: bool = False,
    layer_type: str = "bitorch",
    binary_activations: bool = True,
    ste: str = "approx_sign",
    tau: float = 8.0,
    lam_init: float = 6.0,
    lrt: bool = False,
) -> nn.Module:
    if layer_type == "fp32":
        return nn.Linear(in_features, out_features, bias=bias)
    if layer_type == "bitorch":
        if binary_activations:
            return BinaryLinear(in_features, out_features, bias=bias, ste=ste)
        return STEBinaryLinear(
            in_features, out_features, bias=bias, ste=ste, binary_activations=False
        )
    if layer_type == "ste":
        return STEBinaryLinear(
            in_features,
            out_features,
            bias=bias,
            ste=ste,
            binary_activations=binary_activations,
        )
    if layer_type == "bayes":
        return BayesBinaryLinear(
            in_features,
            out_features,
            bias=bias,
            lam_init=lam_init,
            tau=tau,
            binary_activations=binary_activations,
            lrt=lrt,
            ste=ste,
        )
    raise ValueError(f"Unknown layer_type: {layer_type}")


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (LLaMA / BitNet standard)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


class BinaryMultiheadAttention(nn.Module):
    """Multi-Head Self-Attention with binarized Q/K/V and output projections."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dropout: float = 0.0,
        bias: bool = False,
        layer_type: str = "bitorch",
        binary_activations: bool = True,
        ste: str = "approx_sign",
        tau: float = 8.0,
        lam_init: float = 6.0,
        lrt: bool = False,
    ):
        super().__init__()
        assert d_model % nhead == 0, "d_model must be divisible by nhead"
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.dropout = dropout

        kw = dict(
            bias=bias,
            layer_type=layer_type,
            binary_activations=binary_activations,
            ste=ste,
            tau=tau,
            lam_init=lam_init,
            lrt=lrt,
        )
        self.qkv_proj = _make_linear(d_model, 3 * d_model, **kw)
        self.out_proj = _make_linear(d_model, d_model, **kw)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        is_causal: bool = False,
    ) -> torch.Tensor:
        B, S, D = x.shape
        qkv = self.qkv_proj(x).view(B, S, 3, self.nhead, self.head_dim)
        q, k, v = qkv.unbind(dim=2)  # each [B, S, H, Dh]
        q = q.transpose(1, 2)        # [B, H, S, Dh]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        drop_p = self.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=drop_p, is_causal=is_causal
        )
        out = out.transpose(1, 2).contiguous().view(B, S, D)
        return self.out_proj(out)


class BinaryTransformerBlock(nn.Module):
    """Pre-RMSNorm Transformer block with Binary MHA and Binary FFN."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        d_ff: Optional[int] = None,
        dropout: float = 0.0,
        layer_type: str = "bitorch",
        binary_activations: bool = True,
        ste: str = "approx_sign",
        tau: float = 8.0,
        lam_init: float = 6.0,
        lrt: bool = False,
    ):
        super().__init__()
        d_ff = d_ff or (4 * d_model)
        self.norm1 = RMSNorm(d_model)
        self.attn = BinaryMultiheadAttention(
            d_model,
            nhead,
            dropout=dropout,
            layer_type=layer_type,
            binary_activations=binary_activations,
            ste=ste,
            tau=tau,
            lam_init=lam_init,
            lrt=lrt,
        )
        self.norm2 = RMSNorm(d_model)
        kw = dict(
            bias=False,
            layer_type=layer_type,
            binary_activations=binary_activations,
            ste=ste,
            tau=tau,
            lam_init=lam_init,
            lrt=lrt,
        )
        self.fc1 = _make_linear(d_model, d_ff, **kw)
        self.act = nn.GELU()
        self.ffn_norm = RMSNorm(d_ff) if binary_activations else nn.Identity()
        self.fc2 = _make_linear(d_ff, d_model, **kw)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        is_causal: bool = False,
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), attn_mask=attn_mask, is_causal=is_causal)
        h = self.ffn_norm(self.act(self.fc1(self.norm2(x))))
        return x + self.fc2(h)


class BinaryTransformerEncoder(nn.Module):
    """Stack of BinaryTransformerBlocks for sequence classification / ViT tasks."""

    def __init__(
        self,
        in_dim: int,
        d_model: int,
        nhead: int,
        num_layers: int,
        num_classes: int,
        d_ff: Optional[int] = None,
        max_seq_len: int = 512,
        layer_type: str = "bitorch",
        binary_activations: bool = True,
        ste: str = "approx_sign",
        tau: float = 8.0,
        lam_init: float = 6.0,
        lrt: bool = False,
    ):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, max_seq_len, d_model) * 0.02)
        self.blocks = nn.ModuleList(
            [
                BinaryTransformerBlock(
                    d_model=d_model,
                    nhead=nhead,
                    d_ff=d_ff,
                    layer_type=layer_type,
                    binary_activations=binary_activations,
                    ste=ste,
                    tau=tau,
                    lam_init=lam_init,
                    lrt=lrt,
                )
                for _ in range(num_layers)
            ]
        )
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        S = x.size(1)
        h = self.in_proj(x) + self.pos_emb[:, :S, :]
        for blk in self.blocks:
            h = blk(h, is_causal=False)
        h = self.norm(h).mean(dim=1)
        return self.head(h)


class BinaryGPT(nn.Module):
    """Causal autoregressive Binary Transformer Language Model."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        nhead: int = 4,
        num_layers: int = 4,
        d_ff: Optional[int] = None,
        max_seq_len: int = 512,
        layer_type: str = "bitorch",
        binary_activations: bool = True,
        ste: str = "approx_sign",
        tau: float = 8.0,
        lam_init: float = 6.0,
        lrt: bool = False,
    ):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, max_seq_len, d_model) * 0.02)
        self.blocks = nn.ModuleList(
            [
                BinaryTransformerBlock(
                    d_model=d_model,
                    nhead=nhead,
                    d_ff=d_ff,
                    layer_type=layer_type,
                    binary_activations=binary_activations,
                    ste=ste,
                    tau=tau,
                    lam_init=lam_init,
                    lrt=lrt,
                )
                for _ in range(num_layers)
            ]
        )
        self.norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, S = idx.shape
        h = self.tok_emb(idx) + self.pos_emb[:, :S, :]
        for blk in self.blocks:
            h = blk(h, is_causal=True)
        return self.lm_head(self.norm(h))
