"""
Binary-LoRA: 1-Bit Packed Frozen Base (0.125 B/param) + Low-Rank FP32 LoRA Adapters.

Enables fine-tuning multi-billion-parameter models on a 4 GB GPU by deleting
the FP32 base weight tensor completely and storing ONLY the 1-bit packed
uint64/uint32 base + channel scale alpha + small FP32 LoRA (A, B) matrices!
Supports BitNet W1A8 (default, near-FP32 accuracy!), W1A32, and W1A1 base kernels.
"""

import math
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import functional as BF


class _FrozenPackedBaseFn(torch.autograd.Function):
    """Forward uses packed 1-bit C++/CUDA kernel; backward propagates grad_x through
    the frozen 1-bit base weight (unpacking transiently) without storing FP32 weights."""

    @staticmethod
    def forward(ctx, x, w_packed, alpha, bias, in_features: int, mode: str):
        ctx.save_for_backward(w_packed, alpha)
        ctx.in_features = in_features
        if mode == "w1a8":
            return BF.w1a8_linear_packed(x, w_packed, in_features, alpha, bias)
        if mode == "w1a32":
            return BF.w1a32_linear_packed(x, w_packed, in_features, alpha, bias)
        return BF.binary_linear_packed(x, w_packed, in_features, alpha, bias)

    @staticmethod
    def backward(ctx, grad_output):
        grad_x = None
        if ctx.needs_input_grad[0]:
            w_packed, alpha = ctx.saved_tensors
            w_bin = BF.unpack_bits(w_packed, ctx.in_features)
            go = grad_output.contiguous().view(-1, w_bin.size(0))
            if alpha is not None:
                go = go * alpha.unsqueeze(0)
            grad_x = torch.mm(go, w_bin).view(grad_output.shape[:-1] + (ctx.in_features,))
        return grad_x, None, None, None, None, None


class BinaryLoRALinear(nn.Module):
    """
    Frozen 1-bit packed base weight (NO FP32 weight stored!) + trainable LoRA adapters:
        y = base_1bit(x) + (lora_alpha / rank) * (x @ A^T @ B^T)
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 8,
        lora_alpha: float = 16.0,
        bias: bool = False,
        mode: str = "w1a8",  # "w1a8" (BitNet) | "w1a32" | "w1a1"
        base_weight: Optional[torch.Tensor] = None,
        base_bias: Optional[torch.Tensor] = None,
        device=None,
    ):
        super().__init__()
        assert mode in ("w1a8", "w1a32", "w1a1"), f"Invalid mode: {mode}"
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.lora_alpha = lora_alpha
        self.scaling = lora_alpha / float(rank)
        self.mode = mode

        if base_weight is None:
            w_init = torch.randn(out_features, in_features, device=device) * (1.0 / math.sqrt(in_features))
        else:
            w_init = base_weight.detach().float()
            device = w_init.device

        w_packed, alpha = BF.pack_bits_with_alpha(w_init)
        # Stored as non-trainable buffers — ZERO FP32 base weights kept in VRAM!
        self.register_buffer("w_packed", w_packed)
        self.register_buffer("alpha", alpha)

        if bias or base_bias is not None:
            b = base_bias.detach().clone().float() if base_bias is not None else torch.zeros(out_features, device=device)
            self.register_buffer("bias", b)
        else:
            self.register_buffer("bias", None)

        # Trainable low-rank FP32 LoRA adapters (< 1% of base parameters!)
        self.lora_A = nn.Parameter(torch.empty(rank, in_features, device=device))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank, device=device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def _apply(self, fn):
        old_packed = self.w_packed
        # Detach w_packed during super()._apply(fn) so dtype casts (.half/.float) never corrupt packed bits
        self._buffers["w_packed"] = None
        super()._apply(fn)
        new_dev = self.lora_A.device
        if old_packed is not None:
            if new_dev != old_packed.device:
                old_w = BF.unpack_bits(old_packed, self.in_features)
                self._buffers["w_packed"] = BF.pack_bits(old_w.to(new_dev))
            else:
                self._buffers["w_packed"] = old_packed
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = _FrozenPackedBaseFn.apply(
            x, self.w_packed, self.alpha, self.bias, self.in_features, self.mode
        )
        lora_out = F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling
        return base_out + lora_out

    def memory_bytes(self) -> int:
        base_b = self.w_packed.numel() * self.w_packed.element_size() + self.alpha.numel() * 4
        if self.bias is not None:
            base_b += self.bias.numel() * 4
        lora_b = (self.lora_A.numel() + self.lora_B.numel()) * 4
        return base_b + lora_b

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        rank: int = 8,
        lora_alpha: float = 16.0,
        mode: str = "w1a8",
    ) -> "BinaryLoRALinear":
        return cls(
            linear.in_features,
            linear.out_features,
            rank=rank,
            lora_alpha=lora_alpha,
            bias=(linear.bias is not None),
            mode=mode,
            base_weight=linear.weight,
            base_bias=linear.bias,
        )


def apply_binary_lora(
    model: nn.Module,
    rank: int = 8,
    lora_alpha: float = 16.0,
    mode: str = "w1a8",
    skip=("embed", "lm_head", "head"),
) -> nn.Module:
    """
    Freeze all existing parameters and replace linear layers (nn.Linear,
    BinaryLinear, STEBinaryLinear outside `skip`) with 1-bit packed
    `BinaryLoRALinear` layers (32x base weight reduction!).
    """
    from .linear import BinaryLinear
    from .ste_layers import STEBinaryLinear

    target_types = (nn.Linear, BinaryLinear, STEBinaryLinear)

    for p in model.parameters():
        p.requires_grad_(False)

    for name, mod in list(model.named_modules()):
        for cname, child in list(mod.named_children()):
            full = f"{name}.{cname}" if name else cname
            if isinstance(child, target_types) and not any(s in full for s in skip):
                blora = BinaryLoRALinear.from_linear(
                    child, rank=rank, lora_alpha=lora_alpha, mode=mode
                )
                setattr(mod, cname, blora)
    return model
