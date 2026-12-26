"""Inference-first 1-bit / 1.58-bit / 2-basis packed linear layer (PackedBitLinear).

Stores only bit-packed weights (int64 on CPU, int32 on CUDA), per-output-channel
scale alpha (and optional second plane / column scale), and optional bias — zero
FP32 weight matrices retained in memory.
"""

import math
from typing import Optional
import torch
import torch.nn as nn

from .. import functional as BF
from ..nn._packed import PackedBufferMixin, binary_source
from ..nn.bayes import BayesBinaryLinear
from ..nn.lora import BinaryLoRALinear

SUPPORTED_MODES = ("w1a8", "w1a32", "w1a1", "w158a8", "w1x2a8")


class PackedBitLinear(PackedBufferMixin, nn.Module):
    """Bit-packed linear projection backed by BiTorch's C++/CUDA kernels.

    Supports five compute modes:
      - "w1a8":   BitNet W1A8 (1-bit weights x per-token INT8 activations)
      - "w1a32":  W1A32 (1-bit weights x FP32 activations)
      - "w1a1":   W1A1 (XNOR-POPCNT binary weights x binary activations)
      - "w158a8": BitNet b1.58 Ternary ({-1, 0, +1} weights x per-token INT8 activations)
      - "w1x2a8": Dual-Basis 1-bit (BiLLM / ARB-LLM alpha1*B1 + alpha2*B2 x INT8 activations)

    For 1-bit modes ("w1a8", "w1a32", "w1a1"), setting `svid=True` uses OneBit/ARB-LLM
    Sign-Value-Independent Decomposition W ~= diag(alpha) @ B @ diag(col_scale).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        mode: str = "w1a8",
        weight: Optional[torch.Tensor] = None,
        bias_tensor: Optional[torch.Tensor] = None,
        device=None,
        svid: bool = False,
        col_weights: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        if mode not in SUPPORTED_MODES:
            raise ValueError(f"Unsupported mode: {mode}. Expected one of {SUPPORTED_MODES}.")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.mode = mode
        self.svid = bool(svid)

        if weight is None:
            w = torch.randn(out_features, in_features, device=device) * (1.0 / math.sqrt(in_features))
        else:
            w = weight.detach().float()
            if device is not None:
                w = w.to(device)

        self.register_buffer("w_packed2", None)
        self.register_buffer("alpha2", None)
        self.register_buffer("col_scale", None)

        if mode == "w158a8":
            pos_p, neg_p, alpha = BF.pack_ternary_with_alpha(w)
            self.register_buffer("w_packed", pos_p)
            self.register_buffer("w_packed2", neg_p)
            self.register_buffer("alpha", alpha)
        elif mode == "w1x2a8":
            w1_p, a1, w2_p, a2 = BF.pack_dual_basis(w, col_weights=col_weights)
            self.register_buffer("w_packed", w1_p)
            self.register_buffer("w_packed2", w2_p)
            self.register_buffer("alpha", a1)
            self.register_buffer("alpha2", a2)
        elif svid:
            w_packed, g, h = BF.pack_svid_1bit(w, col_weights=col_weights)
            self.register_buffer("w_packed", w_packed)
            self.register_buffer("alpha", g)
            self.register_buffer("col_scale", h)
        else:
            w_packed, alpha = BF.pack_bits_with_alpha(w)
            self.register_buffer("w_packed", w_packed)
            self.register_buffer("alpha", alpha)

        if bias or bias_tensor is not None:
            b = (
                bias_tensor.detach().clone().float().to(self.alpha.device)
                if bias_tensor is not None
                else torch.zeros(out_features, device=self.alpha.device)
            )
            self.register_buffer("bias", b)
        else:
            self.register_buffer("bias", None)

    @torch.no_grad()
    def pack_from_weight(
        self,
        weight: torch.Tensor,
        col_weights: Optional[torch.Tensor] = None,
    ) -> None:
        """Re-pack this layer's buffers directly from an FP32/FP16 weight matrix."""
        w = weight.detach().float()
        if self.mode == "w158a8":
            pos_p, neg_p, alpha = BF.pack_ternary_with_alpha(w)
            self._buffers["w_packed"] = pos_p
            self._buffers["w_packed2"] = neg_p
            self._buffers["alpha"] = alpha
            self._buffers["alpha2"] = None
            self._buffers["col_scale"] = None
        elif self.mode == "w1x2a8":
            w1_p, a1, w2_p, a2 = BF.pack_dual_basis(w, col_weights=col_weights)
            self._buffers["w_packed"] = w1_p
            self._buffers["w_packed2"] = w2_p
            self._buffers["alpha"] = a1
            self._buffers["alpha2"] = a2
            self._buffers["col_scale"] = None
        elif self.svid:
            w_packed, g, h = BF.pack_svid_1bit(w, col_weights=col_weights)
            self._buffers["w_packed"] = w_packed
            self._buffers["w_packed2"] = None
            self._buffers["alpha"] = g
            self._buffers["alpha2"] = None
            self._buffers["col_scale"] = h
        else:
            w_packed, alpha = BF.pack_bits_with_alpha(w)
            self._buffers["w_packed"] = w_packed
            self._buffers["w_packed2"] = None
            self._buffers["alpha"] = alpha
            self._buffers["alpha2"] = None
            self._buffers["col_scale"] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x if x.dtype == torch.float32 else x.float()
        if self.col_scale is not None:
            x_f = x_f * self.col_scale
        if self.mode == "w1a8":
            out = BF.w1a8_linear_packed(x_f, self.w_packed, self.in_features, self.alpha, self.bias)
        elif self.mode == "w158a8":
            out = BF.w158a8_linear_packed(
                x_f, self.w_packed, self.w_packed2, self.in_features, self.alpha, self.bias
            )
        elif self.mode == "w1x2a8":
            out = BF.w1x2a8_linear_packed(
                x_f, self.w_packed, self.w_packed2, self.in_features, self.alpha, self.alpha2, self.bias
            )
        elif self.mode == "w1a32":
            out = BF.w1a32_linear_packed(x_f, self.w_packed, self.in_features, self.alpha, self.bias)
        else:
            out = BF.binary_linear_packed(x_f, self.w_packed, self.in_features, self.alpha, self.bias)
        return out.to(x.dtype) if out.dtype != x.dtype else out

    def memory_bytes(self) -> int:
        total = self.w_packed.numel() * self.w_packed.element_size() + self.alpha.numel() * 4
        if self.w_packed2 is not None:
            total += self.w_packed2.numel() * self.w_packed2.element_size()
        if self.alpha2 is not None:
            total += self.alpha2.numel() * 4
        if self.col_scale is not None:
            total += self.col_scale.numel() * 4
        if self.bias is not None:
            total += self.bias.numel() * 4
        return total

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        mode: str = "w1a8",
        svid: bool = False,
        col_weights: Optional[torch.Tensor] = None,
    ) -> "PackedBitLinear":
        weight, alpha = binary_source(linear)
        layer = cls(
            linear.in_features,
            linear.out_features,
            bias=(linear.bias is not None),
            mode=mode,
            weight=weight,
            bias_tensor=linear.bias,
            svid=svid,
            col_weights=col_weights,
        )
        if alpha is not None and mode in ("w1a8", "w1a32", "w1a1") and not svid:
            layer.alpha.copy_(alpha)
        return layer

    @torch.no_grad()
    def dequantize(self) -> torch.Tensor:
        """Reconstruct the effective FP32 weight matrix [out_features, in_features]."""
        if self.mode == "w158a8":
            pos = (BF.unpack_bits(self.w_packed, self.in_features) > 0).float()
            neg = (BF.unpack_bits(self.w_packed2, self.in_features) > 0).float()
            w = (pos - neg) * self.alpha.unsqueeze(1)
        elif self.mode == "w1x2a8":
            w = BF.unpack_bits(self.w_packed, self.in_features) * self.alpha.unsqueeze(1)
            w = w + BF.unpack_bits(self.w_packed2, self.in_features) * self.alpha2.unsqueeze(1)
        else:
            w = BF.unpack_bits(self.w_packed, self.in_features) * self.alpha.unsqueeze(1)
        if self.col_scale is not None:
            w = w * self.col_scale.unsqueeze(0)
        return w

    def to_bayes(self, lam_init: float = 3.0) -> BayesBinaryLinear:
        """Trainable BayesBinaryLinear whose MAP weights match this layer."""
        layer = BayesBinaryLinear(
            self.in_features,
            self.out_features,
            bias=(self.bias is not None),
            lam_init=lam_init,
            tau=1.0,
            binary_activations=(self.mode == "w1a1"),
        ).to(self.alpha.device)
        with torch.no_grad():
            if self.mode in ("w158a8", "w1x2a8") or self.col_scale is not None:
                w_eff = self.dequantize()
                sign = torch.where(w_eff >= 0.0, 1.0, -1.0)
                layer.lam.copy_(sign * lam_init)
                layer.alpha.copy_(w_eff.abs().mean(dim=1).clamp_min(1e-6))
            else:
                layer.lam.copy_(BF.unpack_bits(self.w_packed, self.in_features) * lam_init)
                layer.alpha.copy_(self.alpha)
            if self.bias is not None:
                layer.bias.copy_(self.bias)
        return layer

    def to_binary_lora(self, rank: int = 8, lora_alpha: float = 16.0) -> BinaryLoRALinear:
        """Attach trainable FP32 LoRA adapters directly onto a 1-bit packed base."""
        target_mode = self.mode if self.mode in ("w1a8", "w1a32", "w1a1") else "w1a8"
        if self.mode in ("w158a8", "w1x2a8") or self.col_scale is not None:
            w_eff = self.dequantize()
            return BinaryLoRALinear(
                self.in_features,
                self.out_features,
                rank=rank,
                lora_alpha=lora_alpha,
                bias=(self.bias is not None),
                mode=target_mode,
                base_weight=w_eff,
                base_bias=self.bias,
                device=self.alpha.device,
            )
        blora = BinaryLoRALinear(
            self.in_features,
            self.out_features,
            rank=rank,
            lora_alpha=lora_alpha,
            bias=(self.bias is not None),
            mode=target_mode,
            device=self.alpha.device,
        )
        blora._buffers["w_packed"] = self.w_packed.clone()
        blora._buffers["alpha"] = self.alpha.clone()
        if self.bias is not None:
            blora._buffers["bias"] = self.bias.clone()
        return blora

    def extra_repr(self) -> str:
        s = (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, mode='{self.mode}'"
        )
        if self.svid:
            s += ", svid=True"
        return s
