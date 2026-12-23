"""Inference-first 1-bit packed linear layer (PackedBitLinear).

Stores only bit-packed weights (int64 on CPU, int32 on CUDA), per-output-channel
scale alpha, and optional bias — zero FP32 weight matrices retained in memory.
"""

import math
from typing import Optional
import torch
import torch.nn as nn

from .. import functional as BF
from ..nn._packed import PackedBufferMixin, binary_source
from ..nn.bayes import BayesBinaryLinear
from ..nn.lora import BinaryLoRALinear


class PackedBitLinear(PackedBufferMixin, nn.Module):
    """1-bit packed linear projection backed by BiTorch's C++/CUDA kernels.

    Supports three compute modes:
      - "w1a8":  BitNet W1A8 (1-bit weights x per-token INT8 activations)
      - "w1a32": W1A32 (1-bit weights x FP32 activations)
      - "w1a1":  W1A1 (XNOR-POPCNT binary weights x binary activations)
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
    ):
        super().__init__()
        if mode not in ("w1a8", "w1a32", "w1a1"):
            raise ValueError(f"Unsupported mode: {mode}. Expected 'w1a8', 'w1a32', or 'w1a1'.")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.mode = mode

        if weight is None:
            w = torch.randn(out_features, in_features, device=device) * (1.0 / math.sqrt(in_features))
        else:
            w = weight.detach().float()
            if device is not None:
                w = w.to(device)

        w_packed, alpha = BF.pack_bits_with_alpha(w)
        self.register_buffer("w_packed", w_packed)
        self.register_buffer("alpha", alpha)

        if bias or bias_tensor is not None:
            b = (
                bias_tensor.detach().clone().float().to(alpha.device)
                if bias_tensor is not None
                else torch.zeros(out_features, device=alpha.device)
            )
            self.register_buffer("bias", b)
        else:
            self.register_buffer("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x if x.dtype == torch.float32 else x.float()
        if self.mode == "w1a8":
            out = BF.w1a8_linear_packed(x_f, self.w_packed, self.in_features, self.alpha, self.bias)
        elif self.mode == "w1a32":
            out = BF.w1a32_linear_packed(x_f, self.w_packed, self.in_features, self.alpha, self.bias)
        else:
            out = BF.binary_linear_packed(x_f, self.w_packed, self.in_features, self.alpha, self.bias)
        return out.to(x.dtype) if out.dtype != x.dtype else out

    def memory_bytes(self) -> int:
        total = self.w_packed.numel() * self.w_packed.element_size() + self.alpha.numel() * 4
        if self.bias is not None:
            total += self.bias.numel() * 4
        return total

    @classmethod
    def from_linear(cls, linear: nn.Linear, mode: str = "w1a8") -> "PackedBitLinear":
        weight, alpha = binary_source(linear)
        layer = cls(
            linear.in_features,
            linear.out_features,
            bias=(linear.bias is not None),
            mode=mode,
            weight=weight,
            bias_tensor=linear.bias,
        )
        if alpha is not None:
            layer.alpha.copy_(alpha)
        return layer

    def to_bayes(self, lam_init: float = 3.0) -> BayesBinaryLinear:
        """Trainable BayesBinaryLinear whose MAP weights equal this layer's bits."""
        layer = BayesBinaryLinear(
            self.in_features,
            self.out_features,
            bias=(self.bias is not None),
            lam_init=lam_init,
            tau=1.0,
            binary_activations=(self.mode == "w1a1"),
        ).to(self.alpha.device)
        with torch.no_grad():
            layer.lam.copy_(BF.unpack_bits(self.w_packed, self.in_features) * lam_init)
            layer.alpha.copy_(self.alpha)
            if self.bias is not None:
                layer.bias.copy_(self.bias)
        return layer

    def to_binary_lora(self, rank: int = 8, lora_alpha: float = 16.0) -> BinaryLoRALinear:
        """Attach trainable FP32 LoRA adapters directly onto this 1-bit packed base."""
        blora = BinaryLoRALinear(
            self.in_features,
            self.out_features,
            rank=rank,
            lora_alpha=lora_alpha,
            bias=(self.bias is not None),
            mode=self.mode,
            device=self.alpha.device,
        )
        blora._buffers["w_packed"] = self.w_packed.clone()
        blora._buffers["alpha"] = self.alpha.clone()
        if self.bias is not None:
            blora._buffers["bias"] = self.bias.clone()
        return blora

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, mode='{self.mode}'"
        )
