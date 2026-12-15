"""BinaryLinear module mirroring torch.nn.Linear with automatic eval/freeze 1-bit weight caching."""

import math
from typing import Optional
import torch
import torch.nn as nn

from .. import functional as BF


class BinaryLinear(nn.Module):
    """
    Drop-in replacement for `torch.nn.Linear` using 1-bit weights and activations.

    During training, maintains full-precision latent weights and uses custom
    AVX2/CUDA XNOR-POPCNT GEMM for forward and fused STE kernels for backward.
    During inference (`eval()` + `torch.no_grad()`, or explicit `freeze()`),
    automatically caches 1-bit packed weights (32x smaller!) and XNOR-Net scaling
    factors `alpha` for zero weight-quantization overhead.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        weight_scale: bool = True,
        ste: str = "approx_sign",
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight_scale = weight_scale
        self.ste = ste

        factory_kwargs = {"device": device, "dtype": dtype or torch.float32}
        self.weight = nn.Parameter(
            torch.empty((out_features, in_features), **factory_kwargs)
        )
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features, **factory_kwargs))
        else:
            self.register_parameter("bias", None)

        self._frozen = False
        self._weight_packed: Optional[torch.Tensor] = None
        self._cached_alpha: Optional[torch.Tensor] = None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1.0 / math.sqrt(fan_in) if fan_in > 0 else 0.0
            nn.init.uniform_(self.bias, -bound, bound)

    @torch.no_grad()
    def freeze(self) -> "BinaryLinear":
        """Pre-pack binary weights and cache alpha for ultra-fast inference."""
        if self.weight_scale:
            packed, alpha = BF.pack_bits_with_alpha(self.weight.detach())
            self._weight_packed = packed
            self._cached_alpha = alpha
        else:
            self._weight_packed = BF.pack_bits(self.weight.detach())
            self._cached_alpha = None
        self._frozen = True
        return self

    def unfreeze(self) -> "BinaryLinear":
        """Invalidate packed weight cache (called automatically on `.train(True)`)."""
        self._frozen = False
        self._weight_packed = None
        self._cached_alpha = None
        return self

    @property
    def is_frozen(self) -> bool:
        return self._frozen

    def train(self, mode: bool = True) -> "BinaryLinear":
        super().train(mode)
        if mode:
            self.unfreeze()
        return self

    def _apply(self, fn):
        self.unfreeze()
        return super()._apply(fn)

    def packed_weight_bytes(self) -> int:
        if self._weight_packed is not None:
            b = self._weight_packed.numel() * self._weight_packed.element_size()
            if self._cached_alpha is not None:
                b += self._cached_alpha.numel() * self._cached_alpha.element_size()
            return b
        # Theoretical packed size (64-bit aligned)
        words = (self.in_features + 63) // 64
        b = self.out_features * words * 8
        if self.weight_scale:
            b += self.out_features * 4
        return b

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if not self.training and not torch.is_grad_enabled():
            if (
                not self._frozen
                or self._weight_packed is None
                or self._weight_packed.device != input.device
            ):
                self.freeze()
            return BF.binary_linear_packed(
                input,
                self._weight_packed,
                self.in_features,
                self._cached_alpha,
                self.bias,
            )
        return BF.binary_linear(
            input, self.weight, self.bias, self.weight_scale, self.ste
        )

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        weight_scale: bool = True,
        ste: str = "approx_sign",
    ) -> "BinaryLinear":
        """Convert an existing `torch.nn.Linear` layer into a `BinaryLinear`."""
        layer = cls(
            linear.in_features,
            linear.out_features,
            bias=(linear.bias is not None),
            weight_scale=weight_scale,
            ste=ste,
            device=linear.weight.device,
            dtype=linear.weight.dtype,
        )
        with torch.no_grad():
            layer.weight.copy_(linear.weight)
            if linear.bias is not None and layer.bias is not None:
                layer.bias.copy_(linear.bias)
        return layer

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, weight_scale={self.weight_scale}, "
            f"ste='{self.ste}', frozen={self._frozen}"
        )
