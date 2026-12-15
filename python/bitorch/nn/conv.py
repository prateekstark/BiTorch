"""BinaryConv2d module mirroring torch.nn.Conv2d with 1-bit im2col + XNOR-POPCNT GEMM."""

import math
from typing import Optional, Tuple, Union
import torch
import torch.nn as nn

from .. import functional as BF


def _pair(v: Union[int, Tuple[int, int]]) -> Tuple[int, int]:
    return (v, v) if isinstance(v, int) else (int(v[0]), int(v[1]))


class BinaryConv2d(nn.Module):
    """
    Drop-in replacement for `torch.nn.Conv2d` using 1-bit weights and activations.

    Uses channels-last weight packing (`[C_out, kH, kW, C_in]`) for word-aligned
    1-bit im2col and exact zero-padding border correction so outputs match
    `F.conv2d(sign(x), sign(w), padding=p) * alpha + bias` bit-for-bit!
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Union[int, Tuple[int, int]],
        stride: Union[int, Tuple[int, int]] = 1,
        padding: Union[int, Tuple[int, int]] = 0,
        dilation: Union[int, Tuple[int, int]] = 1,
        bias: bool = True,
        weight_scale: bool = True,
        ste: str = "approx_sign",
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = _pair(kernel_size)
        self.stride = _pair(stride)
        self.padding = _pair(padding)
        self.dilation = _pair(dilation)
        self.weight_scale = weight_scale
        self.ste = ste

        factory_kwargs = {"device": device, "dtype": dtype or torch.float32}
        self.weight = nn.Parameter(
            torch.empty(
                (out_channels, in_channels, self.kernel_size[0], self.kernel_size[1]),
                **factory_kwargs,
            )
        )
        if bias:
            self.bias = nn.Parameter(torch.empty(out_channels, **factory_kwargs))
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
    def freeze(self) -> "BinaryConv2d":
        """Pre-pack binary weights in [C_out, kH, kW, C_in] layout and cache alpha."""
        w_nhwc = (
            self.weight.detach()
            .permute(0, 2, 3, 1)
            .contiguous()
            .view(self.out_channels, -1)
        )
        if self.weight_scale:
            packed, alpha = BF.pack_bits_with_alpha(w_nhwc)
            self._weight_packed = packed
            self._cached_alpha = alpha
        else:
            self._weight_packed = BF.pack_bits(w_nhwc)
            self._cached_alpha = None
        self._frozen = True
        return self

    def unfreeze(self) -> "BinaryConv2d":
        self._frozen = False
        self._weight_packed = None
        self._cached_alpha = None
        return self

    @property
    def is_frozen(self) -> bool:
        return self._frozen

    def train(self, mode: bool = True) -> "BinaryConv2d":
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
        K = self.in_channels * self.kernel_size[0] * self.kernel_size[1]
        words = (K + 63) // 64
        b = self.out_channels * words * 8
        if self.weight_scale:
            b += self.out_channels * 4
        return b

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if not self.training and not torch.is_grad_enabled():
            if (
                not self._frozen
                or self._weight_packed is None
                or self._weight_packed.device != input.device
            ):
                self.freeze()
            return BF.binary_conv2d_packed(
                input,
                self._weight_packed,
                self.out_channels,
                self.kernel_size,
                self.stride,
                self.padding,
                self.dilation,
                self._cached_alpha,
                self.bias,
            )
        return BF.binary_conv2d(
            input,
            self.weight,
            self.bias,
            self.stride,
            self.padding,
            self.dilation,
            self.weight_scale,
            self.ste,
        )

    @classmethod
    def from_conv2d(
        cls,
        conv: nn.Conv2d,
        weight_scale: bool = True,
        ste: str = "approx_sign",
    ) -> "BinaryConv2d":
        """Convert an existing `torch.nn.Conv2d` (groups=1) into a `BinaryConv2d`."""
        if conv.groups != 1:
            raise ValueError("BinaryConv2d currently supports groups=1 only")
        layer = cls(
            conv.in_channels,
            conv.out_channels,
            conv.kernel_size,
            stride=conv.stride,
            padding=conv.padding,
            dilation=conv.dilation,
            bias=(conv.bias is not None),
            weight_scale=weight_scale,
            ste=ste,
            device=conv.weight.device,
            dtype=conv.weight.dtype,
        )
        with torch.no_grad():
            layer.weight.copy_(conv.weight)
            if conv.bias is not None and layer.bias is not None:
                layer.bias.copy_(conv.bias)
        return layer

    def extra_repr(self) -> str:
        return (
            f"{self.in_channels}, {self.out_channels}, kernel_size={self.kernel_size}, "
            f"stride={self.stride}, padding={self.padding}, dilation={self.dilation}, "
            f"bias={self.bias is not None}, weight_scale={self.weight_scale}, "
            f"ste='{self.ste}', frozen={self._frozen}"
        )
