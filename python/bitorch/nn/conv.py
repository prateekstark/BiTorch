"""BinaryConv2d module mirroring torch.nn.Conv2d with 1-bit im2col + XNOR-POPCNT GEMM."""

import math
from typing import Tuple, Union
import torch
import torch.nn as nn

from .. import functional as BF
from ._packed import PackedWeightMixin, symmetric_padding


class BinaryConv2d(PackedWeightMixin, nn.Module):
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
        padding: Union[int, str, Tuple[int, int]] = 0,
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
        self.kernel_size = BF._pair(kernel_size)
        self.stride = BF._pair(stride)
        self.dilation = BF._pair(dilation)
        self.padding = symmetric_padding(padding, kernel_size, stride, dilation)
        if self.padding is None:
            raise ValueError("padding='same' needs an odd effective kernel size")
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

        self._init_packed_cache()
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1.0 / math.sqrt(fan_in) if fan_in > 0 else 0.0
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if self._use_packed():
            w_packed = self._packed_weight()
            return BF.binary_conv2d_packed(
                input,
                w_packed,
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
        if conv.padding_mode != "zeros":
            raise ValueError("BinaryConv2d currently supports padding_mode='zeros' only")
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
        layer.weight.requires_grad_(conv.weight.requires_grad)
        if conv.bias is not None:
            layer.bias.requires_grad_(conv.bias.requires_grad)
        return layer.train(conv.training)

    def extra_repr(self) -> str:
        return (
            f"{self.in_channels}, {self.out_channels}, kernel_size={self.kernel_size}, "
            f"stride={self.stride}, padding={self.padding}, dilation={self.dilation}, "
            f"bias={self.bias is not None}, weight_scale={self.weight_scale}, "
            f"ste='{self.ste}', frozen={self._frozen}"
        )
