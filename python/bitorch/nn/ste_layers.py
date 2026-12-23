"""
STE Binary layers (BinaryConnect / XNOR-Net / Bi-Real Net style) with learnable
per-channel alpha and BiTorch C++/CUDA 1-bit packed acceleration.

Matches the exact parameterisation of BayesBinaryLinear/Conv2d so comparisons
between STE (clipped / approx_sign / tanh / identity), Bop, and BayesBiNN2
isolate the training rule cleanly.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import functional as BF
from ._packed import (
    PackedWeightMixin,
    reads_child_weights_directly,
    replace_child,
    symmetric_padding,
)


class STEBinaryLinear(PackedWeightMixin, nn.Linear):
    """
    sign(W) * alpha with configurable STE ('clipped', 'approx_sign', 'identity', 'tanh').
    Supports both W1A32 (binary_activations=False, BitNet/BinaryConnect) and
    W1A1 (binary_activations=True, XNOR-Net) with BiTorch C++/CUDA packed inference!
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        ste: str = "clipped",
        binary_activations: bool = False,
    ):
        super().__init__(in_features, out_features, bias)
        self.ste = ste
        self.binary_activations = binary_activations
        self.weight._ste = True
        self.alpha = nn.Parameter(torch.full((out_features,), 1.0 / math.sqrt(in_features)))
        nn.init.uniform_(self.weight, -1.0, 1.0)
        self._init_packed_cache()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._use_packed():
            w_packed = self._packed_weight()
            if self.binary_activations:
                return BF.binary_linear_packed(
                    x, w_packed, self.in_features, self.alpha, self.bias
                )
            return BF.w1a32_linear_packed(
                x, w_packed, self.in_features, self.alpha, self.bias
            )

        w_bin = BF.sign_ste(self.weight, self.ste) * self.alpha[:, None]
        x_in = BF.sign_ste(x, self.ste) if self.binary_activations else x
        return F.linear(x_in, w_bin, self.bias)


class STEBinaryConv2d(PackedWeightMixin, nn.Conv2d):
    """STE BinaryConv2d with learnable per-channel alpha and BiTorch packed inference."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size,
        stride=1,
        padding=0,
        dilation=1,
        groups: int = 1,
        bias: bool = False,
        ste: str = "clipped",
        binary_activations: bool = False,
    ):
        super().__init__(
            in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias
        )
        self.ste = ste
        self.binary_activations = binary_activations
        fan_in = self.weight[0].numel()
        self.weight._ste = True
        self.alpha = nn.Parameter(torch.full((out_channels,), 1.0 / math.sqrt(fan_in)))
        nn.init.uniform_(self.weight, -1.0, 1.0)
        self._init_packed_cache()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pad = symmetric_padding(self.padding, self.kernel_size, self.stride, self.dilation)
        if self._use_packed() and self.binary_activations and self.groups == 1 and pad is not None:
            return BF.binary_conv2d_packed(
                x,
                self._packed_weight(),
                self.out_channels,
                self.kernel_size,
                self.stride,
                pad,
                self.dilation,
                self.alpha,
                self.bias,
            )

        w_bin = BF.sign_ste(self.weight, self.ste) * self.alpha.view(-1, 1, 1, 1)
        x_in = BF.sign_ste(x, self.ste) if self.binary_activations else x
        return self._conv_forward(x_in, w_bin, self.bias)


def ste_binarize(
    model: nn.Module,
    skip=(),
    ste: str = "clipped",
    binary_activations: bool = False,
) -> nn.Module:
    """Replace nn.Linear modules (outside `skip` substrings) with STEBinaryLinear."""
    for name, mod in list(model.named_modules()):
        for cname, child in list(mod.named_children()):
            full = f"{name}.{cname}" if name else cname
            if reads_child_weights_directly(mod):
                continue
            if type(child) is nn.Linear and not any(s in full for s in skip):
                replace_child(
                    mod,
                    cname,
                    STEBinaryLinear(
                        child.in_features,
                        child.out_features,
                        bias=(child.bias is not None),
                        ste=ste,
                        binary_activations=binary_activations,
                    ).to(child.weight.device),
                )
    return model
