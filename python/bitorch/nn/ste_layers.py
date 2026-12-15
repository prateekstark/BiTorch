"""
STE Binary layers (BinaryConnect / XNOR-Net / Bi-Real Net style) with learnable
per-channel alpha and BiTorch C++/CUDA 1-bit packed acceleration.

Matches the exact parameterisation of BayesBinaryLinear/Conv2d so comparisons
between STE (clipped / approx_sign / tanh / identity), Bop, and BayesBiNN2
isolate the training rule cleanly.
"""

import math
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import functional as BF


class STEBinaryLinear(nn.Linear):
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
        self._frozen = False
        self._weight_packed: Optional[torch.Tensor] = None

    @torch.no_grad()
    def freeze(self) -> "STEBinaryLinear":
        self._weight_packed = BF.pack_bits(self.weight.detach())
        self._frozen = True
        return self

    def unfreeze(self) -> "STEBinaryLinear":
        self._frozen = False
        self._weight_packed = None
        return self

    def train(self, mode: bool = True) -> "STEBinaryLinear":
        super().train(mode)
        if mode:
            self.unfreeze()
        return self

    def _apply(self, fn):
        self.unfreeze()
        return super()._apply(fn)

    def packed_weight_bytes(self) -> int:
        if self._weight_packed is not None:
            return (
                self._weight_packed.numel() * self._weight_packed.element_size()
                + self.alpha.numel() * 4
            )
        words = (self.in_features + 63) // 64
        return self.out_features * words * 8 + self.out_features * 4

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training and not torch.is_grad_enabled():
            if (
                not self._frozen
                or self._weight_packed is None
                or self._weight_packed.device != x.device
            ):
                self.freeze()
            if self.binary_activations:
                return BF.binary_linear_packed(
                    x, self._weight_packed, self.in_features, self.alpha, self.bias
                )
            return BF.w1a32_linear_packed(
                x, self._weight_packed, self.in_features, self.alpha, self.bias
            )

        w_bin = BF.sign_ste(self.weight, self.ste) * self.alpha[:, None]
        x_in = BF.sign_ste(x, self.ste) if self.binary_activations else x
        return F.linear(x_in, w_bin, self.bias)


class STEBinaryConv2d(nn.Conv2d):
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
        self._frozen = False
        self._weight_packed: Optional[torch.Tensor] = None

    @torch.no_grad()
    def freeze(self) -> "STEBinaryConv2d":
        w_nhwc = self.weight.detach().permute(0, 2, 3, 1).contiguous().view(self.out_channels, -1)
        self._weight_packed = BF.pack_bits(w_nhwc)
        self._frozen = True
        return self

    def unfreeze(self) -> "STEBinaryConv2d":
        self._frozen = False
        self._weight_packed = None
        return self

    def train(self, mode: bool = True) -> "STEBinaryConv2d":
        super().train(mode)
        if mode:
            self.unfreeze()
        return self

    def _apply(self, fn):
        self.unfreeze()
        return super()._apply(fn)

    def packed_weight_bytes(self) -> int:
        if self._weight_packed is not None:
            return (
                self._weight_packed.numel() * self._weight_packed.element_size()
                + self.alpha.numel() * 4
            )
        K = self.in_channels * self.kernel_size[0] * self.kernel_size[1]
        words = (K + 63) // 64
        return self.out_channels * words * 8 + self.out_channels * 4

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            not self.training
            and not torch.is_grad_enabled()
            and self.binary_activations
            and self.groups == 1
        ):
            if (
                not self._frozen
                or self._weight_packed is None
                or self._weight_packed.device != x.device
            ):
                self.freeze()
            return BF.binary_conv2d_packed(
                x,
                self._weight_packed,
                self.out_channels,
                self.kernel_size,
                self.stride,
                self.padding,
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
            if type(child) is nn.Linear and not any(s in full for s in skip):
                setattr(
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
