"""
Bayesian Binary Neural Network layers (BayesBiNN 2.0) accelerated by BiTorch's
C++/CUDA 1-bit packed kernels (both W1A1 XNOR-POPCNT and W1A32 BitNet-style).
"""

import math
from contextlib import contextmanager
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import functional as BF

MODES = ("sample", "map", "mean")


class BayesBinaryMixin:
    """Shared Bayesian Bernoulli posterior logic + BiTorch 1-bit packed MAP inference."""

    def _init_binary(
        self,
        weight_shape,
        fan_in: int,
        out_channels: int,
        lam_init: float,
        tau: float,
        binary_activations: bool = False,
        lrt: bool = False,
        ste: str = "approx_sign",
    ):
        self.lam = nn.Parameter(torch.empty(weight_shape))
        self.lam._bayesbinn = True
        self.alpha = nn.Parameter(torch.full((out_channels,), 1.0 / math.sqrt(fan_in)))
        self.tau = tau
        self.noise = 1.0
        self.mode = "sample"
        self.lrt = lrt
        self.binary_activations = binary_activations
        self.ste = ste
        self.lam_init = lam_init

        self._frozen = False
        self._weight_packed: Optional[torch.Tensor] = None
        self.reset_lambda()

    @torch.no_grad()
    def reset_lambda(self, from_weight: Optional[torch.Tensor] = None):
        if from_weight is not None:
            w = from_weight / (from_weight.std() + 1e-8)
            self.lam.copy_(torch.clamp(w * self.lam_init, -2.0 * self.lam_init, 2.0 * self.lam_init))
            return
        sign = torch.randint_like(self.lam, 2) * 2 - 1
        self.lam.copy_(sign * torch.rand_like(self.lam) * self.lam_init)

    def binary_weight(self) -> torch.Tensor:
        lam = self.lam
        if self.mode == "map":
            w = torch.where(lam >= 0.0, 1.0, -1.0).to(lam.dtype)
        elif self.mode == "mean":
            w = torch.tanh(lam)
        else:
            if self.noise > 0.0:
                u = torch.rand_like(lam).clamp_(1e-6, 1.0 - 1e-6)
                lam = lam + self.noise * 0.5 * torch.log(u / (1.0 - u))
            w_soft = torch.tanh(lam / self.tau)
            w_hard = torch.where(w_soft >= 0.0, 1.0, -1.0).to(lam.dtype)
            w = w_hard + (w_soft - w_soft.detach())
        shape = (-1,) + (1,) * (lam.dim() - 1)
        return w * self.alpha.view(shape)

    def lrt_active(self) -> bool:
        return self.lrt and self.training and self.mode == "sample" and self.noise > 0.0

    def lrt_forward(self, x: torch.Tensor, op):
        lam = self.lam
        mu = torch.tanh(lam).detach() + (lam - lam.detach())
        a = self.alpha.view((-1,) + (1,) * (lam.dim() - 1))
        mean = op(x, mu * a, self.bias)
        var = op(x * x, (1.0 - mu * mu) * a * a, None)
        std = var.float().clamp_min(1e-8).sqrt().to(mean.dtype)
        return mean + self.noise * std * torch.randn_like(mean)

    def unfreeze(self):
        self._frozen = False
        self._weight_packed = None
        return self

    @property
    def is_frozen(self) -> bool:
        return self._frozen

    def packed_weight_bytes(self) -> int:
        if self._weight_packed is not None:
            return (
                self._weight_packed.numel() * self._weight_packed.element_size()
                + self.alpha.numel() * 4
            )
        rows = self.lam.size(0)
        cols = self.lam.numel() // rows
        words = (cols + 63) // 64
        return rows * words * 8 + rows * 4


class BayesBinaryLinear(BayesBinaryMixin, nn.Linear):
    """
    Bayesian Binary Linear layer with BayesBiNN 2.0 training (Gumbel-Sigmoid or LRT)
    and BiTorch C++/CUDA 1-bit packed MAP inference (W1A1 XNOR-POPCNT or W1A32 BitNet).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        lam_init: float = 6.0,
        tau: float = 8.0,
        binary_activations: bool = False,
        lrt: bool = False,
        ste: str = "approx_sign",
    ):
        nn.Linear.__init__(self, in_features, out_features, bias)
        shape = self.weight.shape
        del self.weight
        self.register_parameter("weight", None)
        self._init_binary(shape, in_features, out_features, lam_init, tau, binary_activations, lrt, ste)

    @torch.no_grad()
    def freeze(self) -> "BayesBinaryLinear":
        self._weight_packed = BF.pack_bits(self.lam.detach())
        self._frozen = True
        return self

    def train(self, mode: bool = True) -> "BayesBinaryLinear":
        super().train(mode)
        if mode:
            self.unfreeze()
        return self

    def _apply(self, fn):
        self.unfreeze()
        return super()._apply(fn)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training and not torch.is_grad_enabled() and self.mode == "map":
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

        x_in = BF.sign_ste(x, self.ste) if self.binary_activations else x
        if self.lrt_active():
            return self.lrt_forward(x_in, F.linear)
        return F.linear(x_in, self.binary_weight(), self.bias)


class BayesBinaryConv2d(BayesBinaryMixin, nn.Conv2d):
    """
    Bayesian Binary Conv2d layer with BayesBiNN 2.0 training (Gumbel-Sigmoid or LRT)
    and BiTorch C++/CUDA 1-bit packed MAP inference.
    """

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
        lam_init: float = 6.0,
        tau: float = 8.0,
        binary_activations: bool = False,
        lrt: bool = False,
        ste: str = "approx_sign",
    ):
        nn.Conv2d.__init__(
            self, in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias
        )
        shape = self.weight.shape
        del self.weight
        self.register_parameter("weight", None)
        fan_in = shape[1] * shape[2] * shape[3]
        self._init_binary(shape, fan_in, out_channels, lam_init, tau, binary_activations, lrt, ste)

    @torch.no_grad()
    def freeze(self) -> "BayesBinaryConv2d":
        w_nhwc = self.lam.detach().permute(0, 2, 3, 1).contiguous().view(self.out_channels, -1)
        self._weight_packed = BF.pack_bits(w_nhwc)
        self._frozen = True
        return self

    def train(self, mode: bool = True) -> "BayesBinaryConv2d":
        super().train(mode)
        if mode:
            self.unfreeze()
        return self

    def _apply(self, fn):
        self.unfreeze()
        return super()._apply(fn)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            not self.training
            and not torch.is_grad_enabled()
            and self.mode == "map"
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

        x_in = BF.sign_ste(x, self.ste) if self.binary_activations else x
        if self.lrt_active():
            return self.lrt_forward(x_in, self._conv_forward)
        return self._conv_forward(x_in, self.binary_weight(), self.bias)


def binary_layers(model: nn.Module):
    return [m for m in model.modules() if isinstance(m, BayesBinaryMixin)]


def set_mode(model: nn.Module, mode: str) -> None:
    assert mode in MODES, f"Invalid mode '{mode}', expected one of {MODES}"
    for m in binary_layers(model):
        m.mode = mode


def set_tau(model: nn.Module, tau: float) -> None:
    for m in binary_layers(model):
        m.tau = tau


@contextmanager
def binary_mode(model: nn.Module, mode: str):
    old = [m.mode for m in binary_layers(model)]
    set_mode(model, mode)
    try:
        yield model
    finally:
        for m, o in zip(binary_layers(model), old):
            m.mode = o


def bayes_binarize(
    model: nn.Module,
    skip=(),
    lam_init: float = 6.0,
    tau: float = 8.0,
    binary_activations: bool = False,
    lrt: bool = False,
    init_from_weights: bool = False,
    min_features: int = 0,
    _prefix: str = "",
) -> nn.Module:
    """Replace nn.Linear / nn.Conv2d layers with BiTorch BayesBinaryLinear / BayesBinaryConv2d."""
    for name, child in list(model.named_children()):
        full = _prefix + name
        if any(s in full for s in skip):
            continue
        new = None
        if isinstance(child, nn.Linear) and not isinstance(child, BayesBinaryMixin):
            if child.in_features >= min_features:
                new = BayesBinaryLinear(
                    child.in_features,
                    child.out_features,
                    bias=(child.bias is not None),
                    lam_init=lam_init,
                    tau=tau,
                    binary_activations=binary_activations,
                    lrt=lrt,
                )
        elif isinstance(child, nn.Conv2d) and not isinstance(child, BayesBinaryMixin):
            if child.in_channels * child.kernel_size[0] * child.kernel_size[1] >= min_features:
                new = BayesBinaryConv2d(
                    child.in_channels,
                    child.out_channels,
                    child.kernel_size,
                    child.stride,
                    child.padding,
                    child.dilation,
                    child.groups,
                    bias=(child.bias is not None),
                    lam_init=lam_init,
                    tau=tau,
                    binary_activations=binary_activations,
                    lrt=lrt,
                )
        if new is not None:
            new = new.to(next(child.parameters()).device)
            with torch.no_grad():
                if child.bias is not None and new.bias is not None:
                    new.bias.copy_(child.bias)
                if init_from_weights:
                    w = child.weight
                    new.reset_lambda(from_weight=w)
                    dims = tuple(range(1, w.dim()))
                    new.alpha.copy_(w.abs().mean(dim=dims))
            setattr(model, name, new)
        else:
            bayes_binarize(
                child, skip, lam_init, tau, binary_activations, lrt, init_from_weights, min_features, full + "."
            )
    return model
