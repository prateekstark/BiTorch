"""Binary activations and ReActNet learnable distribution-reshaping blocks."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import functional as BF


class BinaryActivation(nn.Module):
    """Binarizes activations with configurable Straight-Through Estimator."""

    def __init__(self, ste: str = "approx_sign"):
        super().__init__()
        self.ste = ste

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return BF.sign_ste(x, self.ste)

    def extra_repr(self) -> str:
        return f"ste='{self.ste}'"


class LearnableBias(nn.Module):
    """Channel-wise learnable bias (ReActNet RSign shift)."""

    def __init__(self, channels: int):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            return x + self.bias.view(1, -1)
        return x + self.bias


class RPReLU(nn.Module):
    """
    ReActNet's RPReLU (Shifted PReLU):
      y = PReLU(x + move1, slope) + move2
    Crucial for high-accuracy Binary Neural Networks (ECCV 2020).
    """

    def __init__(self, channels: int, init_slope: float = 0.25):
        super().__init__()
        self.channels = channels
        self.move1 = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.move2 = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.slope = nn.Parameter(torch.full((channels,), init_slope))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            m1 = self.move1.view(1, -1)
            m2 = self.move2.view(1, -1)
            return F.prelu(x + m1, self.slope) + m2
        return F.prelu(x + self.move1, self.slope) + self.move2

    def extra_repr(self) -> str:
        return f"channels={self.channels}"
