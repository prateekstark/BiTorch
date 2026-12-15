"""Ready-to-use SOTA Binary Neural Network blocks and architectures."""

from typing import List
import torch
import torch.nn as nn

from .linear import BinaryLinear
from .conv import BinaryConv2d
from .activation import RPReLU


class BiRealBasicBlock(nn.Module):
    """
    Bi-Real Net / ReActNet Basic Residual Block with double skip connections,
    BinaryConv2d, BatchNorm2d, and RPReLU.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        ste: str = "approx_sign",
    ):
        super().__init__()
        self.conv1 = BinaryConv2d(
            in_channels, out_channels, kernel_size=3, stride=stride,
            padding=1, bias=False, weight_scale=True, ste=ste,
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.act1 = RPReLU(out_channels)

        self.conv2 = BinaryConv2d(
            out_channels, out_channels, kernel_size=3, stride=1,
            padding=1, bias=False, weight_scale=True, ste=ste,
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.act2 = RPReLU(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.AvgPool2d(kernel_size=stride, stride=stride),
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.downsample = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.downsample(x) if self.downsample is not None else x
        out = self.bn1(self.conv1(x))
        out = self.act1(out + residual)
        residual2 = out
        out = self.bn2(self.conv2(out))
        out = self.act2(out + residual2)
        return out


class BinaryMLP(nn.Module):
    """
    High-speed Binary MLP (first & last layers kept in FP32 by default for
    maximal accuracy, hidden layers fully binarized with BatchNorm + RPReLU).
    """

    def __init__(
        self,
        in_features: int,
        hidden_dims: List[int],
        out_features: int,
        ste: str = "approx_sign",
        binarize_first: bool = False,
        binarize_last: bool = False,
    ):
        super().__init__()
        layers = []
        dims = [in_features] + list(hidden_dims) + [out_features]
        for idx in range(len(dims) - 1):
            d_in, d_out = dims[idx], dims[idx + 1]
            is_first = (idx == 0)
            is_last = (idx == len(dims) - 2)
            use_bin = (
                (not is_first or binarize_first)
                and (not is_last or binarize_last)
            )
            if use_bin:
                layers.append(BinaryLinear(d_in, d_out, bias=True, ste=ste))
            else:
                layers.append(nn.Linear(d_in, d_out, bias=True))
            if not is_last:
                layers.append(nn.BatchNorm1d(d_out))
                layers.append(RPReLU(d_out))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class BinaryResNet(nn.Module):
    """
    Compact Bi-Real / ReActNet-style Binary ResNet suitable for CIFAR-10/100
    and ImageNet-like benchmarks. First stem conv and final classifier head
    are kept in FP32 following standard BNN best practices.
    """

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 10,
        channels: List[int] = None,
        blocks_per_stage: List[int] = None,
        ste: str = "approx_sign",
    ):
        super().__init__()
        if channels is None:
            channels = [64, 128, 256]
        if blocks_per_stage is None:
            blocks_per_stage = [2, 2, 2]

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, channels[0], kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(channels[0]),
            RPReLU(channels[0]),
        )

        stages = []
        c_in = channels[0]
        for s_idx, (c_out, n_blocks) in enumerate(zip(channels, blocks_per_stage)):
            for b_idx in range(n_blocks):
                stride = 2 if (s_idx > 0 and b_idx == 0) else 1
                stages.append(BiRealBasicBlock(c_in, c_out, stride=stride, ste=ste))
                c_in = c_out
        self.stages = nn.Sequential(*stages)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(channels[-1], num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stages(x)
        x = self.pool(x).flatten(1)
        return self.fc(x)
