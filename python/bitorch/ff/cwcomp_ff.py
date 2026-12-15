"""
CwComp-FF (Channel-Wise Competitive Forward-Forward, AAAI 2024) for Binary ConvNets.

Eliminates synthetic negative data completely by partitioning each BinaryConv2d
layer's output channels into `num_classes` competitive groups and training each
layer locally with cross-entropy over per-group pre-sign goodness!
"""

from typing import Dict, List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..nn.conv import BinaryConv2d


class CwCompBinaryConv2d(nn.Module):
    """Single BinaryConv2d layer trained with Channel-Wise Competitive FF (zero cross-layer BP!)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_classes: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        pool: bool = False,
        ste: str = "approx_sign",
    ):
        super().__init__()
        assert out_channels % num_classes == 0, "out_channels must be divisible by num_classes"
        self.num_classes = num_classes
        self.channels_per_class = out_channels // num_classes
        self.conv = BinaryConv2d(
            in_channels, out_channels, kernel_size=kernel_size,
            stride=stride, padding=padding, bias=True, weight_scale=True, ste=ste,
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.pool = nn.MaxPool2d(2) if pool else nn.Identity()

    def class_goodness(self, z: torch.Tensor) -> torch.Tensor:
        """Compute per-class channel-group goodness [B, num_classes] from pre-sign activations."""
        B, C, H, W = z.shape
        g_map = F.relu(z).pow(2)
        grouped = g_map.view(B, self.num_classes, self.channels_per_class, H, W)
        return grouped.mean(dim=(2, 3, 4))  # [B, num_classes]

    def forward_local(self, x: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run layer on detached input, compute local CwComp cross-entropy, return (loss, next_x, goodness)."""
        z = self.bn(self.conv(x.detach()))
        goodness = self.class_goodness(z)
        loss = F.cross_entropy(goodness, y)
        # Pass normalized / pooled activation detached to next layer
        h = self.pool(F.relu(z))
        h_norm = h / (h.pow(2).mean(dim=(1, 2, 3), keepdim=True).sqrt() + 1e-6)
        return loss, h_norm.detach(), goodness.detach()

    @torch.no_grad()
    def forward_eval(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.bn(self.conv(x))
        goodness = self.class_goodness(z)
        h = self.pool(F.relu(z))
        h_norm = h / (h.pow(2).mean(dim=(1, 2, 3), keepdim=True).sqrt() + 1e-6)
        return goodness, h_norm


class CwCompBinaryCNN(nn.Module):
    """Multi-layer Channel-Wise Competitive Binary CNN (zero cross-layer BP, zero negative data!)."""

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 10,
        channels: List[int] = None,
        pool_layers: List[bool] = None,
    ):
        super().__init__()
        if channels is None:
            channels = [40, 80, 120]  # divisible by 10 classes
        if pool_layers is None:
            pool_layers = [True, True, False]

        layers = []
        c_in = in_channels
        for c_out, do_pool in zip(channels, pool_layers):
            layers.append(CwCompBinaryConv2d(c_in, c_out, num_classes, kernel_size=3, padding=1, pool=do_pool))
            c_in = c_out
        self.layers = nn.ModuleList(layers)

    def train_step_local(self, x: torch.Tensor, y: torch.Tensor, optimizer: torch.optim.Optimizer) -> Dict[str, float]:
        self.train()
        optimizer.zero_grad()
        h = x
        total_loss = 0.0
        for layer in self.layers:
            loss_l, h, _ = layer.forward_local(h, y)
            loss_l.backward()
            total_loss += loss_l.item()
        optimizer.step()
        return {"loss": total_loss / len(self.layers)}

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        self.eval()
        h = x
        total_g = 0
        for layer in self.layers:
            g, h = layer.forward_eval(h)
            total_g = total_g + g
        return total_g.argmax(dim=-1)
