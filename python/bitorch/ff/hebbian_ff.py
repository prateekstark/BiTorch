"""
Algorithm #3: Pure-Bit Hebbian-FF + Bop (True Zero-Autograd, Zero-STE, 1-Bit Packed Training)

Key Novel Contributions:
  1. ZERO PyTorch autograd, ZERO STE, ZERO FP32 latent weights!
     The model's weights ARE the 1-bit packed uint64 (CPU) / uint32 (CUDA) tensors
     (0.125 bytes/param — 32x smaller than FP32!).
  2. Forward pass runs directly via BiTorch's AVX2/CUDA XNOR-POPCNT BGEMM.
  3. Analytical local SymBa Hebbian gradient is computed without any autograd graph
     and fed directly into an in-place bitwise XOR Bop flipper on the packed words!
"""

import math
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import _C
from .. import functional as BF


class PureBitHebbianFFLinear(nn.Module):
    """
    A pure 1-bit Forward-Forward layer trained with ZERO autograd and ZERO FP32 weights.
    Stores ONLY:
      - w_packed: 1-bit packed weights (int64 CPU / int32 CUDA)
      - momentum: EMA buffer for Bop bit-flipping
      - alpha: fixed or scalar per-channel scale (1 / sqrt(in_features))
      - bias: optional FP32 bias
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        beta: float = 2.0,
        gamma: float = 0.05,
        threshold: float = 1e-4,
        lr_bias: float = 1e-2,
        device=None,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.beta = beta
        self.gamma = gamma
        self.threshold = threshold
        self.lr_bias = lr_bias

        init_w = torch.randn(out_features, in_features, device=device)
        w_packed = BF.pack_bits(init_w)
        self.register_buffer("w_packed", w_packed)
        self.register_buffer("momentum", torch.zeros(out_features, in_features, device=device))
        self.register_buffer("alpha", torch.full((out_features,), 1.0 / math.sqrt(in_features), device=device))
        if bias:
            self.register_buffer("bias", torch.zeros(out_features, device=device))
        else:
            self.register_buffer("bias", None)

    def _apply(self, fn):
        # Repack w_packed if moving between CPU (int64) <-> CUDA (int32)
        old_dev = self.w_packed.device
        old_w = BF.unpack_bits(self.w_packed, self.in_features)
        super()._apply(fn)
        new_dev = self.momentum.device
        if new_dev != old_dev:
            self.w_packed = BF.pack_bits(old_w.to(new_dev))
        return self

    def packed_weight_bytes(self) -> int:
        b = self.w_packed.numel() * self.w_packed.element_size() + self.alpha.numel() * 4
        if self.bias is not None:
            b += self.bias.numel() * 4
        return b

    @torch.no_grad()
    def forward_z(self, x: torch.Tensor) -> torch.Tensor:
        """Pure 1-bit XNOR-POPCNT forward returning pre-sign activations z."""
        return BF.binary_linear_packed(x, self.w_packed, self.in_features, self.alpha, self.bias)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (goodness [B], next_binary_input [B, out_features])."""
        z = self.forward_z(x)
        g = F.relu(z).pow(2).mean(dim=-1)
        x_next = torch.where(z >= 0.0, torch.ones_like(z), -torch.ones_like(z))
        return g, x_next

    @torch.no_grad()
    def hebbian_step(
        self, x_pos: torch.Tensor, x_neg: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
        """
        Execute one zero-autograd, in-place 1-bit Hebbian-FF + Bop update step in C++/CUDA!
        """
        next_pos, next_neg, g_pos, g_neg, flips = _C.hebbian_ff_bop_step(
            x_pos,
            x_neg,
            self.w_packed,
            self.momentum,
            self.alpha,
            self.bias,
            self.in_features,
            self.beta,
            self.gamma,
            self.threshold,
            self.lr_bias,
        )
        return next_pos, next_neg, {"g_pos": g_pos, "g_neg": g_neg, "flips": flips}


class PureBitHebbianFFNetwork(nn.Module):
    """
    Multi-layer Pure-Bit Hebbian-FF Network:
      - 100% forward-only, zero autograd, zero STE, zero FP32 weights!
      - Directly flips packed 1-bit weights in C++/CUDA via XNOR-POPCNT + Bop!
    """

    def __init__(
        self,
        in_features: int,
        hidden_dims: List[int],
        num_classes: int,
        beta: float = 2.0,
        gamma: float = 0.05,
        threshold: float = 1e-4,
        lr_bias: float = 1e-2,
    ):
        super().__init__()
        self.in_features = in_features
        self.num_classes = num_classes
        dims = [in_features + num_classes] + list(hidden_dims)
        self.layers = nn.ModuleList(
            [
                PureBitHebbianFFLinear(
                    dims[i], dims[i + 1], bias=True,
                    beta=beta, gamma=gamma, threshold=threshold, lr_bias=lr_bias,
                )
                for i in range(len(dims) - 1)
            ]
        )

    def overlay_label(self, x: torch.Tensor, y: torch.Tensor, scale: float = 2.0) -> torch.Tensor:
        # Bipolar {-1, +1} label encoding so 1-bit sign(x) preserves class identity!
        one_hot = (F.one_hot(y, num_classes=self.num_classes).to(x.dtype) * 2.0 - 1.0) * scale
        return torch.cat([x, one_hot], dim=-1)

    def make_negatives(self, x: torch.Tensor, y: torch.Tensor, scale: float = 2.0) -> torch.Tensor:
        offset = torch.randint(1, self.num_classes, y.shape, device=y.device)
        y_neg = (y + offset) % self.num_classes
        return self.overlay_label(x, y_neg, scale=scale)

    @torch.no_grad()
    def train_step(self, x: torch.Tensor, y: torch.Tensor, overlay_scale: float = 2.0) -> Dict[str, float]:
        """Full multi-layer training step with ZERO autograd!"""
        hp = self.overlay_label(x, y, scale=overlay_scale)
        hn = self.make_negatives(x, y, scale=overlay_scale)
        g_pos_tot, g_neg_tot, flips_tot = 0.0, 0.0, 0
        for layer in self.layers:
            hp, hn, m = layer.hebbian_step(hp, hn)
            g_pos_tot += m["g_pos"]
            g_neg_tot += m["g_neg"]
            flips_tot += m["flips"]
        n = len(self.layers)
        return {"g_pos": g_pos_tot / n, "g_neg": g_neg_tot / n, "flips": flips_tot}

    @torch.no_grad()
    def predict(self, x: torch.Tensor, overlay_scale: float = 2.0) -> torch.Tensor:
        B = x.size(0)
        scores = torch.zeros(B, self.num_classes, device=x.device, dtype=x.dtype)
        for c in range(self.num_classes):
            yc = torch.full((B,), c, device=x.device, dtype=torch.long)
            h = self.overlay_label(x, yc, scale=overlay_scale)
            g_tot = torch.zeros(B, device=x.device, dtype=x.dtype)
            for layer in self.layers:
                g, h = layer(h)
                g_tot += g
            scores[:, c] = g_tot
        return scores.argmax(dim=-1)

    def weight_memory_bytes(self) -> int:
        return sum(l.packed_weight_bytes() for l in self.layers)
