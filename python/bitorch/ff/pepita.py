"""Bi-PEPITA: Backprop-free 1-bit training via error-modulated dual forward passes.

Combines PEPITA (Dellaferrera & Kreiman, ICML 2022) with BiTorch's C++/CUDA
1-bit packed kernels and in-place Bop XOR bit-flipper. Stores only 1-bit packed
weights (w_packed) plus Bop momentum buffers — no FP32 shadow weights, no STE,
and zero autograd graph.

Each training step runs two forward passes under torch.no_grad():
  1. Clean pass:      h_0 = x -> ... -> logits -> e = softmax(logits) - y
  2. Modulated pass:  h_0_mod = x + e @ F -> ... -> h_{L-1}_mod
and flips bits in-place via local Hebbian outer products:
  - Hidden layers:  delta_W_l = (h_l - h_l_mod)^T @ h_{l-1}_mod / B
  - Output layer:   delta_W_L = e^T @ h_{L-1}_mod / B
Inference requires only a single forward pass.
"""

import math
from typing import Dict, List, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import _C
from .. import functional as BF


class BiPEPITALinear(nn.Module):
    """Pure 1-bit packed linear layer updated in-place by Bop XOR bit-flipping.

    Stores no nn.Parameters and builds no autograd graph. Forward execution uses
    BiTorch's packed C++/CUDA kernels (W1A8 default, W1A32, or W1A1).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        mode: str = "w1a8",
        gamma: float = 0.05,
        threshold: float = 1e-4,
        lr_bias: float = 1e-2,
        alpha_scale: float = 1.0,
        device=None,
    ):
        super().__init__()
        if mode not in ("w1a8", "w1a32", "w1a1"):
            raise ValueError(f"Unsupported mode: {mode}. Expected 'w1a8', 'w1a32', or 'w1a1'.")

        self.in_features = in_features
        self.out_features = out_features
        self.mode = mode
        self.gamma = gamma
        self.threshold = threshold
        self.lr_bias = lr_bias

        init_w = torch.randn(out_features, in_features, device=device)
        w_packed = BF.pack_bits(init_w)
        self.register_buffer("w_packed", w_packed)
        self.register_buffer("momentum", torch.zeros(out_features, in_features, device=device))
        self.register_buffer(
            "alpha",
            torch.full(
                (out_features,),
                alpha_scale / math.sqrt(in_features),
                device=device,
            ),
        )
        if bias:
            self.register_buffer("bias", torch.zeros(out_features, device=device))
        else:
            self.register_buffer("bias", None)

    def _apply(self, fn):
        old_packed = self.w_packed
        self._buffers["w_packed"] = None
        super()._apply(fn)
        new_dev = self.momentum.device
        if old_packed is not None:
            if new_dev != old_packed.device:
                old_w = BF.unpack_bits(old_packed, self.in_features)
                self._buffers["w_packed"] = BF.pack_bits(old_w.to(new_dev))
            else:
                self._buffers["w_packed"] = old_packed
        return self

    def packed_weight_bytes(self) -> int:
        total = self.w_packed.numel() * self.w_packed.element_size() + self.alpha.numel() * 4
        if self.bias is not None:
            total += self.bias.numel() * 4
        return total

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "w1a8":
            return BF.w1a8_linear_packed(x, self.w_packed, self.in_features, self.alpha, self.bias)
        if self.mode == "w1a32":
            return BF.w1a32_linear_packed(x, self.w_packed, self.in_features, self.alpha, self.bias)
        return BF.binary_linear_packed(x, self.w_packed, self.in_features, self.alpha, self.bias)

    @torch.no_grad()
    def bop_update(
        self,
        delta_w: torch.Tensor,
        delta_b: Optional[torch.Tensor] = None,
        gamma: Optional[float] = None,
        threshold: Optional[float] = None,
    ) -> int:
        """Flip 1-bit packed weights in-place via C++/CUDA Bop.

        Preserves the true error magnitude so bit flips naturally cease once
        the network converges (instead of re-inflating near-zero gradients).
        """
        dw_c = delta_w.contiguous()

        flips = _C.bop_flip_packed(
            self.w_packed,
            self.momentum,
            dw_c,
            self.in_features,
            self.gamma if gamma is None else gamma,
            self.threshold if threshold is None else threshold,
        )

        if self.bias is not None and delta_b is not None and self.lr_bias > 0.0:
            self.bias.sub_(delta_b, alpha=self.lr_bias)
        return int(flips)


class BiPEPITANetwork(nn.Module):
    """Multi-layer 1-bit PEPITA classifier trained with zero autograd.

    Args:
        in_features: Flattened input dimension.
        hidden_dims: Hidden layer widths (e.g. [512, 512]).
        num_classes: Number of output classes.
        mode: 1-bit packed kernel mode ('w1a8', 'w1a32', or 'w1a1').
        feedback_scale: Scaling factor for the fixed random error projection F.
        gamma: Bop momentum EMA rate.
        threshold: Bop bit-flip threshold (applied to RMS-normalized updates).
        lr_bias: Learning rate for bias vectors.
        dropout: Optional dropout rate applied identically to both passes.
    """

    def __init__(
        self,
        in_features: int,
        hidden_dims: List[int],
        num_classes: int,
        mode: str = "w1a8",
        feedback_scale: float = 0.5,
        gamma: float = 0.01,
        threshold: float = 1e-3,
        lr_bias: float = 1e-2,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.in_features = in_features
        self.num_classes = num_classes
        self.mode = mode
        self.feedback_scale = feedback_scale
        self.dropout = dropout

        dims = [in_features] + list(hidden_dims) + [num_classes]
        self.layers = nn.ModuleList(
            [
                BiPEPITALinear(
                    dims[i],
                    dims[i + 1],
                    bias=True,
                    mode=mode,
                    gamma=gamma,
                    threshold=threshold,
                    lr_bias=lr_bias,
                    # He-like sqrt(2) scale on ReLU hidden layers keeps variance ~1
                    alpha_scale=math.sqrt(2.0) if i < len(dims) - 2 else 1.0,
                )
                for i in range(len(dims) - 1)
            ]
        )

        # Fixed random projection F: [num_classes, in_features]
        # Scaled by feedback_scale / sqrt(in_features) so ||e @ F|| is well-conditioned.
        f_init = torch.randn(num_classes, in_features) * (feedback_scale / math.sqrt(in_features))
        self.register_buffer("F_proj", f_init)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Single-pass 1-bit inference returning class logits [B, num_classes]."""
        h = x.view(x.size(0), -1)
        for i, layer in enumerate(self.layers):
            h = layer(h)
            if i < len(self.layers) - 1:
                h = F.relu(h)
        return h

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x).argmax(dim=-1)

    @torch.no_grad()
    def train_step(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        gamma: Optional[float] = None,
        threshold: Optional[float] = None,
    ) -> Dict[str, float]:
        """Run one backprop-free dual-forward Bi-PEPITA step and flip 1-bit weights."""
        x_flat = x.view(x.size(0), -1)
        B = x_flat.size(0)
        num_layers = len(self.layers)

        # Optional shared dropout masks across clean and modulated passes
        masks: List[Optional[torch.Tensor]] = []

        # Pass 1: clean forward
        h_clean: List[torch.Tensor] = [x_flat]
        h = x_flat
        for i, layer in enumerate(self.layers):
            z = layer(h)
            if i < num_layers - 1:
                h = F.relu(z)
                if self.dropout > 0.0 and self.training:
                    keep = 1.0 - self.dropout
                    mask = (torch.rand_like(h) < keep).to(h.dtype) / keep
                    h = h * mask
                    masks.append(mask)
                else:
                    masks.append(None)
                h_clean.append(h)
            else:
                logits = z

        probs = F.softmax(logits, dim=-1)
        y_onehot = F.one_hot(y, num_classes=self.num_classes).to(probs.dtype)
        err = probs - y_onehot
        loss = float(F.cross_entropy(logits, y).item())
        acc = float((logits.argmax(dim=-1) == y).float().mean().item())

        # Pass 2: error-modulated forward
        h_mod = x_flat + torch.mm(err, self.F_proj)
        h_mods: List[torch.Tensor] = [h_mod]
        for i in range(num_layers - 1):
            z_mod = self.layers[i](h_mod)
            h_mod = F.relu(z_mod)
            if masks[i] is not None:
                h_mod = h_mod * masks[i]
            h_mods.append(h_mod)

        # Local Hebbian 1-bit Bop updates
        # Dividing (h - h_mod) by feedback_scale puts hidden-layer updates on
        # the same O(1) scale as the output layer while still vanishing as err -> 0.
        inv_f = 1.0 / max(self.feedback_scale, 1e-6)
        total_flips = 0
        for i in range(num_layers - 1):
            delta_h = (h_clean[i + 1] - h_mods[i + 1]) * inv_f
            delta_w = torch.mm(delta_h.t(), h_mods[i]) / float(B)
            delta_b = delta_h.mean(dim=0)
            total_flips += self.layers[i].bop_update(
                delta_w, delta_b, gamma=gamma, threshold=threshold
            )

        # Output layer update
        delta_w_last = torch.mm(err.t(), h_mods[-1]) / float(B)
        delta_b_last = err.mean(dim=0)
        total_flips += self.layers[-1].bop_update(
            delta_w_last, delta_b_last, gamma=gamma, threshold=threshold
        )

        return {"loss": loss, "acc": acc, "flips": total_flips}

    def weight_memory_bytes(self) -> int:
        return sum(l.packed_weight_bytes() for l in self.layers)
