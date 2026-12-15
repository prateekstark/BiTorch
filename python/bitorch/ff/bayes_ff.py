"""
Algorithm #1: Bayes-FF (Bayesian Signal-to-Noise Goodness & Uncertainty-Driven Local Learning)

Key Novel Contributions:
  1. Epistemic Signal-to-Noise (SNR) Goodness:
     Using BayesBiNN's Bernoulli weight posterior q(w=+1) = sigmoid(2*lam) and
     Local Reparameterisation (LRT), every layer outputs an exact pre-activation
     Gaussian N(mu, sigma^2) where:
         mu    = x @ (alpha * tanh(lam))^T + b
         var   = x^2 @ (alpha^2 * (1 - tanh(lam)^2))^T
     Goodness is defined as:
         g_Bayes(x) = mean_j( act(mu_j)^2 / (var_j + eps) )
     Maximizing g_Bayes on positives increases signal AND collapses epistemic
     variance (crystallizing binary weights on real features); minimizing on
     negatives suppresses signal AND raises posterior uncertainty!
  2. Free Binary Normalization:
     Passing sign(z).detach() to the next layer automatically strips magnitude
     (constant L2 norm sqrt(D)) with zero cross-layer backprop.
  3. Built-in Calibrated OOD Detection & Early-Exit Confidence:
     g_Bayes(x) directly separates in-distribution from out-of-distribution inputs.
"""

import math
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import functional as BF
from ..nn.bayes import BayesBinaryLinear


class BayesFFLinear(nn.Module):
    """Single layer of Bayes-FF with SNR Goodness, SymBa local loss, and 1-bit packed inference."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        lam_init: float = 2.0,
        binary_activations: bool = True,
        snr_eps: float = 0.25,
        beta: float = 2.0,
        kl_weight: float = 1e-4,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.binary_activations = binary_activations
        self.snr_eps = snr_eps
        self.beta = beta
        self.kl_weight = kl_weight

        self.linear = BayesBinaryLinear(
            in_features,
            out_features,
            bias=bias,
            lam_init=lam_init,
            tau=4.0,
            binary_activations=binary_activations,
            lrt=True,
        )

    def forward_moments(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute exact pre-activation mean mu and epistemic variance var under q(W)."""
        lam = self.linear.lam
        # Natural-gradient LRT surrogate: value = tanh(lam), d/dlam = d/dmu
        mu_w = torch.tanh(lam).detach() + (lam - lam.detach())
        a = self.linear.alpha.unsqueeze(1)  # [out, 1]

        mean = F.linear(x, mu_w * a, self.linear.bias)
        var = F.linear(x * x, (1.0 - mu_w * mu_w).clamp_min(1e-6) * (a * a), None)
        return mean, var.clamp_min(0.0)

    def snr_goodness(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute per-sample Bayesian Signal-to-Noise goodness g_Bayes(x) [B].
        Returns (goodness, mean, var).
        """
        mean, var = self.forward_moments(x)
        act = F.relu(mean)
        # SNR goodness: high when signal is strong AND epistemic weight uncertainty is low
        snr = (act * act) / (var + self.snr_eps)
        g = snr.mean(dim=-1)
        return g, mean, var

    def next_input(self, mean: torch.Tensor, var: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Produce detached input for layer l+1, stripping magnitude so layer l+1
        cannot free-ride on layer l's goodness.
        In W1A1 mode, sign(mean) automatically strips magnitude (constant norm sqrt(D))!
        """
        h = F.relu(mean) if not self.binary_activations else mean
        if self.binary_activations:
            # sign() strips magnitude completely -> free FF normalization!
            return torch.where(h >= 0.0, torch.ones_like(h), -torch.ones_like(h)).detach()
        return F.normalize(h, dim=-1, eps=1e-6).detach()

    def local_loss(
        self, x_pos: torch.Tensor, x_neg: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, float]]:
        """
        Compute local SymBa-Bayes-FF loss for this layer only (inputs are detached).
        Returns (loss, next_pos, next_neg, metrics).
        """
        xp = x_pos.detach()
        xn = x_neg.detach()

        g_pos, mean_pos, var_pos = self.snr_goodness(xp)
        g_neg, mean_neg, var_neg = self.snr_goodness(xn)

        # SymBa symmetric margin loss: aligns pos & neg gradients without threshold theta
        symba_loss = F.softplus(-self.beta * (g_pos - g_neg)).mean()

        # Mild Bernoulli KL prior pull toward uniform prior (prevents premature saturation)
        if self.kl_weight > 0.0:
            p = torch.sigmoid(2.0 * self.linear.lam)
            kl = (
                p * (2.0 * p).clamp_min(1e-7).log()
                + (1.0 - p) * (2.0 * (1.0 - p)).clamp_min(1e-7).log()
            ).mean()
            loss = symba_loss + self.kl_weight * kl
        else:
            loss = symba_loss

        metrics = {
            "g_pos": g_pos.mean().item(),
            "g_neg": g_neg.mean().item(),
            "var_pos": var_pos.mean().item(),
            "var_neg": var_neg.mean().item(),
            "loss": loss.item(),
        }
        return loss, self.next_input(mean_pos, var_pos), self.next_input(mean_neg, var_neg), metrics

    @torch.no_grad()
    def freeze(self) -> "BayesFFLinear":
        self.linear.mode = "map"
        self.linear.freeze()
        return self

    def forward_fast_eval(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Fast 1-bit packed MAP forward for inference; returns (pre_sign_z, next_x)."""
        self.linear.eval()
        self.linear.mode = "map"
        z = self.linear(x)
        return z, self.next_input(z)


class BayesFFNetwork(nn.Module):
    """
    Multi-layer Bayes-FF Network supporting:
      - Zero cross-layer backpropagation (100% layer-local training!)
      - Label-overlay goodness classification AND fast single-pass readout head
      - Calibrated OOD detection via epistemic SNR goodness
      - 1-bit packed MAP inference via BiTorch C++/CUDA kernels
    """

    def __init__(
        self,
        in_features: int,
        hidden_dims: List[int],
        num_classes: int,
        binary_activations: bool = True,
        snr_eps: float = 0.25,
        beta: float = 2.0,
        kl_weight: float = 1e-4,
        lam_init: float = 2.0,
    ):
        super().__init__()
        self.in_features = in_features
        self.num_classes = num_classes
        self.binary_activations = binary_activations

        dims = [in_features + num_classes] + list(hidden_dims)
        self.layers = nn.ModuleList(
            [
                BayesFFLinear(
                    dims[i],
                    dims[i + 1],
                    bias=True,
                    lam_init=lam_init,
                    binary_activations=(binary_activations and i > 0),
                    snr_eps=snr_eps,
                    beta=beta,
                    kl_weight=kl_weight,
                )
                for i in range(len(dims) - 1)
            ]
        )
        # Optional single-pass linear probe on concatenated detached layer features
        self.readout = nn.Linear(sum(hidden_dims), num_classes)

    def overlay_label(self, x: torch.Tensor, y: torch.Tensor, scale: float = 2.0) -> torch.Tensor:
        """Append scaled one-hot label to input features (clean, non-destructive overlay)."""
        one_hot = F.one_hot(y, num_classes=self.num_classes).to(x.dtype) * scale
        return torch.cat([x, one_hot], dim=-1)

    def make_negatives(self, x: torch.Tensor, y: torch.Tensor, scale: float = 2.0) -> torch.Tensor:
        """Construct hard negative pairs with guaranteed wrong labels."""
        offset = torch.randint(1, self.num_classes, y.shape, device=y.device)
        y_neg = (y + offset) % self.num_classes
        return self.overlay_label(x, y_neg, scale=scale)

    def train_step_local(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        optimizer: torch.optim.Optimizer,
        readout_optimizer: Optional[torch.optim.Optimizer] = None,
        overlay_scale: float = 2.0,
    ) -> Dict[str, float]:
        """
        One complete layer-local Bayes-FF training step:
          - Each layer computes its own local SNR-SymBa loss and steps independently.
          - Zero cross-layer gradient propagation!
        """
        self.train()
        h_pos = self.overlay_label(x, y, scale=overlay_scale)
        h_neg = self.make_negatives(x, y, scale=overlay_scale)

        optimizer.zero_grad()
        total_loss = 0.0
        g_pos_sum, g_neg_sum = 0.0, 0.0

        for layer in self.layers:
            loss_l, h_pos, h_neg, m = layer.local_loss(h_pos, h_neg)
            loss_l.backward()
            total_loss += m["loss"]
            g_pos_sum += m["g_pos"]
            g_neg_sum += m["g_neg"]
        optimizer.step()

        # Optional fast single-pass readout trained on neutral (zero-label) detached features
        if readout_optimizer is not None:
            with torch.no_grad():
                h0 = torch.cat([x, torch.zeros(x.size(0), self.num_classes, device=x.device, dtype=x.dtype)], dim=-1)
                feats = []
                cur = h0
                for layer in self.layers:
                    mean, _ = layer.forward_moments(cur)
                    feats.append(F.normalize(F.relu(mean), dim=-1, eps=1e-6))
                    cur = layer.next_input(mean)
                feat_cat = torch.cat(feats, dim=-1).detach()
            readout_optimizer.zero_grad()
            r_loss = F.cross_entropy(self.readout(feat_cat), y)
            r_loss.backward()
            readout_optimizer.step()

        n = len(self.layers)
        return {
            "loss": total_loss / n,
            "g_pos": g_pos_sum / n,
            "g_neg": g_neg_sum / n,
        }

    @torch.no_grad()
    def goodness_scores(self, x: torch.Tensor, overlay_scale: float = 2.0, use_packed: bool = False) -> torch.Tensor:
        """
        Evaluate total SNR goodness across all candidate classes -> logits [B, num_classes].
        If use_packed=True, uses frozen 1-bit packed BiTorch kernels!
        """
        self.eval()
        B = x.size(0)
        scores = torch.zeros(B, self.num_classes, device=x.device, dtype=x.dtype)
        for c in range(self.num_classes):
            yc = torch.full((B,), c, device=x.device, dtype=torch.long)
            h = self.overlay_label(x, yc, scale=overlay_scale)
            g_total = torch.zeros(B, device=x.device, dtype=x.dtype)
            for layer in self.layers:
                if use_packed:
                    z, h = layer.forward_fast_eval(h)
                    g_total += (F.relu(z) ** 2).mean(dim=-1)
                else:
                    g, mean, var = layer.snr_goodness(h)
                    g_total += g
                    h = layer.next_input(mean, var)
            scores[:, c] = g_total
        return scores

    @torch.no_grad()
    def predict(self, x: torch.Tensor, overlay_scale: float = 2.0, use_packed: bool = False) -> torch.Tensor:
        return self.goodness_scores(x, overlay_scale=overlay_scale, use_packed=use_packed).argmax(dim=-1)

    @torch.no_grad()
    def predict_fast(self, x: torch.Tensor) -> torch.Tensor:
        """Single-pass prediction via frozen 1-bit packed layers + linear readout."""
        self.eval()
        cur = torch.cat([x, torch.zeros(x.size(0), self.num_classes, device=x.device, dtype=x.dtype)], dim=-1)
        feats = []
        for layer in self.layers:
            z, cur = layer.forward_fast_eval(cur)
            feats.append(F.normalize(F.relu(z), dim=-1, eps=1e-6))
        return self.readout(torch.cat(feats, dim=-1)).argmax(dim=-1)

    @torch.no_grad()
    def ood_confidence(self, x: torch.Tensor, overlay_scale: float = 2.0) -> torch.Tensor:
        """
        Max SNR goodness across classes — higher for in-distribution, lower for OOD!
        """
        return self.goodness_scores(x, overlay_scale=overlay_scale, use_packed=False).max(dim=-1).values
