"""Bop (Binary Optimizer, Helwegen et al., NeurIPS 2019) for PyTorch."""

from typing import Iterable, Optional
import torch
from torch.optim import Optimizer


class Bop(Optimizer):
    """
    Binary Optimizer (Bop) designed specifically for training Binary Neural Networks.

    Maintains an exponential moving average of gradients `m_t` and flips binary
    weights whenever `|m_t| >= threshold` and `sign(m_t) == sign(w)`.
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        gamma: float = 1e-4,
        threshold: float = 1e-8,
        gamma_decay: float = 1.0,
    ):
        if gamma <= 0.0 or gamma > 1.0:
            raise ValueError(f"Invalid gamma: {gamma} (expected in (0, 1])")
        if threshold < 0.0:
            raise ValueError(f"Invalid threshold: {threshold} (expected >= 0)")
        defaults = dict(gamma=gamma, threshold=threshold, gamma_decay=gamma_decay)
        super().__init__(params, defaults)
        self.last_flip_count = 0

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        total_flips = 0
        for group in self.param_groups:
            gamma = group["gamma"]
            tau = group["threshold"]
            decay = group["gamma_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]
                if len(state) == 0:
                    state["momentum"] = torch.zeros_like(p)

                m = state["momentum"]
                m.mul_(1.0 - gamma).add_(grad, alpha=gamma)

                w_sign = torch.where(p >= 0.0, torch.ones_like(p), -torch.ones_like(p))
                flip_mask = (m.abs() >= tau) & ((m * w_sign) > 0.0)
                total_flips += int(flip_mask.sum().item())
                p.copy_(torch.where(flip_mask, -w_sign, w_sign))

            if decay != 1.0:
                group["gamma"] = gamma * decay

        self.last_flip_count = total_flips
        return loss
