"""
LOMO-Bop: Low-Memory Layer-Wise Fused Backward + FP16 Binary Optimizer.

Registers `register_post_accumulate_grad_hook` on every binary parameter so
the instant a layer's gradient finishes computing during `loss.backward()`,
LOMO-Bop:
  1. Updates its compact FP16 momentum EMA buffer (2 bytes/param instead of 8 B for AdamW)
  2. Flips binary weights in-place
  3. Immediately frees `p.grad = None` (ZERO stored gradient buffer across layers!)

Total memory for binary layers drops from 16 B/param (FP32 AdamW) to ~2–6 B/param,
enabling multi-billion-parameter from-scratch BNN training on consumer GPUs!
"""

from typing import Iterable, List, Optional
import torch
import torch.nn as nn


class LOMOBop:
    """
    Fused Low-Memory Binary Optimizer (LOMO + FP16-Bop).

    Usage:
        lomo = LOMOBop(model, gamma=1e-2, threshold=1e-4)
        loss = model(x)
        loss.backward()   # <-- Binary weights update & free grads layer-by-layer DURING backward!
        lomo.step_real()  # <-- Steps remaining non-binary params (norms, biases, heads)
    """

    def __init__(
        self,
        model: nn.Module,
        gamma: float = 2e-2,
        threshold: float = 1e-4,
        momentum_dtype: torch.dtype = torch.float16,
        lr_real: float = 3e-3,
        weight_decay_real: float = 1e-4,
    ):
        self.gamma = gamma
        self.threshold = threshold
        self.momentum_dtype = momentum_dtype
        self.last_flip_count = 0
        self._handles: List[torch.utils.hooks.RemovableHandle] = []
        self._momentum = {}

        from ..nn.linear import BinaryLinear
        from ..nn.conv import BinaryConv2d
        from ..nn.ste_layers import STEBinaryLinear, STEBinaryConv2d

        binary_param_ids = set()
        for m in model.modules():
            if isinstance(m, (BinaryLinear, BinaryConv2d, STEBinaryLinear, STEBinaryConv2d)):
                if m.weight is not None and m.weight.requires_grad:
                    binary_param_ids.add(id(m.weight))

        self.binary_params: List[nn.Parameter] = []
        self.real_params: List[nn.Parameter] = []

        for p in model.parameters():
            if not p.requires_grad:
                continue
            if id(p) in binary_param_ids:
                self.binary_params.append(p)
                self._momentum[id(p)] = torch.zeros_like(p, dtype=momentum_dtype)
                h = p.register_post_accumulate_grad_hook(self._make_hook(p))
                self._handles.append(h)
            else:
                self.real_params.append(p)

        self.real_opt: Optional[torch.optim.Optimizer] = (
            torch.optim.AdamW(self.real_params, lr=lr_real, weight_decay=weight_decay_real)
            if self.real_params
            else None
        )

    def _make_hook(self, param: nn.Parameter):
        pid = id(param)

        @torch.no_grad()
        def _hook(p: torch.Tensor):
            if p.grad is None:
                return
            g = p.grad
            m = self._momentum[pid]
            # Update FP16 momentum EMA in-place
            m_f32 = m.float()
            m_f32.mul_(1.0 - self.gamma).add_(g.float(), alpha=self.gamma)
            m.copy_(m_f32.to(self.momentum_dtype))

            # Flip binary weights where |m| >= threshold and sign(m) == sign(w)
            w_sign = torch.where(p >= 0.0, torch.ones_like(p), -torch.ones_like(p))
            flip_mask = (m_f32.abs() >= self.threshold) & ((m_f32 * w_sign) > 0.0)
            self.last_flip_count += int(flip_mask.sum().item())
            p.copy_(torch.where(flip_mask, -w_sign, w_sign))

            # Immediately free gradient tensor (LOMO memory win!)
            p.grad = None

        return _hook

    def zero_grad(self):
        self.last_flip_count = 0
        if self.real_opt is not None:
            self.real_opt.zero_grad(set_to_none=True)
        for p in self.binary_params:
            p.grad = None

    def step_real(self):
        """Step remaining non-binary parameters (biases, norms, embeddings, heads)."""
        if self.real_opt is not None:
            self.real_opt.step()

    def remove_hooks(self):
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def optimizer_state_bytes(self) -> int:
        return sum(m.numel() * m.element_size() for m in self._momentum.values())
