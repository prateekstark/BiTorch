"""Low-Rank Zeroth-Order optimizer (Bi-LOZO) for backprop-free training.

Implements LOZO (Chen et al., ICLR 2025) with optional low-rank momentum and
row-wise HiZOO curvature preconditioning. All forward evaluations and weight
updates execute strictly under torch.no_grad() with zero autograd graph and
zero full-matrix perturbation allocations (using in-place addmm_).
"""

import math
from typing import Callable, Iterable, List, Optional, Union
import torch


class BiLOZO:
    """Zero-autograd Low-Rank Zeroth-Order (LOZO) optimizer.

    Uses two forward passes per step (central finite differences along rank-r
    perturbations Delta_W = (U @ V^T) / sqrt(r)) to estimate directional
    derivatives without backpropagation or activation caching.

    Works with any PyTorch/BiTorch module whose forward pass is smooth in its
    trainable parameters (e.g., BinaryLoRALinear adapters on a 1-bit packed
    base, BayesBinaryLinear in soft training mode, or standard FP32 layers).

    Args:
        params: Iterable of trainable parameter tensors (or param group dicts).
        lr: Learning rate.
        eps: Finite-difference perturbation scale (default: 1e-3).
        rank: Low-rank perturbation rank r for 2D weight matrices (default: 4).
            Set rank=0 to fall back to full-rank MeZO perturbations.
        lazy_interval: Number of steps between resampling the right factor V
            (default: 50).
        momentum: Low-rank momentum coefficient in [0, 1) (default: 0.0).
        weight_decay: Decoupled weight decay coefficient (default: 0.0).
        hizoo: Enable row-wise second-order curvature scaling (adds a 3rd
            forward pass at the unperturbed point to estimate curvature).
        hizoo_alpha: EMA rate for HiZOO curvature estimate (default: 1e-2).
        grad_clip: Optional clamp on |projected_grad| to prevent outlier spikes.
        num_samples: Number of independent perturbation pairs averaged per step.
        seed: Optional base RNG seed for deterministic perturbations.
    """

    def __init__(
        self,
        params: Iterable,
        lr: float = 1e-3,
        eps: float = 1e-3,
        rank: int = 4,
        lazy_interval: int = 50,
        momentum: float = 0.0,
        weight_decay: float = 0.0,
        hizoo: bool = False,
        hizoo_alpha: float = 1e-2,
        grad_clip: Optional[float] = 10.0,
        num_samples: int = 1,
        seed: Optional[int] = None,
    ):
        if lr <= 0.0:
            raise ValueError(f"Invalid lr: {lr}")
        if eps <= 0.0:
            raise ValueError(f"Invalid eps: {eps}")
        if rank < 0:
            raise ValueError(f"Invalid rank: {rank}")
        if lazy_interval < 1:
            raise ValueError(f"Invalid lazy_interval: {lazy_interval}")
        if not (0.0 <= momentum < 1.0):
            raise ValueError(f"Invalid momentum: {momentum}")
        if num_samples < 1:
            raise ValueError(f"Invalid num_samples: {num_samples}")

        self.param_groups = []
        params_list = list(params)
        if len(params_list) == 0:
            raise ValueError("BiLOZO got an empty parameter list")

        if isinstance(params_list[0], dict):
            for grp in params_list:
                g = dict(grp)
                g["params"] = [p for p in g["params"] if p.requires_grad]
                g.setdefault("lr", lr)
                g.setdefault("weight_decay", weight_decay)
                if g["params"]:
                    self.param_groups.append(g)
        else:
            trainable = [p for p in params_list if p.requires_grad]
            if not trainable:
                trainable = params_list
            self.param_groups.append(
                {"params": trainable, "lr": lr, "weight_decay": weight_decay}
            )

        self.lr = lr
        self.eps = eps
        self.rank = rank
        self.lazy_interval = lazy_interval
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.hizoo = hizoo
        self.hizoo_alpha = hizoo_alpha
        self.grad_clip = grad_clip
        self.num_samples = num_samples

        self._base_seed = seed if seed is not None else int(torch.randint(0, 2**31 - 1, (1,)).item())
        self.step_count = 0
        self.last_loss: float = 0.0
        self.last_projected_grad: float = 0.0

        # Per-parameter state: low-rank right factor V, low-rank momentum M_U, HiZOO curvature H
        self._state = {}
        self._generators = {}

    def _get_generator(self, device: torch.device, seed: int) -> torch.Generator:
        key = (device.type, device.index)
        gen = self._generators.get(key)
        if gen is None:
            gen = torch.Generator(device=device)
            self._generators[key] = gen
        gen.manual_seed(seed)
        return gen

    def _use_low_rank(self, p: torch.Tensor) -> bool:
        return self.rank > 0 and p.ndim == 2 and min(p.shape[0], p.shape[1]) >= self.rank

    def _ensure_state(self, p: torch.Tensor, resample_v: bool) -> dict:
        st = self._state.get(p)
        if st is None:
            st = {}
            self._state[p] = st

        if self._use_low_rank(p):
            m, n = p.shape
            r = self.rank
            if "V" not in st or resample_v:
                st["V"] = torch.randn(n, r, device=p.device, dtype=p.dtype)
                if self.momentum > 0.0:
                    st["M_U"] = torch.zeros(m, r, device=p.device, dtype=p.dtype)
            elif self.momentum > 0.0 and "M_U" not in st:
                st["M_U"] = torch.zeros(m, r, device=p.device, dtype=p.dtype)
            if self.hizoo and "H" not in st:
                # Row-wise curvature (m, 1) so addmm_ stays allocation-free
                st["H"] = torch.ones(m, 1, device=p.device, dtype=p.dtype)
        else:
            if self.momentum > 0.0 and "M" not in st:
                st["M"] = torch.zeros_like(p)
            if self.hizoo and "H" not in st:
                st["H"] = torch.ones_like(p)
        return st

    def _perturb_all(self, sample_seed: int, scale: float) -> None:
        """Apply p <- p + scale * Delta_p in-place using deterministic seed."""
        idx = 0
        for grp in self.param_groups:
            for p in grp["params"]:
                idx += 1
                st = self._state[p]
                gen = self._get_generator(p.device, sample_seed + idx * 1000003)
                if self._use_low_rank(p):
                    m, _ = p.shape
                    r = self.rank
                    U = torch.randn(m, r, device=p.device, dtype=p.dtype, generator=gen)
                    if self.hizoo:
                        U.mul_(st["H"].rsqrt())
                    p.addmm_(U, st["V"].t(), alpha=scale / math.sqrt(r))
                else:
                    z = torch.randn(p.shape, device=p.device, dtype=p.dtype, generator=gen)
                    if self.hizoo:
                        z.mul_(st["H"].rsqrt())
                    p.add_(z, alpha=scale)

    def _apply_update(
        self,
        sample_seeds: List[int],
        proj_grads: List[float],
        curvatures: Optional[List[float]] = None,
    ) -> None:
        """Apply ZO descent step (with optional low-rank momentum & weight decay)."""
        k_samples = len(sample_seeds)
        idx = 0
        for grp in self.param_groups:
            lr = grp["lr"]
            wd = grp["weight_decay"]
            for p in grp["params"]:
                idx += 1
                st = self._state[p]

                if wd > 0.0:
                    p.mul_(1.0 - lr * wd)

                if self._use_low_rank(p):
                    m, _ = p.shape
                    r = self.rank
                    inv_sqrt_r = 1.0 / math.sqrt(r)
                    V_t = st["V"].t()

                    # Accumulate averaged U_eff across num_samples
                    U_acc = None
                    # Every sample was perturbed with the curvature as it was before this update.
                    h_inv_sqrt = st["H"].rsqrt() if self.hizoo else None
                    for s_i, (seed_i, g_i) in enumerate(zip(sample_seeds, proj_grads)):
                        gen = self._get_generator(p.device, seed_i + idx * 1000003)
                        U = torch.randn(m, r, device=p.device, dtype=p.dtype, generator=gen)
                        if self.hizoo:
                            if curvatures is not None:
                                # Update row-wise HiZOO curvature estimate
                                row_energy = U.pow(2).mean(dim=1, keepdim=True)
                                st["H"].mul_(1.0 - self.hizoo_alpha).add_(
                                    row_energy, alpha=self.hizoo_alpha * curvatures[s_i]
                                )
                                st["H"].clamp_(min=0.1, max=10.0)
                            U.mul_(h_inv_sqrt)
                        coeff = (g_i * inv_sqrt_r) / k_samples
                        if U_acc is None:
                            U_acc = U.mul_(coeff)
                        else:
                            U_acc.add_(U, alpha=coeff)

                    if self.momentum > 0.0:
                        M_U = st["M_U"]
                        M_U.mul_(self.momentum).add_(U_acc, alpha=1.0 - self.momentum)
                        p.addmm_(M_U, V_t, alpha=-lr)
                    else:
                        p.addmm_(U_acc, V_t, alpha=-lr)
                else:
                    g_acc = None
                    h_inv_sqrt = st["H"].rsqrt() if self.hizoo else None
                    for s_i, (seed_i, g_i) in enumerate(zip(sample_seeds, proj_grads)):
                        gen = self._get_generator(p.device, seed_i + idx * 1000003)
                        z = torch.randn(p.shape, device=p.device, dtype=p.dtype, generator=gen)
                        if self.hizoo:
                            if curvatures is not None:
                                st["H"].mul_(1.0 - self.hizoo_alpha).add_(
                                    z.pow(2), alpha=self.hizoo_alpha * curvatures[s_i]
                                )
                                st["H"].clamp_(min=0.1, max=10.0)
                            z.mul_(h_inv_sqrt)
                        coeff = g_i / k_samples
                        if g_acc is None:
                            g_acc = z.mul_(coeff)
                        else:
                            g_acc.add_(z, alpha=coeff)

                    if self.momentum > 0.0:
                        M = st["M"]
                        M.mul_(self.momentum).add_(g_acc, alpha=1.0 - self.momentum)
                        p.add_(M, alpha=-lr)
                    else:
                        p.add_(g_acc, alpha=-lr)

    @torch.no_grad()
    def step(self, closure: Callable[[], Union[torch.Tensor, float]]) -> float:
        """Perform a single zero-autograd LOZO optimization step.

        Args:
            closure: Zero-argument callable returning scalar loss (Tensor or float).
                     Must be deterministic for the same batch across the 2 (or 3)
                     forward passes within one step (disable dropout or fix seed).

        Returns:
            Estimated scalar loss at the current parameters.
        """
        resample_v = (self.step_count % self.lazy_interval) == 0
        for grp in self.param_groups:
            for p in grp["params"]:
                self._ensure_state(p, resample_v=resample_v)

        def _eval_loss() -> float:
            val = closure()
            return float(val.item()) if isinstance(val, torch.Tensor) else float(val)

        loss0 = _eval_loss() if self.hizoo else None

        sample_seeds: List[int] = []
        proj_grads: List[float] = []
        curvatures: Optional[List[float]] = [] if self.hizoo else None
        loss_acc = 0.0

        for s in range(self.num_samples):
            sample_seed = (self._base_seed + self.step_count * 9973 + s * 31337) & 0x7FFFFFFF
            sample_seeds.append(sample_seed)

            # Forward 1: theta + eps * Delta
            self._perturb_all(sample_seed, +self.eps)
            loss_pos = _eval_loss()

            # Forward 2: theta - eps * Delta
            self._perturb_all(sample_seed, -2.0 * self.eps)
            loss_neg = _eval_loss()

            # Restore theta
            self._perturb_all(sample_seed, +self.eps)

            g_proj = (loss_pos - loss_neg) / (2.0 * self.eps)
            if self.grad_clip is not None:
                if g_proj > self.grad_clip:
                    g_proj = self.grad_clip
                elif g_proj < -self.grad_clip:
                    g_proj = -self.grad_clip
            proj_grads.append(g_proj)

            if self.hizoo and loss0 is not None and curvatures is not None:
                c_val = abs(loss_pos + loss_neg - 2.0 * loss0) / (self.eps * self.eps)
                curvatures.append(min(c_val, 10.0))

            loss_acc += 0.5 * (loss_pos + loss_neg)

        self._apply_update(sample_seeds, proj_grads, curvatures)
        self.step_count += 1
        self.last_loss = loss0 if loss0 is not None else (loss_acc / self.num_samples)
        self.last_projected_grad = sum(proj_grads) / len(proj_grads)
        return self.last_loss

    def state_memory_bytes(self) -> int:
        """Total bytes held by optimizer state (V, M_U, H)."""
        total = 0
        for st in self._state.values():
            for v in st.values():
                if isinstance(v, torch.Tensor):
                    total += v.numel() * v.element_size()
        return total
