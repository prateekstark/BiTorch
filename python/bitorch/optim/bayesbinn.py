"""BayesBiNN 2.0 Optimizer & STE weight-clipping utilities for BiTorch."""

import torch
from torch.optim import Optimizer


def _tagged_ids(model: torch.nn.Module, layer_types, name: str, tag: str) -> set:
    """ids of `name` parameters of `layer_types`, plus any parameter tagged by hand.

    Tags alone are not enough: `copy.deepcopy(model)` drops attributes set on Parameters.
    """
    ids = {id(p) for p in model.parameters() if getattr(p, tag, False)}
    ids.update(id(getattr(m, name)) for m in model.modules() if isinstance(m, layer_types))
    return ids


class BayesBiNN2(Optimizer):
    """
    BayesBiNN 2.0 optimizer (Bayesian Learning Rule in natural-parameter space).

    Handles two parameter classes:
      1. Binary posteriors (`lam` of BayesBinaryLinear / BayesBinaryConv2d):
         - Optional Fisher / natural-gradient scaling: g <- g / (1 - tanh(lam)^2)
         - Per-parameter Adam-normalized update
         - KL / Gaussian prior pull: lam <- lam - lr * prior * (lam - lam_prior)
         - Clamping to [-lam_max, lam_max] to keep weights flippable
      2. Real parameters (alpha scales, LayerNorm/RMSNorm, biases, embeddings, head):
         - Decoupled AdamW update.

    Use `BayesBiNN2.from_model(model, ...)` to split parameter groups automatically.
    """

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas=(0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        prior: float = 0.0,
        lam_prior: float = 0.0,
        lam_max: float = 8.0,
        natural: bool = False,
    ):
        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            binary=False,
            prior=prior,
            lam_prior=lam_prior,
            lam_max=lam_max,
            natural=natural,
        )
        super().__init__(params, defaults)

    @classmethod
    def from_model(
        cls,
        model: torch.nn.Module,
        lr: float = 1e-3,
        lr_binary: float = None,
        weight_decay: float = 1e-4,
        no_decay_1d: bool = True,
        **binary_kwargs,
    ) -> "BayesBiNN2":
        """Automatically split model parameters into binary `lam` and real AdamW groups."""
        from ..nn.bayes import BayesBinaryMixin

        binary_ids = _tagged_ids(model, BayesBinaryMixin, "lam", "_bayesbinn")
        binary, decay, no_decay = [], [], []
        for p in model.parameters():
            if not p.requires_grad:
                continue
            if id(p) in binary_ids:
                binary.append(p)
            elif no_decay_1d and p.dim() <= 1:
                no_decay.append(p)
            else:
                decay.append(p)

        groups = []
        if binary:
            groups.append(
                dict(
                    params=binary,
                    binary=True,
                    weight_decay=0.0,
                    lr=lr_binary if lr_binary is not None else lr,
                    **binary_kwargs,
                )
            )
        if decay:
            groups.append(dict(params=decay, weight_decay=weight_decay))
        if no_decay:
            groups.append(dict(params=no_decay, weight_decay=0.0))
        return cls(groups, lr=lr)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr, (b1, b2), eps = group["lr"], group["betas"], group["eps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if group["binary"] and group["natural"]:
                    mu = torch.tanh(p)
                    g = g / (1.0 - mu * mu).clamp_min(1e-4)

                st = self.state[p]
                if not st:
                    st["step"] = 0
                    st["m"] = torch.zeros_like(p)
                    st["v"] = torch.zeros_like(p)
                st["step"] += 1
                t = st["step"]
                st["m"].mul_(b1).add_(g, alpha=1.0 - b1)
                st["v"].mul_(b2).addcmul_(g, g, value=1.0 - b2)
                m_hat = st["m"] / (1.0 - b1 ** t)
                v_hat = st["v"] / (1.0 - b2 ** t)

                if group["binary"]:
                    p.addcdiv_(m_hat, v_hat.sqrt().add_(eps), value=-lr)
                    if group["prior"] > 0.0:
                        p.add_(p - group["lam_prior"], alpha=-lr * group["prior"])
                    p.clamp_(-group["lam_max"], group["lam_max"])
                else:
                    if group["weight_decay"] > 0.0:
                        p.mul_(1.0 - lr * group["weight_decay"])
                    p.addcdiv_(m_hat, v_hat.sqrt().add_(eps), value=-lr)
        return loss

    @torch.no_grad()
    def posterior_stats(self) -> dict:
        """Return mean |lam|, mean Bernoulli entropy (nats), and uncertain weight fraction."""
        lams = [p for g in self.param_groups if g["binary"] for p in g["params"]]
        if not lams:
            return {}
        lam = torch.cat([p.flatten() for p in lams])
        prob = torch.sigmoid(2.0 * lam)
        ent = -(
            prob * prob.clamp_min(1e-12).log()
            + (1.0 - prob) * (1.0 - prob).clamp_min(1e-12).log()
        )
        return {
            "lam_abs": lam.abs().mean().item(),
            "entropy": ent.mean().item(),
            "uncertain_frac": (torch.minimum(prob, 1.0 - prob) > 0.01).float().mean().item(),
        }


@torch.no_grad()
def clip_ste_weights(model: torch.nn.Module, value: float = 1.0) -> None:
    """Clamp latent weights tagged with `_ste` to [-value, value] (BinaryConnect style)."""
    from ..nn.ste_layers import STEBinaryConv2d, STEBinaryLinear

    ste_ids = _tagged_ids(model, (STEBinaryLinear, STEBinaryConv2d), "weight", "_ste")
    for p in model.parameters():
        if id(p) in ste_ids:
            p.clamp_(-value, value)
