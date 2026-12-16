"""Universal 1-bit conversion and quantization-aware distillation for HF/PyTorch models."""

from __future__ import annotations

import math
import time
from typing import Callable, Dict, Optional, Sequence, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..nn.bayes import BayesBinaryLinear
from ..nn.lora import BinaryLoRALinear
from ..optim.bayesbinn import BayesBiNN2
from ..optim.lozo import BiLOZO
from .packed_linear import PackedBitLinear


def quantize_model_1bit(
    model: nn.Module,
    mode: str = "w1a8",
    method: str = "packed",
    rank: int = 8,
    lora_alpha: float = 16.0,
    lam_init: float = 3.0,
    skip: Sequence[str] = ("embed", "lm_head", "head"),
) -> nn.Module:
    """Convert all eligible nn.Linear layers in any PyTorch / HF model to 1-bit.

    Args:
        model: Any PyTorch nn.Module (including transformers.PreTrainedModel).
        mode: Compute kernel mode ('w1a8', 'w1a32', or 'w1a1').
        method:
          - 'packed': Instant 1-bit PackedBitLinear (inference-only, 32x smaller).
          - 'lora':   Frozen 1-bit base + trainable FP32 LoRA adapters (BinaryLoRALinear).
          - 'bayes':  BayesBinaryLinear initialized from sign(W) for BayesBiNN2 QAT.
        rank: LoRA rank (used when method='lora').
        lora_alpha: LoRA scaling alpha (used when method='lora').
        lam_init: Initial natural parameter magnitude (used when method='bayes').
        skip: Substring patterns of module names to keep in full precision.
    """
    if method not in ("packed", "lora", "bayes"):
        raise ValueError(f"Unsupported method: {method}. Expected 'packed', 'lora', or 'bayes'.")

    for name, mod in list(model.named_modules()):
        for cname, child in list(mod.named_children()):
            full = f"{name}.{cname}" if name else cname
            if not isinstance(child, nn.Linear):
                continue
            if any(s in full for s in skip):
                continue

            if method == "packed":
                new_mod = PackedBitLinear.from_linear(child, mode=mode)
            elif method == "lora":
                new_mod = BinaryLoRALinear.from_linear(
                    child, rank=rank, lora_alpha=lora_alpha, mode=mode
                )
            else:
                new_mod = BayesBinaryLinear(
                    child.in_features,
                    child.out_features,
                    bias=(child.bias is not None),
                    lam_init=lam_init,
                    tau=1.0,
                    binary_activations=(mode == "w1a1"),
                ).to(child.weight.device)
                with torch.no_grad():
                    w = child.weight.detach().float()
                    alpha = w.abs().mean(dim=1).clamp_min(1e-6)
                    sign = torch.where(w >= 0.0, torch.ones_like(w), -torch.ones_like(w))
                    new_mod.lam.copy_(sign * lam_init)
                    new_mod.alpha.copy_(alpha)
                    if child.bias is not None and new_mod.bias is not None:
                        new_mod.bias.copy_(child.bias.detach().float())

            setattr(mod, cname, new_mod)

    if method == "lora":
        for p in model.parameters():
            p.requires_grad_(False)
        for n, p in model.named_parameters():
            if "lora_" in n or "norm" in n:
                p.requires_grad_(True)

    return model


def _extract_logits(out) -> torch.Tensor:
    if isinstance(out, torch.Tensor):
        return out
    if hasattr(out, "logits"):
        return out.logits
    if isinstance(out, (tuple, list)):
        return out[0]
    raise TypeError(f"Cannot extract logits from model output of type {type(out)}")


def distill_1bit(
    student: nn.Module,
    token_ids: torch.Tensor,
    steps: int = 200,
    batch_size: int = 4,
    seq_len: int = 128,
    lr: float = 2e-3,
    method: str = "lora",
    teacher: Optional[nn.Module] = None,
    kd_temperature: float = 2.0,
    kd_alpha: float = 0.5,
    log_every: int = 50,
    log_fn: Optional[Callable[[str], None]] = None,
) -> Dict[str, float]:
    """Recover accuracy of a 1-bit student LM via SFT or Teacher-Student KD.

    Args:
        student: 1-bit student model (BitLlamaForCausalLM or converted HF model).
        token_ids: 1D int64 tensor of calibration/training token IDs.
        steps: Number of optimization steps.
        batch_size: Micro-batch size.
        seq_len: Sequence length per sample.
        lr: Peak learning rate (cosine-decayed to 10%).
        method: 'lora' (AdamW on LoRA+norms), 'bayes' (BayesBiNN2), or 'lozo' (zero-autograd BiLOZO).
        teacher: Optional full-precision teacher model for KL logit distillation.
        kd_temperature: Softmax temperature for KL distillation.
        kd_alpha: Weight on KL distillation loss (1 - kd_alpha on CE loss).
        log_every: Print progress every N steps.
    """
    if method not in ("lora", "bayes", "lozo"):
        raise ValueError(f"Unsupported distill method: {method}")

    device = next(
        (p.device for p in student.parameters()),
        next((b.device for b in student.buffers()), torch.device("cpu")),
    )
    n_tok = token_ids.numel()
    if n_tok <= seq_len + 1:
        raise ValueError(f"token_ids too short ({n_tok}) for seq_len={seq_len}")

    def sample_batch() -> Tuple[torch.Tensor, torch.Tensor]:
        starts = torch.randint(0, n_tok - seq_len - 1, (batch_size,))
        x = torch.stack([token_ids[s : s + seq_len] for s in starts]).long().to(device)
        y = torch.stack([token_ids[s + 1 : s + 1 + seq_len] for s in starts]).long().to(device)
        return x, y

    if teacher is not None:
        teacher.eval()

    # Enable gradient checkpointing automatically on large models (>= 1B) to keep VRAM < 4 GB
    if hasattr(student, "gradient_checkpointing") and hasattr(student, "config"):
        if student.config.num_hidden_layers >= 24 and student.config.hidden_size >= 1024 and method != "lozo":
            student.gradient_checkpointing = True

    # Freeze embeddings/lm_head during LoRA/LOZO distillation so they consume zero optimizer state
    if method in ("lora", "lozo"):
        for n, p in student.named_parameters():
            if "lora_" in n or "norm" in n:
                p.requires_grad_(True)
            else:
                p.requires_grad_(False)

    trainable = [p for p in student.parameters() if p.requires_grad]
    if not trainable:
        for n, p in student.named_parameters():
            if "lora_" in n or "norm" in n or "lam" in n:
                p.requires_grad_(True)
        trainable = [p for p in student.parameters() if p.requires_grad]
    if not trainable:
        raise RuntimeError("No trainable parameters found on student model (use lora_rank > 0 or method='bayes').")

    if method == "lozo":
        opt = BiLOZO(trainable, lr=lr, eps=1e-3, rank=4, lazy_interval=50, momentum=0.5, grad_clip=5.0)
        student.eval()
    elif method == "bayes":
        bin_p = [p for n, p in student.named_parameters() if p.requires_grad and n.endswith(".lam")]
        real_p = [p for n, p in student.named_parameters() if p.requires_grad and not n.endswith(".lam")]
        opt = BayesBiNN2(bin_p, real_p, lr=lr, lr_binary=lr * 5.0)
        student.train()
    else:
        opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
        student.train()

    def compute_loss(xb: torch.Tensor, yb: torch.Tensor) -> torch.Tensor:
        s_logits = _extract_logits(student(xb))
        V = s_logits.size(-1)
        ce = F.cross_entropy(s_logits.reshape(-1, V), yb.reshape(-1))
        if teacher is None:
            return ce
        with torch.no_grad():
            t_logits = _extract_logits(teacher(xb))
        T = kd_temperature
        kd = F.kl_div(
            F.log_softmax(s_logits.reshape(-1, V) / T, dim=-1),
            F.softmax(t_logits.reshape(-1, V) / T, dim=-1),
            reduction="batchmean",
        ) * (T * T)
        return (1.0 - kd_alpha) * ce + kd_alpha * kd

    t0 = time.perf_counter()
    first_loss: Optional[float] = None
    last_loss: float = 0.0
    running = 0.0
    cnt = 0

    for step in range(1, steps + 1):
        progress = step / float(steps)
        sched = 0.1 + 0.45 * (1.0 + math.cos(math.pi * progress))
        lr_now = lr * sched

        xb, yb = sample_batch()
        if method == "lozo":
            for grp in opt.param_groups:
                grp["lr"] = lr_now
            loss_val = opt.step(lambda: compute_loss(xb, yb))
        else:
            if method == "bayes":
                tau_now = 1.0 * (0.1 ** progress)
                for m in student.modules():
                    if isinstance(m, BayesBinaryLinear):
                        m.tau = tau_now
                opt.lr = lr_now
                opt.lr_binary = lr_now * 5.0
            else:
                for grp in opt.param_groups:
                    grp["lr"] = lr_now
            opt.zero_grad()
            loss = compute_loss(xb, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            loss_val = float(loss.item())

        if first_loss is None:
            first_loss = loss_val
        last_loss = loss_val
        running += loss_val
        cnt += 1

        if log_every > 0 and (step % log_every == 0 or step == steps):
            avg = running / max(cnt, 1)
            running, cnt = 0.0, 0
            msg = f"[Distill {step:4d}/{steps}] loss={avg:.4f} | ppl={math.exp(min(avg, 20.0)):.2f} | lr={lr_now:.2e}"
            if log_fn is not None:
                log_fn(msg)
            else:
                print(msg, flush=True)

    elapsed = time.perf_counter() - t0
    return {
        "initial_loss": first_loss or 0.0,
        "final_loss": last_loss,
        "steps": float(steps),
        "elapsed_s": elapsed,
        "tokens_per_sec": (steps * batch_size * seq_len) / max(elapsed, 1e-6),
    }
