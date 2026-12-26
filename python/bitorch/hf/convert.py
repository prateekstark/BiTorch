"""Universal 1-bit conversion and quantization-aware distillation for HF/PyTorch models."""

from __future__ import annotations

import math
import os
import time
from typing import Callable, Dict, Optional, Sequence, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..nn._packed import reads_child_weights_directly, replace_child
from ..nn.bayes import BayesBinaryLinear, binary_mode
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
    svid: bool = False,
    calib_inputs: Optional[Sequence[torch.Tensor]] = None,
) -> nn.Module:
    """Convert all eligible nn.Linear layers in any PyTorch / HF model to 1-bit / 1.58-bit / 2-basis.

    Args:
        model: Any PyTorch nn.Module (including transformers.PreTrainedModel).
        mode: Compute kernel mode ('w1a8', 'w158a8', 'w1x2a8', 'w1a32', or 'w1a1').
        method:
          - 'packed': Instant packed PackedBitLinear (inference-only, 16-32x smaller).
          - 'lora':   Frozen 1-bit base + trainable FP32 LoRA adapters (BinaryLoRALinear).
          - 'bayes':  BayesBinaryLinear initialized from sign(W) for BayesBiNN2 QAT.
        rank: LoRA rank (used when method='lora').
        lora_alpha: LoRA scaling alpha (used when method='lora').
        lam_init: Initial natural parameter magnitude (used when method='bayes').
        skip: Substring patterns of module names to keep in full precision.
        svid: Use OneBit/ARB-LLM SVID row-column decomposition for 1-bit packed layers.
        calib_inputs: Optional calibration input tensors to collect per-channel activation
            energy E[x^2] (diagonal Hessian) for activation-aware packing (BiLLM/AWQ-style).
    """
    if method not in ("packed", "lora", "bayes"):
        raise ValueError(f"Unsupported method: {method}. Expected 'packed', 'lora', or 'bayes'.")

    # Optional activation-aware diagonal Hessian collection E[x^2]
    col_energy: Dict[str, torch.Tensor] = {}
    if calib_inputs is not None and method == "packed":
        hooks = []
        counts: Dict[str, int] = {}

        def _make_hook(layer_name: str):
            def _hook(_mod, inp, _out):
                x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                e = x.pow(2).sum(dim=0).cpu()
                if layer_name not in col_energy:
                    col_energy[layer_name] = e
                    counts[layer_name] = x.shape[0]
                else:
                    col_energy[layer_name] += e
                    counts[layer_name] += x.shape[0]
            return _hook

        for name, mod in model.named_modules():
            if isinstance(mod, nn.Linear) and not any(s in name for s in skip):
                hooks.append(mod.register_forward_hook(_make_hook(name)))
        was_train = model.training
        model.eval()
        with torch.no_grad():
            for sample in calib_inputs:
                model(sample)
        for h in hooks:
            h.remove()
        if was_train:
            model.train()
        for k in list(col_energy.keys()):
            col_energy[k] = col_energy[k] / max(counts[k], 1)

    for name, mod in list(model.named_modules()):
        for cname, child in list(mod.named_children()):
            full = f"{name}.{cname}" if name else cname
            if not isinstance(child, nn.Linear):
                continue
            if reads_child_weights_directly(mod) or any(s in full for s in skip):
                continue

            if method == "packed":
                new_mod = PackedBitLinear.from_linear(
                    child, mode=mode, svid=svid, col_weights=col_energy.get(full)
                )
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

            replace_child(mod, cname, new_mod)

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
    eval_every: int = 0,
    val_token_ids: Optional[torch.Tensor] = None,
    save_best_path: Optional[str] = None,
    sample_prompt: Optional[str] = None,
    sample_tokens: int = 48,
    log_fn: Optional[Callable[[str], None]] = None,
) -> Dict[str, float]:
    """Recover accuracy of a 1-bit student LM via SFT or Teacher-Student KD.

    Args:
        student: 1-bit student model (BitLlamaForCausalLM or converted HF model).
        token_ids: 1D int64 tensor of training token IDs.
        steps: Number of optimization steps (0 = run indefinitely until interrupted).
        batch_size: Micro-batch size.
        seq_len: Sequence length per sample.
        lr: Peak learning rate (cosine-decayed when steps > 0, constant when steps == 0).
        method: 'lora' (AdamW on LoRA+norms), 'bayes' (BayesBiNN2), or 'lozo' (zero-autograd BiLOZO).
        teacher: Optional full-precision teacher model for KL logit distillation.
        kd_temperature: Softmax temperature for KL distillation.
        kd_alpha: Weight on KL distillation loss (1 - kd_alpha on CE loss).
        log_every: Print train progress every N steps.
        eval_every: Evaluate val loss, save best checkpoint, and generate sample every N steps
            and after the last step.
        val_token_ids: Optional 1D int64 validation tokens (uses held-out slice if provided).
        save_best_path: If set (with eval_every > 0), atomically saves student via save_bitorch() before
            training and on each new best val loss.
        sample_prompt: Optional prompt string to generate a sample after each eval.
        sample_tokens: Number of tokens to generate per sample.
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

    # BayesBiNN2 trains weight posteriors, so give already-packed layers a latent to train.
    packed_modes: Dict[str, str] = {}
    if method == "bayes":
        for name, mod in list(student.named_modules()):
            for cname, child in list(mod.named_children()):
                if isinstance(child, PackedBitLinear):
                    packed_modes[f"{name}.{cname}" if name else cname] = child.mode
                    replace_child(mod, cname, child.to_bayes())
        if not any(isinstance(m, BayesBinaryLinear) for m in student.modules()):
            raise ValueError(
                "method='bayes' needs PackedBitLinear or BayesBinaryLinear layers "
                "(see quantize_model_1bit(..., method='bayes'))"
            )
        if packed_modes:  # like LoRA: keep (possibly FP16) embeddings and head frozen
            for n, p in student.named_parameters():
                p.requires_grad_("embed" not in n and "head" not in n)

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
        opt = BayesBiNN2.from_model(student, lr=lr, lr_binary=lr * 5.0)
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

    def _emit(msg: str) -> None:
        if log_fn is not None:
            log_fn(msg)
        else:
            print(msg, flush=True)

    @torch.no_grad()
    def _eval_val(n_batches: int = 8) -> float:
        src = val_token_ids if (val_token_ids is not None and val_token_ids.numel() > seq_len + 1) else token_ids
        was_train = student.training
        student.eval()
        total = 0.0
        n_src = src.numel()
        stride = max(1, (n_src - seq_len - 1) // max(n_batches, 1))
        for b_idx in range(n_batches):
            s = min(b_idx * stride, n_src - seq_len - 2)
            xb_v = src[s : s + seq_len].unsqueeze(0).long().to(device)
            yb_v = src[s + 1 : s + 1 + seq_len].unsqueeze(0).long().to(device)
            with binary_mode(student, "map"):  # score the bits that get saved, not a sample
                logits_v = _extract_logits(student(xb_v))
            total += float(F.cross_entropy(logits_v.reshape(-1, logits_v.size(-1)), yb_v.reshape(-1)).item())
        if was_train:
            student.train()
        return total / max(n_batches, 1)

    def _save_atomic(path: str) -> None:
        tmp_path = f"{path}.tmp.{os.getpid()}"
        student.save_bitorch(tmp_path)
        os.replace(tmp_path, path)

    @torch.no_grad()
    def _generate_sample() -> None:
        if not sample_prompt or not getattr(student, "tokenizer_json", None):
            return
        from tokenizers import Tokenizer
        tok = Tokenizer.from_str(student.tokenizer_json)
        was_train = student.training
        student.eval()
        ids_p = tok.encode(sample_prompt).ids or [student.config.bos_token_id]
        inp = torch.tensor([ids_p], dtype=torch.long, device=device)
        t_g = time.perf_counter()
        with binary_mode(student, "map"):
            out = student.generate(inp, max_new_tokens=sample_tokens, temperature=0.7, top_p=0.9)[0].tolist()
        dt_g = time.perf_counter() - t_g
        gen_ids = out[len(ids_p) :]
        text = tok.decode(gen_ids, skip_special_tokens=True)
        _emit(f"--- Sample ({len(gen_ids)} tok, {len(gen_ids)/max(dt_g,1e-6):.1f} tok/s) ---\n{text}\n---")
        if was_train:
            student.train()

    t0 = time.perf_counter()
    first_loss: Optional[float] = None
    last_loss: float = 0.0
    best_val: float = float("inf")
    running = 0.0
    cnt = 0
    step = 0

    if eval_every > 0:
        best_val = _eval_val()
        # Without this, a run that never beats the baseline leaves an older file in place.
        if save_best_path is not None and hasattr(student, "save_bitorch"):
            _save_atomic(save_best_path)
        _emit(f"[Eval    0] val_loss={best_val:.4f} | val_ppl={math.exp(min(best_val, 20.0)):.2f} (baseline)")

    try:
        while steps <= 0 or step < steps:
            step += 1
            if steps > 0:
                progress = step / float(steps)
                sched = 0.1 + 0.45 * (1.0 + math.cos(math.pi * progress))
            else:
                # Indefinite mode: gentle cosine floor or steady LR
                sched = max(0.25, 0.5 * (1.0 + math.cos(math.pi * min(step / 2000.0, 1.0))))
            lr_now = lr * sched

            xb, yb = sample_batch()
            if method == "lozo":
                for grp in opt.param_groups:
                    grp["lr"] = lr_now
                loss_val = opt.step(lambda: compute_loss(xb, yb))
            else:
                if method == "bayes":
                    progress_b = min(1.0, step / float(max(steps, 1000)))
                    tau_now = 1.0 * (0.1 ** progress_b)
                    for m in student.modules():
                        if isinstance(m, BayesBinaryLinear):
                            m.tau = tau_now
                    for grp in opt.param_groups:
                        grp["lr"] = lr_now * (5.0 if grp["binary"] else 1.0)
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

            if log_every > 0 and (step % log_every == 0 or (steps > 0 and step == steps)):
                avg = running / max(cnt, 1)
                running, cnt = 0.0, 0
                step_lbl = f"{step:4d}/{steps}" if steps > 0 else f"{step:5d}"
                _emit(f"[Distill {step_lbl}] loss={avg:.4f} | ppl={math.exp(min(avg, 20.0)):.2f} | lr={lr_now:.2e}")

            if eval_every > 0 and (step % eval_every == 0 or step == steps):
                val_loss = _eval_val()
                val_ppl = math.exp(min(val_loss, 20.0))
                tag = ""
                if val_loss < best_val:
                    best_val = val_loss
                    if save_best_path is not None and hasattr(student, "save_bitorch"):
                        _save_atomic(save_best_path)
                        tag = f" *NEW BEST -> saved {save_best_path}*"
                    else:
                        tag = " *NEW BEST*"
                _emit(f"[Eval {step:5d}] val_loss={val_loss:.4f} | val_ppl={val_ppl:.2f} | best={best_val:.4f}{tag}")
                _generate_sample()
    except KeyboardInterrupt:
        _emit(f"\nInterrupted at step {step}; keeping best checkpoint (best_val={best_val:.4f}).")

    elapsed = time.perf_counter() - t0
    for full, mode in packed_modes.items():
        parent, _, cname = full.rpartition(".")
        mod = student.get_submodule(parent)
        replace_child(mod, cname, PackedBitLinear.from_linear(getattr(mod, cname), mode=mode))
    return {
        "initial_loss": first_loss or 0.0,
        "final_loss": last_loss,
        "best_val_loss": best_val,
        "steps": float(step),
        "elapsed_s": elapsed,
        "tokens_per_sec": (step * batch_size * seq_len) / max(elapsed, 1e-6),
    }
