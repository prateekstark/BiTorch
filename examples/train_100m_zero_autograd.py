"""Train a 100M-parameter BinaryRetNetLM on TinyStories with zero autograd.

Uses BiTorch's 1-bit W1A8 BinaryLoRA (packing ~96M base weights into ~12 MB)
and the zero-autograd BiLOZO optimizer (no backward pass, no activation cache,
no .grad buffers).

Usage:
  TINYSTORIES_DIR=/path/to/tinystories python examples/train_100m_zero_autograd.py \
      --steps 300 --batch-size 4 --seq-len 64 --lr 3e-4
"""

import argparse
import math
import os
import time
import numpy as np
import torch
import torch.nn.functional as F

import bitorch
import bitorch.nn as bnn
import bitorch.optim as boptim


def load_memmap(data_dir: str):
    train_path = os.path.join(data_dir, "train.bin")
    val_path = os.path.join(data_dir, "val.bin")
    if not (os.path.exists(train_path) and os.path.exists(val_path)):
        raise FileNotFoundError(
            f"Expected train.bin and val.bin in {data_dir}. "
            "Set TINYSTORIES_DIR or pass --data-dir."
        )
    train_data = np.memmap(train_path, dtype=np.uint16, mode="r")
    val_data = np.memmap(val_path, dtype=np.uint16, mode="r")
    return train_data, val_data


def sample_batch(data: np.memmap, batch_size: int, seq_len: int, device: torch.device, rng: np.random.Generator):
    starts = rng.integers(0, len(data) - seq_len - 1, size=batch_size)
    x = np.stack([data[s : s + seq_len].astype(np.int64) for s in starts])
    y = np.stack([data[s + 1 : s + 1 + seq_len].astype(np.int64) for s in starts])
    return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


@torch.no_grad()
def eval_val(model, val_data, batch_size: int, seq_len: int, vocab_size: int, device: torch.device, n_batches: int = 16):
    rng = np.random.default_rng(12345)
    total = 0.0
    for _ in range(n_batches):
        xb, yb = sample_batch(val_data, batch_size, seq_len, device, rng)
        logits, _, _ = model(xb)
        total += float(F.cross_entropy(logits.reshape(-1, vocab_size), yb.reshape(-1)).item())
    loss = total / n_batches
    return loss, math.exp(min(loss, 20.0))


def measure_backprop_vram(cfg, lora_rank: int, mode: str, batch_size: int, seq_len: int, device: torch.device):
    if device.type != "cuda":
        return None
    torch.cuda.empty_cache()
    m = bnn.BinaryRetNetLM(cfg)
    bnn.apply_binary_lora(m, rank=lora_rank, mode=mode)
    m = m.to(device)
    trainable = []
    for n, p in m.named_parameters():
        if "lora_" in n or "head" in n or "norm" in n or "embed" in n:
            p.requires_grad_(True)
            trainable.append(p)
        else:
            p.requires_grad_(False)
    opt = torch.optim.AdamW(trainable, lr=1e-4)
    xb = torch.randint(0, cfg.vocab_size, (batch_size, seq_len), device=device)
    yb = torch.randint(0, cfg.vocab_size, (batch_size, seq_len), device=device)
    torch.cuda.reset_peak_memory_stats(device)
    try:
        opt.zero_grad()
        logits, _, _ = m(xb)
        loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), yb.reshape(-1))
        loss.backward()
        opt.step()
        torch.cuda.synchronize()
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    except torch.cuda.OutOfMemoryError:
        peak_mb = float("inf")
    del opt, m, xb, yb
    torch.cuda.empty_cache()
    return peak_mb


def main():
    parser = argparse.ArgumentParser(description="Train a 100M BinaryRetNetLM on TinyStories with zero autograd.")
    parser.add_argument("--data-dir", type=str, default=os.environ.get("TINYSTORIES_DIR", ""))
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--eps", type=float, default=1e-3)
    parser.add_argument("--zo-rank", type=int, default=4)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lazy-interval", type=int, default=50)
    parser.add_argument("--momentum", type=float, default=0.5)
    parser.add_argument("--mode", type=str, default="w1a8", choices=["w1a8", "w1a32", "w1a1"])
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--save-ckpt", type=str, default="")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)

    train_data, val_data = load_memmap(args.data_dir)
    print(f"Device: {device} | TinyStories train tokens: {len(train_data):,} | val tokens: {len(val_data):,}")

    # 100.05M-parameter RetNet 2.0 configuration
    cfg = bnn.BinaryRetNetConfig(
        vocab_size=4096,
        d_model=896,
        n_layers=10,
        n_heads=8,
        value_factor=2,
        ffn_mult=2,
        dropout=0.0,
    )

    # Optional Backprop VRAM reference for comparison
    bp_vram = measure_backprop_vram(cfg, args.lora_rank, args.mode, args.batch_size, args.seq_len, device)

    # Build 100M model on CPU, pack to 1-bit BinaryLoRA, then move to GPU (~50 MB footprint)
    model = bnn.BinaryRetNetLM(cfg)
    base_params = sum(p.numel() for p in model.parameters())
    bnn.apply_binary_lora(model, rank=args.lora_rank, mode=args.mode)
    model = model.to(device)
    model.eval()

    for p in model.parameters():
        p.requires_grad_(False)
    trainable = []
    for n, p in model.named_parameters():
        if "lora_" in n or "head" in n or "norm" in n or "embed" in n:
            p.requires_grad_(True)
            trainable.append(p)
    zo_params = sum(p.numel() for p in trainable)

    packed_bytes = sum(
        m.memory_bytes() for m in model.modules() if isinstance(m, bnn.BinaryLoRALinear)
    )
    print(f"Model: BinaryRetNetLM (d={cfg.d_model}, L={cfg.n_layers}, H={cfg.n_heads})")
    print(f"  Base parameters:     {base_params:,} ({base_params / 1e6:.2f}M)")
    print(f"  Packed 1-bit + LoRA: {packed_bytes / (1024 ** 2):.2f} MB (vs {base_params * 4 / (1024 ** 2):.1f} MB FP32)")
    print(f"  ZO-trainable params: {zo_params:,} ({zo_params / 1e6:.2f}M)")

    opt = boptim.BiLOZO(
        trainable,
        lr=args.lr,
        eps=args.eps,
        rank=args.zo_rank,
        lazy_interval=args.lazy_interval,
        momentum=args.momentum,
        grad_clip=5.0,
        seed=args.seed,
    )

    val_loss0, val_ppl0 = eval_val(model, val_data, args.batch_size, args.seq_len, cfg.vocab_size, device)
    print(f"\n[Step    0] Val Loss = {val_loss0:.4f} | Val PPL = {val_ppl0:8.1f}")

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    rng = np.random.default_rng(args.seed)
    t_start = time.perf_counter()
    running_loss = 0.0
    tokens_per_step = args.batch_size * args.seq_len

    for step in range(1, args.steps + 1):
        # Cosine LR schedule down to 10% of initial lr
        progress = step / float(args.steps)
        lr_now = args.lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * progress)))
        for grp in opt.param_groups:
            grp["lr"] = lr_now

        xb, yb = sample_batch(train_data, args.batch_size, args.seq_len, device, rng)

        def closure():
            logits, _, _ = model(xb)
            return F.cross_entropy(logits.reshape(-1, cfg.vocab_size), yb.reshape(-1))

        loss = opt.step(closure)
        running_loss += loss

        if step % args.log_every == 0 or step == args.steps:
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - t_start
            avg_train = running_loss / args.log_every if step % args.log_every == 0 else running_loss / (step % args.log_every)
            running_loss = 0.0
            val_loss, val_ppl = eval_val(model, val_data, args.batch_size, args.seq_len, cfg.vocab_size, device)
            tok_s = (step * tokens_per_step) / elapsed
            vram_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
            print(
                f"[Step {step:4d}/{args.steps}] "
                f"Train = {avg_train:.4f} | Val = {val_loss:.4f} | PPL = {val_ppl:8.1f} | "
                f"{tok_s:6.0f} tok/s | Peak VRAM = {vram_mb:5.1f} MB | lr = {lr_now:.2e}"
            )

    # Verify zero autograd
    grad_count = sum(1 for p in model.parameters() if p.grad is not None)
    assert grad_count == 0, f"Expected 0 parameters with .grad, found {grad_count}"

    total_time = time.perf_counter() - t_start
    peak_lozo = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    print("\n" + "=" * 72)
    print(f"Done in {total_time:.1f}s ({args.steps * tokens_per_step:,} tokens, 0 autograd, 0 .grad tensors)")
    print(f"Val Loss: {val_loss0:.4f} -> {val_loss:.4f} (Val PPL: {val_ppl0:.1f} -> {val_ppl:.1f})")
    if device.type == "cuda" and bp_vram is not None:
        bp_str = "OOM" if math.isinf(bp_vram) else f"{bp_vram:.1f} MB ({bp_vram / peak_lozo:.2f}x)"
        print(f"Peak GPU VRAM: Bi-LOZO = {peak_lozo:.1f} MB | Backprop (AdamW) = {bp_str}")
    print("=" * 72)

    if args.save_ckpt:
        bitorch.save_packed(model, args.save_ckpt)
        sz_mb = os.path.getsize(args.save_ckpt) / (1024 ** 2)
        print(f"Saved packed checkpoint to {args.save_ckpt} ({sz_mb:.2f} MB)")


if __name__ == "__main__":
    main()
