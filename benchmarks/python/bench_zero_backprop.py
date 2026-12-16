"""Benchmarks for backprop-free 1-bit training (Bi-PEPITA & Bi-LOZO).

Experiment 1: Bi-PEPITA vs Pure-Bit Hebbian-FF vs Backprop on real MNIST.
Experiment 2: Bi-LOZO (zero-autograd) vs Backprop on real TinyStories LM
              (BinaryRetNetLM + 1-bit packed BinaryLoRA) + Peak VRAM scaling.

Environment variables:
  MNIST_DIR         Directory for MNIST dataset (default: /tmp/bitorch_mnist)
  TINYSTORIES_DIR   Directory containing train.bin & val.bin (uint16 tokens)
"""

import math
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import bitorch
import bitorch.nn as bnn
import bitorch.optim as boptim
import bitorch.ff as bff


def run_mnist_benchmark(device: torch.device):
    print("\n" + "=" * 72)
    print("Experiment 1: Real MNIST — Bi-PEPITA vs Pure-Bit Hebbian-FF vs Backprop")
    print("=" * 72)

    from torchvision import datasets, transforms

    mnist_dir = os.environ.get("MNIST_DIR", "/tmp/bitorch_mnist")
    tfm = transforms.Compose([transforms.ToTensor()])
    train_ds = datasets.MNIST(mnist_dir, train=True, download=True, transform=tfm)
    test_ds = datasets.MNIST(mnist_dir, train=False, download=True, transform=tfm)

    # Inputs in [0, 1] for all three methods (apples-to-apples)
    x_train = (train_ds.data.float().view(-1, 784) / 255.0).to(device)
    y_train = train_ds.targets.long().to(device)
    x_test = (test_ds.data.float().view(-1, 784) / 255.0).to(device)
    y_test = test_ds.targets.long().to(device)

    n_train = x_train.size(0)
    batch_size = 128
    epochs = 15

    # 1. Bi-PEPITA (zero autograd, pure 1-bit packed weights, single-pass inference)
    torch.manual_seed(42)
    pepita = bff.BiPEPITANetwork(
        in_features=784,
        hidden_dims=[512, 256],
        num_classes=10,
        mode="w1a8",
        feedback_scale=0.5,
        gamma=0.01,
        threshold=1e-3,
        lr_bias=1e-2,
    ).to(device)

    t0 = time.perf_counter()
    for ep in range(epochs):
        perm = torch.randperm(n_train, device=device)
        gamma_ep = 0.01 * (0.95 ** ep)
        for i in range(0, n_train, batch_size):
            idx = perm[i : i + batch_size]
            pepita.train_step(x_train[idx], y_train[idx], gamma=gamma_ep)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_pepita = time.perf_counter() - t0
    with torch.no_grad():
        acc_pepita = float((pepita.predict(x_test) == y_test).float().mean().item()) * 100.0
    kb_pepita = pepita.weight_memory_bytes() / 1024.0
    print(
        f"  Bi-PEPITA (1-bit W1A8, 0-autograd): "
        f"Test Acc = {acc_pepita:5.2f}% | Time = {t_pepita:5.2f}s | Weights = {kb_pepita:6.1f} KB"
    )

    # 2. Pure-Bit Hebbian-FF (zero autograd, pure 1-bit W1A1, 10-pass inference)
    torch.manual_seed(42)
    hff = bff.PureBitHebbianFFNetwork(
        in_features=784,
        hidden_dims=[512, 256],
        num_classes=10,
        beta=2.0,
        gamma=0.05,
        threshold=1e-4,
        lr_bias=1e-2,
    ).to(device)

    t0 = time.perf_counter()
    for ep in range(5):  # 5 epochs (10-pass eval is slower)
        perm = torch.randperm(n_train, device=device)
        for i in range(0, n_train, batch_size):
            idx = perm[i : i + batch_size]
            hff.train_step(x_train[idx], y_train[idx])
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_hff = time.perf_counter() - t0
    with torch.no_grad():
        acc_hff = float((hff.predict(x_test) == y_test).float().mean().item()) * 100.0
    kb_hff = hff.weight_memory_bytes() / 1024.0
    print(
        f"  Pure-Bit Hebbian-FF (0-autograd):   "
        f"Test Acc = {acc_hff:5.2f}% | Time = {t_hff:5.2f}s | Weights = {kb_hff:6.1f} KB"
    )

    # 3. End-to-End Backprop reference (BinaryMLP with STE + Adam)
    torch.manual_seed(42)
    bp_net = bnn.BinaryMLP(784, [512, 256], 10).to(device)
    opt_bp = torch.optim.Adam(bp_net.parameters(), lr=2e-3)

    t0 = time.perf_counter()
    for ep in range(epochs):
        perm = torch.randperm(n_train, device=device)
        for i in range(0, n_train, batch_size):
            idx = perm[i : i + batch_size]
            opt_bp.zero_grad()
            loss = F.cross_entropy(bp_net(x_train[idx]), y_train[idx])
            loss.backward()
            opt_bp.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_bp = time.perf_counter() - t0
    bp_net.eval()
    with torch.no_grad():
        acc_bp = float((bp_net(x_test).argmax(dim=-1) == y_test).float().mean().item()) * 100.0
    kb_bp = sum(p.numel() * p.element_size() for p in bp_net.parameters()) / 1024.0
    print(
        f"  Backprop BinaryMLP (STE + Adam):    "
        f"Test Acc = {acc_bp:5.2f}% | Time = {t_bp:5.2f}s | Weights = {kb_bp:6.1f} KB"
    )


def _load_tinystories(data_dir: str):
    train_path = os.path.join(data_dir, "train.bin")
    val_path = os.path.join(data_dir, "val.bin")
    if not (os.path.exists(train_path) and os.path.exists(val_path)):
        return None, None
    train_data = np.memmap(train_path, dtype=np.uint16, mode="r")
    val_data = np.memmap(val_path, dtype=np.uint16, mode="r")
    return train_data, val_data


def _sample_batch(data: np.memmap, batch_size: int, seq_len: int, device: torch.device, rng: np.random.Generator):
    starts = rng.integers(0, len(data) - seq_len - 1, size=batch_size)
    x = np.stack([data[s : s + seq_len].astype(np.int64) for s in starts])
    y = np.stack([data[s + 1 : s + 1 + seq_len].astype(np.int64) for s in starts])
    return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


@torch.no_grad()
def _eval_lm(model, val_data, batch_size: int, seq_len: int, device: torch.device, n_batches: int = 10):
    rng = np.random.default_rng(1234)
    losses = []
    for _ in range(n_batches):
        xb, yb = _sample_batch(val_data, batch_size, seq_len, device, rng)
        logits, _, _ = model(xb)
        losses.append(float(F.cross_entropy(logits.reshape(-1, logits.size(-1)), yb.reshape(-1)).item()))
    mean_loss = sum(losses) / len(losses)
    return mean_loss, math.exp(min(mean_loss, 20.0))


def run_tinystories_benchmark(device: torch.device):
    print("\n" + "=" * 72)
    print("Experiment 2: Real TinyStories LM — Bi-LOZO (0-autograd) vs Backprop")
    print("=" * 72)

    data_dir = os.environ.get("TINYSTORIES_DIR", "")
    train_data, val_data = _load_tinystories(data_dir) if data_dir else (None, None)
    if train_data is None:
        print("  [Skipping TinyStories: set TINYSTORIES_DIR to folder with train.bin & val.bin]")
        return

    vocab_size = 4096
    cfg = bnn.BinaryRetNetConfig(
        vocab_size=vocab_size,
        d_model=128,
        n_layers=4,
        n_heads=4,
        value_factor=2,
        ffn_mult=2,
        dropout=0.0,
    )

    # First briefly warm-start a base BinaryRetNetLM for 80 steps (simulating a pretrained 1-bit base)
    # OR adapt directly with 1-bit packed BinaryLoRA!
    print("  Building BinaryRetNetLM (d=128, L=4) + 1-bit packed BinaryLoRA (W1A8)...")
    torch.manual_seed(42)
    base_model = bnn.BinaryRetNetLM(cfg).to(device)
    base_opt = torch.optim.AdamW(base_model.parameters(), lr=3e-3, weight_decay=0.01)
    rng_pre = np.random.default_rng(0)
    for _ in range(60):
        xb, yb = _sample_batch(train_data, 16, 64, device, rng_pre)
        base_opt.zero_grad()
        logits, _, _ = base_model(xb)
        loss = F.cross_entropy(logits.reshape(-1, vocab_size), yb.reshape(-1))
        loss.backward()
        base_opt.step()

    init_state = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}
    val0, ppl0 = _eval_lm(base_model, val_data, 16, 64, device)
    print(f"  Pre-adaptation Base: Val Loss = {val0:.3f} | PPL = {ppl0:.1f}")

    # --- A: Bi-LOZO (0-autograd) on 1-bit packed BinaryLoRA ---
    model_lozo = bnn.BinaryRetNetLM(cfg).to(device)
    model_lozo.load_state_dict(init_state)
    bnn.apply_binary_lora(model_lozo, rank=8, mode="w1a8")
    model_lozo.eval()
    for p in model_lozo.parameters():
        p.requires_grad_(False)
    trainable_lozo = []
    for n, p in model_lozo.named_parameters():
        if "lora_" in n or "lm_head" in n or "norm" in n:
            p.requires_grad_(True)
            trainable_lozo.append(p)

    val_packed0, ppl_packed0 = _eval_lm(model_lozo, val_data, 16, 64, device)
    print(f"  After 1-bit W1A8 pack: Val Loss = {val_packed0:.3f} | PPL = {ppl_packed0:.1f}")

    opt_lozo = boptim.BiLOZO(
        trainable_lozo,
        lr=5e-3,
        eps=1e-3,
        rank=4,
        lazy_interval=50,
        momentum=0.5,
        grad_clip=5.0,
        seed=42,
    )

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    rng_lozo = np.random.default_rng(7)
    steps_lozo = 500
    t0 = time.perf_counter()
    for _ in range(steps_lozo):
        xb, yb = _sample_batch(train_data, 16, 64, device, rng_lozo)
        def closure():
            logits, _, _ = model_lozo(xb)
            return F.cross_entropy(logits.reshape(-1, vocab_size), yb.reshape(-1))
        opt_lozo.step(closure)
    if device.type == "cuda":
        torch.cuda.synchronize()
        vram_lozo = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    else:
        vram_lozo = 0.0
    t_lozo = time.perf_counter() - t0
    val_lozo, ppl_lozo = _eval_lm(model_lozo, val_data, 16, 64, device)
    print(
        f"  Bi-LOZO (0-autograd, {steps_lozo} steps): "
        f"Val Loss = {val_lozo:.3f} | PPL = {ppl_lozo:6.1f} | "
        f"Time = {t_lozo:5.2f}s | Peak VRAM = {vram_lozo:5.1f} MB"
    )

    # --- B: Backprop (AdamW) on the exact same 1-bit packed BinaryLoRA ---
    model_bp = bnn.BinaryRetNetLM(cfg).to(device)
    model_bp.load_state_dict(init_state)
    bnn.apply_binary_lora(model_bp, rank=8, mode="w1a8")
    for p in model_bp.parameters():
        p.requires_grad_(False)
    trainable_bp = []
    for n, p in model_bp.named_parameters():
        if "lora_" in n or "lm_head" in n or "norm" in n:
            p.requires_grad_(True)
            trainable_bp.append(p)

    opt_bp = torch.optim.AdamW(trainable_bp, lr=3e-3, weight_decay=0.01)

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    rng_bp = np.random.default_rng(7)
    steps_bp = 200
    t0 = time.perf_counter()
    for _ in range(steps_bp):
        xb, yb = _sample_batch(train_data, 16, 64, device, rng_bp)
        opt_bp.zero_grad()
        logits, _, _ = model_bp(xb)
        loss = F.cross_entropy(logits.reshape(-1, vocab_size), yb.reshape(-1))
        loss.backward()
        opt_bp.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
        vram_bp = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    else:
        vram_bp = 0.0
    t_bp = time.perf_counter() - t0
    val_bp, ppl_bp = _eval_lm(model_bp, val_data, 16, 64, device)
    print(
        f"  Backprop (AdamW, {steps_bp} steps):     "
        f"Val Loss = {val_bp:.3f} | PPL = {ppl_bp:6.1f} | "
        f"Time = {t_bp:5.2f}s | Peak VRAM = {vram_bp:5.1f} MB"
    )


def run_vram_scaling_benchmark(device: torch.device):
    if device.type != "cuda":
        return

    print("\n" + "=" * 72)
    print("Experiment 3: Peak GPU VRAM Scaling — Bi-LOZO (0-autograd) vs Backprop")
    print("  Model: BinaryRetNetLM (d=512, L=8, ~25M params, 1-bit W1A8 BinaryLoRA)")
    print("=" * 72)

    cfg = bnn.BinaryRetNetConfig(
        vocab_size=4096,
        d_model=512,
        n_layers=8,
        n_heads=8,
        value_factor=2,
        ffn_mult=2,
        dropout=0.0,
    )

    for seq_len in [64, 128, 256, 512]:
        # Bi-LOZO VRAM
        torch.cuda.empty_cache()
        model = bnn.BinaryRetNetLM(cfg).to(device)
        bnn.apply_binary_lora(model, rank=8, mode="w1a8")
        trainable = [p for n, p in model.named_parameters() if "lora_" in n or "norm" in n]
        opt_lozo = boptim.BiLOZO(trainable, lr=1e-3, eps=1e-3, rank=4, seed=0)

        xb = torch.randint(0, 4096, (4, seq_len), device=device)
        yb = torch.randint(0, 4096, (4, seq_len), device=device)

        torch.cuda.reset_peak_memory_stats(device)
        def closure():
            logits, _, _ = model(xb)
            return F.cross_entropy(logits.reshape(-1, 4096), yb.reshape(-1))
        opt_lozo.step(closure)
        torch.cuda.synchronize()
        vram_lozo = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        del opt_lozo, model
        torch.cuda.empty_cache()

        # Backprop VRAM
        model = bnn.BinaryRetNetLM(cfg).to(device)
        bnn.apply_binary_lora(model, rank=8, mode="w1a8")
        trainable = [p for n, p in model.named_parameters() if "lora_" in n or "norm" in n]
        opt_bp = torch.optim.AdamW(trainable, lr=1e-3)

        torch.cuda.reset_peak_memory_stats(device)
        try:
            opt_bp.zero_grad()
            logits, _, _ = model(xb)
            loss = F.cross_entropy(logits.reshape(-1, 4096), yb.reshape(-1))
            loss.backward()
            opt_bp.step()
            torch.cuda.synchronize()
            vram_bp = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
            bp_str = f"{vram_bp:6.1f} MB ({vram_bp / vram_lozo:.2f}x)"
        except torch.cuda.OutOfMemoryError:
            bp_str = "OOM!"
        del opt_bp, model
        torch.cuda.empty_cache()

        print(f"  seq_len={seq_len:3d} (B=4): Bi-LOZO = {vram_lozo:6.1f} MB | Backprop = {bp_str}")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on device: {device}")
    run_mnist_benchmark(device)
    run_tinystories_benchmark(device)
    run_vram_scaling_benchmark(device)


if __name__ == "__main__":
    main()
