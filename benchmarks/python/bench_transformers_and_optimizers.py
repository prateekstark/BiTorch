"""
Head-to-Head Benchmark:
  Part A: Binary Transformer Block Speed (CPU & CUDA)
          BiTorch W1A1 (XNOR-POPCNT) vs BiTorch W1A32 (1-bit Packed) vs
          PyTorch FP32 vs BayesBiNN2.0 (FP32-emulated) vs PyTorch STE
  Part B: Training Optimizer & Rule Comparison on a 10-Class Sequence Classification
          Transformer Task:
            1. PyTorch FP32 + AdamW
            2. BiTorch STE (Clipped) + AdamW + Weight Clip
            3. BiTorch STE (ApproxSign / Bi-Real) + AdamW
            4. BiTorch STE (Tanh) + AdamW
            5. BiTorch Bop (Binary Optimizer)
            6. BiTorch BayesBiNN2 (Gumbel-Sigmoid) + BayesBiNN2
            7. BiTorch BayesBiNN2 (LRT + Natural Grad) + BayesBiNN2
            8. BiTorch W1A1 XNOR-POPCNT (ApproxSign) + AdamW
"""

import json
import os
import time
import torch
import torch.nn as nn

import bitorch
import bitorch.nn as bnn
import bitorch.optim as boptim


def sync(device: str):
    if device == "cuda":
        torch.cuda.synchronize()


def bench_ms(fn, device: str, warmup: int = 5, iters: int = 20) -> float:
    for _ in range(warmup):
        fn()
    sync(device)
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    sync(device)
    return (time.perf_counter() - t0) * 1000.0 / iters


def benchmark_transformer_speed(device: str):
    is_cuda = device == "cuda"
    dev_label = "CUDA GPU" if is_cuda else "CPU (AVX2+POPCNT+OpenMP)"
    warmup = 8 if is_cuda else 4
    iters = 20 if is_cuda else 12

    print(f"\n{'='*96}")
    print(f" PART A: Transformer Block INFERENCE Speed (d_model=512, nhead=8, d_ff=2048) — {dev_label}")
    print(f"{'='*96}")
    print(f"{'Workload':<24}{'FP32':>10}{'PyTorch STE':>13}{'BiTorch W1A32':>15}{'BiTorch W1A1':>14}{'W1A1/FP32':>11}{'W1A32/FP32':>11}")
    print("-" * 96)

    rows = []
    for label, B, S in [
        ("Decode (B=1, S=1)", 1, 1),
        ("Short  (B=4, S=32)", 4, 32),
        ("Medium (B=8, S=64)", 8, 64),
    ]:
        x = torch.randn(B, S, 512, device=device)

        m_fp32 = bnn.BinaryTransformerBlock(512, 8, 2048, layer_type="fp32").to(device).eval()
        m_pt_ste = bnn.BinaryTransformerBlock(
            512, 8, 2048, layer_type="ste", binary_activations=False, ste="clipped"
        ).to(device).eval()
        m_w1a32 = bnn.BinaryTransformerBlock(
            512, 8, 2048, layer_type="bayes", binary_activations=False
        ).to(device)
        bitorch.freeze_model(m_w1a32)

        m_w1a1 = bnn.BinaryTransformerBlock(
            512, 8, 2048, layer_type="bitorch", binary_activations=True
        ).to(device)
        bitorch.freeze_model(m_w1a1)

        with torch.no_grad():
            t_fp32 = bench_ms(lambda: m_fp32(x), device, warmup, iters)
            # Unfrozen PyTorch-style STE (FP32 matmul + sign overhead, simulating bayesbinn2/ste.py)
            m_pt_ste.train()  # forces FP32 sign+matmul path without packed kernel
            t_pt_ste = bench_ms(lambda: m_pt_ste(x), device, warmup, iters)
            t_w1a32 = bench_ms(lambda: m_w1a32(x), device, warmup, iters)
            t_w1a1 = bench_ms(lambda: m_w1a1(x), device, warmup, iters)

        print(
            f"{label:<24}"
            f"{t_fp32:>8.3f}ms"
            f"{t_pt_ste:>11.3f}ms"
            f"{t_w1a32:>13.3f}ms"
            f"{t_w1a1:>12.3f}ms"
            f"{t_fp32 / t_w1a1:>10.2f}x"
            f"{t_fp32 / t_w1a32:>10.2f}x"
        )
        rows.append({
            "name": label,
            "fp32_ms": t_fp32,
            "pt_ste_ms": t_pt_ste,
            "w1a32_ms": t_w1a32,
            "w1a1_ms": t_w1a1,
            "w1a1_vs_fp32": t_fp32 / t_w1a1,
            "w1a32_vs_fp32": t_fp32 / t_w1a32,
        })
    return rows


def make_sequence_dataset(n_samples=1200, seq_len=16, in_dim=32, n_classes=10, seed=42):
    """Non-trivial sequence classification task: class depends on multi-token pattern & order."""
    g = torch.Generator().manual_seed(seed)
    prototypes = torch.randn(n_classes, seq_len, in_dim, generator=g) * 0.9
    y = torch.randint(0, n_classes, (n_samples,), generator=g)
    X = prototypes[y] + torch.randn(n_samples, seq_len, in_dim, generator=g) * 1.6
    return X, y


def benchmark_optimizers_and_ste():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    X, y = make_sequence_dataset(1280, seq_len=16, in_dim=32, n_classes=10, seed=42)
    X_tr, y_tr = X[:1024].to(device), y[:1024].to(device)
    X_te, y_te = X[1024:].to(device), y[1024:].to(device)

    configs = [
        ("PyTorch FP32 + AdamW",         "fp32",    False, "clipped",     False, "adamw"),
        ("STE (Clipped) + AdamW",        "ste",     False, "clipped",     False, "adamw_clip"),
        ("STE (ApproxSign) + AdamW",     "ste",     False, "approx_sign", False, "adamw"),
        ("STE (Tanh) + AdamW",           "ste",     False, "tanh",        False, "adamw"),
        ("Bop (Binary Optimizer)",       "ste",     False, "approx_sign", False, "bop"),
        ("BayesBiNN2 (Gumbel-Sigmoid)",  "bayes",   False, "approx_sign", False, "bayesbinn2"),
        ("BayesBiNN2 (LRT + NatGrad)",   "bayes",   False, "approx_sign", True,  "bayesbinn2_nat"),
        ("BiTorch W1A1 + AdamW",         "bitorch", True,  "approx_sign", False, "adamw"),
    ]

    epochs = 25
    batch_size = 128
    crit = nn.CrossEntropyLoss()

    print(f"\n{'='*104}")
    print(f" PART B: Transformer Training Method & Optimizer Comparison (2-Layer Transformer, d=128, {device.upper()})")
    print(f"{'='*104}")
    print(f"{'Method / Optimizer':<30}{'Train(s)':>10}{'Eval(ms)':>10}{'Test Acc':>10}{'Weight MB':>11}{'Compress':>10}{'Notes':>23}")
    print("-" * 104)

    results = []
    for name, ltype, bin_act, ste, lrt, opt_kind in configs:
        torch.manual_seed(0)
        model = bnn.BinaryTransformerEncoder(
            in_dim=32, d_model=128, nhead=4, num_layers=2, num_classes=10,
            d_ff=256, layer_type=ltype, binary_activations=bin_act,
            ste=ste, tau=4.0, lam_init=3.0, lrt=lrt,
        ).to(device)

        if opt_kind == "adamw" or opt_kind == "adamw_clip":
            opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
            opt_aux = None
        elif opt_kind == "bop":
            bin_p = [p for p in model.parameters() if getattr(p, "_ste", False)]
            real_p = [p for p in model.parameters() if not getattr(p, "_ste", False)]
            opt = boptim.Bop(bin_p, gamma=5e-2, threshold=1e-5)
            opt_aux = torch.optim.AdamW(real_p, lr=3e-3)
        elif opt_kind == "bayesbinn2":
            opt = boptim.BayesBiNN2.from_model(
                model, lr=3e-3, lr_binary=3e-2, prior=1e-4, lam_max=6.0, natural=False
            )
            opt_aux = None
        else:  # bayesbinn2_nat
            opt = boptim.BayesBiNN2.from_model(
                model, lr=3e-3, lr_binary=2e-2, prior=1e-4, lam_max=6.0, natural=True
            )
            opt_aux = None

        sync(device)
        t0 = time.perf_counter()
        for ep in range(epochs):
            model.train()
            if ltype == "bayes" and not lrt:
                # Anneal tau smoothly from 4.0 -> 0.5
                tau = max(0.5, 4.0 * (0.85 ** ep))
                bnn.set_tau(model, tau)
            for i in range(0, len(X_tr), batch_size):
                xb, yb = X_tr[i:i + batch_size], y_tr[i:i + batch_size]
                opt.zero_grad()
                if opt_aux is not None:
                    opt_aux.zero_grad()
                loss = crit(model(xb), yb)
                loss.backward()
                opt.step()
                if opt_aux is not None:
                    opt_aux.step()
                if opt_kind == "adamw_clip":
                    boptim.clip_ste_weights(model, 1.0)
        sync(device)
        train_sec = time.perf_counter() - t0

        notes = ""
        if isinstance(opt, boptim.BayesBiNN2):
            ps = opt.posterior_stats()
            notes = f"|lam|={ps['lam_abs']:.2f} H={ps['entropy']:.3f}"

        bitorch.freeze_model(model)
        mem = bitorch.model_memory_stats(model)

        with torch.no_grad():
            eval_ms = bench_ms(lambda: model(X_te), device, warmup=5, iters=20)
            preds = model(X_te).argmax(dim=1)
            acc = (preds == y_te).float().mean().item() * 100.0

        print(
            f"{name:<30}"
            f"{train_sec:>9.3f}s"
            f"{eval_ms:>8.3f}ms"
            f"{acc:>9.2f}%"
            f"{mem['packed_mb']:>9.3f}MB"
            f"{mem['compression_ratio']:>9.2f}x"
            f"{notes:>23}"
        )
        results.append({
            "method": name,
            "train_sec": train_sec,
            "eval_ms": eval_ms,
            "test_acc": acc,
            "packed_mb": mem["packed_mb"],
            "compression": mem["compression_ratio"],
            "notes": notes,
        })
    return results


def main():
    print(f"=== BiTorch v{bitorch.__version__} — Transformers, BayesBiNN2 & STE Comparison ===")
    out = {}
    out["transformer_cpu"] = benchmark_transformer_speed("cpu")
    if torch.cuda.is_available():
        out["transformer_cuda"] = benchmark_transformer_speed("cuda")
    out["optimizer_comparison"] = benchmark_optimizers_and_ste()

    path = os.path.join(os.path.dirname(__file__), "transformer_bayes_results.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved results to {path}")


if __name__ == "__main__":
    main()
