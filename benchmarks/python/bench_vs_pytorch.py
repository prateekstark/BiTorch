"""
Head-to-head Python Benchmark: BiTorch vs PyTorch (FP32 & Naive PyTorch BNN)
Covers:
  1. BinaryLinear Inference & Training (CPU & CUDA)
  2. BinaryConv2d Inference & Training (CPU & CUDA)
  3. End-to-End 4-Layer BinaryMLP Inference & Training (CPU & CUDA)
  4. End-to-End BinaryResNet Inference & Memory Footprint (32x compression)
Saves structured JSON results for plotting & reporting.
"""

import json
import os
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

import bitorch
import bitorch.nn as bnn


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


class PyTorchBNNLinear(nn.Module):
    """Standard PyTorch BNN implementation (STE sign + XNOR-Net alpha in FP32)."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features) * 0.1)
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_bin = x + (torch.where(x >= 0.0, 1.0, -1.0) - x).detach()
        w_bin = self.weight + (torch.where(self.weight >= 0.0, 1.0, -1.0) - self.weight).detach()
        alpha = self.weight.abs().mean(dim=1)
        out = F.linear(x_bin, w_bin) * alpha.unsqueeze(0)
        if self.bias is not None:
            out = out + self.bias.unsqueeze(0)
        return out


class PyTorchBNNConv2d(nn.Module):
    """Standard PyTorch BNN Conv2d implementation (STE sign + XNOR-Net alpha in FP32)."""

    def __init__(self, cin: int, cout: int, k: int, stride: int = 1, padding: int = 0):
        super().__init__()
        self.stride = stride
        self.padding = padding
        self.weight = nn.Parameter(torch.randn(cout, cin, k, k) * 0.1)
        self.bias = nn.Parameter(torch.zeros(cout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_bin = x + (torch.where(x >= 0.0, 1.0, -1.0) - x).detach()
        w_bin = self.weight + (torch.where(self.weight >= 0.0, 1.0, -1.0) - self.weight).detach()
        alpha = self.weight.abs().mean(dim=(1, 2, 3))
        return F.conv2d(x_bin, w_bin, None, self.stride, self.padding) * alpha.view(1, -1, 1, 1) + self.bias.view(1, -1, 1, 1)


def print_table(title: str, rows):
    print(f"\n{'='*90}")
    print(f" {title}")
    print(f"{'='*90}")
    print(f"{'Benchmark':<28}{'PyTorch FP32':>13}{'PyTorch BNN':>13}{'BiTorch':>12}{'vs FP32':>12}{'vs BNN':>12}")
    print("-" * 90)
    for r in rows:
        print(
            f"{r['name']:<28}"
            f"{r['fp32_ms']:>11.3f}ms"
            f"{r['pt_bnn_ms']:>11.3f}ms"
            f"{r['bitorch_ms']:>10.3f}ms"
            f"{r['speedup_vs_fp32']:>11.2f}x"
            f"{r['speedup_vs_bnn']:>11.2f}x"
        )


def run_device_benchmarks(device: str):
    is_cuda = device == "cuda"
    warmup = 10 if is_cuda else 5
    iters = 30 if is_cuda else 20
    dev_label = "CUDA GPU" if is_cuda else "CPU (AVX2+POPCNT+OpenMP)"
    results = {}

    # 1. Linear Inference
    lin_inf_rows = []
    for M, K, N in [(1, 1024, 1024), (32, 1024, 1024), (64, 2048, 2048), (128, 2048, 2048), (128, 4096, 4096)]:
        x = torch.randn(M, K, device=device)
        m_fp32 = nn.Linear(K, N).to(device).eval()
        m_bnn = PyTorchBNNLinear(K, N).to(device).eval()
        m_bt = bnn.BinaryLinear(K, N).to(device).eval().freeze()

        with torch.no_grad():
            t_fp32 = bench_ms(lambda: m_fp32(x), device, warmup, iters)
            t_bnn = bench_ms(lambda: m_bnn(x), device, warmup, iters)
            t_bt = bench_ms(lambda: m_bt(x), device, warmup, iters)

        lin_inf_rows.append({
            "name": f"Linear({M}x{K}->{N})",
            "fp32_ms": t_fp32,
            "pt_bnn_ms": t_bnn,
            "bitorch_ms": t_bt,
            "speedup_vs_fp32": t_fp32 / t_bt,
            "speedup_vs_bnn": t_bnn / t_bt,
        })
    print_table(f"Python Linear INFERENCE — {dev_label}", lin_inf_rows)
    results["linear_inference"] = lin_inf_rows

    # 2. Linear Training (Forward + Backward)
    lin_tr_rows = []
    for M, K, N in [(64, 1024, 1024), (128, 2048, 2048), (128, 4096, 4096)]:
        x = torch.randn(M, K, device=device)
        m_fp32 = nn.Linear(K, N).to(device)
        m_bnn = PyTorchBNNLinear(K, N).to(device)
        m_bt = bnn.BinaryLinear(K, N).to(device)

        def step(mod):
            mod.zero_grad(set_to_none=True)
            mod(x).sum().backward()

        t_fp32 = bench_ms(lambda: step(m_fp32), device, 3, 10)
        t_bnn = bench_ms(lambda: step(m_bnn), device, 3, 10)
        t_bt = bench_ms(lambda: step(m_bt), device, 3, 10)

        lin_tr_rows.append({
            "name": f"Train({M}x{K}->{N})",
            "fp32_ms": t_fp32,
            "pt_bnn_ms": t_bnn,
            "bitorch_ms": t_bt,
            "speedup_vs_fp32": t_fp32 / t_bt,
            "speedup_vs_bnn": t_bnn / t_bt,
        })
    print_table(f"Python Linear TRAINING (Fwd+Bwd) — {dev_label}", lin_tr_rows)
    results["linear_training"] = lin_tr_rows

    # 3. Conv2d Inference
    conv_inf_rows = []
    conv_cfgs = [
        ("Conv1x1 128->128 32x32", 4, 128, 128, 32, 32, 1, 1, 0),
        ("Conv3x3 64->64 32x32",   4, 64,  64,  32, 32, 3, 1, 1),
        ("Conv3x3 128->128 16x16", 4, 128, 128, 16, 16, 3, 1, 1),
        ("Conv3x3 256->256 16x16", 4, 256, 256, 16, 16, 3, 1, 1),
        ("Conv3x3 512->512 8x8",   4, 512, 512, 8,  8,  3, 1, 1),
    ]
    for label, B, Cin, Cout, H, W, k, s, p in conv_cfgs:
        x = torch.randn(B, Cin, H, W, device=device)
        m_fp32 = nn.Conv2d(Cin, Cout, k, stride=s, padding=p).to(device).eval()
        m_bnn = PyTorchBNNConv2d(Cin, Cout, k, stride=s, padding=p).to(device).eval()
        m_bt = bnn.BinaryConv2d(Cin, Cout, k, stride=s, padding=p).to(device).eval().freeze()

        with torch.no_grad():
            t_fp32 = bench_ms(lambda: m_fp32(x), device, 3, 10)
            t_bnn = bench_ms(lambda: m_bnn(x), device, 3, 10)
            t_bt = bench_ms(lambda: m_bt(x), device, 3, 10)

        conv_inf_rows.append({
            "name": label,
            "fp32_ms": t_fp32,
            "pt_bnn_ms": t_bnn,
            "bitorch_ms": t_bt,
            "speedup_vs_fp32": t_fp32 / t_bt,
            "speedup_vs_bnn": t_bnn / t_bt,
        })
    print_table(f"Python Conv2d INFERENCE — {dev_label}", conv_inf_rows)
    results["conv2d_inference"] = conv_inf_rows

    # 4. End-to-End 4-layer MLP (2048 hidden) Inference & Training
    mlp_rows = []
    x_mlp = torch.randn(64, 1024, device=device)
    y_mlp = torch.randint(0, 10, (64,), device=device)

    fp32_mlp = nn.Sequential(
        nn.Linear(1024, 2048), nn.BatchNorm1d(2048), nn.ReLU(),
        nn.Linear(2048, 2048), nn.BatchNorm1d(2048), nn.ReLU(),
        nn.Linear(2048, 2048), nn.BatchNorm1d(2048), nn.ReLU(),
        nn.Linear(2048, 10),
    ).to(device)

    pt_bnn_mlp = nn.Sequential(
        nn.Linear(1024, 2048), nn.BatchNorm1d(2048), nn.ReLU(),
        PyTorchBNNLinear(2048, 2048), nn.BatchNorm1d(2048), nn.ReLU(),
        PyTorchBNNLinear(2048, 2048), nn.BatchNorm1d(2048), nn.ReLU(),
        nn.Linear(2048, 10),
    ).to(device)

    bt_mlp = nn.Sequential(
        nn.Linear(1024, 2048), nn.BatchNorm1d(2048), nn.ReLU(),
        bnn.BinaryLinear(2048, 2048), nn.BatchNorm1d(2048), nn.ReLU(),
        bnn.BinaryLinear(2048, 2048), nn.BatchNorm1d(2048), nn.ReLU(),
        nn.Linear(2048, 10),
    ).to(device)

    # Inference
    fp32_mlp.eval(); pt_bnn_mlp.eval(); bitorch.freeze_model(bt_mlp)
    with torch.no_grad():
        t_fp32 = bench_ms(lambda: fp32_mlp(x_mlp), device, 5, 15)
        t_bnn = bench_ms(lambda: pt_bnn_mlp(x_mlp), device, 5, 15)
        t_bt = bench_ms(lambda: bt_mlp(x_mlp), device, 5, 15)
    mlp_rows.append({
        "name": "MLP-4L Inference (B=64)",
        "fp32_ms": t_fp32, "pt_bnn_ms": t_bnn, "bitorch_ms": t_bt,
        "speedup_vs_fp32": t_fp32 / t_bt, "speedup_vs_bnn": t_bnn / t_bt,
    })

    # Training (Fwd+Bwd+Adam)
    fp32_mlp.train(); pt_bnn_mlp.train(); bt_mlp.train()
    opt_fp32 = torch.optim.Adam(fp32_mlp.parameters(), lr=1e-3)
    opt_bnn = torch.optim.Adam(pt_bnn_mlp.parameters(), lr=1e-3)
    opt_bt = torch.optim.Adam(bt_mlp.parameters(), lr=1e-3)
    crit = nn.CrossEntropyLoss()

    def train_step(m, opt):
        opt.zero_grad(set_to_none=True)
        loss = crit(m(x_mlp), y_mlp)
        loss.backward()
        opt.step()

    t_fp32 = bench_ms(lambda: train_step(fp32_mlp, opt_fp32), device, 3, 10)
    t_bnn = bench_ms(lambda: train_step(pt_bnn_mlp, opt_bnn), device, 3, 10)
    t_bt = bench_ms(lambda: train_step(bt_mlp, opt_bt), device, 3, 10)
    mlp_rows.append({
        "name": "MLP-4L Train Step (B=64)",
        "fp32_ms": t_fp32, "pt_bnn_ms": t_bnn, "bitorch_ms": t_bt,
        "speedup_vs_fp32": t_fp32 / t_bt, "speedup_vs_bnn": t_bnn / t_bt,
    })

    print_table(f"Python End-to-End 4-Layer MLP — {dev_label}", mlp_rows)
    results["e2e_mlp"] = mlp_rows

    return results


def main():
    print(f"=== BiTorch v{bitorch.__version__} vs PyTorch {torch.__version__} Benchmark ===")
    print("Backend Info:", bitorch.backend_info())

    all_results = {"backend": bitorch.backend_info(), "pytorch_version": torch.__version__}
    all_results["cpu"] = run_device_benchmarks("cpu")
    if torch.cuda.is_available():
        all_results["cuda"] = run_device_benchmarks("cuda")

    # Memory Compression Report
    res = bnn.BinaryResNet(in_channels=3, num_classes=10, channels=[64, 128, 256], blocks_per_stage=[2, 2, 2])
    bitorch.freeze_model(res)
    mem_stats = bitorch.model_memory_stats(res)
    pure_bin = bnn.BinaryLinear(4096, 4096).eval().freeze()
    pure_stats = bitorch.model_memory_stats(pure_bin)
    print(f"\n{'='*90}")
    print(" MEMORY COMPRESSION REPORT")
    print(f"{'='*90}")
    print(f"  BinaryLinear(4096, 4096): FP32={pure_stats['fp32_mb']:.2f} MB -> BiTorch={pure_stats['packed_mb']:.2f} MB ({pure_stats['compression_ratio']:.2f}x compression)")
    print(f"  BinaryResNet (CIFAR-10):  FP32={mem_stats['fp32_mb']:.2f} MB -> BiTorch={mem_stats['packed_mb']:.2f} MB ({mem_stats['compression_ratio']:.2f}x compression)")
    all_results["memory"] = {"linear_4096": pure_stats, "binary_resnet": mem_stats}

    out_path = os.path.join(os.path.dirname(__file__), "benchmark_results.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved JSON results to {out_path}")


if __name__ == "__main__":
    main()
