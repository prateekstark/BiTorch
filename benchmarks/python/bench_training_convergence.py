"""
Real End-to-End Training Convergence & Speedup Verification:
Trains identical 4-layer Binary MLPs on a 10-class nonlinear classification dataset
comparing:
  1. PyTorch FP32 MLP
  2. PyTorch Naive BNN MLP (STE + XNOR-Net alpha in FP32)
  3. BiTorch BinaryMLP (AVX2/POPCNT XNOR-POPCNT GEMM + fused STE)
Verifies both wall-clock training speedup AND comparable convergence accuracy!
"""

import time
import torch
import torch.nn as nn
import torch.nn.functional as F

import bitorch
import bitorch.nn as bnn


class PyTorchBNNLinear(nn.Module):
    def __init__(self, in_f, out_f):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_f, in_f))
        self.bias = nn.Parameter(torch.empty(out_f))
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)
        nn.init.zeros_(self.bias)

    def forward(self, x):
        x_bin = x + (torch.where(x >= 0.0, 1.0, -1.0) - x).detach()
        w_bin = self.weight + (torch.where(self.weight >= 0.0, 1.0, -1.0) - self.weight).detach()
        alpha = self.weight.abs().mean(dim=1)
        return F.linear(x_bin, w_bin) * alpha.unsqueeze(0) + self.bias.unsqueeze(0)


def make_dataset(n_samples=2048, n_features=256, n_classes=10, seed=42):
    g = torch.Generator().manual_seed(seed)
    centers = torch.randn(n_classes, n_features, generator=g) * 1.5
    y = torch.randint(0, n_classes, (n_samples,), generator=g)
    X = centers[y] + torch.randn(n_samples, n_features, generator=g) * 1.8
    return X, y


def train_model(model, X_tr, y_tr, X_te, y_te, epochs=12, batch_size=128, lr=3e-3):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss()
    t0 = time.perf_counter()
    for _ in range(epochs):
        model.train()
        for i in range(0, len(X_tr), batch_size):
            xb, yb = X_tr[i:i + batch_size], y_tr[i:i + batch_size]
            opt.zero_grad(set_to_none=True)
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
    train_sec = time.perf_counter() - t0

    if isinstance(model, nn.Module):
        bitorch.freeze_model(model)
    model.eval()
    t1 = time.perf_counter()
    with torch.no_grad():
        preds = model(X_te).argmax(dim=1)
        acc = (preds == y_te).float().mean().item() * 100.0
    inf_ms = (time.perf_counter() - t1) * 1000.0
    return train_sec, inf_ms, acc


def main():
    X, y = make_dataset(2560, 256, 10, seed=123)
    X_tr, y_tr = X[:2048], y[:2048]
    X_te, y_te = X[2048:], y[2048:]

    torch.manual_seed(0)
    m_fp32 = nn.Sequential(
        nn.Linear(256, 1024), nn.BatchNorm1d(1024), nn.PReLU(1024),
        nn.Linear(1024, 1024), nn.BatchNorm1d(1024), nn.PReLU(1024),
        nn.Linear(1024, 1024), nn.BatchNorm1d(1024), nn.PReLU(1024),
        nn.Linear(1024, 10),
    )

    torch.manual_seed(0)
    m_pt_bnn = nn.Sequential(
        nn.Linear(256, 1024), nn.BatchNorm1d(1024), nn.PReLU(1024),
        PyTorchBNNLinear(1024, 1024), nn.BatchNorm1d(1024), nn.PReLU(1024),
        PyTorchBNNLinear(1024, 1024), nn.BatchNorm1d(1024), nn.PReLU(1024),
        nn.Linear(1024, 10),
    )

    torch.manual_seed(0)
    m_bitorch = nn.Sequential(
        nn.Linear(256, 1024), nn.BatchNorm1d(1024), nn.PReLU(1024),
        bnn.BinaryLinear(1024, 1024), nn.BatchNorm1d(1024), nn.PReLU(1024),
        bnn.BinaryLinear(1024, 1024), nn.BatchNorm1d(1024), nn.PReLU(1024),
        nn.Linear(1024, 10),
    )

    tr_fp32, inf_fp32, acc_fp32 = train_model(m_fp32, X_tr, y_tr, X_te, y_te)
    tr_bnn, inf_bnn, acc_bnn = train_model(m_pt_bnn, X_tr, y_tr, X_te, y_te)
    tr_bt, inf_bt, acc_bt = train_model(m_bitorch, X_tr, y_tr, X_te, y_te)

    print("=== End-to-End 10-Class Training Convergence & Speedup (CPU) ===")
    print(f"{'Model':<22}{'Train Time':>12}{'Eval Time':>12}{'Test Acc':>12}")
    print("-" * 58)
    print(f"{'PyTorch FP32':<22}{tr_fp32:>10.3f}s{inf_fp32:>10.2f}ms{acc_fp32:>11.2f}%")
    print(f"{'PyTorch BNN':<22}{tr_bnn:>10.3f}s{inf_bnn:>10.2f}ms{acc_bnn:>11.2f}%")
    print(f"{'BiTorch (ours)':<22}{tr_bt:>10.3f}s{inf_bt:>10.2f}ms{acc_bt:>11.2f}%")
    print(f"\nBiTorch Training Speedup vs PyTorch BNN:  {tr_bnn / tr_bt:.2f}x")
    print(f"BiTorch Eval Speedup vs PyTorch FP32:     {inf_fp32 / inf_bt:.2f}x")
    print(f"BiTorch Eval Speedup vs PyTorch BNN:      {inf_bnn / inf_bt:.2f}x")


if __name__ == "__main__":
    main()
