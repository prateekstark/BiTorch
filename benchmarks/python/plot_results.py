"""Generate publication-quality comparison charts from benchmark_results.json."""

import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def make_chart(rows, title, out_path):
    names = [r["name"] for r in rows]
    vs_fp32 = [r["speedup_vs_fp32"] for r in rows]
    vs_bnn = [r["speedup_vs_bnn"] for r in rows]

    x = np.arange(len(names))
    w = 0.36

    fig, ax = plt.subplots(figsize=(10, 4.8))
    b1 = ax.bar(x - w / 2, vs_fp32, w, label="Speedup vs PyTorch FP32", color="#2563EB")
    b2 = ax.bar(x + w / 2, vs_bnn, w, label="Speedup vs PyTorch BNN", color="#10B981")

    ax.axhline(1.0, color="#6B7280", linestyle="--", linewidth=1.0, label="PyTorch Baseline (1.0x)")
    ax.set_ylabel("Speedup (higher is better)")
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=18, ha="right", fontsize=9)
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}x",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
            )

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved chart: {out_path}")


def main():
    base_dir = os.path.dirname(__file__)
    json_path = os.path.join(base_dir, "benchmark_results.json")
    with open(json_path) as f:
        data = json.load(f)

    charts_dir = os.path.join(base_dir, "charts")
    os.makedirs(charts_dir, exist_ok=True)

    if "cpu" in data:
        make_chart(
            data["cpu"]["linear_inference"],
            "BiTorch CPU (AVX2+POPCNT) vs PyTorch — Linear Inference",
            os.path.join(charts_dir, "cpu_linear_inference.png"),
        )
        make_chart(
            data["cpu"]["conv2d_inference"],
            "BiTorch CPU (AVX2+POPCNT) vs PyTorch — Conv2d Inference",
            os.path.join(charts_dir, "cpu_conv2d_inference.png"),
        )
        make_chart(
            data["cpu"]["linear_training"] + data["cpu"]["e2e_mlp"],
            "BiTorch CPU vs PyTorch — Training & End-to-End MLP",
            os.path.join(charts_dir, "cpu_training_e2e.png"),
        )

    if "cuda" in data:
        make_chart(
            data["cuda"]["linear_inference"],
            "BiTorch CUDA (__popc Tiled GEMM) vs PyTorch — Linear Inference",
            os.path.join(charts_dir, "cuda_linear_inference.png"),
        )
        make_chart(
            data["cuda"]["conv2d_inference"],
            "BiTorch CUDA vs PyTorch — Conv2d Inference",
            os.path.join(charts_dir, "cuda_conv2d_inference.png"),
        )


if __name__ == "__main__":
    main()
