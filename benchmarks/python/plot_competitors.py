"""Generate crisp, publication-quality charts from competitor_results.json for README."""

import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "axes.facecolor": "#FFFFFF",
    "figure.facecolor": "#FFFFFF",
})

PALETTE = {
    "w1a1": "#0EA5E9",    # Sky blue
    "w1a8": "#2563EB",    # Royal blue
    "w158": "#10B981",    # Emerald
    "w1x2": "#8B5CF6",    # Violet
    "fp16": "#F59E0B",    # Amber
    "int8": "#F59E0B",    # Amber
    "bnn":  "#14B8A6",    # Teal
    "base": "#64748B",    # Slate
}


def short_label(name: str) -> str:
    return (
        name.replace("Llama-8B Decode ", "Llama-8B\nDecode ")
        .replace("Llama-8B FFN Decode ", "Llama-8B FFN\nDecode ")
        .replace("SmolLM2 Decode ", "SmolLM2\nDecode ")
        .replace("Prefill / Batch ", "Prefill\n")
        .replace("->", "→")
    )


def plot_llm_linear(rows, device_label: str, comp_label: str, comp_key: str, out_path: str):
    # Focus on the 4 main workloads that highlight decode + prefill clearly
    sel = [r for r in rows if "SmolLM2 Decode (576" not in r["workload"]]
    labels = [short_label(r["workload"]) for r in sel]

    s_comp = [r["fp32_ms"] / r[comp_key] for r in sel]
    s_w1a1 = [r["fp32_ms"] / r["w1a1_ms"] for r in sel]
    s_w1a8 = [r["fp32_ms"] / r["w1a8_ms"] for r in sel]
    s_w158 = [r["fp32_ms"] / r["w158a8_ms"] for r in sel]
    s_w1x2 = [r["fp32_ms"] / r["w1x2a8_ms"] for r in sel]

    x = np.arange(len(labels))
    w = 0.16

    fig, ax = plt.subplots(figsize=(11.0, 5.0))
    series = [
        (comp_label, s_comp, PALETTE["int8"], -2 * w),
        ("BiTorch W1A1 (1-bit)", s_w1a1, PALETTE["w1a1"], -w),
        ("BiTorch W1A8 (BitNet 1-bit)", s_w1a8, PALETTE["w1a8"], 0.0),
        ("BiTorch W1.58A8 (Ternary)", s_w158, PALETTE["w158"], w),
        ("BiTorch W1x2A8 (Dual-Basis)", s_w1x2, PALETTE["w1x2"], 2 * w),
    ]

    for idx_s, (lbl, vals, col, off) in enumerate(series):
        bars = ax.bar(x + off, vals, w, label=lbl, color=col, edgecolor="white", linewidth=0.5)
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}×",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3 if idx_s % 2 == 0 else 9),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=6.9,
                fontweight="bold",
                color="#1E293B",
            )

    ax.axhline(1.0, color=PALETTE["base"], linestyle="--", linewidth=1.1, label="PyTorch FP32 Baseline (1.0×)")
    ax.set_ylabel("Speedup vs. PyTorch FP32 (higher is better)", fontsize=10.5, fontweight="bold", color="#1E293B")
    ax.set_title(f"BiTorch vs. Competitors — LLM Linear Inference ({device_label})", fontsize=13, fontweight="bold", color="#0F172A", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9, color="#1E293B")
    ax.set_ylim(0, max(max(s_w1a1), max(s_w1a8)) * 1.18)
    ax.grid(axis="y", alpha=0.25, linestyle="-")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, ncol=3, loc="upper right", fontsize=8.8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_conv2d(cpu_rows, cuda_rows, out_path: str):
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))
    for ax, rows, title in [
        (axes[0], cpu_rows, "CPU (Intel i7-8550U AVX2)"),
        (axes[1], cuda_rows, "NVIDIA CUDA (GeForce 940MX)"),
    ]:
        labels = [
            r["workload"].replace("ResNet18 ", "").replace(" B=4", "").replace("->", "→").replace(" ", "\n", 1)
            for r in rows
        ]
        vs_fp = [r["speedup_vs_fp32"] for r in rows]
        vs_bnn = [r["speedup_vs_pybnn"] for r in rows]
        x = np.arange(len(labels))
        w = 0.34
        b1 = ax.bar(x - w / 2, vs_fp, w, label="vs. PyTorch FP32", color=PALETTE["w1a8"], edgecolor="white")
        b2 = ax.bar(x + w / 2, vs_bnn, w, label="vs. PyTorch STE-BNN", color=PALETTE["w158"], edgecolor="white")
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.annotate(
                    f"{h:.1f}×",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    fontweight="bold",
                    color="#1E293B",
                )
        ax.axhline(1.0, color=PALETTE["base"], linestyle="--", linewidth=1.0)
        ax.set_title(title, fontsize=11.5, fontweight="bold", color="#0F172A")
        ax.set_ylabel("Speedup (higher is better)", fontsize=9.5, fontweight="bold", color="#1E293B")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.8, color="#1E293B")
        ax.set_ylim(0, max(max(vs_fp), max(vs_bnn)) * 1.2)
        ax.grid(axis="y", alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(frameon=False, fontsize=8.8, loc="upper left")

    fig.suptitle("Binary Conv2d (Larq / Bi-Real Net ResNet-18 Stages, Batch=4)", fontsize=13.5, fontweight="bold", color="#0F172A", y=1.01)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_smollm2_e2e(smol_data: dict, out_path: str):
    if not smol_data:
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4))

    variants = list(smol_data.keys())
    short = [v.replace(" (", "\n(") for v in variants]
    cpu_tps = [smol_data[v]["cpu_tok_s"] for v in variants]
    cuda_tps = [smol_data[v]["cuda_tok_s"] for v in variants]

    x = np.arange(len(variants))
    w = 0.35
    b1 = ax1.bar(x - w / 2, cpu_tps, w, label="CPU (i7-8550U AVX2)", color=PALETTE["w1a8"], edgecolor="white")
    b2 = ax1.bar(x + w / 2, cuda_tps, w, label="NVIDIA CUDA (940MX)", color=PALETTE["w158"], edgecolor="white")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.annotate(
                f"{h:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                color="#1E293B",
            )
    ax1.set_title("End-to-End Decode Speed (SmolLM2-135M)", fontsize=11.5, fontweight="bold", color="#0F172A")
    ax1.set_ylabel("Tokens / Second (higher is better)", fontsize=9.5, fontweight="bold", color="#1E293B")
    ax1.set_xticks(x)
    ax1.set_xticklabels(short, fontsize=8.3, color="#1E293B")
    ax1.set_ylim(0, max(max(cpu_tps), max(cuda_tps)) * 1.22)
    ax1.grid(axis="y", alpha=0.25)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=False, fontsize=8.8)

    # Panel 2: Weight quantization relative MSE & Linear Weight Size (SmolLM2-135M)
    mse_labels = ["Naive 1-bit\n(W1A8)", "SVID 1-bit\n(W1A8)", "BitNet b1.58\n(W1.58A8)", "Dual-Basis\n(W1x2A8)"]
    linear_mb = [smol_data[v]["packed_linear_mb"] for v in variants]
    fp16_linear_mb = 212.0  # ~106M linear params * 2 bytes
    comp_ratio = [fp16_linear_mb / mb for mb in linear_mb]
    colors = [PALETTE["w1a1"], PALETTE["w1a8"], PALETTE["w158"], PALETTE["w1x2"]]
    bars2 = ax2.bar(np.arange(len(mse_labels)), linear_mb, 0.52, color=colors, edgecolor="white")
    for bar, ratio in zip(bars2, comp_ratio):
        h = bar.get_height()
        ax2.annotate(
            f"{h:.1f} MB\n({ratio:.1f}× vs FP16)",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color="#1E293B",
        )
    ax2.set_title("Packed Linear Weight Footprint (vs. 212 MB FP16)", fontsize=11.5, fontweight="bold", color="#0F172A")
    ax2.set_ylabel("Linear Weights Size in MB (lower is better)", fontsize=9.5, fontweight="bold", color="#1E293B")
    ax2.set_xticks(np.arange(len(mse_labels)))
    ax2.set_xticklabels(mse_labels, fontsize=8.5, color="#1E293B")
    ax2.set_ylim(0, max(linear_mb) * 1.32)
    ax2.grid(axis="y", alpha=0.25)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle("SmolLM2-135M-Instruct — Native Packed Inference & Compression", fontsize=13.5, fontweight="bold", color="#0F172A", y=1.01)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    base_dir = os.path.dirname(__file__)
    json_path = os.path.join(base_dir, "competitor_results.json")
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    charts_dir = os.path.join(base_dir, "charts")
    os.makedirs(charts_dir, exist_ok=True)

    if "cpu_linear" in data:
        plot_llm_linear(
            data["cpu_linear"],
            "CPU — Intel Core i7-8550U AVX2",
            "PyTorch INT8 (FBGEMM)",
            "int8_ms",
            os.path.join(charts_dir, "competitor_cpu_llm.png"),
        )
    if "cuda_linear" in data:
        plot_llm_linear(
            data["cuda_linear"],
            "NVIDIA CUDA — GeForce 940MX",
            "PyTorch FP16 (cuBLAS)",
            "fp16_ms",
            os.path.join(charts_dir, "competitor_cuda_llm.png"),
        )
    if "cpu_conv2d" in data and "cuda_conv2d" in data:
        plot_conv2d(
            data["cpu_conv2d"],
            data["cuda_conv2d"],
            os.path.join(charts_dir, "competitor_conv2d.png"),
        )
    if "smollm2_135m_conversion" in data:
        plot_smollm2_e2e(
            data["smollm2_135m_conversion"],
            os.path.join(charts_dir, "smollm2_e2e.png"),
        )
    plot_architecture(os.path.join(charts_dir, "bitorch_architecture.png"))


def plot_architecture(out_path: str):
    """Render a clean architectural overview banner of the BiTorch stack."""
    from matplotlib.patches import FancyBboxPatch

    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 52)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    def box(x, y, w, h, title, subtitle, bg, edge, title_color="#0F172A", sub_color="#334155", title_y=0.66, sub_y=0.28):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.6,rounding_size=1.4",
            facecolor=bg, edgecolor=edge, linewidth=1.6,
        )
        ax.add_patch(p)
        ax.text(x + w / 2, y + h * title_y, title, ha="center", va="center",
                fontsize=10.2, fontweight="bold", color=title_color)
        ax.text(x + w / 2, y + h * sub_y, subtitle, ha="center", va="center",
                fontsize=8.0, color=sub_color, linespacing=1.35)

    # Header
    ax.text(50, 49.5, "BiTorch v1.1 Architecture — Universal 1-Bit & 1.58-Bit Deep Learning Stack",
            ha="center", va="center", fontsize=14, fontweight="bold", color="#0F172A")

    # Layer 1: High-Level Frontends
    ax.text(2, 44.3, "FRONTENDS & APIs", fontsize=8.5, fontweight="bold", color="#64748B")
    box(2, 35.0, 22, 7.6, "PyTorch nn & functional", "Drop-in BinaryLinear / Conv2d\nRetNet 2.0 • Transformers • LoRA", "#EFF6FF", "#3B82F6")
    box(26.5, 35.0, 22, 7.6, "HF 1-Bit Toolkit & CLI", "convert • distill • generate • serve\nLlama / SmolLM / Qwen2-3 / Mistral", "#ECFDF5", "#10B981")
    box(51, 35.0, 22, 7.6, "Trainers & Optimizers", "BayesBiNN 2.0 • Bop • LOMO-Bop\nZero-Autograd BiLOZO & BiPEPITA", "#F5F3FF", "#8B5CF6")
    box(75.5, 35.0, 22.5, 7.6, "Native C++ (LibTorch)", "Shared libbitorch_core backend\nC++20 autograd • .bitorch format", "#FFFBEB", "#F59E0B")

    # Layer 2: Precision Modes & Quantizers
    ax.text(2, 30.2, "PRECISION MODES & SOTA CONVERSION", fontsize=8.5, fontweight="bold", color="#64748B")
    box(2, 20.6, 17.5, 7.8, "W1A1 (1-bit)", "XNOR-POPCNT\n32× smaller", "#E0F2FE", "#0284C7")
    box(21.5, 20.6, 17.5, 7.8, "W1A8 + SVID", "BitNet 1-bit × INT8\nRow-Col SVID PTQ", "#DBEAFE", "#2563EB")
    box(41, 20.6, 18.5, 7.8, "W1.58A8 (Ternary)", "BitNet b1.58 {-1,0,+1}\n2× lower weight MSE", "#D1FAE5", "#059669")
    box(61.5, 20.6, 18.5, 7.8, "W1x2A8 (Dual-Basis)", "BiLLM / ARB-LLM α₁B₁+α₂B₂\n3.1× lower weight MSE", "#EDE9FE", "#7C3AED")
    box(82, 20.6, 16, 7.8, "W1A32 & W8 Head", "FP32 Activations\nINT8 Vocab Head", "#FEF3C7", "#D97706")

    # Layer 3: Hardware Kernel Backends
    ax.text(2, 16.0, "HARDWARE KERNEL BACKENDS", fontsize=8.5, fontweight="bold", color="#64748B")
    box(2, 2.0, 30.5, 12.2, "NVIDIA CUDA (Maxwell → Hopper)",
        "• sm_80–89 1-bit Tensor Core BMMA\n  (mma.sync.m16n8k256 xor/and.popc)\n• Warp-cooperative GEMV (M≤8)\n• Coalesced shared-mem tiled __popc",
        "#F0FDF4", "#16A34A", "#14532D", "#166534", title_y=0.80, sub_y=0.35)
    box(34.7, 2.0, 30.5, 12.2, "x86_64 CPUs (AVX-512 / AVX2)",
        "• AVX-512 VPOPCNTDQ (512 MACs/inst)\n• AVX2 vpshufb LUT (128 MACs/pair)\n• Fused dual-plane Ternary & W1x2 LUT\n• OpenMP cache-blocked scheduling",
        "#EFF6FF", "#1D4ED8", "#1E3A8A", "#1E40AF", title_y=0.80, sub_y=0.35)
    box(67.4, 2.0, 30.6, 12.2, "ARM64 NEON & Other Devices",
        "• ARM64 vqtbl1q_u8 16-row LUT\n• ARM64 vcntq_u8 vector popcount\n  (Apple Silicon, Graviton, RPi)\n• Transparent MPS / XPU fallbacks",
        "#FAF5FF", "#7E22CE", "#581C87", "#6B21A8", title_y=0.80, sub_y=0.35)

    # Connecting arrows positioned cleanly clear of section titles
    arrow_kw = dict(arrowstyle="-|>", color="#94A3B8", lw=1.5, mutation_scale=12)
    for cx in (37.5, 62.0, 86.7):
        ax.annotate("", xy=(cx, 29.2), xytext=(cx, 34.2), arrowprops=arrow_kw)
    for cx in (50.0, 82.7):
        ax.annotate("", xy=(cx, 15.0), xytext=(cx, 19.8), arrowprops=arrow_kw)

    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
