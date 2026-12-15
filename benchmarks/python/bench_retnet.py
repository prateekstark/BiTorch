"""
Head-to-Head Benchmark: BiTorch RetNet 2.0 vs PyTorch FP32 & PyTorch STE RetNet 2.0
Measures:
  1. Single-Block O(1) Recurrent Decode (B=1, T=1) & Parallel Prefill (B=4, T=64) on CPU & CUDA
  2. Full 6-Layer RetNet 2.0 LM Autoregressive generate() (tokens/sec) & Weight Compression
  3. Plain RetNet (memory="none") vs Delta-Rule RetNet 2.0 (memory="delta", short_conv=4)
"""

import time
import torch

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


def benchmark_retnet_block(device: str):
    is_cuda = device == "cuda"
    dev_label = "CUDA GPU" if is_cuda else "CPU (AVX2+POPCNT+OpenMP)"
    warmup = 8 if is_cuda else 4
    iters = 20 if is_cuda else 12

    print(f"\n{'='*98}")
    print(f" RetNet 2.0 Block INFERENCE (d_model=512, n_heads=8, v_factor=2, ffn=2x) — {dev_label}")
    print(f"{'='*98}")
    print(f"{'Workload':<30}{'FP32':>10}{'PyTorch STE':>13}{'BiTorch W1A32':>15}{'BiTorch W1A1':>14}{'W1A1/FP32':>11}{'W1A32/FP32':>11}")
    print("-" * 98)

    for label, mem, sconv, mode, B, T in [
        ("Plain  Recurrent (B=1,T=1)",   "none",  0, "recurrent", 1, 1),
        ("Delta  Recurrent (B=1,T=1)",   "delta", 4, "recurrent", 1, 1),
        ("Plain  Parallel  (B=4,T=64)",  "none",  0, "parallel",  4, 64),
        ("Delta  Parallel  (B=4,T=64)",  "delta", 4, "parallel",  4, 64),
    ]:
        x = torch.randn(B, T, 512, device=device)

        def make_blk(ltype, bin_act):
            cfg = bnn.BinaryRetNetConfig(
                d_model=512, n_heads=8, memory=mem, beta_max=2.0, short_conv=sconv,
                layer_type=ltype, binary_activations=bin_act,
            )
            return bnn.BinaryRetNetBlock(cfg).to(device)

        m_fp32 = make_blk("fp32", False).eval()
        m_pt_ste = make_blk("ste", False).train()  # unfrozen FP32 STE emulation
        m_w1a32 = bitorch.freeze_model(make_blk("bayes", False))
        m_w1a1 = bitorch.freeze_model(make_blk("bitorch", True))

        with torch.no_grad():
            t_fp32 = bench_ms(lambda: m_fp32(x, None, 0, mode, 64, False), device, warmup, iters)
            t_ste = bench_ms(lambda: m_pt_ste(x, None, 0, mode, 64, False), device, warmup, iters)
            t_w1a32 = bench_ms(lambda: m_w1a32(x, None, 0, mode, 64, False), device, warmup, iters)
            t_w1a1 = bench_ms(lambda: m_w1a1(x, None, 0, mode, 64, False), device, warmup, iters)

        print(
            f"{label:<30}"
            f"{t_fp32:>8.3f}ms"
            f"{t_ste:>11.3f}ms"
            f"{t_w1a32:>13.3f}ms"
            f"{t_w1a1:>12.3f}ms"
            f"{t_fp32 / t_w1a1:>10.2f}x"
            f"{t_fp32 / t_w1a32:>10.2f}x"
        )


def benchmark_retnet_lm_generate(device: str):
    dev_label = "CUDA GPU" if device == "cuda" else "CPU (AVX2+POPCNT+OpenMP)"
    print(f"\n{'='*90}")
    print(f" Full 6-Layer RetNet 2.0 LM (d=512, H=8, Delta+Conv4) generate(32 tok) — {dev_label}")
    print(f"{'='*90}")
    print(f"{'Model Variant':<28}{'Gen Time':>12}{'Tok/sec':>12}{'Speedup':>10}{'Weight MB':>12}{'Compress':>12}")
    print("-" * 90)

    prompt = torch.randint(0, 4096, (1, 16), device=device)
    base_ms = None
    for name, ltype, bin_act in [
        ("PyTorch FP32 RetNet 2.0",     "fp32",    False),
        ("BiTorch W1A32 (BayesBiNN2)",  "bayes",   False),
        ("BiTorch W1A1 (XNOR-POPCNT)",  "bitorch", True),
    ]:
        cfg = bnn.BinaryRetNetConfig(
            vocab_size=4096, d_model=512, n_layers=6, n_heads=8,
            memory="delta", beta_max=2.0, short_conv=4,
            layer_type=ltype, binary_activations=bin_act,
        )
        m = bnn.BinaryRetNetLM(cfg).to(device)
        bitorch.freeze_model(m)
        mem = bitorch.model_memory_stats(m)

        with torch.no_grad():
            ms = bench_ms(lambda: m.generate(prompt, max_new_tokens=32, temperature=0.0), device, warmup=2, iters=5)
        if base_ms is None:
            base_ms = ms
        tps = 32.0 / (ms / 1000.0)
        print(
            f"{name:<28}"
            f"{ms:>10.2f}ms"
            f"{tps:>11.1f}"
            f"{base_ms / ms:>9.2f}x"
            f"{mem['packed_mb']:>10.2f}MB"
            f"{mem['compression_ratio']:>11.2f}x"
        )


def main():
    print(f"=== BiTorch v{bitorch.__version__} — RetNet 2.0 Benchmark Suite ===")
    benchmark_retnet_block("cpu")
    benchmark_retnet_lm_generate("cpu")
    if torch.cuda.is_available():
        benchmark_retnet_block("cuda")
        benchmark_retnet_lm_generate("cuda")


if __name__ == "__main__":
    main()
