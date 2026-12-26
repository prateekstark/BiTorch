# BiTorch

[![CI](https://github.com/prateekstark/BiTorch/actions/workflows/ci.yml/badge.svg)](https://github.com/prateekstark/BiTorch/actions/workflows/ci.yml)
[![Release](https://img.shields.io/badge/Release-v1.1.0-0EA5E9.svg)](CHANGELOG.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C.svg)](CMakeLists.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg)](pyproject.toml)

**High-Performance 1-Bit, 1.58-Bit (Ternary), and Dual-Basis Binary Neural Networks for NVIDIA GPUs, x86_64/ARM64 CPUs, C++ (LibTorch), and PyTorch.**

Standard PyTorch BNN implementations simulate 1-bit math in FP32 (`sign(x) @ sign(w).T`), which is slower than regular FP32 and consumes the same memory. BiTorch packs binary and ternary weights into bit-packed words (**16–32× smaller than FP32**) and executes them via custom **NVIDIA CUDA (1-bit Tensor Core BMMA + warp-cooperative GEMV)**, **x86_64 (AVX-512 VPOPCNTDQ / AVX2 `vpshufb` LUT)**, and **ARM64 NEON (`vqtbl1q_u8` / `vcntq_u8`)** kernels behind drop-in PyTorch, LibTorch, and Hugging Face CLI APIs.

- **Up to 42.2× faster** than MKL FP32 (and **42.8× faster** than PyTorch INT8 FBGEMM) on CPU LLM decode; **up to 27.6× faster** than cuBLAS FP32 (**14.5× vs. FP16**) on NVIDIA CUDA.
- **Five bit-packed precision modes**: `W1A1` (1-bit), `W1A8` (BitNet 1-bit × INT8 + **SVID**), **`W1.58A8` (BitNet b1.58 Ternary `{-1, 0, +1}`)**, **`W1x2A8` (BiLLM/ARB-LLM Dual-Basis `α₁B₁ + α₂B₂`)**, and `W1A32`.
- **Portable across hardware**: NVIDIA CUDA (`sm_50` Maxwell → `sm_90+` Hopper, with runtime `sm_80`–`sm_89` 1-bit Tensor Core BMMA dispatch), x86_64 (AVX-512 / AVX2), ARM64 NEON (Apple Silicon, Graviton, Raspberry Pi), and transparent MPS/XPU fallbacks.
- **537M parameters fine-tuned in 146.6 MB VRAM** on a 4 GB GeForce 940MX using 1-bit packed **Binary-LoRA**.
- **Native C++ (LibTorch) and Python (PyTorch)** sharing one `libbitorch_core` backend, with full autograd, **RetNet 2.0**, **Transformers**, **BayesBiNN 2.0**, **LOMO-Bop**, zero-autograd **BiLOZO / BiPEPITA**, and portable **`.bitorch`** checkpoints.

<p align="center">
  <img src="benchmarks/python/charts/bitorch_architecture.png" alt="BiTorch v1.1 Architecture" width="96%" />
</p>

<p align="center">
  <img src="benchmarks/python/charts/competitor_cpu_llm.png" alt="BiTorch vs Competitors CPU LLM Linear Inference" width="49%" />
  <img src="benchmarks/python/charts/competitor_cuda_llm.png" alt="BiTorch vs Competitors NVIDIA CUDA LLM Linear Inference" width="49%" />
</p>

<p align="center">
  <img src="benchmarks/python/charts/competitor_conv2d.png" alt="BiTorch Binary Conv2d CPU and CUDA Speedup" width="49%" />
  <img src="benchmarks/python/charts/smollm2_e2e.png" alt="SmolLM2-135M End-to-End Decode Speed and Compression" width="49%" />
</p>

---

## Precision Modes & Hardware Kernels

Pick the right speed/accuracy tradeoff per layer — all five modes share BiTorch's bit-packed C++/CUDA/SIMD backend:

| Mode | Weights | Activations | CPU Kernels (AVX-512 / AVX2 / ARM64 NEON) | NVIDIA CUDA Kernels (Maxwell → Hopper) | Weight Compression vs. FP32 |
|---|---|---|---|---|---|
| **`W1A1`** | 1-bit `{-1, +1}` | 1-bit | Two-rows-per-`vpshufb` LUT / AVX-512 `vpopcntq` / ARM64 `vcntq_u8` | Warp-cooperative GEMV (`M≤8`), `sm_80–89` 1-bit Tensor Core BMMA (`mma.sync.b1.xor.popc`), 64×64 tiled `__popc` | **~32×** |
| **`W1A8`** | 1-bit `{-1, +1}` (+ optional **SVID**) | INT8 (per-token) | Exact `vpshufb` / ARM64 `vqtbl1q_u8` LUT (128 MACs/pair) | Warp-cooperative bit-plane GEMV (`M≤2`), `sm_80–89` Tensor Core BMMA (`mma.sync.b1.and.popc`), tiled `__popc` | **~32×** |
| **`W1.58A8`** | 1.58-bit `{-1, 0, +1}` (BitNet b1.58) | INT8 (per-token) | Fused dual-plane `vpshufb` / ARM64 `vqtbl1q_u8` LUT (1 table build for `pos - neg`) | Fused dual-plane bit-plane GEMV & tiled `__popc` | **~16×** (2× lower MSE than 1-bit) |
| **`W1x2A8`** | Dual-basis `α₁B₁ + α₂B₂` (BiLLM/ARB-LLM) | INT8 (per-token) | Fused dual-plane `vpshufb` / ARM64 `vqtbl1q_u8` LUT (1 table build for both bases) | Fused dual-plane bit-plane GEMV & tiled `__popc` | **~16×** (3.1× lower MSE than 1-bit) |
| **`W1A32`** | 1-bit `{-1, +1}` | FP32 | `vpermps` signed-sum LUT (24 MACs/lookup) | Bank-conflict-free warp GEMV (`M≤2`) + coalesced shared-mem tiled | **~32×** |

> **Hardware portability**: CMake auto-detects `x86_64` (AVX-512 VPOPCNTDQ / AVX2 + FMA + POPCNT), `aarch64`/`arm64` (ARM64 NEON `vqtbl1q_u8` + `vcntq_u8` for Apple Silicon, AWS Graviton, Raspberry Pi), and NVIDIA CUDA (`sm_50` through `sm_90+`, with runtime `cudaFuncGetAttributes` + compute-capability Tensor Core BMMA dispatch on Ampere/Ada). Pass `-DBITORCH_PORTABLE=ON` for portable distribution builds. Non-CPU/CUDA PyTorch accelerators (Apple MPS, Intel XPU) work automatically via transparent PyTorch fallbacks.

---

## Quickstart

### 1. Drop-in PyTorch Layers or One-Line Model Conversion

```python
import torch
import bitorch
from bitorch.hf import quantize_model_1bit

# Option A: Trainable 1-bit conversion (keeps first & last layers in FP32 by default)
model = bitorch.convert_model(my_model, keep_first_last=True, ste="approx_sign").cuda()
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
model(x).pow(2).mean().backward()
opt.step()

# Freeze to pre-pack 1-bit weights (32x smaller) and save a compact .bitorch checkpoint
bitorch.freeze_model(model)
bitorch.save_packed(model, "model.bitorch")
print(bitorch.model_memory_stats(model))

# Option B: Instant PTQ conversion (W1A8 + SVID, BitNet b1.58 W1.58A8, or Dual-Basis W1x2A8)
# Optionally pass calib_inputs for activation-aware diagonal-Hessian packing!
q_model = quantize_model_1bit(my_model, mode="w158a8", calib_inputs=[x_calib])
q_dual  = quantize_model_1bit(my_model, mode="w1x2a8", calib_inputs=[x_calib])
q_svid  = quantize_model_1bit(my_model, mode="w1a8", svid=True, calib_inputs=[x_calib])
```

### 2. 1-Bit / 1.58-Bit / 2-Basis Hugging Face CLI (`convert`, `distill`, `generate`, `serve`)

Convert any Llama / SmolLM / Qwen2 / Qwen3 / Mistral checkpoint directly from Hugging Face Hub into a single portable `.bitorch` file, fine-tune it via LoRA / `BayesBiNN2` / zero-autograd `BiLOZO`, and serve it with an OpenAI-compatible HTTP API:

```bash
# Stream-pack HuggingFaceTB/SmolLM2-135M-Instruct in 1-bit SVID, BitNet b1.58 ternary, or Dual-Basis
bitorch convert HuggingFaceTB/SmolLM2-135M-Instruct -o smollm2-svid.bitorch    --mode w1a8 --svid
bitorch convert HuggingFaceTB/SmolLM2-135M-Instruct -o smollm2-ternary.bitorch --mode w158a8
bitorch convert HuggingFaceTB/SmolLM2-135M-Instruct -o smollm2-dual.bitorch    --mode w1x2a8

# Inspect model size, compression ratio, and backend capabilities
bitorch info smollm2-ternary.bitorch

# Recover quality on small models via LoRA, BayesBiNN2, or zero-autograd BiLOZO distillation
bitorch distill HuggingFaceTB/SmolLM2-135M-Instruct --data corpus.txt -o smollm2-distilled.bitorch \
    --method lora --steps 200 --eval-every 50

# Local generation (cached RoPE + pre-allocated static KV-cache + INT8 head) or OpenAI-compatible API
bitorch generate smollm2-distilled.bitorch --prompt "Once upon a time" --max-tokens 64
bitorch serve smollm2-distilled.bitorch --port 8000
```

> [!NOTE]
> Post-training 1-bit/1.58-bit conversion without retraining degrades very small (<1B) dense LLMs; `bitorch distill` recovers quality using LoRA, `BayesBiNN2`, or zero-autograd `BiLOZO` (use `--eval-every` to track held-out loss over sufficient steps).

### 3. Binary RetNet 2.0 (Delta-Rule Memory + O(1) Recurrent Generation)

```python
import torch
import bitorch
import bitorch.nn as bnn
import bitorch.optim as boptim

cfg = bnn.BinaryRetNetConfig(
    vocab_size=4096, d_model=512, n_layers=6, n_heads=8,
    memory="delta", beta_max=2.0, short_conv=4,
    layer_type="bayes", binary_activations=False,
)
lm = bnn.BinaryRetNetLM(cfg).cuda()
opt = boptim.BayesBiNN2.from_model(lm, lr=3e-3, lr_binary=2e-2)

# Parallel training
logits, loss, _ = lm(input_ids, targets=targets, mode="parallel")
loss.backward()
opt.step()

# Frozen MAP inference: chunkwise prefill + O(1) recurrent decode (no KV cache)
bitorch.freeze_model(lm)
out = lm.generate(prompt, max_new_tokens=64, temperature=0.0)
```

### 4. Binary-LoRA (Fine-Tune Large Models on 4 GB VRAM)

```python
import bitorch.nn as bnn

# Replaces nn.Linear with frozen 1-bit packed W1A8 base + trainable FP32 LoRA adapters
bnn.apply_binary_lora(model, rank=8, mode="w1a8", skip=("embed", "lm_head"))
```

### 5. Native C++ (LibTorch)

```cpp
#include <bitorch/bitorch.h>

int main() {
    bitorch::nn::BinaryLinear fc(2048, 2048);
    fc->to(torch::kCUDA);

    auto x = torch::randn({64, 2048}, torch::kCUDA);
    fc->forward(x).sum().backward();  // custom C++ autograd

    fc->eval();
    fc->freeze();                     // pre-pack 1-bit weights
    torch::NoGradGuard ng;
    auto y = fc->forward(x);
}
```

---

## Supported Components

| Category | Python (`bitorch.*`) | C++ (`bitorch::*`) |
|---|---|---|
| **Core Layers** | `BinaryLinear`, `BinaryConv2d`, `RPReLU`, `BiRealBasicBlock`, `BinaryMLP`, `BinaryResNet` | `BinaryLinear`, `BinaryConv2d`, `RPReLU`, `BiRealBasicBlock` |
| **Packed Kernels** | `bgemm`, `w1a8_linear_packed`, `w158a8_linear_packed`, `w1x2a8_linear_packed`, `w1a32_linear_packed`, `int8_linear`, `pack_ternary_with_alpha`, `pack_dual_basis`, `pack_svid_1bit` | `bgemm`, `w1a8_linear_packed`, `w158a8_linear_packed`, `w1x2a8_linear_packed`, `w1a32_linear_packed`, `int8_linear` |
| **Sequence Models** | `BinaryMultiheadAttention`, `BinaryTransformerBlock`, `BinaryTransformerEncoder`, `BinaryGPT`, `BinaryMultiScaleRetention`, `BinaryRetNetBlock`, `BinaryRetNetLM` | `BinaryTransformerBlock`, `BinaryRetNetBlock` |
| **Bayesian & STE** | `BayesBinaryLinear`, `BayesBinaryConv2d` (Gumbel-Sigmoid & LRT), `STEBinaryLinear`, `STEBinaryConv2d` | `BayesBinaryLinear` |
| **Low-Memory Training** | `BinaryLoRALinear`, `apply_binary_lora`, `LOMOBop`, `Bop`, `BayesBiNN2`, `BiLOZO` (zero-autograd) | `Bop`, `BayesBiNN2` |
| **Backprop-Free / FF** | `BiPEPITANetwork` (zero-autograd 1-bit), `BayesFFNetwork`, `DeltaSurpriseRetNetTrainer`, `PureBitHebbianFFNetwork`, `CwCompBinaryCNN` | `bop_flip_packed`, `hebbian_ff_bop_step` |
| **HF Toolkit** | `bitorch.hf` (`BitLlamaForCausalLM`, `PackedBitLinear`, `quantize_model_1bit`, `distill_1bit`, `serve_bitorch`), `bitorch` CLI | — |
| **Utilities** | `convert_model`, `freeze_model`, `save_packed` / `load_packed` (`.bitorch`), `model_memory_stats`, `BinaryTensor` | `BinaryTensor` |

---

## Competitor Benchmarks

Hardware: **Intel Core i7-8550U** (4C/8T, AVX2 + POPCNT) and **NVIDIA GeForce 940MX** (4 GB VRAM, Maxwell `sm_50`, CUDA 12.9), PyTorch 2.14.  
All competitor numbers below are measured with interleaved `best_ms` timing via `python benchmarks/python/bench_competitors.py` (saved in [competitor_results.json](benchmarks/python/competitor_results.json)).

### 1. LLM Linear Layers — BiTorch vs. PyTorch FP32 / FP16 / INT8 (FBGEMM) / PyTorch BNN

| Workload | Device | FP32 (MKL/cuBLAS) | INT8 (CPU) / FP16 (CUDA) | PyTorch BNN | **BiTorch W1A1** | **BiTorch W1A8** | **BiTorch W1.58A8** | **BiTorch W1x2A8** | **BiTorch W1A32** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Llama-8B Decode (`1×4096→4096`) | CPU | 4.463 ms | 4.534 ms | 77.246 ms | **0.106 ms** (**42.2×**) | **0.253 ms** (**17.6×**) | **0.542 ms** (**8.2×**) | **0.524 ms** (**8.5×**) | **0.304 ms** (**14.7×**) |
| Llama-8B FFN (`1×4096→14336`) | CPU | 15.568 ms | 16.043 ms | 216.179 ms | **0.578 ms** (**27.0×**) | **0.866 ms** (**18.0×**) | **1.744 ms** (**8.9×**) | **1.596 ms** (**9.8×**) | **1.016 ms** (**15.3×**) |
| SmolLM2 Decode (`1×1536→576`) | CPU | 0.050 ms | 0.058 ms | 2.277 ms | **0.014 ms** (**3.5×**) | **0.020 ms** (**2.5×**) | **0.030 ms** (**1.7×**) | **0.029 ms** (**1.7×**) | **0.020 ms** (**2.5×**) |
| Prefill (`32×2048→2048`) | CPU | 3.856 ms | 4.428 ms | 14.398 ms | **0.199 ms** (**19.4×**) | **0.652 ms** (**5.9×**) | **1.499 ms** (**2.6×**) | **1.492 ms** (**2.6×**) | **1.578 ms** (**2.4×**) |
| Prefill (`128×4096→4096`) | CPU | 42.158 ms | 40.228 ms | 116.698 ms | **2.586 ms** (**16.3×**) | **8.443 ms** (**5.0×**) | **16.398 ms** (**2.6×**) | **17.447 ms** (**2.4×**) | **21.192 ms** (**2.0×**) |
| Llama-8B Decode (`1×4096→4096`) | CUDA | 4.782 ms | 2.542 ms | 16.667 ms | **0.182 ms** (**26.3×**) | **0.197 ms** (**24.2×**) | **0.390 ms** (**12.3×**) | **0.382 ms** (**12.5×**) | **0.406 ms** (**11.8×**) |
| Llama-8B FFN (`1×4096→14336`) | CUDA | 16.562 ms | 8.670 ms | 58.082 ms | **0.600 ms** (**27.6×**) | **0.622 ms** (**26.6×**) | **1.269 ms** (**13.0×**) | **1.264 ms** (**13.1×**) | **1.347 ms** (**12.3×**) |
| SmolLM2 Decode (`1×1536→576`) | CUDA | 0.285 ms | 0.168 ms | 0.944 ms | **0.024 ms** (**11.9×**) | **0.026 ms** (**10.8×**) | **0.029 ms** (**9.7×**) | **0.030 ms** (**9.6×**) | **0.033 ms** (**8.6×**) |
| Prefill (`32×2048→2048`) | CUDA | 1.468 ms | 1.209 ms | 4.488 ms | **0.128 ms** (**11.5×**) | **0.455 ms** (**3.2×**) | **0.758 ms** (**1.9×**) | **0.780 ms** (**1.9×**) | **1.154 ms** (**1.3×**) |

### 2. Vision Binary Conv2d (Larq / Bi-Real Net ResNet-18 Stages, B=4)

| Workload | Device | PyTorch FP32 | PyTorch STE-BNN | **BiTorch** | vs. FP32 | vs. PyTorch BNN |
|---|---|---:|---:|---:|---:|---:|
| `Conv3×3 128→128 32×32` | CPU | 8.153 ms | 9.624 ms | **1.552 ms** | **5.25×** | **6.20×** |
| `Conv3×3 256→256 16×16` | CPU | 7.932 ms | 8.228 ms | **1.120 ms** | **7.08×** | **7.35×** |
| `Conv3×3 512→512 8×8` | CPU | 13.555 ms | 21.360 ms | **1.417 ms** | **9.57×** | **15.08×** |
| `Conv3×3 128→128 32×32` | CUDA | 6.142 ms | 6.867 ms | **1.222 ms** | **5.03×** | **5.62×** |
| `Conv3×3 256→256 16×16` | CUDA | 4.835 ms | 5.529 ms | **0.823 ms** | **5.88×** | **6.72×** |
| `Conv3×3 512→512 8×8` | CUDA | 3.730 ms | 5.533 ms | **0.581 ms** | **6.42×** | **9.52×** |

### 3. End-to-End `SmolLM2-135M-Instruct` Packed Inference & Weight Compression

| Variant | Packed Linear Weights | Compression vs. 212 MB FP16 Linear | Weight Rel. MSE (Gaussian) | CPU Decode (AVX2) | CUDA Decode (940MX) |
|---|---:|---:|---:|---:|---:|
| Naive 1-bit (`W1A8`) | **13.2 MB** | **16.0×** | 0.3634 | **24.4 tok/s** | **18.3 tok/s** |
| SVID 1-bit (`W1A8`, `--svid`) | **13.8 MB** | **15.3×** | 0.3631 (lower on outliers) | **23.7 tok/s** | **15.4 tok/s** |
| BitNet b1.58 (`W1.58A8`) | **25.9 MB** | **8.2×** | **0.1901** (1.9× better) | **20.7 tok/s** | **14.2 tok/s** |
| Dual-Basis (`W1x2A8`) | **26.5 MB** | **8.0×** | **0.1170** (3.1× better) | **24.3 tok/s** | **18.7 tok/s** |

### 4. RetNet 2.0, Training, & Low-VRAM Memory Footprint

| Workload | Baseline | BiTorch | Gain |
|---|---|---|---|
| RetNet 2.0 `generate(32 tok)` — CPU | 58.6 tok/s (FP32) | **102.3 tok/s** (`W1A1`) / **99.9 tok/s** (`W1A32`) | **1.75× / 1.71×** |
| RetNet 2.0 `generate(32 tok)` — CUDA | 96.4 tok/s (FP32) | **132.9 tok/s** (`W1A32`) | **1.38×** |
| `.bitorch` Checkpoint (6L RetNet-512) | 80.22 MB (`.pt`) | **10.59 MB** (`.bitorch`, ~30× on binary layers) | **7.57× smaller** |
| `BinaryLoRALinear` (537M params, 940MX) | ~8.0 GB (FP32 AdamW) | **146.6 MB** peak VRAM (`W1A8` + rank 8) | **55.9× less VRAM** |
| `LOMOBop` (50.3M params, from-scratch) | 979.9 MB (AdamW) | **645.4 MB** peak VRAM | **1.52× less VRAM** |
| 25M `BinaryRetNetLM` VRAM (`B=4, T=512`) | 1,188.6 MB (Backprop AdamW) | **148.2 MB** (`BiLOZO`, 0-autograd) | **8.02× less VRAM** |
| MNIST `784→512→256→10` (CUDA) | 97.93% (BP STE, 2.1 MB) | **88.18%** (`BiPEPITANetwork`, **72.4 KB**) | 29× smaller, 0-autograd |

---

## Build, Test & Reproduce

Requires **CMake >= 3.18**, a **C++20** compiler, and **PyTorch** (CUDA optional).

```bash
git clone https://github.com/prateekstark/BiTorch.git
cd BiTorch

mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
cmake --build . -j$(nproc)

cd ..
pip install --no-build-isolation --no-deps -e .
```

> **Portable / Cross-Arch Build Options**:
> - Pass `-DBITORCH_PORTABLE=ON` to build without `-march=native` (`-mavx2 -mpopcnt -mfma` on x86_64, `-march=armv8-a+simd` on ARM64).
> - On Conda + CUDA, pass `-DPython3_EXECUTABLE=$(which python) -DCMAKE_CUDA_COMPILER=$(which nvcc) -DCMAKE_CUDA_HOST_COMPILER=<g++>`.
> - For Ampere/Ada Tensor Core BMMA kernels on `sm_80`/`sm_86`/`sm_89`, set `TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9"` (or `"native"` on the target GPU).

### Run Tests (108 C++ + 518 Python = 626 Tests)

```bash
./build/test_bitorch_cpp
pytest -v tests/python/
```

### Run Benchmarks & Regenerate Charts

```bash
python benchmarks/python/bench_competitors.py
python benchmarks/python/plot_competitors.py
./build/bench_bitorch_vs_libtorch
python benchmarks/python/bench_vs_pytorch.py
python benchmarks/python/bench_retnet.py
python benchmarks/python/bench_systems_scale_and_realdata.py
python benchmarks/python/bench_zero_backprop.py
```

---

## Project Layout

```text
include/bitorch/   C++20 public headers (BinaryTensor, kernels, functional, nn, optim, config)
csrc/cpu/          x86_64 AVX-512/AVX2 & ARM64 NEON kernels (pack, bgemm, w1a8, w158a8, w1x2a8, w1a32, w8 head, bconv2d, ste)
csrc/cuda/         NVIDIA CUDA kernels (sm_80-89 BMMA Tensor Cores, warp-cooperative GEMV, tiled __popc, w158a8, w1x2a8, w1a32, w8 head, bconv2d)
csrc/core/         LibTorch autograd functions, C++ nn modules, Bop & BayesBiNN2
csrc/python/       Pybind11 extension (bitorch._C)
python/bitorch/    PyTorch package (nn, optim, ff, hf, functional, checkpoint, cli, utils)
tests/             108 C++ and 518 pytest unit/regression tests (CPU & CUDA)
benchmarks/        Competitor & LibTorch/PyTorch benchmark suites + chart generators
```

## Changelog & License

See [CHANGELOG.md](CHANGELOG.md) for release history. Released under the [MIT License](LICENSE).
