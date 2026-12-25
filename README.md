# BiTorch

[![CI](https://github.com/prateekstark/BiTorch/actions/workflows/ci.yml/badge.svg)](https://github.com/prateekstark/BiTorch/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C.svg)](CMakeLists.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg)](pyproject.toml)

**Fast 1-bit Binary Neural Networks for C++ (LibTorch) and PyTorch.**

Standard PyTorch BNN implementations simulate 1-bit math in FP32 (`sign(x) @ sign(w).T`), which is slower than regular FP32 and uses the same memory. BiTorch packs binary weights into `uint64_t` (CPU) and `uint32_t` (CUDA) words (**~32× smaller**) and executes them with custom AVX2/POPCNT and CUDA kernels behind drop-in PyTorch and LibTorch APIs.

- **Up to 14× faster** than MKL FP32 and **13.2× faster** than cuBLAS FP32 on `W1A1` linear layers (45–870× faster than FP32-emulated PyTorch BNNs).
- **Up to 9.8× faster** on CPU (`1.7×` on CUDA) with **BitNet `W1A8`** (1-bit weights × per-token INT8 activations) at >0.999 cosine similarity to W1A32.
- **537M parameters fine-tuned in 146.6 MB VRAM** on a 4 GB GeForce 940MX using 1-bit packed **Binary-LoRA**.
- **Native C++ (LibTorch) and Python (PyTorch)** APIs sharing one `libbitorch_core` backend, with full autograd, **RetNet 2.0** (delta-rule memory + O(1) recurrent decode), **Transformers**, **BayesBiNN 2.0**, **LOMO-Bop**, and **`.bitorch` 1-bit checkpoints**.

<p align="center">
  <img src="benchmarks/python/charts/cpu_linear_inference.png" alt="BiTorch CPU Linear Inference Speedup" width="49%" />
  <img src="benchmarks/python/charts/cuda_linear_inference.png" alt="BiTorch CUDA Linear Inference Speedup" width="49%" />
</p>
<p align="center">
  <img src="benchmarks/python/charts/cpu_conv2d_inference.png" alt="BiTorch CPU Conv2d Inference Speedup" width="49%" />
  <img src="benchmarks/python/charts/cuda_conv2d_inference.png" alt="BiTorch CUDA Conv2d Inference Speedup" width="49%" />
</p>

---

## Precision Modes & Kernels

Pick the right speed/accuracy tradeoff per layer — all three use the exact same 1-bit packed weight storage:

| Mode | Weights | Activations | CPU Kernel (AVX2) | CUDA Kernel | Best For |
|---|---|---|---|---|---|
| **`W1A1`** | 1-bit | 1-bit | Two-rows-per-`vpshufb` Hamming tables / Harley-Seal for tiny batches | 64×64 shared-mem tiled `__popc` | Maximum speed (CNNs, MLPs, edge) |
| **`W1A8`** | 1-bit | INT8 (per-token) | Exact `vpshufb` tables (128 MACs per lookup pair) | 8 bit planes × tiled `__popc` | LLMs / Transformers / RetNet (near-FP32 accuracy) |
| **`W1A32`** | 1-bit | FP32 | `vpermps` signed-sum tables (24 MACs per lookup) | Bit-unpacked FP32 add/sub | Single-token decode & BayesBiNN2 MAP inference |

---

## Quickstart

### 1. Drop-in PyTorch Layers or One-Line Conversion

```python
import torch
import bitorch
import bitorch.nn as bnn

# Convert any existing PyTorch model (keeps first & last layers in FP32 by default)
model = bitorch.convert_model(my_model, keep_first_last=True, ste="approx_sign").cuda()

# Train normally with PyTorch autograd
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
loss = model(x).pow(2).mean()
loss.backward()
opt.step()

# Freeze to pre-pack 1-bit weights (32x smaller) and save a compact .bitorch checkpoint
bitorch.freeze_model(model)
bitorch.save_packed(model, "model.bitorch")
print(bitorch.model_memory_stats(model))
```

### 2. Binary RetNet 2.0 (Delta-Rule Memory + O(1) Recurrent Generation)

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

### 3. 1-Bit Hugging Face CLI (`convert`, `distill`, `generate`, `serve`)

Convert any Llama / SmolLM / Qwen2 / Mistral checkpoint directly from Hugging Face Hub into a single portable `.bitorch` 1-bit file, fine-tune it via LoRA / `BayesBiNN2` / zero-autograd `BiLOZO`, and serve it with an OpenAI-compatible HTTP API:

```bash
# Stream-pack HuggingFaceTB/SmolLM2-135M-Instruct (270 MB FP16 -> 69 MB .bitorch, 13.2 MB 1-bit linear)
bitorch convert HuggingFaceTB/SmolLM2-135M-Instruct -o smollm2-1bit.bitorch --mode w1a8

# Conversion alone does not keep the model usable: fine-tune on your own text (LoRA, BayesBiNN2, or zero-autograd BiLOZO)
bitorch distill HuggingFaceTB/SmolLM2-135M-Instruct --data corpus.txt -o smollm2-distilled.bitorch --method lora --steps 200 --eval-every 50

# Run local CPU/CUDA generation (24.4 tok/s on i7-8550U AVX2) or serve an OpenAI-compatible API
bitorch generate smollm2-distilled.bitorch --prompt "Once upon a time" --max-tokens 64
bitorch serve smollm2-distilled.bitorch --port 8000
```

200 steps only show that training works; they do not recover the original quality. On SmolLM2-135M (`w1a8`, LoRA rank 8, trained on Python documentation text), held-out loss fell from 17.4 to 6.3 and the generated text was still incoherent. Expect to need far more steps, and check held-out loss with `--eval-every`.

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
| **Sequence Models** | `BinaryMultiheadAttention`, `BinaryTransformerBlock`, `BinaryTransformerEncoder`, `BinaryGPT`, `BinaryMultiScaleRetention`, `BinaryRetNetBlock`, `BinaryRetNetLM` | `BinaryTransformerBlock`, `BinaryRetNetBlock` |
| **Bayesian & STE** | `BayesBinaryLinear`, `BayesBinaryConv2d` (Gumbel-Sigmoid & LRT), `STEBinaryLinear`, `STEBinaryConv2d` | `BayesBinaryLinear` |
| **Low-Memory Training** | `BinaryLoRALinear`, `apply_binary_lora`, `LOMOBop`, `Bop`, `BayesBiNN2`, `BiLOZO` (zero-autograd) | `Bop`, `BayesBiNN2` |
| **Backprop-Free / FF** | `BiPEPITANetwork` (zero-autograd 1-bit), `BayesFFNetwork`, `DeltaSurpriseRetNetTrainer`, `PureBitHebbianFFNetwork`, `CwCompBinaryCNN` | `bop_flip_packed`, `hebbian_ff_bop_step` |
| **HF 1-Bit Toolkit** | `bitorch.hf` (`BitLlamaForCausalLM`, `PackedBitLinear`, `quantize_model_1bit`, `distill_1bit`, `serve_bitorch`), `bitorch` CLI | — |
| **Utilities** | `convert_model`, `freeze_model`, `save_packed` / `load_packed` (`.bitorch`), `model_memory_stats`, `BinaryTensor` | `BinaryTensor` |

---

## Benchmarks

Hardware: **Intel Core i7-8550U** (4C/8T, AVX2 + POPCNT) and **NVIDIA GeForce 940MX** (4 GB VRAM, Maxwell `sm_50`, CUDA 12.9), PyTorch 2.14.  
*"PyTorch BNN" / "LibTorch BNN"* = standard STE `sign(x) @ sign(w).T * alpha + bias` in FP32.

### C++ BiTorch vs. LibTorch (Inference & Training)

| Benchmark | Device | LibTorch FP32 | LibTorch BNN | **BiTorch** | vs FP32 | vs BNN |
|---|---|---:|---:|---:|---:|---:|
| `Linear(1×1024 → 1024)` (Inf) | CPU | 0.036 ms | 9.744 ms | **0.011 ms** | **3.24×** | **874.65×** |
| `Linear(64×2048 → 2048)` (Inf) | CPU | 7.348 ms | 45.881 ms | **0.524 ms** | **14.02×** | **87.52×** |
| `Linear(128×4096 → 4096)` (Inf) | CPU | 36.073 ms | 220.014 ms | **4.905 ms** | **7.35×** | **44.86×** |
| `Train(128×2048 → 2048)` (Fwd+Bwd) | CPU | 12.062 ms | 78.208 ms | **8.478 ms** | **1.42×** | **9.23×** |
| `Conv3×3 512→512 8×8` (Inf) | CPU | 20.589 ms | 32.827 ms | **1.992 ms** | **10.34×** | **16.48×** |
| `Linear(128×4096 → 4096)` (Inf) | CUDA | 14.200 ms | 64.076 ms | **1.073 ms** | **13.23×** | **59.72×** |
| `Train(128×4096 → 4096)` (Fwd+Bwd) | CUDA | 22.928 ms | 117.581 ms | **15.893 ms** | **1.44×** | **7.40×** |
| `Conv3×3 256→256 16×16` (Inf) | CUDA | 4.878 ms | 7.606 ms | **0.745 ms** | **6.55×** | **10.22×** |
| `Conv3×3 512→512 8×8` (Inf) | CUDA | 3.758 ms | 11.725 ms | **0.544 ms** | **6.91×** | **21.55×** |

### Precision Comparison: `W1A8` (BitNet) vs. `W1A32` vs. `W1A1` vs. FP32

| Shape (`M×K → N`) | Device | FP32 | W1A32 | **W1A8** | **W1A1** | W1A8 / FP32 | W1A1 / FP32 |
|---|---|---:|---:|---:|---:|---:|---:|
| `1×4096 → 4096` | CPU | 5.648 ms | 1.056 ms | **0.578 ms** | **0.055 ms** | **9.77×** | **102.04×** |
| `32×2048 → 2048` | CPU | 5.657 ms | 3.428 ms | **2.679 ms** | **0.204 ms** | **2.11×** | **27.68×** |
| `1×4096 → 4096` | CUDA | 4.737 ms | 2.667 ms | **2.741 ms** | **0.433 ms** | **1.73×** | **10.94×** |
| `32×2048 → 2048` | CUDA | 2.080 ms | 1.202 ms | **1.305 ms** | **0.152 ms** | **1.59×** | **13.68×** |

### Table-Lookup Kernels vs. the Previous Kernels

Best-of-N wall time of the same Python calls before and after the table-lookup CPU kernels and bit-plane CUDA `W1A8` kernel (4 threads, i7-8550U with other processes running; the tables above and the charts predate these kernels):

| Workload | Device | Before | After | Speedup |
|---|---|---:|---:|---:|
| `W1A1` `128×4096 → 4096` | CPU | 5.43 ms | **2.68 ms** | **2.0×** |
| `W1A8` `1×4096 → 4096` | CPU | 0.65 ms | **0.20 ms** | **3.3×** |
| `W1A8` `32×2048 → 2048` | CPU | 5.45 ms | **0.68 ms** | **8.1×** |
| `W1A32` `32×2048 → 2048` | CPU | 5.91 ms | **1.73 ms** | **3.4×** |
| `Conv3×3 256→256 16×16`, B=4 | CPU | 2.32 ms | **1.15 ms** | **2.0×** |
| `Conv3×3 96→96 32×32`, B=4 (channels not a multiple of 64) | CPU | 6.48 ms | **1.39 ms** | **4.7×** |
| `Train(64×1024 → 1024)` (Fwd+Bwd) | CPU | 4.18 ms | **2.58 ms** | **1.6×** |
| 135M-parameter Llama, 64-token prefill (`W1A8`) | CPU | 404 ms | **120 ms** | **3.4×** |
| `W1A8` `1×4096 → 4096` | CUDA | 2.55 ms | **0.33 ms** | **7.8×** |
| `W1A8` `32×2048 → 2048` | CUDA | 1.30 ms | **0.44 ms** | **2.9×** |
| `W1A32` `1×4096 → 4096` | CUDA | 2.38 ms | **0.91 ms** | **2.6×** |

### INT8 Vocabulary Head

The binary layers of a small language model are so cheap that the FP32 vocabulary projection takes a large share of each token. `generate()` therefore uses an INT8 copy of it by default. Best-of-N on SmolLM2-135M (`W1A8`, 49152-token vocabulary, 4 threads, other processes running):

| Per token | Device | FP32 head | INT8 head | Speedup |
|---|---|---:|---:|---:|
| Vocabulary projection | CPU | 8.10 ms | **2.16 ms** | **3.7×** |
| Whole decode step | CPU | 32.5 ms | **24.3 ms** | **1.3×** |
| Vocabulary projection | CUDA | 14.45 ms | **2.29 ms** | **6.3×** |
| Whole decode step | CUDA | 66.4 ms | **53.5 ms** | **1.2×** |

With the original SmolLM2-135M weights, the INT8 head changes the loss from 2.7674 to 2.7693 and keeps the same top token at 97.4% of positions, so greedy output can differ. It needs one extra byte per head weight (28 MB here). Use `generate(..., int8_head=False)` for the FP32 head.

### RetNet 2.0 (`6L, d=512, H=8, Delta+Conv4`) & Memory Footprint

| Workload | Baseline | BiTorch | Gain |
|---|---|---|---|
| RetNet 2.0 `generate(32 tok)` — CPU | 58.6 tok/s (FP32) | **102.3 tok/s** (`W1A1`) / **99.9 tok/s** (`W1A32`) | **1.75× / 1.71×** |
| RetNet 2.0 `generate(32 tok)` — CUDA | 96.4 tok/s (FP32) | **132.9 tok/s** (`W1A32`) | **1.38×** |
| `.bitorch` Checkpoint (6L RetNet-512) | 80.22 MB (`.pt`) | **10.59 MB** (`.bitorch`, ~30× on binary layers) | **7.57× smaller** |
| `BinaryLoRALinear` (537M params, 940MX) | ~8.0 GB (FP32 AdamW) | **146.6 MB** peak VRAM (`W1A8` + rank 8) | **55.9× less VRAM** |
| `LOMOBop` (50.3M params, from-scratch) | 979.9 MB (AdamW) | **645.4 MB** peak VRAM | **1.52× less VRAM** |

### Backprop-Free (Zero-Autograd) Training: `BiLOZO` & `BiPEPITANetwork`

| Workload | Baseline | Zero-Autograd (`BiTorch`) | Notes |
|---|---|---|---|
| MNIST `784→512→256→10` (60k/10k, CUDA) | 97.93% (BP STE, 2.1 MB) | **88.18%** (`BiPEPITANetwork`, **72.4 KB**) | 29× smaller weights, single-pass inference |
| TinyStories LM (`BinaryRetNetLM` + LoRA) | PPL 332.9 → 192.7 (BP, 155.8 MB) | **PPL 332.9 → 296.1** (`BiLOZO`, **86.9 MB**) | 0-autograd, 1-bit W1A8 frozen base |
| 25M `BinaryRetNetLM` VRAM (`B=4, T=512`) | 1,188.6 MB (Backprop AdamW) | **148.2 MB** (`BiLOZO`, 0-autograd) | **8.02× less VRAM** (inference-level memory) |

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

> **Conda + CUDA note**: If `nvcc` is inside a conda env or your system GCC is newer than what `nvcc` supports, pass:
> `-DPython3_EXECUTABLE=$(which python) -DCMAKE_CUDA_COMPILER=$(which nvcc) -DCMAKE_CUDA_HOST_COMPILER=<gcc-14>`

### Run Tests (108 C++ + 423 Python)

```bash
./build/test_bitorch_cpp
pytest -v tests/python/
```

### Run Benchmarks

```bash
./build/bench_bitorch_vs_libtorch
python benchmarks/python/bench_vs_pytorch.py
python benchmarks/python/bench_transformers_and_optimizers.py
python benchmarks/python/bench_retnet.py
python benchmarks/python/bench_systems_scale_and_realdata.py
python benchmarks/python/bench_zero_backprop.py
python benchmarks/python/exp_novel_ff_algorithms.py
```

---

## Project Layout

```text
include/bitorch/   C++ public headers (BinaryTensor, kernels, functional, nn, optim)
csrc/cpu/          AVX2 kernels (pack, bgemm, w1a8, w1a32, w8 head, bconv2d, ste; shared panel layout in panel_avx2.h)
csrc/cuda/         CUDA kernels (warp-ballot pack, tiled __popc bgemm, w1a8, w1a32, w8 head, bconv2d, hebbian_ff)
csrc/core/         LibTorch autograd functions, C++ nn modules, Bop & BayesBiNN2
csrc/python/       Pybind11 extension (bitorch._C)
python/bitorch/    PyTorch package (nn, optim, ff, functional, checkpoint, utils)
tests/             C++ and pytest suites (CPU & CUDA)
benchmarks/        C++ vs LibTorch and Python vs PyTorch benchmark scripts + charts
```

## License

[MIT](LICENSE)
