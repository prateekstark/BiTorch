# BiTorch

C++ (LibTorch) and Python (PyTorch) library for training and running 1-bit Binary Neural Networks on CPU (AVX2/POPCNT/OpenMP) and CUDA.

Weights are bit-packed into `uint64_t` (CPU) or `uint32_t` (CUDA) words (~32x smaller than FP32). Both APIs share the same `libbitorch_core` C++/CUDA backend.

## Overview

- **Kernels (`csrc/cpu/`, `csrc/cuda/`)**
  - `W1A1` XNOR-POPCNT GEMM: 4x4 register-blocked AVX2 `vpshufb` / Harley-Seal CSA popcount on CPU; 64x64 shared-memory tiled `__popc` on CUDA.
  - `W1A8` (BitNet-style 1-bit weights x per-token INT8 activations): AVX2 `vpmaddwd` (`_mm256_madd_epi16`) on CPU; shared-memory tiled INT8 kernel on CUDA.
  - `W1A32` (1-bit weights x FP32 activations): AVX2 sign-mask LUT (`xor` + `add`) on CPU; bit-unpacked CUDA kernel.
  - `BinaryConv2d`: channels-last (`[C_out, kH, kW, C_in]`) bit-packing, word-aligned 1-bit `im2col`, zero-copy 1x1 path, and exact border zero-padding correction so outputs match `F.conv2d(sign(x), sign(w), padding=p)`.
  - Fused STE (`approx_sign`, `clipped`, `tanh`, `identity`) and zero-autograd in-place 1-bit Bop bitwise XOR flipper.
- **Layers & Architectures (`bitorch.nn` / `bitorch::nn`)**
  - `BinaryLinear`, `BinaryConv2d`, `RPReLU`, `BiRealBasicBlock`, `BinaryMLP`, `BinaryResNet`
  - `BayesBinaryLinear`, `BayesBinaryConv2d` (Gumbel-Sigmoid, Local Reparameterization Trick, MAP/sample/mean modes)
  - `STEBinaryLinear`, `STEBinaryConv2d`
  - `BinaryMultiheadAttention`, `BinaryTransformerBlock`, `BinaryTransformerEncoder`, `BinaryGPT`
  - `BinaryMultiScaleRetention`, `BinaryRetNetBlock`, `BinaryRetNetLM` (parallel, chunkwise, and O(1) recurrent modes, delta-rule overwritable memory, causal `short_conv`, absolute RoPE)
  - `BinaryLoRALinear`, `apply_binary_lora` (frozen 1-bit packed base + trainable FP32 LoRA adapters)
- **Optimizers & Local Learning (`bitorch.optim`, `bitorch.ff`)**
  - `Bop` (Binary Optimizer), `LOMOBop` (fused backward-hook FP16-momentum Bop), `BayesBiNN2` (natural-parameter Bayesian learning rule with optional Fisher scaling and KL prior)
  - Forward-Forward / local training: `BayesFFNetwork` (epistemic SNR goodness), `DeltaSurpriseRetNetTrainer` (block-local delta-rule prediction error + frozen-lens), `PureBitHebbianFFNetwork` (zero-autograd C++/CUDA bit-flipping), `CwCompBinaryCNN`
- **Checkpoints (`bitorch.save_packed` / `load_packed`)**
  - Saves binary layers directly as packed bit tensors + channel scales (`.bitorch`) rather than FP32 latent weights.

## Build & Install

Requires CMake >= 3.18, a C++20 compiler, and PyTorch (with optional CUDA toolkit).

```bash
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
cmake --build . -j$(nproc)

# Install editable Python package
cd ..
pip install --no-build-isolation --no-deps -e .
```

If using a conda environment with CUDA, pass `-DPython3_EXECUTABLE=$(which python)` and `-DCMAKE_CUDA_COMPILER=$(which nvcc)` (plus `-DCMAKE_CUDA_HOST_COMPILER` if your system GCC is newer than what `nvcc` supports).

### Tests

```bash
# C++ unit tests (94 assertions, CPU & CUDA)
./build/test_bitorch_cpp

# Python unit tests (158 tests, CPU & CUDA)
pytest -v tests/python/
```

## Usage

### Python

```python
import torch
import bitorch
import bitorch.nn as bnn
import bitorch.optim as boptim

# 1. Convert an existing model or build directly
model = bnn.BinaryMLP(784, [1024, 1024], 10, ste="approx_sign").cuda()
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

x = torch.randn(64, 784, device="cuda")
model(x).pow(2).mean().backward()
opt.step()

# Pre-pack weights for inference and save a 1-bit checkpoint
bitorch.freeze_model(model)
bitorch.save_packed(model, "mlp.bitorch")
print(bitorch.model_memory_stats(model))
```

RetNet 2.0 with delta-rule memory and O(1) recurrent generation:

```python
cfg = bnn.BinaryRetNetConfig(
    vocab_size=4096, d_model=512, n_layers=6, n_heads=8,
    memory="delta", beta_max=2.0, short_conv=4,
    layer_type="bayes", binary_activations=False,
)
lm = bnn.BinaryRetNetLM(cfg).cuda()
opt = boptim.BayesBiNN2.from_model(lm, lr=3e-3, lr_binary=2e-2)

# After training: switch to MAP 1-bit packed inference
bitorch.freeze_model(lm)
tokens = lm.generate(torch.randint(0, 4096, (1, 16), device="cuda"), max_new_tokens=32, temperature=0.0)
```

### C++ (LibTorch)

```cpp
#include <bitorch/bitorch.h>

int main() {
    bitorch::nn::BinaryLinear fc(1024, 1024);
    fc->to(torch::kCUDA);

    auto x = torch::randn({64, 1024}, torch::kCUDA);
    fc->forward(x).sum().backward();

    fc->eval();
    fc->freeze();
    torch::NoGradGuard ng;
    auto y = fc->forward(x);
}
```

## Benchmarks

Measured on Intel Core i7-8550U (4C/8T, AVX2+POPCNT) and NVIDIA GeForce 940MX (4 GB, Maxwell `sm_50`, CUDA 12.9) with PyTorch 2.14. "PyTorch BNN" / "LibTorch BNN" refers to standard STE `sign(x) @ sign(w).T * alpha + bias` in FP32.

### Linear & Conv2d (C++ BiTorch vs. LibTorch)

| Benchmark | Device | LibTorch FP32 | LibTorch BNN | BiTorch | vs FP32 | vs BNN |
|---|---|---:|---:|---:|---:|---:|
| `Linear(1x1024 -> 1024)` (Inf) | CPU | 0.036 ms | 9.744 ms | 0.011 ms | 3.24x | 874.65x |
| `Linear(64x2048 -> 2048)` (Inf) | CPU | 7.348 ms | 45.881 ms | 0.524 ms | 14.02x | 87.52x |
| `Linear(128x4096 -> 4096)` (Inf) | CPU | 36.073 ms | 220.014 ms | 4.905 ms | 7.35x | 44.86x |
| `Train(128x2048 -> 2048)` (Fwd+Bwd) | CPU | 12.062 ms | 78.208 ms | 8.478 ms | 1.42x | 9.23x |
| `Conv3x3 512->512 8x8` (Inf) | CPU | 20.589 ms | 32.827 ms | 1.992 ms | 10.34x | 16.48x |
| `Linear(128x4096 -> 4096)` (Inf) | CUDA | 14.200 ms | 64.076 ms | 1.073 ms | 13.23x | 59.72x |
| `Train(128x4096 -> 4096)` (Fwd+Bwd) | CUDA | 22.928 ms | 117.581 ms | 15.893 ms | 1.44x | 7.40x |
| `Conv3x3 256->256 16x16` (Inf) | CUDA | 4.878 ms | 7.606 ms | 0.745 ms | 6.55x | 10.22x |
| `Conv3x3 512->512 8x8` (Inf) | CUDA | 3.758 ms | 11.725 ms | 0.544 ms | 6.91x | 21.55x |

<p align="center">
  <img src="benchmarks/python/charts/cpu_linear_inference.png" alt="CPU Linear Inference" width="49%" />
  <img src="benchmarks/python/charts/cuda_linear_inference.png" alt="CUDA Linear Inference" width="49%" />
</p>
<p align="center">
  <img src="benchmarks/python/charts/cpu_conv2d_inference.png" alt="CPU Conv2d Inference" width="49%" />
  <img src="benchmarks/python/charts/cuda_conv2d_inference.png" alt="CUDA Conv2d Inference" width="49%" />
</p>

### W1A8 (BitNet) vs. W1A32 vs. W1A1 vs. FP32

| Shape (`M x K -> N`) | Device | FP32 | W1A32 | W1A8 | W1A1 | W1A8 / FP32 | W1A1 / FP32 |
|---|---|---:|---:|---:|---:|---:|---:|
| `1x4096 -> 4096` | CPU | 5.648 ms | 1.056 ms | 0.578 ms | 0.055 ms | 9.77x | 102.04x |
| `32x2048 -> 2048` | CPU | 5.657 ms | 3.428 ms | 2.679 ms | 0.204 ms | 2.11x | 27.68x |
| `1x4096 -> 4096` | CUDA | 4.737 ms | 2.667 ms | 2.741 ms | 0.433 ms | 1.73x | 10.94x |
| `32x2048 -> 2048` | CUDA | 2.080 ms | 1.202 ms | 1.305 ms | 0.152 ms | 1.59x | 13.68x |

### RetNet 2.0 (`6L, d=512, H=8, Delta+Conv4`) & Memory

- **Autoregressive `generate(32 tokens)`**:
  - CPU: FP32 `546.5 ms` (58.6 tok/s) -> BiTorch W1A32 `320.2 ms` (99.9 tok/s, **1.71x**) -> BiTorch W1A1 `312.7 ms` (102.3 tok/s, **1.75x**).
  - CUDA: FP32 `331.8 ms` (96.4 tok/s) -> BiTorch W1A32 `240.9 ms` (132.9 tok/s, **1.38x**).
- **Checkpoints**: `80.22 MB` FP32 `.pt` -> `10.59 MB` `.bitorch` (**7.57x** smaller total; ~30x on binary layers).
- **Low-Memory Training on 4 GB 940MX**:
  - `BinaryLoRALinear` (537M params, 32 x `4096x4096`, `W1A8` + rank 8): **146.6 MB** peak VRAM (vs. ~8.0 GB FP32 AdamW).
  - `LOMOBop` (50.3M binary params, from-scratch): **645.4 MB** peak VRAM (vs. 979.9 MB AdamW).

Reproduce benchmarks with:

```bash
./build/bench_bitorch_vs_libtorch
python benchmarks/python/bench_vs_pytorch.py
python benchmarks/python/bench_transformers_and_optimizers.py
python benchmarks/python/bench_retnet.py
python benchmarks/python/bench_systems_scale_and_realdata.py
```

## License

MIT
