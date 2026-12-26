# Changelog

All notable changes to BiTorch are documented in this file.

## [1.1.0] - 2026-12-26

### Added
- **NVIDIA Ampere/Ada 1-Bit Tensor Core BMMA (`sm_80`–`sm_89`)**:
  - Inline PTX `mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.xor.popc` in `bgemm_cuda` and `.and.popc` in `w1a8_gemm_cuda`.
  - Runtime compute-capability and `cudaFuncGetAttributes` PTX-version gating so binaries compiled for `< sm_80` safely fall back to SIMT kernels under PTX JIT.
- **Warp-Cooperative Small-Batch / Decode CUDA GEMV Kernels**:
  - Dedicated warp-reduction kernels (`uint4`-vectorized where aligned) for `bgemm_cuda` (`M <= 8`), `w1a8_gemm_cuda`, `w158a8_gemm_cuda`, `w1x2a8_gemm_cuda`, and bank-conflict-free `w1a32_gemm_cuda` (`M <= 2`).
  - Up to **27.6×** speedup vs. cuBLAS FP32 (**14.5×** vs. FP16) on Llama-8B FFN decode and **2.5–3.2×** faster SmolLM2 decode on GeForce 940MX.
- **BitNet b1.58 Ternary (`W1.58A8`) & Dual-Basis 1-Bit (`W1x2A8`)**:
  - Exact fused dual-plane AVX2 `vpshufb`, ARM64 NEON `vqtbl1q_u8`, and NVIDIA CUDA bit-plane kernels (`w158a8_linear_packed`, `w1x2a8_linear_packed`) that quantize and build lookup tables/bit-planes once per forward pass.
  - Row-chunked `pack_ternary_with_alpha` (per-row MSE-optimal threshold search, ~2× lower MSE than 1-bit) and `pack_dual_basis` (alternating 2×2 least squares with singular-row fallback, ~3.1× lower MSE than 1-bit).
- **SOTA Conversion & Fast LLM Decoding**:
  - OneBit/ARB-LLM `pack_svid_1bit` row-column binary decomposition (`--svid` in `bitorch convert`).
  - Activation-aware diagonal-Hessian calibration (`calib_inputs`) in `quantize_model_1bit`.
  - `PackedBitLinear.dequantize()` and full `to_bayes()` / `to_binary_lora()` support across all five precision modes (`w1a1`, `w1a8`, `w158a8`, `w1x2a8`, `w1a32`).
  - Cached RoPE `(cos, sin)` tables and pre-allocated static KV-cache in `BitLlamaForCausalLM.generate()`.
- **Cross-Platform Hardware Backends**:
  - Architecture-aware CMake flags for `x86_64` (AVX-512 / AVX2), `aarch64`/`arm64` (NEON), generic targets, and `-DBITORCH_PORTABLE=ON`.
  - Native **AVX-512 `VPOPCNTDQ`** (`_mm512_popcnt_epi64`) path in `bgemm_cpu`.
  - Native **ARM64 NEON** (`vcntq_u8` popcount and `vqtbl1q_u8` 16-row LUT) paths for `W1A1`, `W1A8`, `W1.58A8`, and `W1x2A8`.
  - Transparent PyTorch fallbacks for Apple MPS, Intel XPU, and other non-CPU/CUDA devices.
- **Competitor Benchmark Suite & Charts**:
  - Added `benchmarks/python/bench_competitors.py` and `benchmarks/python/plot_competitors.py` comparing BiTorch against PyTorch FP32 (MKL/cuBLAS), FP16 (cuBLAS), `torch.ao` INT8 (FBGEMM), PyTorch STE-BNN, Larq/Bi-Real Net ResNet-18 Conv2d stages, and `SmolLM2-135M-Instruct` end-to-end generation.

### Fixed
- Fixed `grid.y` overflow on CUDA kernels when `M` exceeds `65535 * tile_m` by chunking `M` in host dispatch loops.
- Fixed uncoalesced strided `B_packed` global loads in `w1a32_gemm_cuda` via cooperative shared-memory tiling.
- Replaced 3 separate CUDA scratch allocations in `w1a8_linear_packed` with a single combined stream-ordered flat allocation (multi-stream safe, zero permanent VRAM retention, zero static-destruction-order hazard).
- Fixed singular 2×2 determinant blowup in `pack_dual_basis` on constant/all-zero weight rows.
- Cleared `_rope_cache` on `BitLlamaForCausalLM._apply()` device transitions and added clear validation when combining `lora_rank > 0` with ternary/dual-basis modes.
- Eliminated all C++/CUDA compiler warnings across `sm_50`, `sm_75`, `sm_80`, and `sm_90`.

## [1.0.0] - 2026-12-25

- Initial release with AVX2/POPCNT table-lookup CPU kernels, CUDA warp-ballot + tiled `__popc` kernels, `W1A1`/`W1A8`/`W1A32`/INT8 vocab head, Binary RetNet 2.0, BayesBiNN 2.0, Binary-LoRA, LOMO-Bop, BiLOZO, BiPEPITA, and Hugging Face 1-bit CLI.
