#pragma once

#include <torch/torch.h>
#include <cstdint>
#include <vector>
#include "bitorch/config.h"

namespace bitorch {
namespace kernels {

// ============================================================================
// CPU Kernels (AVX2 + POPCNT + OpenMP)
// ============================================================================

/// Pack FP32 matrix [rows, cols] into uint64_t bit-packed [rows, ceil(cols/64)].
/// Bit k of word w is 1 iff x[r, 64*w + k] >= 0.0f. Unused tail bits are 0.
void pack_bits_cpu(
    const float* input,
    uint64_t* output,
    int64_t rows,
    int64_t cols);

/// Fused pack + L1 row-mean alpha computation for weights [out_features, in_features].
/// alpha[r] = (1 / in_features) * sum_k |W[r, k]|.
void pack_bits_with_alpha_cpu(
    const float* input,
    uint64_t* output,
    float* alpha,
    int64_t rows,
    int64_t cols);

/// Unpack uint64_t bit-packed [rows, ceil(cols/64)] back to FP32 {-1.0f, +1.0f}.
void unpack_bits_cpu(
    const uint64_t* input,
    float* output,
    int64_t rows,
    int64_t cols);

/// Transpose a bit matrix: [rows, ceil(cols/64)] -> [cols, ceil(rows/64)] (tail bits are 0).
void transpose_bits_cpu(
    const uint64_t* input,
    uint64_t* output,
    int64_t rows,
    int64_t cols);

/// XNOR-POPCNT GEMM on CPU:
///   C[m, n] = alpha[n] * (K - 2 * popcount(A_packed[m, :] ^ B_packed[n, :])) + bias[n]
/// where:
///   A_packed: [M, K_words] (uint64_t)
///   B_packed: [N, K_words] (uint64_t) — note transposed layout (N rows of K_words)
///   C:        [M, N] (float)
///   alpha:    optional [N] scaling factors (nullptr => 1.0f)
///   bias:     optional [N] bias terms (nullptr => 0.0f)
/// Blocks of activation rows look up Hamming distances for 32 weight rows at a time;
/// batches of a few rows use a Harley-Seal popcount instead.
void bgemm_cpu(
    const uint64_t* A_packed,
    const uint64_t* B_packed,
    float* C,
    const float* alpha,
    const float* bias,
    int64_t M,
    int64_t N,
    int64_t K);

/// W1A32 GEMM on CPU (FP32 activations A x 1-bit packed weights B):
///   C[m, n] = alpha[n] * sum_k (A[m, k] * sign(B_packed[n, k])) + bias[n]
/// Signed sums of 3 activations are tabulated once per row and selected by weight bits.
void w1a32_gemm_cpu(
    const float* A,
    const uint64_t* B_packed,
    float* C,
    const float* alpha,
    const float* bias,
    int64_t M,
    int64_t N,
    int64_t K);

/// High-performance BitNet W1A8 GEMM on CPU (INT8 per-token quantized A x 1-bit packed B):
///   C[m, n] = (s_m * alpha[n]) * sum_k (Q_int8[m, k] * sign(B_packed[n, k])) + bias[n]
/// The integer dot product is exact: sums of 4 activations are tabulated and selected by weight bits.
void w1a8_gemm_cpu(
    const float* A,
    const uint64_t* B_packed,
    float* C,
    const float* alpha,
    const float* bias,
    int64_t M,
    int64_t N,
    int64_t K);

/// BitNet b1.58 Ternary W1.58A8 GEMM on CPU (INT8 per-token A x ternary weights in {-1, 0, +1}):
///   W[n, k] = B_pos[n, k] - B_neg[n, k] in {-1, 0, +1}
///   C[m, n] = (s_m * alpha[n]) * sum_k (Q_int8[m, k] * W[n, k]) + bias[n]
/// Quantizes and builds LUT tables ONCE, evaluating both bit-planes against L1-resident tables.
void w158a8_gemm_cpu(
    const float* A,
    const uint64_t* B_pos,
    const uint64_t* B_neg,
    float* C,
    const float* alpha,
    const float* bias,
    int64_t M,
    int64_t N,
    int64_t K);

/// Dual-basis 1-bit W1x2A8 GEMM on CPU (BiLLM / ARB-LLM residual 2-basis binary):
///   C[m, n] = s_m * (alpha1[n] * dot(Q_m, sign(B1[n])) + alpha2[n] * dot(Q_m, sign(B2[n]))) + bias[n]
/// Quantizes and builds LUT tables ONCE, evaluating both binary bases in a single fused pass.
void w1x2a8_gemm_cpu(
    const float* A,
    const uint64_t* B1_packed,
    const uint64_t* B2_packed,
    float* C,
    const float* alpha1,
    const float* alpha2,
    const float* bias,
    int64_t M,
    int64_t N,
    int64_t K);

/// Symmetric per-row INT8 quantization of W [N, K] into the padded layout of w8_gemm_cpu.
void quantize_int8_cpu(const float* W, int8_t* W_q, float* scale, int64_t N, int64_t K);

/// INT8-weight GEMM on CPU, for the vocabulary head of language models:
///   C[m, n] = scale[n] * sum_k (A[m, k] * W[n, k])
/// W: [N, ceil(K/16)*16] INT8 in [-127, 127], padded with zeros. Activations are quantized to
/// (up to) 16 bits per row, so nearly all of the rounding error comes from the weights.
void w8_gemm_cpu(
    const float* A,
    const int8_t* W,
    const float* scale,
    float* C,
    int64_t M,
    int64_t N,
    int64_t K);

/// High-performance Binary Conv2d forward on CPU using fused 1-bit im2col + BGEMM.
/// Supports arbitrary NCHW inputs, stride, padding, dilation, pre-packed weights.
/// input:    [B, C_in, H, W] (FP32)
/// w_packed: [C_out, ceil((C_in * kH * kW) / 64)] (uint64_t)
/// alpha:    optional [C_out] (FP32)
/// bias:     optional [C_out] (FP32)
/// output:   [B, C_out, H_out, W_out] (FP32)
void bconv2d_forward_cpu(
    const float* input,
    const uint64_t* w_packed,
    const float* alpha,
    const float* bias,
    float* output,
    int64_t B, int64_t C_in, int64_t H, int64_t W,
    int64_t C_out, int64_t kH, int64_t kW,
    int64_t stride_h, int64_t stride_w,
    int64_t pad_h, int64_t pad_w,
    int64_t dil_h, int64_t dil_w);

/// Fused sign(x) forward on CPU (AVX2): out[i] = x[i] >= 0 ? 1.0f : -1.0f
void sign_forward_cpu(const float* x, float* out, int64_t n);

/// Fused STE backward on CPU (AVX2): grad_x[i] = grad_out[i] * d_ste(x[i])
void ste_backward_cpu(
    const float* grad_out,
    const float* x,
    float* grad_x,
    int64_t n,
    STEType ste_type);

/// Fused row-wise scale: out[m, n] = in[m, n] * scale[n] (AVX2 + OpenMP)
void scale_cols_cpu(
    const float* input,
    const float* scale,
    float* output,
    int64_t M,
    int64_t N);

/// BinaryLinear backward on CPU, from the bits packed in the forward pass:
///   grad_input  = (grad_out * alpha) @ sign(W) * d_ste(input)
///   grad_weight = (grad_out * alpha)^T @ sign(input)
/// Both products are W1A32 GEMMs against bit-transposed operands (no FP32 sign matrices).
void blinear_backward_cpu(
    const torch::Tensor& grad_output,
    const torch::Tensor& input,
    const torch::Tensor& input_packed,
    const torch::Tensor& weight_packed,
    const torch::Tensor& alpha,
    STEType ste_type,
    bool needs_input_grad,
    bool needs_weight_grad,
    torch::Tensor& grad_input,
    torch::Tensor& grad_weight);

/// CPU backend of packed_linear_vjp for a [M, N] FP32 gradient (alpha already applied).
torch::Tensor packed_linear_vjp_cpu(
    const torch::Tensor& grad_out,
    const torch::Tensor& weight_packed,
    int64_t in_features);

// ============================================================================
// CUDA Kernels (Warp-Ballot Pack + Shared-Memory Tiled __popc GEMM)
// ============================================================================
#ifdef BITORCH_WITH_CUDA

/// Pack FP32 [rows, cols] -> uint32_t [rows, ceil(cols/32)] using __ballot_sync.
void pack_bits_cuda(
    const float* input,
    uint32_t* output,
    int64_t rows,
    int64_t cols);

/// Fused pack + L1 alpha on CUDA.
void pack_bits_with_alpha_cuda(
    const float* input,
    uint32_t* output,
    float* alpha,
    int64_t rows,
    int64_t cols);

/// Unpack uint32_t [rows, ceil(cols/32)] -> FP32 {-1, +1} on CUDA.
void unpack_bits_cuda(
    const uint32_t* input,
    float* output,
    int64_t rows,
    int64_t cols);

/// Shared-memory tiled XNOR-POPCNT (__popc) GEMM on CUDA:
///   C[m, n] = alpha[n] * (K - 2 * popc(A[m,:] ^ B[n,:])) + bias[n]
void bgemm_cuda(
    const uint32_t* A_packed,
    const uint32_t* B_packed,
    float* C,
    const float* alpha,
    const float* bias,
    int64_t M,
    int64_t N,
    int64_t K);

/// Shared-memory tiled W1A32 GEMM on CUDA (FP32 A x 1-bit packed B):
///   C[m, n] = alpha[n] * sum_k (A[m, k] * sign(B_packed[n, k])) + bias[n]
void w1a32_gemm_cuda(
    const float* A,
    const uint32_t* B_packed,
    float* C,
    const float* alpha,
    const float* bias,
    int64_t M,
    int64_t N,
    int64_t K);

/// BitNet W1A8 GEMM on CUDA (INT8 per-token quantized A x 1-bit packed B).
/// Activations are split into 8 bit planes so that every 32 MACs take 8 __popc instructions.
/// Scratch: planes [M, 8, words(K)], q_sums [M], scales [M].
void w1a8_gemm_cuda(
    const float* A,
    uint32_t* planes_scratch,
    int32_t* q_sums_scratch,
    float* scales_scratch,
    const uint32_t* B_packed,
    float* C,
    const float* alpha,
    const float* bias,
    int64_t M,
    int64_t N,
    int64_t K);

/// BitNet b1.58 Ternary W1.58A8 GEMM on CUDA (INT8 per-token A x ternary weights in {-1, 0, +1}).
/// Quantizes activations into 8 bit-planes ONCE and evaluates popc(plane & B_pos) - popc(plane & B_neg).
void w158a8_gemm_cuda(
    const float* A,
    uint32_t* planes_scratch,
    int32_t* q_sums_scratch,
    float* scales_scratch,
    const uint32_t* B_pos,
    const uint32_t* B_neg,
    float* C,
    const float* alpha,
    const float* bias,
    int64_t M,
    int64_t N,
    int64_t K);

/// Dual-basis 1-bit W1x2A8 GEMM on CUDA (BiLLM / ARB-LLM residual 2-basis binary).
/// Quantizes activations into 8 bit-planes ONCE and evaluates both binary bases in a single pass.
void w1x2a8_gemm_cuda(
    const float* A,
    uint32_t* planes_scratch,
    int32_t* q_sums_scratch,
    float* scales_scratch,
    const uint32_t* B1_packed,
    const uint32_t* B2_packed,
    float* C,
    const float* alpha1,
    const float* alpha2,
    const float* bias,
    int64_t M,
    int64_t N,
    int64_t K);

/// INT8-weight GEMM on CUDA with FP32 activations: C[m, n] = scale[n] * sum_k (A[m, k] * W[n, k]).
/// W: [ceil(N/32), ceil(K/4), 32] words; word [p, w, r] holds weights 4w..4w+3 of row 32p + r.
void w8_gemm_cuda(
    const float* A,
    const uint32_t* W,
    const float* scale,
    float* C,
    int64_t M,
    int64_t N,
    int64_t K);

/// CUDA Binary Conv2d forward using fused bit-im2col + bgemm_cuda.
void bconv2d_forward_cuda(
    const float* input,
    const uint32_t* w_packed,
    const float* alpha,
    const float* bias,
    float* output,
    int64_t B, int64_t C_in, int64_t H, int64_t W,
    int64_t C_out, int64_t kH, int64_t kW,
    int64_t stride_h, int64_t stride_w,
    int64_t pad_h, int64_t pad_w,
    int64_t dil_h, int64_t dil_w);

/// Fused sign forward on CUDA.
void sign_forward_cuda(const float* x, float* out, int64_t n);

/// Fused STE backward on CUDA.
void ste_backward_cuda(
    const float* grad_out,
    const float* x,
    float* grad_x,
    int64_t n,
    STEType ste_type);

/// In-place 1-bit Bop bitwise XOR flipper on CUDA (returns total flipped bits).
int64_t bop_flip_packed_cuda(
    uint32_t* w_packed,
    float* momentum,
    const float* delta_w,
    int64_t rows,
    int64_t cols,
    float gamma,
    float threshold);

#endif // BITORCH_WITH_CUDA

// ============================================================================
// High-Level Tensor Dispatch Helpers (CPU & CUDA)
// ============================================================================

/// Pack a 2D (or flattened) FP32 torch::Tensor along its last dimension.
/// Returns a contiguous int64 (CPU) or int32 (CUDA) packed tensor.
torch::Tensor pack_tensor(const torch::Tensor& input);

/// Fused pack + L1 alpha along last dimension. Returns {packed, alpha}.
std::pair<torch::Tensor, torch::Tensor> pack_tensor_with_alpha(const torch::Tensor& input);

/// Unpack a bit-packed tensor back to FP32 {-1, +1} of shape [rows, orig_cols].
torch::Tensor unpack_tensor(const torch::Tensor& packed, int64_t orig_cols);

/// Unified BGEMM dispatch for CPU (int64-backed uint64_t) and CUDA (int32-backed uint32_t).
torch::Tensor bgemm(
    const torch::Tensor& a_packed,
    const torch::Tensor& b_packed,
    int64_t K,
    const c10::optional<torch::Tensor>& alpha = c10::nullopt,
    const c10::optional<torch::Tensor>& bias = c10::nullopt);

/// Unified W1A32 GEMM dispatch (FP32 input [..., K] x 1-bit packed weight [N, K_words]).
torch::Tensor w1a32_linear_packed(
    const torch::Tensor& input,
    const torch::Tensor& weight_packed,
    int64_t in_features,
    const c10::optional<torch::Tensor>& alpha = c10::nullopt,
    const c10::optional<torch::Tensor>& bias = c10::nullopt);

/// Unified BitNet W1A8 GEMM dispatch (per-token INT8 activations x 1-bit packed weights).
torch::Tensor w1a8_linear_packed(
    const torch::Tensor& input,
    const torch::Tensor& weight_packed,
    int64_t in_features,
    const c10::optional<torch::Tensor>& alpha = c10::nullopt,
    const c10::optional<torch::Tensor>& bias = c10::nullopt);

/// Unified BitNet b1.58 Ternary W1.58A8 GEMM dispatch (per-token INT8 A x ternary {pos, neg}).
torch::Tensor w158a8_linear_packed(
    const torch::Tensor& input,
    const torch::Tensor& pos_packed,
    const torch::Tensor& neg_packed,
    int64_t in_features,
    const c10::optional<torch::Tensor>& alpha = c10::nullopt,
    const c10::optional<torch::Tensor>& bias = c10::nullopt);

/// Unified Dual-Basis 1-bit W1x2A8 GEMM dispatch (per-token INT8 A x (alpha1*B1 + alpha2*B2)).
torch::Tensor w1x2a8_linear_packed(
    const torch::Tensor& input,
    const torch::Tensor& w1_packed,
    const torch::Tensor& w2_packed,
    int64_t in_features,
    const torch::Tensor& alpha1,
    const torch::Tensor& alpha2,
    const c10::optional<torch::Tensor>& bias = c10::nullopt);

/// Quantize a CPU weight [N, K] of any floating dtype for int8_linear. Returns {weight_q, scale}.
std::pair<torch::Tensor, torch::Tensor> quantize_int8(const torch::Tensor& weight);

/// INT8-weight linear (inference only): input [..., in_features] -> [..., scale.numel()].
/// weight_q is INT8 [N, ceil(K/16)*16] on CPU, INT32 [ceil(N/32), ceil(K/4), 32] on CUDA.
torch::Tensor int8_linear(
    const torch::Tensor& input,
    const torch::Tensor& weight_q,
    const torch::Tensor& scale,
    int64_t in_features);

/// Gradient of a packed linear layer w.r.t. its input: (grad_out * alpha) @ sign(W).
/// grad_out: [..., N] FP32, weight_packed: [N, words(in_features)]. Returns [..., in_features].
torch::Tensor packed_linear_vjp(
    const torch::Tensor& grad_out,
    const torch::Tensor& weight_packed,
    int64_t in_features,
    const c10::optional<torch::Tensor>& alpha = c10::nullopt);

/// Unified BinaryLinear forward (from FP32 input + pre-packed weight).
torch::Tensor blinear_forward_packed(
    const torch::Tensor& input,
    const torch::Tensor& weight_packed,
    int64_t in_features,
    const c10::optional<torch::Tensor>& alpha = c10::nullopt,
    const c10::optional<torch::Tensor>& bias = c10::nullopt);

/// Unified BinaryConv2d forward (from FP32 input + pre-packed weight).
torch::Tensor bconv2d_forward_packed(
    const torch::Tensor& input,
    const torch::Tensor& weight_packed,
    int64_t C_out, int64_t kH, int64_t kW,
    int64_t stride_h, int64_t stride_w,
    int64_t pad_h, int64_t pad_w,
    int64_t dil_h, int64_t dil_w,
    const c10::optional<torch::Tensor>& alpha = c10::nullopt,
    const c10::optional<torch::Tensor>& bias = c10::nullopt);

/// In-place 1-bit Bop bitwise XOR weight flipper (CPU & CUDA).
/// Updates momentum <- (1 - gamma) * momentum + gamma * delta_w and flips
/// bits in w_packed when |momentum| >= threshold and momentum * w_sign > 0.
int64_t bop_flip_packed(
    torch::Tensor& w_packed,
    torch::Tensor& momentum,
    const torch::Tensor& delta_w,
    int64_t in_features,
    double gamma,
    double threshold);

/// Zero-autograd Pure-Bit Hebbian-FF + in-place 1-bit Bop step (CPU & CUDA).
/// Returns {next_pos_bin, next_neg_bin, g_pos_mean, g_neg_mean, num_flips}.
std::tuple<torch::Tensor, torch::Tensor, double, double, int64_t> hebbian_ff_bop_step(
    const torch::Tensor& x_pos,
    const torch::Tensor& x_neg,
    torch::Tensor& w_packed,
    torch::Tensor& momentum,
    const c10::optional<torch::Tensor>& alpha,
    c10::optional<torch::Tensor> bias,
    int64_t in_features,
    double beta,
    double gamma,
    double threshold,
    double lr_bias);

} // namespace kernels
} // namespace bitorch
