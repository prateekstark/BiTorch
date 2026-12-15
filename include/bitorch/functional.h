#pragma once

#include <torch/torch.h>
#include "bitorch/config.h"

namespace bitorch {
namespace functional {

/// Binarize tensor with Straight-Through Estimator (autograd-enabled).
/// Forward: sign(x) in {-1, +1} (with sign(0) = +1).
/// Backward: STE derivative according to `ste_type`.
torch::Tensor sign_ste(
    const torch::Tensor& input,
    STEType ste_type = STEType::ApproxSign);

/// Autograd-enabled Binary Linear layer:
///   y = (sign(x) @ sign(W)^T) * alpha + bias
/// Uses AVX2/POPCNT XNOR-POPCNT GEMM on CPU and __popc GEMM on CUDA for forward,
/// and fused STE kernels for backward!
torch::Tensor binary_linear(
    const torch::Tensor& input,
    const torch::Tensor& weight,
    const c10::optional<torch::Tensor>& bias = c10::nullopt,
    bool weight_scale = true,
    STEType ste_type = STEType::ApproxSign);

/// Fast inference-only Binary Linear using pre-packed 1-bit weights & cached alpha.
/// Zero weight-quantization overhead and 32x smaller weight footprint.
torch::Tensor binary_linear_packed(
    const torch::Tensor& input,
    const torch::Tensor& weight_packed,
    int64_t in_features,
    const c10::optional<torch::Tensor>& alpha = c10::nullopt,
    const c10::optional<torch::Tensor>& bias = c10::nullopt);

/// Autograd-enabled Binary Conv2d:
///   y = conv2d(sign(x), sign(W)) * alpha + bias
/// Uses fused 1-bit im2col + XNOR-POPCNT GEMM for forward and fused STE backward.
torch::Tensor binary_conv2d(
    const torch::Tensor& input,
    const torch::Tensor& weight,
    const c10::optional<torch::Tensor>& bias = c10::nullopt,
    int64_t stride_h = 1, int64_t stride_w = 1,
    int64_t pad_h = 0, int64_t pad_w = 0,
    int64_t dil_h = 1, int64_t dil_w = 1,
    bool weight_scale = true,
    STEType ste_type = STEType::ApproxSign);

/// Fast inference-only Binary Conv2d using pre-packed 1-bit weights & cached alpha.
torch::Tensor binary_conv2d_packed(
    const torch::Tensor& input,
    const torch::Tensor& weight_packed,
    int64_t out_channels, int64_t kH, int64_t kW,
    int64_t stride_h = 1, int64_t stride_w = 1,
    int64_t pad_h = 0, int64_t pad_w = 0,
    int64_t dil_h = 1, int64_t dil_w = 1,
    const c10::optional<torch::Tensor>& alpha = c10::nullopt,
    const c10::optional<torch::Tensor>& bias = c10::nullopt);

} // namespace functional
} // namespace bitorch
