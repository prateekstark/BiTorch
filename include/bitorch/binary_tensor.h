#pragma once

#include <torch/torch.h>
#include <vector>
#include "bitorch/config.h"

namespace bitorch {

/// Compact 1-bit packed tensor representation supporting CPU (uint64) and CUDA (uint32).
/// Provides up to 32x memory compression compared to FP32 tensors.
class BinaryTensor {
public:
    BinaryTensor() = default;

    /// Pack a floating-point tensor along its last dimension into 1-bit storage.
    static BinaryTensor pack(const torch::Tensor& tensor, bool compute_alpha = false);

    /// Construct directly from pre-packed storage and metadata.
    BinaryTensor(
        torch::Tensor packed_data,
        std::vector<int64_t> original_shape,
        c10::optional<torch::Tensor> alpha = c10::nullopt);

    /// Unpack back to FP32 tensor with values in {-1, +1} (optionally scaled by alpha).
    torch::Tensor unpack(bool apply_alpha = false) const;

    /// Move packed tensor (and alpha) to target device (CPU <-> CUDA, repacking word width if needed).
    BinaryTensor to(torch::Device device) const;

    const torch::Tensor& packed_data() const { return packed_; }
    const std::vector<int64_t>& shape() const { return original_shape_; }
    const c10::optional<torch::Tensor>& alpha() const { return alpha_; }
    torch::Device device() const { return packed_.device(); }
    bool defined() const { return packed_.defined(); }

    /// Logical number of binary elements.
    int64_t numel() const;

    /// Actual packed storage size in bytes.
    int64_t memory_bytes() const;

    /// Equivalent FP32 storage size in bytes.
    int64_t fp32_memory_bytes() const { return numel() * 4; }

    /// Compression ratio vs FP32 (approaches 32.0x).
    double compression_ratio() const;

private:
    torch::Tensor packed_;
    std::vector<int64_t> original_shape_;
    c10::optional<torch::Tensor> alpha_;
};

} // namespace bitorch
