#include "bitorch/binary_tensor.h"
#include "bitorch/kernels.h"

#include <numeric>
#include <stdexcept>

namespace bitorch {
namespace kernels {

torch::Tensor pack_tensor(const torch::Tensor& input) {
    TORCH_CHECK(input.dtype() == torch::kFloat32, "BiTorch pack_tensor expects float32 tensor");
    TORCH_CHECK(input.dim() >= 1 && input.size(-1) > 0, "BiTorch pack_tensor expects non-empty last dimension");
    auto contig = input.contiguous();
    const int64_t cols = contig.size(-1);
    const int64_t rows = contig.numel() / cols;

    if (contig.is_cuda()) {
#ifdef BITORCH_WITH_CUDA
        const int64_t k_words = num_words_u32(cols);
        auto out = torch::empty(
            {rows, k_words},
            torch::TensorOptions().dtype(torch::kInt32).device(contig.device()));
        pack_bits_cuda(
            contig.data_ptr<float>(),
            reinterpret_cast<uint32_t*>(out.data_ptr<int32_t>()),
            rows, cols);
        return out;
#else
        TORCH_CHECK(false, "BiTorch was compiled without CUDA support");
#endif
    } else {
        const int64_t k_words = num_words_u64(cols);
        auto out = torch::empty(
            {rows, k_words},
            torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU));
        pack_bits_cpu(
            contig.data_ptr<float>(),
            reinterpret_cast<uint64_t*>(out.data_ptr<int64_t>()),
            rows, cols);
        return out;
    }
}

std::pair<torch::Tensor, torch::Tensor> pack_tensor_with_alpha(const torch::Tensor& input) {
    TORCH_CHECK(input.dtype() == torch::kFloat32, "BiTorch pack_tensor_with_alpha expects float32 tensor");
    auto contig = input.contiguous();
    const int64_t cols = contig.size(-1);
    const int64_t rows = contig.numel() / cols;

    auto alpha = torch::empty(
        {rows},
        torch::TensorOptions().dtype(torch::kFloat32).device(contig.device()));

    if (contig.is_cuda()) {
#ifdef BITORCH_WITH_CUDA
        const int64_t k_words = num_words_u32(cols);
        auto out = torch::empty(
            {rows, k_words},
            torch::TensorOptions().dtype(torch::kInt32).device(contig.device()));
        pack_bits_with_alpha_cuda(
            contig.data_ptr<float>(),
            reinterpret_cast<uint32_t*>(out.data_ptr<int32_t>()),
            alpha.data_ptr<float>(),
            rows, cols);
        return {out, alpha};
#else
        TORCH_CHECK(false, "BiTorch was compiled without CUDA support");
#endif
    } else {
        const int64_t k_words = num_words_u64(cols);
        auto out = torch::empty(
            {rows, k_words},
            torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU));
        pack_bits_with_alpha_cpu(
            contig.data_ptr<float>(),
            reinterpret_cast<uint64_t*>(out.data_ptr<int64_t>()),
            alpha.data_ptr<float>(),
            rows, cols);
        return {out, alpha};
    }
}

torch::Tensor unpack_tensor(const torch::Tensor& packed, int64_t orig_cols) {
    auto contig = packed.contiguous();
    const int64_t rows = contig.size(0);
    auto out = torch::empty(
        {rows, orig_cols},
        torch::TensorOptions().dtype(torch::kFloat32).device(contig.device()));

    if (contig.is_cuda()) {
#ifdef BITORCH_WITH_CUDA
        TORCH_CHECK(contig.dtype() == torch::kInt32, "CUDA packed tensor must be int32");
        unpack_bits_cuda(
            reinterpret_cast<const uint32_t*>(contig.data_ptr<int32_t>()),
            out.data_ptr<float>(),
            rows, orig_cols);
#else
        TORCH_CHECK(false, "BiTorch was compiled without CUDA support");
#endif
    } else {
        TORCH_CHECK(contig.dtype() == torch::kInt64, "CPU packed tensor must be int64");
        unpack_bits_cpu(
            reinterpret_cast<const uint64_t*>(contig.data_ptr<int64_t>()),
            out.data_ptr<float>(),
            rows, orig_cols);
    }
    return out;
}

torch::Tensor bgemm(
    const torch::Tensor& a_packed,
    const torch::Tensor& b_packed,
    int64_t K,
    const c10::optional<torch::Tensor>& alpha,
    const c10::optional<torch::Tensor>& bias) {
    TORCH_CHECK(a_packed.device() == b_packed.device(), "bgemm: a_packed and b_packed must be on the same device");
    auto a = a_packed.contiguous();
    auto b = b_packed.contiguous();
    const int64_t M = a.size(0);
    const int64_t N = b.size(0);

    auto out = torch::empty(
        {M, N},
        torch::TensorOptions().dtype(torch::kFloat32).device(a.device()));

    torch::Tensor alpha_c, bias_c;
    const float* alpha_ptr = nullptr;
    const float* bias_ptr = nullptr;
    if (alpha.has_value() && alpha->defined()) {
        alpha_c = alpha->contiguous();
        alpha_ptr = alpha_c.data_ptr<float>();
    }
    if (bias.has_value() && bias->defined()) {
        bias_c = bias->contiguous();
        bias_ptr = bias_c.data_ptr<float>();
    }

    if (a.is_cuda()) {
#ifdef BITORCH_WITH_CUDA
        TORCH_CHECK(a.dtype() == torch::kInt32 && b.dtype() == torch::kInt32,
                    "CUDA bgemm expects int32 packed tensors");
        bgemm_cuda(
            reinterpret_cast<const uint32_t*>(a.data_ptr<int32_t>()),
            reinterpret_cast<const uint32_t*>(b.data_ptr<int32_t>()),
            out.data_ptr<float>(),
            alpha_ptr, bias_ptr, M, N, K);
#else
        TORCH_CHECK(false, "BiTorch was compiled without CUDA support");
#endif
    } else {
        TORCH_CHECK(a.dtype() == torch::kInt64 && b.dtype() == torch::kInt64,
                    "CPU bgemm expects int64 packed tensors");
        bgemm_cpu(
            reinterpret_cast<const uint64_t*>(a.data_ptr<int64_t>()),
            reinterpret_cast<const uint64_t*>(b.data_ptr<int64_t>()),
            out.data_ptr<float>(),
            alpha_ptr, bias_ptr, M, N, K);
    }
    return out;
}

torch::Tensor w1a32_linear_packed(
    const torch::Tensor& input,
    const torch::Tensor& weight_packed,
    int64_t in_features,
    const c10::optional<torch::Tensor>& alpha,
    const c10::optional<torch::Tensor>& bias) {
    TORCH_CHECK(input.dtype() == torch::kFloat32, "w1a32_linear_packed expects float32 input");
    TORCH_CHECK(input.device() == weight_packed.device(), "w1a32_linear_packed: device mismatch");
    TORCH_CHECK(input.size(-1) == in_features,
                "Input last dim (", input.size(-1), ") != in_features (", in_features, ")");
    auto in_2d = input.contiguous().view({-1, in_features});
    auto w_c = weight_packed.contiguous();
    const int64_t M = in_2d.size(0);
    const int64_t N = w_c.size(0);

    auto out_2d = torch::empty(
        {M, N},
        torch::TensorOptions().dtype(torch::kFloat32).device(in_2d.device()));

    torch::Tensor alpha_c, bias_c;
    const float* alpha_ptr = nullptr;
    const float* bias_ptr = nullptr;
    if (alpha.has_value() && alpha->defined()) {
        alpha_c = alpha->contiguous();
        alpha_ptr = alpha_c.data_ptr<float>();
    }
    if (bias.has_value() && bias->defined()) {
        bias_c = bias->contiguous();
        bias_ptr = bias_c.data_ptr<float>();
    }

    if (in_2d.is_cuda()) {
#ifdef BITORCH_WITH_CUDA
        TORCH_CHECK(w_c.dtype() == torch::kInt32, "CUDA packed weight must be int32");
        w1a32_gemm_cuda(
            in_2d.data_ptr<float>(),
            reinterpret_cast<const uint32_t*>(w_c.data_ptr<int32_t>()),
            out_2d.data_ptr<float>(),
            alpha_ptr, bias_ptr, M, N, in_features);
#else
        TORCH_CHECK(false, "BiTorch compiled without CUDA");
#endif
    } else {
        TORCH_CHECK(w_c.dtype() == torch::kInt64, "CPU packed weight must be int64");
        w1a32_gemm_cpu(
            in_2d.data_ptr<float>(),
            reinterpret_cast<const uint64_t*>(w_c.data_ptr<int64_t>()),
            out_2d.data_ptr<float>(),
            alpha_ptr, bias_ptr, M, N, in_features);
    }

    std::vector<int64_t> out_shape(input.sizes().begin(), input.sizes().end());
    out_shape.back() = N;
    return out_2d.view(out_shape);
}

torch::Tensor w1a8_linear_packed(
    const torch::Tensor& input,
    const torch::Tensor& weight_packed,
    int64_t in_features,
    const c10::optional<torch::Tensor>& alpha,
    const c10::optional<torch::Tensor>& bias) {
    TORCH_CHECK(input.dtype() == torch::kFloat32, "w1a8_linear_packed expects float32 input");
    TORCH_CHECK(input.device() == weight_packed.device(), "w1a8_linear_packed: device mismatch");
    TORCH_CHECK(input.size(-1) == in_features,
                "Input last dim (", input.size(-1), ") != in_features (", in_features, ")");
    auto in_2d = input.contiguous().view({-1, in_features});
    auto w_c = weight_packed.contiguous();
    const int64_t M = in_2d.size(0);
    const int64_t N = w_c.size(0);

    auto out_2d = torch::empty(
        {M, N},
        torch::TensorOptions().dtype(torch::kFloat32).device(in_2d.device()));

    torch::Tensor alpha_c, bias_c;
    const float* alpha_ptr = nullptr;
    const float* bias_ptr = nullptr;
    if (alpha.has_value() && alpha->defined()) {
        alpha_c = alpha->contiguous();
        alpha_ptr = alpha_c.data_ptr<float>();
    }
    if (bias.has_value() && bias->defined()) {
        bias_c = bias->contiguous();
        bias_ptr = bias_c.data_ptr<float>();
    }

    if (in_2d.is_cuda()) {
#ifdef BITORCH_WITH_CUDA
        TORCH_CHECK(w_c.dtype() == torch::kInt32, "CUDA packed weight must be int32");
        auto q_scratch = torch::empty({M, in_features}, torch::TensorOptions().dtype(torch::kInt8).device(in_2d.device()));
        auto s_scratch = torch::empty({M}, torch::TensorOptions().dtype(torch::kFloat32).device(in_2d.device()));
        w1a8_gemm_cuda(
            in_2d.data_ptr<float>(),
            q_scratch.data_ptr<int8_t>(),
            s_scratch.data_ptr<float>(),
            reinterpret_cast<const uint32_t*>(w_c.data_ptr<int32_t>()),
            out_2d.data_ptr<float>(),
            alpha_ptr, bias_ptr, M, N, in_features);
#else
        TORCH_CHECK(false, "BiTorch compiled without CUDA");
#endif
    } else {
        TORCH_CHECK(w_c.dtype() == torch::kInt64, "CPU packed weight must be int64");
        w1a8_gemm_cpu(
            in_2d.data_ptr<float>(),
            reinterpret_cast<const uint64_t*>(w_c.data_ptr<int64_t>()),
            out_2d.data_ptr<float>(),
            alpha_ptr, bias_ptr, M, N, in_features);
    }

    std::vector<int64_t> out_shape(input.sizes().begin(), input.sizes().end());
    out_shape.back() = N;
    return out_2d.view(out_shape);
}

torch::Tensor blinear_forward_packed(
    const torch::Tensor& input,
    const torch::Tensor& weight_packed,
    int64_t in_features,
    const c10::optional<torch::Tensor>& alpha,
    const c10::optional<torch::Tensor>& bias) {
    TORCH_CHECK(input.size(-1) == in_features,
                "Input last dim (", input.size(-1), ") != in_features (", in_features, ")");
    auto in_2d = input.contiguous().view({-1, in_features});
    auto a_packed = pack_tensor(in_2d);
    auto out_2d = bgemm(a_packed, weight_packed, in_features, alpha, bias);

    std::vector<int64_t> out_shape(input.sizes().begin(), input.sizes().end());
    out_shape.back() = weight_packed.size(0);
    return out_2d.view(out_shape);
}

torch::Tensor bconv2d_forward_packed(
    const torch::Tensor& input,
    const torch::Tensor& weight_packed,
    int64_t C_out, int64_t kH, int64_t kW,
    int64_t stride_h, int64_t stride_w,
    int64_t pad_h, int64_t pad_w,
    int64_t dil_h, int64_t dil_w,
    const c10::optional<torch::Tensor>& alpha,
    const c10::optional<torch::Tensor>& bias) {
    TORCH_CHECK(input.dim() == 4, "BinaryConv2d expects 4D NCHW input");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "BinaryConv2d expects float32 input");
    TORCH_CHECK(input.device() == weight_packed.device(), "BinaryConv2d input and weight_packed must be on the same device");
    auto in_c = input.contiguous();
    auto w_c = weight_packed.contiguous();

    const int64_t B = in_c.size(0);
    const int64_t C_in = in_c.size(1);
    const int64_t H = in_c.size(2);
    const int64_t W = in_c.size(3);
    const int64_t H_out = (H + 2 * pad_h - dil_h * (kH - 1) - 1) / stride_h + 1;
    const int64_t W_out = (W + 2 * pad_w - dil_w * (kW - 1) - 1) / stride_w + 1;
    TORCH_CHECK(H_out > 0 && W_out > 0, "BinaryConv2d invalid output spatial dimensions");

    auto out = torch::empty(
        {B, C_out, H_out, W_out},
        torch::TensorOptions().dtype(torch::kFloat32).device(in_c.device()));

    torch::Tensor alpha_c, bias_c;
    const float* alpha_ptr = nullptr;
    const float* bias_ptr = nullptr;
    if (alpha.has_value() && alpha->defined()) {
        alpha_c = alpha->contiguous();
        alpha_ptr = alpha_c.data_ptr<float>();
    }
    if (bias.has_value() && bias->defined()) {
        bias_c = bias->contiguous();
        bias_ptr = bias_c.data_ptr<float>();
    }

    if (in_c.is_cuda()) {
#ifdef BITORCH_WITH_CUDA
        bconv2d_forward_cuda(
            in_c.data_ptr<float>(),
            reinterpret_cast<const uint32_t*>(w_c.data_ptr<int32_t>()),
            alpha_ptr, bias_ptr, out.data_ptr<float>(),
            B, C_in, H, W, C_out, kH, kW,
            stride_h, stride_w, pad_h, pad_w, dil_h, dil_w);
#else
        TORCH_CHECK(false, "BiTorch was compiled without CUDA support");
#endif
    } else {
        bconv2d_forward_cpu(
            in_c.data_ptr<float>(),
            reinterpret_cast<const uint64_t*>(w_c.data_ptr<int64_t>()),
            alpha_ptr, bias_ptr, out.data_ptr<float>(),
            B, C_in, H, W, C_out, kH, kW,
            stride_h, stride_w, pad_h, pad_w, dil_h, dil_w);
    }
    return out;
}

} // namespace kernels

// ============================================================================
// BinaryTensor Implementation
// ============================================================================

BinaryTensor BinaryTensor::pack(const torch::Tensor& tensor, bool compute_alpha) {
    std::vector<int64_t> shape(tensor.sizes().begin(), tensor.sizes().end());
    if (compute_alpha) {
        auto [packed, alpha] = kernels::pack_tensor_with_alpha(tensor);
        return BinaryTensor(std::move(packed), std::move(shape), std::move(alpha));
    } else {
        auto packed = kernels::pack_tensor(tensor);
        return BinaryTensor(std::move(packed), std::move(shape), c10::nullopt);
    }
}

BinaryTensor::BinaryTensor(
    torch::Tensor packed_data,
    std::vector<int64_t> original_shape,
    c10::optional<torch::Tensor> alpha)
    : packed_(std::move(packed_data)),
      original_shape_(std::move(original_shape)),
      alpha_(std::move(alpha)) {}

torch::Tensor BinaryTensor::unpack(bool apply_alpha) const {
    TORCH_CHECK(defined(), "Cannot unpack undefined BinaryTensor");
    const int64_t cols = original_shape_.back();
    auto fp = kernels::unpack_tensor(packed_, cols);
    if (apply_alpha && alpha_.has_value() && alpha_->defined()) {
        fp = fp * alpha_->unsqueeze(-1);
    }
    return fp.view(original_shape_);
}

BinaryTensor BinaryTensor::to(torch::Device device) const {
    if (!defined() || packed_.device() == device) {
        return *this;
    }
    // Repack if crossing CPU (uint64) <-> CUDA (uint32) word boundary
    auto unpacked = unpack(false).to(device);
    auto new_packed = kernels::pack_tensor(unpacked);
    c10::optional<torch::Tensor> new_alpha = c10::nullopt;
    if (alpha_.has_value() && alpha_->defined()) {
        new_alpha = alpha_->to(device);
    }
    return BinaryTensor(std::move(new_packed), original_shape_, std::move(new_alpha));
}

int64_t BinaryTensor::numel() const {
    if (original_shape_.empty()) return 0;
    return std::accumulate(
        original_shape_.begin(), original_shape_.end(), int64_t(1), std::multiplies<int64_t>());
}

int64_t BinaryTensor::memory_bytes() const {
    if (!defined()) return 0;
    int64_t bytes = packed_.numel() * packed_.element_size();
    if (alpha_.has_value() && alpha_->defined()) {
        bytes += alpha_->numel() * alpha_->element_size();
    }
    return bytes;
}

double BinaryTensor::compression_ratio() const {
    const int64_t mem = memory_bytes();
    if (mem == 0) return 0.0;
    return static_cast<double>(fp32_memory_bytes()) / static_cast<double>(mem);
}

} // namespace bitorch
