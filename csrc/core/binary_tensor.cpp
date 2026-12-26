#include "bitorch/binary_tensor.h"
#include "bitorch/kernels.h"

#include <c10/core/DeviceGuard.h>

#include <algorithm>
#include <numeric>
#include <stdexcept>

namespace bitorch {
namespace kernels {

namespace {

/// Kernels launch on the *current* CUDA device, so make it the tensor's device.
c10::OptionalDeviceGuard cuda_guard(const torch::Tensor& t) {
    return c10::OptionalDeviceGuard(
        t.is_cuda() ? c10::optional<c10::Device>(t.device()) : c10::nullopt);
}

torch::Tensor as_float32(const torch::Tensor& t, const char* op) {
    TORCH_CHECK(t.is_floating_point(), op, ": expected a floating-point input, got ", t.dtype());
    return t.to(torch::kFloat32).contiguous();
}

/// Validate a bit-packed [rows, words(cols)] matrix; kernels index it without bounds checks.
torch::Tensor checked_packed(const torch::Tensor& t, int64_t cols, const char* op) {
    const bool cuda = t.is_cuda();
    TORCH_CHECK(t.dim() == 2, op, ": packed tensor must be 2D [rows, words]");
    TORCH_CHECK(t.dtype() == (cuda ? torch::kInt32 : torch::kInt64),
                op, ": packed tensor must be ", cuda ? "int32 on CUDA" : "int64 on CPU");
    const int64_t words = cuda ? num_words_u32(cols) : num_words_u64(cols);
    TORCH_CHECK(t.size(1) == words,
                op, ": packed tensor has ", t.size(1), " words per row, expected ", words,
                " for ", cols, " bits");
    return t.contiguous();
}

/// Validate an optional per-output vector (alpha / bias). Returns an undefined tensor if absent.
torch::Tensor checked_channel_vec(
    const c10::optional<torch::Tensor>& v, int64_t n, const torch::Tensor& like, const char* name) {
    if (!v.has_value() || !v->defined()) return {};
    TORCH_CHECK(v->numel() == n, name, " has ", v->numel(), " elements, expected ", n);
    TORCH_CHECK(v->device() == like.device(), name, " must be on ", like.device());
    return as_float32(*v, name);
}

const float* data_or_null(const torch::Tensor& t) {
    return t.defined() ? t.data_ptr<float>() : nullptr;
}

/// Shared shape/device/dtype handling for [..., K] x packed [N, K] -> [..., N] linear kernels.
template <typename Kernel>
torch::Tensor linear_packed(
    const char* op,
    const torch::Tensor& input,
    const torch::Tensor& weight_packed,
    int64_t in_features,
    const c10::optional<torch::Tensor>& alpha,
    const c10::optional<torch::Tensor>& bias,
    Kernel&& kernel) {
    TORCH_CHECK(input.device() == weight_packed.device(), op, ": input and weight device mismatch");
    TORCH_CHECK(input.dim() >= 1 && input.size(-1) == in_features,
                op, ": input last dim (", input.size(-1), ") != in_features (", in_features, ")");
    auto w = checked_packed(weight_packed, in_features, op);
    const int64_t N = w.size(0);
    auto alpha_c = checked_channel_vec(alpha, N, w, "alpha");
    auto bias_c = checked_channel_vec(bias, N, w, "bias");
    auto guard = cuda_guard(w);

    auto in_2d = as_float32(input, op).view({-1, in_features});
    auto out = kernel(in_2d, w, alpha_c, bias_c);

    std::vector<int64_t> out_shape(input.sizes().begin(), input.sizes().end());
    out_shape.back() = N;
    return out.view(out_shape).to(input.dtype());
}

} // anonymous namespace

torch::Tensor pack_tensor(const torch::Tensor& input) {
    TORCH_CHECK(input.dim() >= 1 && input.size(-1) > 0, "BiTorch pack_tensor expects non-empty last dimension");
    auto contig = as_float32(input, "pack_tensor");
    auto guard = cuda_guard(contig);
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
    TORCH_CHECK(input.dim() >= 1 && input.size(-1) > 0,
                "BiTorch pack_tensor_with_alpha expects non-empty last dimension");
    auto contig = as_float32(input, "pack_tensor_with_alpha");
    auto guard = cuda_guard(contig);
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
    auto contig = checked_packed(packed, orig_cols, "unpack_tensor");
    auto guard = cuda_guard(contig);
    const int64_t rows = contig.size(0);
    auto out = torch::empty(
        {rows, orig_cols},
        torch::TensorOptions().dtype(torch::kFloat32).device(contig.device()));

    if (contig.is_cuda()) {
#ifdef BITORCH_WITH_CUDA
        unpack_bits_cuda(
            reinterpret_cast<const uint32_t*>(contig.data_ptr<int32_t>()),
            out.data_ptr<float>(),
            rows, orig_cols);
#else
        TORCH_CHECK(false, "BiTorch was compiled without CUDA support");
#endif
    } else {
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
    auto a = checked_packed(a_packed, K, "bgemm");
    auto b = checked_packed(b_packed, K, "bgemm");
    const int64_t M = a.size(0);
    const int64_t N = b.size(0);
    auto alpha_c = checked_channel_vec(alpha, N, b, "alpha");
    auto bias_c = checked_channel_vec(bias, N, b, "bias");
    auto guard = cuda_guard(a);

    auto out = torch::empty(
        {M, N},
        torch::TensorOptions().dtype(torch::kFloat32).device(a.device()));

    if (a.is_cuda()) {
#ifdef BITORCH_WITH_CUDA
        bgemm_cuda(
            reinterpret_cast<const uint32_t*>(a.data_ptr<int32_t>()),
            reinterpret_cast<const uint32_t*>(b.data_ptr<int32_t>()),
            out.data_ptr<float>(),
            data_or_null(alpha_c), data_or_null(bias_c), M, N, K);
#else
        TORCH_CHECK(false, "BiTorch was compiled without CUDA support");
#endif
    } else {
        bgemm_cpu(
            reinterpret_cast<const uint64_t*>(a.data_ptr<int64_t>()),
            reinterpret_cast<const uint64_t*>(b.data_ptr<int64_t>()),
            out.data_ptr<float>(),
            data_or_null(alpha_c), data_or_null(bias_c), M, N, K);
    }
    return out;
}

torch::Tensor w1a32_linear_packed(
    const torch::Tensor& input,
    const torch::Tensor& weight_packed,
    int64_t in_features,
    const c10::optional<torch::Tensor>& alpha,
    const c10::optional<torch::Tensor>& bias) {
    return linear_packed(
        "w1a32_linear_packed", input, weight_packed, in_features, alpha, bias,
        [&](const torch::Tensor& x, const torch::Tensor& w, const torch::Tensor& al, const torch::Tensor& bi) {
            const int64_t M = x.size(0);
            const int64_t N = w.size(0);
            auto out = torch::empty({M, N}, x.options());
            if (x.is_cuda()) {
#ifdef BITORCH_WITH_CUDA
                w1a32_gemm_cuda(
                    x.data_ptr<float>(),
                    reinterpret_cast<const uint32_t*>(w.data_ptr<int32_t>()),
                    out.data_ptr<float>(),
                    data_or_null(al), data_or_null(bi), M, N, in_features);
#else
                TORCH_CHECK(false, "BiTorch compiled without CUDA");
#endif
            } else {
                w1a32_gemm_cpu(
                    x.data_ptr<float>(),
                    reinterpret_cast<const uint64_t*>(w.data_ptr<int64_t>()),
                    out.data_ptr<float>(),
                    data_or_null(al), data_or_null(bi), M, N, in_features);
            }
            return out;
        });
}

#ifdef BITORCH_WITH_CUDA
namespace {
// Single combined 4-byte-aligned scratch allocation on the active CUDA stream:
// [planes: M * 8 * K_words uint32][q_sums: M int32][scales: M float].
// Uses 1 PyTorch caching-allocator lookup instead of 3, is 100% multi-stream safe,
// retains zero VRAM after return, and avoids static-destruction-order issues on exit.
struct W1A8Scratch {
    torch::Tensor storage;
    uint32_t* planes = nullptr;
    int32_t* q_sums = nullptr;
    float* scales = nullptr;

    W1A8Scratch(int64_t M, int64_t K_words, const torch::Tensor& w) {
        const int64_t n_planes = M * 8 * K_words;
        const int64_t total_i32 = n_planes + 2 * M;
        storage = torch::empty({total_i32}, w.options());
        int32_t* base = storage.data_ptr<int32_t>();
        planes = reinterpret_cast<uint32_t*>(base);
        q_sums = base + n_planes;
        scales = reinterpret_cast<float*>(base + n_planes + M);
    }
};
} // anonymous namespace
#endif

torch::Tensor w1a8_linear_packed(
    const torch::Tensor& input,
    const torch::Tensor& weight_packed,
    int64_t in_features,
    const c10::optional<torch::Tensor>& alpha,
    const c10::optional<torch::Tensor>& bias) {
    return linear_packed(
        "w1a8_linear_packed", input, weight_packed, in_features, alpha, bias,
        [&](const torch::Tensor& x, const torch::Tensor& w, const torch::Tensor& al, const torch::Tensor& bi) {
            const int64_t M = x.size(0);
            const int64_t N = w.size(0);
            auto out = torch::empty({M, N}, x.options());
            if (x.is_cuda()) {
#ifdef BITORCH_WITH_CUDA
                W1A8Scratch sc(M, w.size(1), w);
                w1a8_gemm_cuda(
                    x.data_ptr<float>(),
                    sc.planes, sc.q_sums, sc.scales,
                    reinterpret_cast<const uint32_t*>(w.data_ptr<int32_t>()),
                    out.data_ptr<float>(),
                    data_or_null(al), data_or_null(bi), M, N, in_features);
#else
                TORCH_CHECK(false, "BiTorch compiled without CUDA");
#endif
            } else {
                w1a8_gemm_cpu(
                    x.data_ptr<float>(),
                    reinterpret_cast<const uint64_t*>(w.data_ptr<int64_t>()),
                    out.data_ptr<float>(),
                    data_or_null(al), data_or_null(bi), M, N, in_features);
            }
            return out;
        });
}

torch::Tensor w158a8_linear_packed(
    const torch::Tensor& input,
    const torch::Tensor& pos_packed,
    const torch::Tensor& neg_packed,
    int64_t in_features,
    const c10::optional<torch::Tensor>& alpha,
    const c10::optional<torch::Tensor>& bias) {
    TORCH_CHECK(pos_packed.device() == neg_packed.device() && pos_packed.sizes() == neg_packed.sizes(),
                "w158a8_linear_packed: pos_packed and neg_packed must match in device and shape");
    auto w_neg = checked_packed(neg_packed, in_features, "w158a8_linear_packed");
    return linear_packed(
        "w158a8_linear_packed", input, pos_packed, in_features, alpha, bias,
        [&](const torch::Tensor& x, const torch::Tensor& w_pos, const torch::Tensor& al, const torch::Tensor& bi) {
            const int64_t M = x.size(0);
            const int64_t N = w_pos.size(0);
            auto out = torch::empty({M, N}, x.options());
            if (x.is_cuda()) {
#ifdef BITORCH_WITH_CUDA
                W1A8Scratch sc(M, w_pos.size(1), w_pos);
                w158a8_gemm_cuda(
                    x.data_ptr<float>(),
                    sc.planes, sc.q_sums, sc.scales,
                    reinterpret_cast<const uint32_t*>(w_pos.data_ptr<int32_t>()),
                    reinterpret_cast<const uint32_t*>(w_neg.data_ptr<int32_t>()),
                    out.data_ptr<float>(),
                    data_or_null(al), data_or_null(bi), M, N, in_features);
#else
                TORCH_CHECK(false, "BiTorch compiled without CUDA");
#endif
            } else {
                w158a8_gemm_cpu(
                    x.data_ptr<float>(),
                    reinterpret_cast<const uint64_t*>(w_pos.data_ptr<int64_t>()),
                    reinterpret_cast<const uint64_t*>(w_neg.data_ptr<int64_t>()),
                    out.data_ptr<float>(),
                    data_or_null(al), data_or_null(bi), M, N, in_features);
            }
            return out;
        });
}

torch::Tensor w1x2a8_linear_packed(
    const torch::Tensor& input,
    const torch::Tensor& w1_packed,
    const torch::Tensor& w2_packed,
    int64_t in_features,
    const torch::Tensor& alpha1,
    const torch::Tensor& alpha2,
    const c10::optional<torch::Tensor>& bias) {
    TORCH_CHECK(w1_packed.device() == w2_packed.device() && w1_packed.sizes() == w2_packed.sizes(),
                "w1x2a8_linear_packed: w1_packed and w2_packed must match in device and shape");
    auto w2 = checked_packed(w2_packed, in_features, "w1x2a8_linear_packed");
    auto al2 = checked_channel_vec(c10::optional<torch::Tensor>(alpha2), w2.size(0), w2, "alpha2");
    return linear_packed(
        "w1x2a8_linear_packed", input, w1_packed, in_features, c10::optional<torch::Tensor>(alpha1), bias,
        [&](const torch::Tensor& x, const torch::Tensor& w1, const torch::Tensor& al1, const torch::Tensor& bi) {
            const int64_t M = x.size(0);
            const int64_t N = w1.size(0);
            auto out = torch::empty({M, N}, x.options());
            if (x.is_cuda()) {
#ifdef BITORCH_WITH_CUDA
                W1A8Scratch sc(M, w1.size(1), w1);
                w1x2a8_gemm_cuda(
                    x.data_ptr<float>(),
                    sc.planes, sc.q_sums, sc.scales,
                    reinterpret_cast<const uint32_t*>(w1.data_ptr<int32_t>()),
                    reinterpret_cast<const uint32_t*>(w2.data_ptr<int32_t>()),
                    out.data_ptr<float>(),
                    data_or_null(al1), data_or_null(al2), data_or_null(bi), M, N, in_features);
#else
                TORCH_CHECK(false, "BiTorch compiled without CUDA");
#endif
            } else {
                w1x2a8_gemm_cpu(
                    x.data_ptr<float>(),
                    reinterpret_cast<const uint64_t*>(w1.data_ptr<int64_t>()),
                    reinterpret_cast<const uint64_t*>(w2.data_ptr<int64_t>()),
                    out.data_ptr<float>(),
                    data_or_null(al1), data_or_null(al2), data_or_null(bi), M, N, in_features);
            }
            return out;
        });
}

std::pair<torch::Tensor, torch::Tensor> quantize_int8(const torch::Tensor& weight) {
    TORCH_CHECK(weight.dim() == 2 && weight.device().is_cpu(), "quantize_int8: expected a 2D CPU weight");
    const int64_t N = weight.size(0);
    const int64_t K = weight.size(1);
    auto w_q = torch::empty({N, (K + 15) / 16 * 16}, torch::kInt8);
    auto scale = torch::empty({N}, torch::kFloat32);
    // Convert FP16 weights block by block instead of making a full FP32 copy.
    const int64_t block = weight.dtype() == torch::kFloat32 ? std::max<int64_t>(N, 1) : 4096;
    for (int64_t n = 0; n < N; n += block) {
        const int64_t rows = std::min(block, N - n);
        auto w = as_float32(weight.narrow(0, n, rows), "quantize_int8");
        quantize_int8_cpu(
            w.data_ptr<float>(), w_q.data_ptr<int8_t>() + n * w_q.size(1),
            scale.data_ptr<float>() + n, rows, K);
    }
    return {w_q, scale};
}

torch::Tensor int8_linear(
    const torch::Tensor& input,
    const torch::Tensor& weight_q,
    const torch::Tensor& scale,
    int64_t in_features) {
    const int64_t K = in_features;
    TORCH_CHECK(K > 0 && K <= 65536, "int8_linear: in_features must be in [1, 65536], got ", K);
    TORCH_CHECK(input.dim() >= 1 && input.size(-1) == K,
                "int8_linear: input has ", input.dim() ? input.size(-1) : 0, " features, expected ", K);
    TORCH_CHECK(input.device() == weight_q.device() && input.device() == scale.device(),
                "int8_linear: input, weight_q and scale must be on the same device");
    TORCH_CHECK(scale.dim() == 1, "int8_linear: scale must be 1D");
    const int64_t N = scale.numel();
    const bool cuda = input.is_cuda();
    const std::vector<int64_t> want = cuda
        ? std::vector<int64_t>{(N + 31) / 32, (K + 3) / 4, 32}
        : std::vector<int64_t>{N, (K + 15) / 16 * 16};
    TORCH_CHECK(weight_q.dtype() == (cuda ? torch::kInt32 : torch::kInt8) && weight_q.sizes() == want,
                "int8_linear: weight_q does not have the layout made by quantize_int8() on ", input.device());

    auto x = as_float32(input, "int8_linear").reshape({-1, K});
    auto w = weight_q.contiguous();
    auto s = as_float32(scale, "int8_linear");
    auto guard = cuda_guard(x);
    const int64_t M = x.size(0);
    auto out = torch::empty({M, N}, x.options());
    if (cuda) {
#ifdef BITORCH_WITH_CUDA
        w8_gemm_cuda(
            x.data_ptr<float>(), reinterpret_cast<const uint32_t*>(w.data_ptr<int32_t>()),
            s.data_ptr<float>(), out.data_ptr<float>(), M, N, K);
#else
        TORCH_CHECK(false, "BiTorch compiled without CUDA");
#endif
    } else {
        w8_gemm_cpu(
            x.data_ptr<float>(), w.data_ptr<int8_t>(), s.data_ptr<float>(), out.data_ptr<float>(), M, N, K);
    }
    auto shape = input.sizes().vec();
    shape.back() = N;
    return out.reshape(shape);
}

torch::Tensor packed_linear_vjp(
    const torch::Tensor& grad_out,
    const torch::Tensor& weight_packed,
    int64_t in_features,
    const c10::optional<torch::Tensor>& alpha) {
    TORCH_CHECK(grad_out.device() == weight_packed.device(), "packed_linear_vjp: device mismatch");
    auto w = checked_packed(weight_packed, in_features, "packed_linear_vjp");
    const int64_t N = w.size(0);
    TORCH_CHECK(grad_out.dim() >= 1 && grad_out.size(-1) == N,
                "packed_linear_vjp: gradient last dim (", grad_out.size(-1), ") != out_features (", N, ")");
    auto alpha_c = checked_channel_vec(alpha, N, w, "alpha");
    auto guard = cuda_guard(w);

    auto go = as_float32(grad_out, "packed_linear_vjp").view({-1, N});
    if (alpha_c.defined()) go = go * alpha_c.view({1, N});
    auto out = go.is_cuda() ? torch::mm(go, unpack_tensor(w, in_features))
                            : packed_linear_vjp_cpu(go, w, in_features);

    std::vector<int64_t> out_shape(grad_out.sizes().begin(), grad_out.sizes().end());
    out_shape.back() = in_features;
    return out.view(out_shape).to(grad_out.dtype());
}

torch::Tensor blinear_forward_packed(
    const torch::Tensor& input,
    const torch::Tensor& weight_packed,
    int64_t in_features,
    const c10::optional<torch::Tensor>& alpha,
    const c10::optional<torch::Tensor>& bias) {
    return linear_packed(
        "binary_linear_packed", input, weight_packed, in_features, alpha, bias,
        [&](const torch::Tensor& x, const torch::Tensor& w, const torch::Tensor& al, const torch::Tensor& bi) {
            return bgemm(pack_tensor(x), w, in_features, al, bi);
        });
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
    TORCH_CHECK(input.device() == weight_packed.device(), "BinaryConv2d input and weight_packed must be on the same device");
    TORCH_CHECK(stride_h > 0 && stride_w > 0 && dil_h > 0 && dil_w > 0 && pad_h >= 0 && pad_w >= 0,
                "BinaryConv2d requires positive stride/dilation and non-negative padding");
    const int64_t B = input.size(0);
    const int64_t C_in = input.size(1);
    const int64_t H = input.size(2);
    const int64_t W = input.size(3);
    const int64_t span_h = H + 2 * pad_h - dil_h * (kH - 1) - 1;
    const int64_t span_w = W + 2 * pad_w - dil_w * (kW - 1) - 1;
    TORCH_CHECK(span_h >= 0 && span_w >= 0,
                "BinaryConv2d kernel (", kH, "x", kW, ") is larger than the padded input (", H, "x", W, ")");
    const int64_t H_out = span_h / stride_h + 1;
    const int64_t W_out = span_w / stride_w + 1;

    auto w_c = checked_packed(weight_packed, C_in * kH * kW, "BinaryConv2d");
    TORCH_CHECK(w_c.size(0) == C_out,
                "BinaryConv2d weight_packed has ", w_c.size(0), " rows, expected out_channels=", C_out);
    auto alpha_c = checked_channel_vec(alpha, C_out, w_c, "alpha");
    auto bias_c = checked_channel_vec(bias, C_out, w_c, "bias");
    const float* alpha_ptr = data_or_null(alpha_c);
    const float* bias_ptr = data_or_null(bias_c);
    auto guard = cuda_guard(w_c);
    auto in_c = as_float32(input, "BinaryConv2d");

    auto out = torch::empty(
        {B, C_out, H_out, W_out},
        torch::TensorOptions().dtype(torch::kFloat32).device(in_c.device()));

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
    return out.to(input.dtype());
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
    // Unpack and repack: CPU (uint64) and CUDA (uint32) use different word widths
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
