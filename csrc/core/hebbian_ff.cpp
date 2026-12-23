#include "bitorch/kernels.h"

#include <cmath>
#include <tuple>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace bitorch {
namespace kernels {

namespace {

int64_t bop_flip_packed_cpu(
    uint64_t* w_packed,
    float* momentum,
    const float* delta_w,
    int64_t rows,
    int64_t cols,
    float gamma,
    float threshold) {
    const int64_t k_words = num_words_u64(cols);
    int64_t total_flips = 0;

    #pragma omp parallel for reduction(+:total_flips) schedule(static) if(rows * cols >= 16384)
    for (int64_t r = 0; r < rows; ++r) {
        uint64_t* w_row = w_packed + r * k_words;
        float* m_row = momentum + r * cols;
        const float* g_row = delta_w + r * cols;

        for (int64_t w = 0; w < k_words; ++w) {
            uint64_t cur = w_row[w];
            uint64_t flip_mask = 0;
            const int64_t c0 = w * 64;
            const int64_t limit = (c0 + 64 <= cols) ? 64 : (cols - c0);

            for (int64_t b = 0; b < limit; ++b) {
                const int64_t c = c0 + b;
                float m = (1.0f - gamma) * m_row[c] + gamma * g_row[c];
                m_row[c] = m;
                float w_sign = ((cur >> b) & 1ULL) ? 1.0f : -1.0f;
                if (std::fabs(m) >= threshold && (m * w_sign) > 0.0f) {
                    flip_mask |= (uint64_t(1) << b);
                }
            }
            if (flip_mask != 0ULL) {
                w_row[w] = cur ^ flip_mask;
                total_flips += __builtin_popcountll(flip_mask);
            }
        }
    }
    return total_flips;
}

} // anonymous namespace

int64_t bop_flip_packed(
    torch::Tensor& w_packed,
    torch::Tensor& momentum,
    const torch::Tensor& delta_w,
    int64_t in_features,
    double gamma,
    double threshold) {

    torch::NoGradGuard no_grad;

    TORCH_CHECK(w_packed.is_contiguous(), "bop_flip_packed requires contiguous w_packed");
    TORCH_CHECK(w_packed.dim() == 2, "bop_flip_packed requires 2D w_packed [out_features, k_words]");
    TORCH_CHECK(w_packed.size(1) ==
                    (w_packed.is_cuda() ? num_words_u32(in_features) : num_words_u64(in_features)),
                "bop_flip_packed: w_packed width does not match in_features");
    TORCH_CHECK(momentum.device() == w_packed.device() && delta_w.device() == w_packed.device(),
                "bop_flip_packed: all tensors must be on the same device");

    const int64_t N = w_packed.size(0);
    TORCH_CHECK(momentum.dim() == 2 && momentum.size(0) == N && momentum.size(1) == in_features,
                "bop_flip_packed: momentum must have shape [out_features, in_features]");
    TORCH_CHECK(delta_w.dim() == 2 && delta_w.size(0) == N && delta_w.size(1) == in_features,
                "bop_flip_packed: delta_w must have shape [out_features, in_features]");

    auto mom_c = momentum.to(torch::kFloat32).contiguous();
    auto dw_c = delta_w.to(torch::kFloat32).contiguous();

    int64_t flips = 0;
    if (w_packed.is_cuda()) {
#ifdef BITORCH_WITH_CUDA
        TORCH_CHECK(w_packed.scalar_type() == torch::kInt32,
                    "bop_flip_packed: CUDA w_packed must be int32");
        flips = bop_flip_packed_cuda(
            reinterpret_cast<uint32_t*>(w_packed.data_ptr<int32_t>()),
            mom_c.data_ptr<float>(),
            dw_c.data_ptr<float>(),
            N, in_features,
            static_cast<float>(gamma),
            static_cast<float>(threshold));
#else
        TORCH_CHECK(false, "BiTorch compiled without CUDA");
#endif
    } else {
        TORCH_CHECK(w_packed.scalar_type() == torch::kInt64,
                    "bop_flip_packed: CPU w_packed must be int64");
        flips = bop_flip_packed_cpu(
            reinterpret_cast<uint64_t*>(w_packed.data_ptr<int64_t>()),
            mom_c.data_ptr<float>(),
            dw_c.data_ptr<float>(),
            N, in_features,
            static_cast<float>(gamma),
            static_cast<float>(threshold));
    }

    if (mom_c.data_ptr() != momentum.data_ptr()) {
        momentum.copy_(mom_c);
    }
    return flips;
}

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
    double lr_bias) {

    torch::NoGradGuard no_grad;

    TORCH_CHECK(w_packed.is_contiguous(), "hebbian_ff_bop_step requires contiguous w_packed");
    TORCH_CHECK(x_pos.device() == w_packed.device() && x_neg.device() == w_packed.device() &&
                momentum.device() == w_packed.device(),
                "hebbian_ff_bop_step: all tensors must be on the same device");

    TORCH_CHECK(momentum.dim() == 2 && momentum.size(0) == w_packed.size(0) && momentum.size(1) == in_features,
                "hebbian_ff_bop_step: momentum must have shape [out_features, in_features]");

    auto xp = x_pos.contiguous().view({-1, in_features});
    auto xn = x_neg.contiguous().view({-1, in_features});
    const int64_t B = xp.size(0);
    const int64_t N = w_packed.size(0);

    // 1. Forward pass via 1-bit XNOR-POPCNT BGEMM (zero autograd!)
    auto xp_p = pack_tensor(xp);
    auto xn_p = pack_tensor(xn);
    auto z_pos = bgemm(xp_p, w_packed, in_features, alpha, bias);
    auto z_neg = bgemm(xn_p, w_packed, in_features, alpha, bias);

    // 2. Pre-sign ReLU^2 goodness & SymBa margin p_m = sigmoid(-beta * (g+ - g-))
    auto a_pos = torch::relu(z_pos);
    auto a_neg = torch::relu(z_neg);
    auto g_pos = a_pos.pow(2).mean(1);  // [B]
    auto g_neg = a_neg.pow(2).mean(1);  // [B]

    auto p = torch::sigmoid(-static_cast<float>(beta) * (g_pos - g_neg));  // [B]
    const float coeff = static_cast<float>(2.0 * beta / (static_cast<double>(B) * static_cast<double>(N)));

    // 3. Exact analytical local Hebbian-SymBa gradient (zero autograd tape!)
    auto d_pos = -coeff * p.unsqueeze(1) * a_pos;  // [B, N]
    auto d_neg =  coeff * p.unsqueeze(1) * a_neg;  // [B, N]

    if (bias.has_value() && bias->defined() && lr_bias > 0.0) {
        bias->sub_((d_pos + d_neg).sum(0), static_cast<float>(lr_bias));
    }

    if (alpha.has_value() && alpha->defined()) {
        auto al = alpha->unsqueeze(0);
        d_pos = d_pos * al;
        d_neg = d_neg * al;
    }

    auto xp_bin = torch::where(xp >= 0.0f, torch::ones_like(xp), -torch::ones_like(xp));
    auto xn_bin = torch::where(xn >= 0.0f, torch::ones_like(xn), -torch::ones_like(xn));
    auto delta_w = (torch::mm(d_pos.t(), xp_bin) + torch::mm(d_neg.t(), xn_bin)).contiguous();
    // Scale-invariant RMS normalization so Bop threshold works identically across any (B, N, K)
    auto rms = delta_w.pow(2).mean().sqrt().clamp_min(1e-8f);
    delta_w = (delta_w / rms).contiguous();

    // 4. Direct in-place bitwise XOR flipping on packed 1-bit weights!
    int64_t flips = 0;
    auto mom_c = momentum.contiguous();
    if (w_packed.is_cuda()) {
#ifdef BITORCH_WITH_CUDA
        flips = bop_flip_packed_cuda(
            reinterpret_cast<uint32_t*>(w_packed.data_ptr<int32_t>()),
            mom_c.data_ptr<float>(),
            delta_w.data_ptr<float>(),
            N, in_features,
            static_cast<float>(gamma),
            static_cast<float>(threshold));
#else
        TORCH_CHECK(false, "BiTorch compiled without CUDA");
#endif
    } else {
        flips = bop_flip_packed_cpu(
            reinterpret_cast<uint64_t*>(w_packed.data_ptr<int64_t>()),
            mom_c.data_ptr<float>(),
            delta_w.data_ptr<float>(),
            N, in_features,
            static_cast<float>(gamma),
            static_cast<float>(threshold));
    }
    if (mom_c.data_ptr() != momentum.data_ptr()) {
        momentum.copy_(mom_c);
    }

    // 5. Free binary inter-layer normalization: next_x = sign(z)
    auto next_pos = torch::where(z_pos >= 0.0f, torch::ones_like(z_pos), -torch::ones_like(z_pos));
    auto next_neg = torch::where(z_neg >= 0.0f, torch::ones_like(z_neg), -torch::ones_like(z_neg));

    return {next_pos, next_neg, g_pos.mean().item<double>(), g_neg.mean().item<double>(), flips};
}

} // namespace kernels
} // namespace bitorch
