#include "bitorch/optim.h"
#include <algorithm>
#include <cmath>
#include <ATen/CPUGeneratorImpl.h>
#ifdef BITORCH_WITH_CUDA
#include <ATen/cuda/CUDAGeneratorImpl.h>
#endif

namespace bitorch {
namespace optim {

Bop::Bop(std::vector<torch::Tensor> params, BopOptions options)
    : params_(std::move(params)), options_(options) {
    momentum_.resize(params_.size());
}

void Bop::zero_grad() {
    for (auto& p : params_) {
        if (p.grad().defined()) {
            p.grad().zero_();
        }
    }
}

int64_t Bop::step() {
    torch::NoGradGuard no_grad;
    int64_t total_flips = 0;

    const double gamma = options_.gamma();
    const double tau = options_.threshold();

    for (size_t i = 0; i < params_.size(); ++i) {
        auto& p = params_[i];
        if (!p.grad().defined()) continue;

        auto g = p.grad();
        if (!momentum_[i].defined()) {
            momentum_[i] = torch::zeros_like(p);
        }
        auto& m = momentum_[i];

        // Exponential moving average: m_t = (1 - gamma) * m_{t-1} + gamma * g_t
        m.mul_(1.0 - gamma).add_(g, gamma);

        // Flip binary sign wherever |m_t| >= tau AND sign(m_t) == sign(w)
        // (i.e., gradient pushes opposite to current weight sign with sufficient confidence)
        auto w_sign = torch::where(p >= 0.0f, torch::ones_like(p), -torch::ones_like(p));
        auto flip_mask = (m.abs() >= tau) & ((m * w_sign) > 0.0f);

        total_flips += flip_mask.sum().item<int64_t>();
        auto new_w = torch::where(flip_mask, -w_sign, w_sign);
        p.copy_(new_w);
    }

    ++step_count_;
    if (options_.gamma_decay() != 1.0) {
        options_.gamma(options_.gamma() * options_.gamma_decay());
    }
    return total_flips;
}

// ============================================================================
// BayesBiNN2 Implementation
// ============================================================================

BayesBiNN2::BayesBiNN2(
    std::vector<torch::Tensor> binary_params,
    std::vector<torch::Tensor> real_params,
    BayesBiNN2Options options)
    : binary_params_(std::move(binary_params)),
      real_params_(std::move(real_params)),
      options_(options) {
    m_bin_.resize(binary_params_.size());
    v_bin_.resize(binary_params_.size());
    m_real_.resize(real_params_.size());
    v_real_.resize(real_params_.size());
}

void BayesBiNN2::zero_grad() {
    for (auto& p : binary_params_) {
        if (p.grad().defined()) p.grad().zero_();
    }
    for (auto& p : real_params_) {
        if (p.grad().defined()) p.grad().zero_();
    }
}

void BayesBiNN2::step() {
    torch::NoGradGuard no_grad;
    ++step_count_;
    const double b1 = options_.beta1();
    const double b2 = options_.beta2();
    const double eps = options_.eps();
    const double bc1 = 1.0 - std::pow(b1, static_cast<double>(step_count_));
    const double bc2 = 1.0 - std::pow(b2, static_cast<double>(step_count_));
    const double lr_bin = (options_.lr_binary() > 0.0) ? options_.lr_binary() : options_.lr();
    const double lr_real = options_.lr();

    for (size_t i = 0; i < binary_params_.size(); ++i) {
        auto& p = binary_params_[i];
        if (!p.grad().defined()) continue;
        auto g = p.grad();
        if (options_.natural()) {
            auto mu = torch::tanh(p);
            g = g / (1.0f - mu * mu).clamp_min(1e-4f);
        }
        if (!m_bin_[i].defined()) {
            m_bin_[i] = torch::zeros_like(p);
            v_bin_[i] = torch::zeros_like(p);
        }
        m_bin_[i].mul_(b1).add_(g, 1.0 - b1);
        v_bin_[i].mul_(b2).addcmul_(g, g, 1.0 - b2);
        auto m_hat = m_bin_[i] / bc1;
        auto v_hat = v_bin_[i] / bc2;
        p.addcdiv_(m_hat, v_hat.sqrt().add_(eps), -lr_bin);
        if (options_.prior() > 0.0) {
            p.add_(p - options_.lam_prior(), -lr_bin * options_.prior());
        }
        p.clamp_(-options_.lam_max(), options_.lam_max());
    }

    for (size_t i = 0; i < real_params_.size(); ++i) {
        auto& p = real_params_[i];
        if (!p.grad().defined()) continue;
        auto g = p.grad();
        if (!m_real_[i].defined()) {
            m_real_[i] = torch::zeros_like(p);
            v_real_[i] = torch::zeros_like(p);
        }
        m_real_[i].mul_(b1).add_(g, 1.0 - b1);
        v_real_[i].mul_(b2).addcmul_(g, g, 1.0 - b2);
        auto m_hat = m_real_[i] / bc1;
        auto v_hat = v_real_[i] / bc2;
        if (options_.weight_decay() > 0.0 && p.dim() > 1) {
            p.mul_(1.0 - lr_real * options_.weight_decay());
        }
        p.addcdiv_(m_hat, v_hat.sqrt().add_(eps), -lr_real);
    }
}

PosteriorStats BayesBiNN2::posterior_stats() const {
    torch::NoGradGuard no_grad;
    PosteriorStats stats;
    if (binary_params_.empty()) return stats;
    std::vector<torch::Tensor> flat;
    flat.reserve(binary_params_.size());
    for (const auto& p : binary_params_) flat.push_back(p.flatten());
    auto lam = torch::cat(flat);
    auto prob = torch::sigmoid(2.0f * lam);
    auto ent = -(prob * prob.clamp_min(1e-12f).log() + (1.0f - prob) * (1.0f - prob).clamp_min(1e-12f).log());
    stats.lam_abs = lam.abs().mean().item<double>();
    stats.entropy = ent.mean().item<double>();
    stats.uncertain_frac = (torch::minimum(prob, 1.0f - prob) > 0.01f).to(torch::kFloat32).mean().item<double>();
    return stats;
}

// ============================================================================
// BiLOZO Implementation (Zero-Autograd Low-Rank Zeroth-Order Optimizer)
// ============================================================================

namespace {

at::Generator make_seeded_generator(const torch::Device& device, uint64_t seed) {
#ifdef BITORCH_WITH_CUDA
    if (device.is_cuda()) {
        auto gen = at::cuda::detail::createCUDAGenerator(device.index());
        gen.set_current_seed(seed);
        return gen;
    }
#endif
    return at::detail::createCPUGenerator(seed);
}

} // anonymous namespace

BiLOZO::BiLOZO(std::vector<torch::Tensor> params, BiLOZOOptions options)
    : params_(std::move(params)), options_(options) {
    V_.resize(params_.size());
    M_.resize(params_.size());
}

bool BiLOZO::use_low_rank(const torch::Tensor& p) const {
    const int64_t r = options_.rank();
    return r > 0 && p.dim() == 2 && std::min(p.size(0), p.size(1)) >= r;
}

void BiLOZO::ensure_state(bool resample_v) {
    const int64_t r = options_.rank();
    const double mom = options_.momentum();

    for (size_t i = 0; i < params_.size(); ++i) {
        const auto& p = params_[i];
        auto opts = p.options();
        if (use_low_rank(p)) {
            const int64_t m = p.size(0);
            const int64_t n = p.size(1);
            if (!V_[i].defined() || resample_v) {
                V_[i] = torch::randn({n, r}, opts);
                if (mom > 0.0) {
                    M_[i] = torch::zeros({m, r}, opts);
                }
            } else if (mom > 0.0 && !M_[i].defined()) {
                M_[i] = torch::zeros({m, r}, opts);
            }
        } else {
            if (mom > 0.0 && !M_[i].defined()) {
                M_[i] = torch::zeros_like(p);
            }
        }
    }
}

void BiLOZO::perturb_all(uint64_t sample_seed, double scale) {
    const int64_t r = options_.rank();
    const double inv_sqrt_r = (r > 0) ? (1.0 / std::sqrt(static_cast<double>(r))) : 1.0;

    for (size_t i = 0; i < params_.size(); ++i) {
        auto& p = params_[i];
        auto gen = make_seeded_generator(p.device(), sample_seed + static_cast<uint64_t>(i + 1) * 1000003ULL);
        if (use_low_rank(p)) {
            auto U = torch::randn({p.size(0), r}, gen, p.options());
            p.addmm_(U, V_[i].t(), 1.0, scale * inv_sqrt_r);
        } else {
            auto z = torch::randn(p.sizes(), gen, p.options());
            p.add_(z, scale);
        }
    }
}

void BiLOZO::apply_update(uint64_t sample_seed, double g_proj) {
    const int64_t r = options_.rank();
    const double inv_sqrt_r = (r > 0) ? (1.0 / std::sqrt(static_cast<double>(r))) : 1.0;
    const double lr = options_.lr();
    const double wd = options_.weight_decay();
    const double mom = options_.momentum();

    for (size_t i = 0; i < params_.size(); ++i) {
        auto& p = params_[i];
        if (wd > 0.0) {
            p.mul_(1.0 - lr * wd);
        }
        auto gen = make_seeded_generator(p.device(), sample_seed + static_cast<uint64_t>(i + 1) * 1000003ULL);
        if (use_low_rank(p)) {
            auto U = torch::randn({p.size(0), r}, gen, p.options());
            U.mul_(g_proj * inv_sqrt_r);
            if (mom > 0.0) {
                M_[i].mul_(mom).add_(U, 1.0 - mom);
                p.addmm_(M_[i], V_[i].t(), 1.0, -lr);
            } else {
                p.addmm_(U, V_[i].t(), 1.0, -lr);
            }
        } else {
            auto z = torch::randn(p.sizes(), gen, p.options());
            z.mul_(g_proj);
            if (mom > 0.0) {
                M_[i].mul_(mom).add_(z, 1.0 - mom);
                p.add_(M_[i], -lr);
            } else {
                p.add_(z, -lr);
            }
        }
    }
}

double BiLOZO::step(const std::function<double()>& closure) {
    torch::NoGradGuard no_grad;

    const bool resample_v = (step_count_ % options_.lazy_interval()) == 0;
    ensure_state(resample_v);

    const uint64_t sample_seed =
        (static_cast<uint64_t>(options_.seed()) + static_cast<uint64_t>(step_count_) * 9973ULL) & 0x7FFFFFFFULL;
    const double eps = options_.eps();

    // Forward 1: theta + eps * Delta
    perturb_all(sample_seed, +eps);
    const double loss_pos = closure();

    // Forward 2: theta - eps * Delta
    perturb_all(sample_seed, -2.0 * eps);
    const double loss_neg = closure();

    // Restore theta
    perturb_all(sample_seed, +eps);

    double g_proj = (loss_pos - loss_neg) / (2.0 * eps);
    const double clip = options_.grad_clip();
    if (clip > 0.0) {
        g_proj = std::clamp(g_proj, -clip, clip);
    }

    apply_update(sample_seed, g_proj);

    ++step_count_;
    last_proj_grad_ = g_proj;
    return 0.5 * (loss_pos + loss_neg);
}

size_t BiLOZO::state_memory_bytes() const {
    size_t total = 0;
    for (const auto& t : V_) {
        if (t.defined()) total += static_cast<size_t>(t.numel() * t.element_size());
    }
    for (const auto& t : M_) {
        if (t.defined()) total += static_cast<size_t>(t.numel() * t.element_size());
    }
    return total;
}

} // namespace optim
} // namespace bitorch
