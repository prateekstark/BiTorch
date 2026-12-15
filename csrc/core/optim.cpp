#include "bitorch/optim.h"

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

} // namespace optim
} // namespace bitorch
