#pragma once

#include <torch/torch.h>
#include <functional>
#include <vector>

namespace bitorch {
namespace optim {

/// Options for Bop (Binary Optimizer, Helwegen et al., NeurIPS 2019).
/// Designed specifically for training Binary Neural Networks by flipping
/// binary weights when the exponential moving average of gradients exceeds threshold.
struct BopOptions {
    BopOptions(double gamma = 1e-4, double threshold = 1e-8)
        : gamma_(gamma), threshold_(threshold) {}

    /// Exponential moving average adaptivity rate (analogous to learning rate).
    TORCH_ARG(double, gamma) = 1e-4;
    /// Flip threshold tau.
    TORCH_ARG(double, threshold) = 1e-8;
    /// Decay factor applied to gamma per step (1.0 = no decay).
    TORCH_ARG(double, gamma_decay) = 1.0;
};

/// C++ implementation of the Binary Optimizer (Bop).
class Bop {
public:
    Bop(std::vector<torch::Tensor> params, BopOptions options = BopOptions());

    void zero_grad();
    /// Performs one Bop optimization step. Returns total number of flipped weights.
    int64_t step();

    BopOptions& options() { return options_; }
    const std::vector<torch::Tensor>& parameters() const { return params_; }

private:
    std::vector<torch::Tensor> params_;
    std::vector<torch::Tensor> momentum_;
    BopOptions options_;
    int64_t step_count_ = 0;
};

// ============================================================================
// BayesBiNN2 Optimizer (C++ LibTorch implementation)
// ============================================================================

struct BayesBiNN2Options {
    BayesBiNN2Options(double lr = 1e-3) : lr_(lr) {}

    TORCH_ARG(double, lr) = 1e-3;
    TORCH_ARG(double, lr_binary) = -1.0; // <0 => same as lr
    TORCH_ARG(double, beta1) = 0.9;
    TORCH_ARG(double, beta2) = 0.999;
    TORCH_ARG(double, eps) = 1e-8;
    TORCH_ARG(double, weight_decay) = 1e-4;
    TORCH_ARG(double, prior) = 0.0;
    TORCH_ARG(double, lam_prior) = 0.0;
    TORCH_ARG(double, lam_max) = 8.0;
    TORCH_ARG(bool, natural) = false;
};

struct PosteriorStats {
    double lam_abs = 0.0;
    double entropy = 0.0;
    double uncertain_frac = 0.0;
};

/// Bayesian Binary Neural Network optimizer (BayesBiNN 2.0):
/// Handles natural-parameter binary posteriors `lam` (with optional Fisher natural-gradient
/// scaling, KL prior pull, and lam_max clamping) alongside AdamW for real parameters.
class BayesBiNN2 {
public:
    BayesBiNN2(
        std::vector<torch::Tensor> binary_params,
        std::vector<torch::Tensor> real_params = {},
        BayesBiNN2Options options = BayesBiNN2Options());

    void zero_grad();
    void step();
    PosteriorStats posterior_stats() const;

    BayesBiNN2Options& options() { return options_; }

private:
    std::vector<torch::Tensor> binary_params_;
    std::vector<torch::Tensor> real_params_;
    std::vector<torch::Tensor> m_bin_, v_bin_;
    std::vector<torch::Tensor> m_real_, v_real_;
    BayesBiNN2Options options_;
    int64_t step_count_ = 0;
};

// ============================================================================
// BiLOZO: Zero-Autograd Low-Rank Zeroth-Order Optimizer (C++ LibTorch)
// ============================================================================

struct BiLOZOOptions {
    BiLOZOOptions(double lr = 3e-4) : lr_(lr) {}

    TORCH_ARG(double, lr) = 3e-4;
    TORCH_ARG(double, eps) = 1e-3;
    TORCH_ARG(int64_t, rank) = 4;
    TORCH_ARG(int64_t, lazy_interval) = 50;
    TORCH_ARG(double, momentum) = 0.5;
    TORCH_ARG(double, weight_decay) = 0.0;
    TORCH_ARG(double, grad_clip) = 5.0;
    TORCH_ARG(int64_t, seed) = 42;
};

/// Native C++ Low-Rank Zeroth-Order (LOZO) optimizer.
/// Executes strictly under torch::NoGradGuard with in-place addmm_ perturbations
/// (zero autograd graph, zero .grad tensors, zero full-matrix temporaries).
class BiLOZO {
public:
    BiLOZO(std::vector<torch::Tensor> params, BiLOZOOptions options = BiLOZOOptions());

    /// Run one zero-autograd step (2 forward passes). Returns estimated scalar loss.
    double step(const std::function<double()>& closure);

    BiLOZOOptions& options() { return options_; }
    const std::vector<torch::Tensor>& parameters() const { return params_; }
    int64_t step_count() const { return step_count_; }
    double last_projected_grad() const { return last_proj_grad_; }
    size_t state_memory_bytes() const;

private:
    bool use_low_rank(const torch::Tensor& p) const;
    void ensure_state(bool resample_v);
    void perturb_all(uint64_t sample_seed, double scale);
    void apply_update(uint64_t sample_seed, double g_proj);

    std::vector<torch::Tensor> params_;
    std::vector<torch::Tensor> V_;
    std::vector<torch::Tensor> M_;
    BiLOZOOptions options_;
    int64_t step_count_ = 0;
    double last_proj_grad_ = 0.0;
};

} // namespace optim
} // namespace bitorch
