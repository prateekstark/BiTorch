#include "bitorch/nn.h"
#include "bitorch/functional.h"
#include "bitorch/kernels.h"

#include <cmath>

namespace bitorch {
namespace nn {

// ============================================================================
// BinaryLinearImpl
// ============================================================================

BinaryLinearImpl::BinaryLinearImpl(const BinaryLinearOptions& opts)
    : options(opts) {
    reset();
}

void BinaryLinearImpl::reset() {
    weight = register_parameter(
        "weight", torch::empty({options.out_features(), options.in_features()}));
    if (options.bias()) {
        bias = register_parameter("bias", torch::empty({options.out_features()}));
    } else {
        bias = register_parameter("bias", {}, /*requires_grad=*/false);
    }
    reset_parameters();
    frozen_ = false;
}

void BinaryLinearImpl::reset_parameters() {
    torch::nn::init::kaiming_uniform_(weight, std::sqrt(5.0));
    if (bias.defined()) {
        auto fan_in = options.in_features();
        double bound = (fan_in > 0) ? (1.0 / std::sqrt(static_cast<double>(fan_in))) : 0.0;
        torch::nn::init::uniform_(bias, -bound, bound);
    }
}

void BinaryLinearImpl::freeze() {
    torch::NoGradGuard no_grad;
    if (options.weight_scale()) {
        auto [packed, alpha] = kernels::pack_tensor_with_alpha(weight);
        weight_packed_ = packed;
        cached_alpha_ = alpha;
    } else {
        weight_packed_ = kernels::pack_tensor(weight);
        cached_alpha_ = torch::Tensor();
    }
    packed_from_ = LatentVersion::of(weight);
    frozen_ = true;
}

void BinaryLinearImpl::unfreeze() {
    frozen_ = false;
    weight_packed_ = torch::Tensor();
    cached_alpha_ = torch::Tensor();
}

void BinaryLinearImpl::train(bool on) {
    torch::nn::Module::train(on);
    if (on) {
        unfreeze();
    }
}

torch::Tensor BinaryLinearImpl::forward(const torch::Tensor& input) {
    if (!is_training() && !torch::GradMode::is_enabled()) {
        if (!frozen_ || !packed_from_.matches(weight)) {
            freeze();
        }
        c10::optional<torch::Tensor> alpha_opt =
            (options.weight_scale() && cached_alpha_.defined())
                ? c10::optional<torch::Tensor>(cached_alpha_)
                : c10::nullopt;
        c10::optional<torch::Tensor> bias_opt =
            bias.defined() ? c10::optional<torch::Tensor>(bias) : c10::nullopt;
        return functional::binary_linear_packed(
            input, weight_packed_, options.in_features(), alpha_opt, bias_opt);
    }

    c10::optional<torch::Tensor> bias_opt =
        bias.defined() ? c10::optional<torch::Tensor>(bias) : c10::nullopt;
    return functional::binary_linear(
        input, weight, bias_opt, options.weight_scale(), options.ste_type());
}

// ============================================================================
// BinaryConv2dImpl
// ============================================================================

BinaryConv2dImpl::BinaryConv2dImpl(const BinaryConv2dOptions& opts)
    : options(opts) {
    reset();
}

void BinaryConv2dImpl::reset() {
    weight = register_parameter(
        "weight",
        torch::empty({options.out_channels(), options.in_channels(),
                      options.kernel_h(), options.kernel_w()}));
    if (options.bias()) {
        bias = register_parameter("bias", torch::empty({options.out_channels()}));
    } else {
        bias = register_parameter("bias", {}, /*requires_grad=*/false);
    }
    reset_parameters();
    frozen_ = false;
}

void BinaryConv2dImpl::reset_parameters() {
    torch::nn::init::kaiming_uniform_(weight, std::sqrt(5.0));
    if (bias.defined()) {
        int64_t fan_in = options.in_channels() * options.kernel_h() * options.kernel_w();
        double bound = (fan_in > 0) ? (1.0 / std::sqrt(static_cast<double>(fan_in))) : 0.0;
        torch::nn::init::uniform_(bias, -bound, bound);
    }
}

void BinaryConv2dImpl::freeze() {
    torch::NoGradGuard no_grad;
    auto w_nhwc = weight.permute({0, 2, 3, 1}).contiguous().view({options.out_channels(), -1});
    if (options.weight_scale()) {
        auto [packed, alpha] = kernels::pack_tensor_with_alpha(w_nhwc);
        weight_packed_ = packed;
        cached_alpha_ = alpha;
    } else {
        weight_packed_ = kernels::pack_tensor(w_nhwc);
        cached_alpha_ = torch::Tensor();
    }
    packed_from_ = LatentVersion::of(weight);
    frozen_ = true;
}

void BinaryConv2dImpl::unfreeze() {
    frozen_ = false;
    weight_packed_ = torch::Tensor();
    cached_alpha_ = torch::Tensor();
}

void BinaryConv2dImpl::train(bool on) {
    torch::nn::Module::train(on);
    if (on) {
        unfreeze();
    }
}

torch::Tensor BinaryConv2dImpl::forward(const torch::Tensor& input) {
    if (!is_training() && !torch::GradMode::is_enabled()) {
        if (!frozen_ || !packed_from_.matches(weight)) {
            freeze();
        }
        c10::optional<torch::Tensor> alpha_opt =
            (options.weight_scale() && cached_alpha_.defined())
                ? c10::optional<torch::Tensor>(cached_alpha_)
                : c10::nullopt;
        c10::optional<torch::Tensor> bias_opt =
            bias.defined() ? c10::optional<torch::Tensor>(bias) : c10::nullopt;
        return functional::binary_conv2d_packed(
            input, weight_packed_,
            options.out_channels(), options.kernel_h(), options.kernel_w(),
            options.stride_h(), options.stride_w(),
            options.pad_h(), options.pad_w(),
            options.dil_h(), options.dil_w(),
            alpha_opt, bias_opt);
    }

    c10::optional<torch::Tensor> bias_opt =
        bias.defined() ? c10::optional<torch::Tensor>(bias) : c10::nullopt;
    return functional::binary_conv2d(
        input, weight, bias_opt,
        options.stride_h(), options.stride_w(),
        options.pad_h(), options.pad_w(),
        options.dil_h(), options.dil_w(),
        options.weight_scale(), options.ste_type());
}

// ============================================================================
// BinaryActivationImpl & RPReLUImpl
// ============================================================================

BinaryActivationImpl::BinaryActivationImpl(STEType ste) : ste_type(ste) {}

torch::Tensor BinaryActivationImpl::forward(const torch::Tensor& input) {
    return functional::sign_ste(input, ste_type);
}

RPReLUImpl::RPReLUImpl(int64_t ch) : channels(ch) {
    reset();
}

void RPReLUImpl::reset() {
    move1 = register_parameter("move1", torch::zeros({1, channels, 1, 1}));
    move2 = register_parameter("move2", torch::zeros({1, channels, 1, 1}));
    slope = register_parameter("slope", torch::full({channels}, 0.25f));
}

torch::Tensor RPReLUImpl::forward(const torch::Tensor& input) {
    // Broadcast the [1, C, 1, 1] shifts over [B, C] inputs too.
    const bool flat = input.dim() == 2;
    auto m1 = flat ? move1.view({1, channels}) : move1;
    auto m2 = flat ? move2.view({1, channels}) : move2;
    return torch::prelu(input + m1, slope) + m2;
}

// ============================================================================
// BiRealBasicBlockImpl
// ============================================================================

BiRealBasicBlockImpl::BiRealBasicBlockImpl(int64_t in_ch, int64_t out_ch, int64_t s)
    : in_channels(in_ch), out_channels(out_ch), stride(s) {
    reset();
}

void BiRealBasicBlockImpl::reset() {
    auto c1_opts = BinaryConv2dOptions(in_channels, out_channels, 3)
                       .stride(stride).padding(1).bias(false);
    conv1 = register_module("conv1", BinaryConv2d(c1_opts));
    bn1 = register_module("bn1", torch::nn::BatchNorm2d(out_channels));
    act1 = register_module("act1", RPReLU(out_channels));

    auto c2_opts = BinaryConv2dOptions(out_channels, out_channels, 3)
                       .stride(1).padding(1).bias(false);
    conv2 = register_module("conv2", BinaryConv2d(c2_opts));
    bn2 = register_module("bn2", torch::nn::BatchNorm2d(out_channels));
    act2 = register_module("act2", RPReLU(out_channels));

    if (stride != 1 || in_channels != out_channels) {
        downsample = register_module(
            "downsample",
            torch::nn::Sequential(
                torch::nn::AvgPool2d(torch::nn::AvgPool2dOptions(stride).stride(stride)),
                torch::nn::Conv2d(torch::nn::Conv2dOptions(in_channels, out_channels, 1).bias(false)),
                torch::nn::BatchNorm2d(out_channels)));
    }
}

torch::Tensor BiRealBasicBlockImpl::forward(const torch::Tensor& x) {
    auto residual = downsample ? downsample->forward(x) : x;
    auto out = bn1->forward(conv1->forward(x));
    out = act1->forward(out + residual);
    auto residual2 = out;
    out = bn2->forward(conv2->forward(out));
    out = act2->forward(out + residual2);
    return out;
}

void BiRealBasicBlockImpl::freeze() {
    conv1->freeze();
    conv2->freeze();
}

void BiRealBasicBlockImpl::unfreeze() {
    conv1->unfreeze();
    conv2->unfreeze();
}

// ============================================================================
// BayesBinaryLinearImpl
// ============================================================================

BayesBinaryLinearImpl::BayesBinaryLinearImpl(const BayesBinaryLinearOptions& opts)
    : options(opts) {
    reset();
}

void BayesBinaryLinearImpl::reset() {
    lam = register_parameter(
        "lam", torch::empty({options.out_features(), options.in_features()}));
    alpha = register_parameter(
        "alpha",
        torch::full({options.out_features()},
                    static_cast<float>(1.0 / std::sqrt(static_cast<double>(options.in_features())))));
    if (options.bias()) {
        bias = register_parameter("bias", torch::zeros({options.out_features()}));
    } else {
        bias = register_parameter("bias", {}, /*requires_grad=*/false);
    }
    {
        torch::NoGradGuard ng;
        auto sign = torch::randint(0, 2, lam.sizes(), lam.options()) * 2.0f - 1.0f;
        lam.copy_(sign * torch::rand_like(lam) * static_cast<float>(options.lam_init()));
    }
    frozen_ = false;
}

void BayesBinaryLinearImpl::freeze() {
    torch::NoGradGuard ng;
    weight_packed_ = kernels::pack_tensor(lam);
    packed_from_ = LatentVersion::of(lam);
    frozen_ = true;
}

void BayesBinaryLinearImpl::unfreeze() {
    frozen_ = false;
    weight_packed_ = torch::Tensor();
}

void BayesBinaryLinearImpl::train(bool on) {
    torch::nn::Module::train(on);
    if (on) unfreeze();
}

torch::Tensor BayesBinaryLinearImpl::forward(const torch::Tensor& input) {
    // Fast packed MAP inference path (32x smaller weights, custom AVX2/CUDA kernel!)
    if (!is_training() && !torch::GradMode::is_enabled() && mode == "map") {
        if (!frozen_ || !packed_from_.matches(lam)) {
            freeze();
        }
        c10::optional<torch::Tensor> bias_opt =
            bias.defined() ? c10::optional<torch::Tensor>(bias) : c10::nullopt;
        if (options.binary_activations()) {
            return functional::binary_linear_packed(
                input, weight_packed_, options.in_features(), alpha, bias_opt);
        }
        return kernels::w1a32_linear_packed(
            input, weight_packed_, options.in_features(), alpha, bias_opt);
    }

    // Local Reparameterisation Trick (LRT) training path
    if (options.lrt() && is_training() && mode == "sample" && noise > 0.0) {
        auto mu = torch::tanh(lam).detach() + (lam - lam.detach());
        auto a = alpha.unsqueeze(1);
        auto x = options.binary_activations() ? functional::sign_ste(input) : input;
        auto mean = torch::linear(x, mu * a, bias);
        auto var = torch::linear(x * x, (1.0f - mu * mu) * (a * a));
        auto std = var.clamp_min(1e-8f).sqrt();
        return mean + static_cast<float>(noise) * std * torch::randn_like(mean);
    }

    torch::Tensor w;
    if (mode == "map") {
        w = torch::where(lam >= 0.0f, torch::ones_like(lam), -torch::ones_like(lam));
    } else if (mode == "mean") {
        w = torch::tanh(lam);
    } else {
        auto l = lam;
        if (noise > 0.0) {
            auto u = torch::rand_like(lam).clamp(1e-6f, 1.0f - 1e-6f);
            l = lam + static_cast<float>(noise * 0.5) * torch::log(u / (1.0f - u));
        }
        auto w_soft = torch::tanh(l / static_cast<float>(options.tau()));
        auto w_hard = torch::where(w_soft >= 0.0f, torch::ones_like(w_soft), -torch::ones_like(w_soft));
        w = w_hard + (w_soft - w_soft.detach());
    }
    auto x_in = options.binary_activations() ? functional::sign_ste(input) : input;
    return torch::linear(x_in, w * alpha.unsqueeze(1), bias);
}

// ============================================================================
// BinaryTransformerBlockImpl
// ============================================================================

BinaryTransformerBlockImpl::BinaryTransformerBlockImpl(const BinaryTransformerBlockOptions& opts)
    : options(opts) {
    reset();
}

void BinaryTransformerBlockImpl::reset() {
    const int64_t d = options.d_model();
    const int64_t dff = options.d_ff();
    auto ste = options.ste_type();

    norm1 = register_module("norm1", torch::nn::LayerNorm(torch::nn::LayerNormOptions({d})));
    norm2 = register_module("norm2", torch::nn::LayerNorm(torch::nn::LayerNormOptions({d})));
    qkv_proj = register_module("qkv_proj", BinaryLinear(BinaryLinearOptions(d, 3 * d).ste_type(ste)));
    out_proj = register_module("out_proj", BinaryLinear(BinaryLinearOptions(d, d).ste_type(ste)));
    fc1 = register_module("fc1", BinaryLinear(BinaryLinearOptions(d, dff).ste_type(ste)));
    fc2 = register_module("fc2", BinaryLinear(BinaryLinearOptions(dff, d).ste_type(ste)));
}

torch::Tensor BinaryTransformerBlockImpl::forward(const torch::Tensor& x, bool is_causal) {
    const int64_t B = x.size(0);
    const int64_t S = x.size(1);
    const int64_t D = options.d_model();
    const int64_t H = options.nhead();
    const int64_t Dh = D / H;

    auto h = norm1->forward(x);
    auto qkv = qkv_proj->forward(h).view({B, S, 3, H, Dh}).permute({2, 0, 3, 1, 4});
    auto q = qkv[0];
    auto k = qkv[1];
    auto v = qkv[2];

    auto attn = at::scaled_dot_product_attention(q, k, v, c10::nullopt, 0.0, is_causal);
    attn = attn.transpose(1, 2).contiguous().view({B, S, D});
    auto x1 = x + out_proj->forward(attn);

    auto h2 = norm2->forward(x1);
    auto ffn = fc2->forward(torch::gelu(fc1->forward(h2)));
    return x1 + ffn;
}

void BinaryTransformerBlockImpl::freeze() {
    qkv_proj->freeze();
    out_proj->freeze();
    fc1->freeze();
    fc2->freeze();
}

void BinaryTransformerBlockImpl::unfreeze() {
    qkv_proj->unfreeze();
    out_proj->unfreeze();
    fc1->unfreeze();
    fc2->unfreeze();
}

// ============================================================================
// BinaryRetNetBlockImpl (RetNet 2.0: Multi-Scale Retention Parallel & Recurrent)
// ============================================================================

BinaryRetNetBlockImpl::BinaryRetNetBlockImpl(const BinaryRetNetBlockOptions& opts)
    : options(opts) {
    reset();
}

void BinaryRetNetBlockImpl::reset() {
    const int64_t d = options.d_model();
    const int64_t H = options.n_heads();
    const int64_t d_v = d * options.value_factor();
    const int64_t d_ff = d * options.ffn_mult();
    auto ste = options.ste_type();

    norm1 = register_module("norm1", torch::nn::LayerNorm(torch::nn::LayerNormOptions({d})));
    norm2 = register_module("norm2", torch::nn::LayerNorm(torch::nn::LayerNormOptions({d})));
    q_proj = register_module("q_proj", BinaryLinear(BinaryLinearOptions(d, d).bias(false).ste_type(ste)));
    k_proj = register_module("k_proj", BinaryLinear(BinaryLinearOptions(d, d).bias(false).ste_type(ste)));
    v_proj = register_module("v_proj", BinaryLinear(BinaryLinearOptions(d, d_v).bias(false).ste_type(ste)));
    g_proj = register_module("g_proj", BinaryLinear(BinaryLinearOptions(d, d_v).bias(false).ste_type(ste)));
    o_proj = register_module("o_proj", BinaryLinear(BinaryLinearOptions(d_v, d).bias(false).ste_type(ste)));
    ffn_up = register_module("ffn_up", BinaryLinear(BinaryLinearOptions(d, d_ff).bias(false).ste_type(ste)));
    ffn_down = register_module("ffn_down", BinaryLinear(BinaryLinearOptions(d_ff, d).bias(false).ste_type(ste)));

    auto h = torch::arange(H, torch::kFloat64);
    log_gamma = register_buffer("log_gamma", torch::log1p(-torch::pow(2.0, -5.0 - h)));
}

static std::pair<torch::Tensor, torch::Tensor> apply_rope_cpp(
    const torch::Tensor& q,
    const torch::Tensor& k,
    int64_t offset,
    double base) {
    const int64_t T = q.size(2);
    const int64_t dim = q.size(3);
    auto inv_freq = 1.0 / torch::pow(
        base, torch::arange(0, dim, 2, q.options().dtype(torch::kFloat32)) / static_cast<double>(dim));
    auto pos = torch::arange(T, q.options().dtype(torch::kFloat32)) + static_cast<float>(offset);
    auto freqs = pos.unsqueeze(-1) * inv_freq;
    auto emb = torch::cat({freqs, freqs}, -1);
    auto cos = emb.cos().to(q.dtype());
    auto sin = emb.sin().to(q.dtype());

    auto rot = [&](const torch::Tensor& x) {
        auto chunks = x.chunk(2, -1);
        auto rotated = torch::cat({-chunks[1], chunks[0]}, -1);
        return x * cos + rotated * sin;
    };
    return {rot(q), rot(k)};
}

std::pair<torch::Tensor, torch::Tensor> BinaryRetNetBlockImpl::forward(
    const torch::Tensor& x,
    const torch::Tensor& state,
    int64_t offset,
    const std::string& mode) {
    const int64_t B = x.size(0);
    const int64_t T = x.size(1);
    const int64_t H = options.n_heads();
    const int64_t dk = options.d_model() / H;
    const int64_t dv = dk * options.value_factor();
    const float scale = 1.0f / std::sqrt(static_cast<float>(dk));

    auto h = norm1->forward(x);
    auto q = q_proj->forward(h).view({B, T, H, dk}).transpose(1, 2);
    auto k = k_proj->forward(h).view({B, T, H, dk}).transpose(1, 2);
    auto v = v_proj->forward(h).view({B, T, H, dv}).transpose(1, 2);

    auto [qr, kr] = apply_rope_cpp(q, k, offset, options.rope_base());
    kr = kr * scale;

    auto lg = log_gamma.to(x.dtype()).view({H, 1, 1});
    torch::Tensor o;
    torch::Tensor new_state;

    if (mode == "recurrent") {
        auto S = state.defined() ? state : torch::zeros({B, H, dk, dv}, x.options());
        auto gamma = torch::exp(lg);
        std::vector<torch::Tensor> outs;
        outs.reserve(static_cast<size_t>(T));
        for (int64_t t = 0; t < T; ++t) {
            auto kt = kr.select(2, t).unsqueeze(3); // (B, H, dk, 1)
            auto vt = v.select(2, t).unsqueeze(2);  // (B, H, 1, dv)
            S = gamma * S + kt * vt;
            auto qt = qr.select(2, t).unsqueeze(2); // (B, H, 1, dk)
            outs.push_back(torch::matmul(qt, S));
        }
        o = torch::cat(outs, 2);
        new_state = S;
    } else {
        auto idx = torch::arange(T, x.options().dtype(torch::kFloat32));
        auto diff = idx.unsqueeze(1) - idx.unsqueeze(0);
        auto decay = torch::exp(diff.clamp_min(0.0f) * lg).masked_fill(diff < 0.0f, 0.0f);
        o = torch::matmul(torch::matmul(qr, kr.transpose(-1, -2)) * decay, v);
        if (state.defined()) {
            auto q_decay = torch::exp((idx + 1.0f) * lg.squeeze(-1));
            o = o + torch::matmul(qr, state) * q_decay.unsqueeze(-1);
        }
        auto k_decay = torch::exp((static_cast<float>(T - 1) - idx) * lg.squeeze(-1));
        new_state = torch::matmul((kr * k_decay.unsqueeze(-1)).transpose(-1, -2), v);
        if (state.defined()) {
            new_state = new_state + state * torch::exp(static_cast<float>(T) * lg);
        }
    }

    o = torch::layer_norm(o, {dv}, {}, {}, 1e-6);
    o = o.transpose(1, 2).contiguous().view({B, T, H * dv});
    auto y = o_proj->forward(torch::silu(g_proj->forward(h)) * o);
    auto x1 = x + y;
    auto x2 = x1 + ffn_down->forward(torch::gelu(ffn_up->forward(norm2->forward(x1))));
    return {x2, new_state};
}

void BinaryRetNetBlockImpl::freeze() {
    q_proj->freeze();
    k_proj->freeze();
    v_proj->freeze();
    g_proj->freeze();
    o_proj->freeze();
    ffn_up->freeze();
    ffn_down->freeze();
}

void BinaryRetNetBlockImpl::unfreeze() {
    q_proj->unfreeze();
    k_proj->unfreeze();
    v_proj->unfreeze();
    g_proj->unfreeze();
    o_proj->unfreeze();
    ffn_up->unfreeze();
    ffn_down->unfreeze();
}

} // namespace nn
} // namespace bitorch
