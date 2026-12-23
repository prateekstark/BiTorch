#pragma once

#include <torch/torch.h>
#include "bitorch/config.h"
#include "bitorch/binary_tensor.h"

namespace bitorch {
namespace nn {

/// Identifies the latent contents a packed weight cache was built from, so in-place
/// updates (optimizer steps, loading a checkpoint) and device moves invalidate the cache.
struct LatentVersion {
    const void* data = nullptr;
    uint32_t version = 0;

    static LatentVersion of(const torch::Tensor& t) {
        return {t.unsafeGetTensorImpl()->data(), t.is_inference() ? 0u : static_cast<uint32_t>(t._version())};
    }
    bool matches(const torch::Tensor& t) const {
        const auto now = of(t);
        return data == now.data && version == now.version;
    }
};

// ============================================================================
// BinaryLinear (mirroring torch::nn::Linear)
// ============================================================================

struct BinaryLinearOptions {
    BinaryLinearOptions(int64_t in_features, int64_t out_features)
        : in_features_(in_features), out_features_(out_features) {}

    TORCH_ARG(int64_t, in_features);
    TORCH_ARG(int64_t, out_features);
    TORCH_ARG(bool, bias) = true;
    TORCH_ARG(bool, weight_scale) = true;
    TORCH_ARG(STEType, ste_type) = STEType::ApproxSign;
};

class BinaryLinearImpl : public torch::nn::Cloneable<BinaryLinearImpl> {
public:
    BinaryLinearImpl(int64_t in_features, int64_t out_features)
        : BinaryLinearImpl(BinaryLinearOptions(in_features, out_features)) {}
    explicit BinaryLinearImpl(const BinaryLinearOptions& options);

    void reset() override;
    void reset_parameters();

    torch::Tensor forward(const torch::Tensor& input);

    /// Pre-pack weights and cache alpha for ultra-fast inference (32x smaller weights).
    void freeze();
    /// Invalidate packed cache (automatically called on train(true)).
    void unfreeze();
    bool is_frozen() const { return frozen_; }

    void train(bool on = true) override;

    BinaryLinearOptions options;
    torch::Tensor weight;
    torch::Tensor bias;

private:
    bool frozen_ = false;
    LatentVersion packed_from_;
    torch::Tensor weight_packed_;
    torch::Tensor cached_alpha_;
};

TORCH_MODULE(BinaryLinear);

// ============================================================================
// BinaryConv2d (mirroring torch::nn::Conv2d)
// ============================================================================

struct BinaryConv2dOptions {
    BinaryConv2dOptions(int64_t in_channels, int64_t out_channels, int64_t kernel_size)
        : in_channels_(in_channels),
          out_channels_(out_channels),
          kernel_h_(kernel_size),
          kernel_w_(kernel_size) {}

    TORCH_ARG(int64_t, in_channels);
    TORCH_ARG(int64_t, out_channels);
    TORCH_ARG(int64_t, kernel_h);
    TORCH_ARG(int64_t, kernel_w);
    TORCH_ARG(int64_t, stride_h) = 1;
    TORCH_ARG(int64_t, stride_w) = 1;
    TORCH_ARG(int64_t, pad_h) = 0;
    TORCH_ARG(int64_t, pad_w) = 0;
    TORCH_ARG(int64_t, dil_h) = 1;
    TORCH_ARG(int64_t, dil_w) = 1;
    TORCH_ARG(bool, bias) = true;
    TORCH_ARG(bool, weight_scale) = true;
    TORCH_ARG(STEType, ste_type) = STEType::ApproxSign;

public:
    BinaryConv2dOptions& stride(int64_t s) { stride_h_ = s; stride_w_ = s; return *this; }
    BinaryConv2dOptions& padding(int64_t p) { pad_h_ = p; pad_w_ = p; return *this; }
    BinaryConv2dOptions& dilation(int64_t d) { dil_h_ = d; dil_w_ = d; return *this; }
};

class BinaryConv2dImpl : public torch::nn::Cloneable<BinaryConv2dImpl> {
public:
    BinaryConv2dImpl(int64_t in_channels, int64_t out_channels, int64_t kernel_size)
        : BinaryConv2dImpl(BinaryConv2dOptions(in_channels, out_channels, kernel_size)) {}
    explicit BinaryConv2dImpl(const BinaryConv2dOptions& options);

    void reset() override;
    void reset_parameters();

    torch::Tensor forward(const torch::Tensor& input);

    void freeze();
    void unfreeze();
    bool is_frozen() const { return frozen_; }

    void train(bool on = true) override;

    BinaryConv2dOptions options;
    torch::Tensor weight;
    torch::Tensor bias;

private:
    bool frozen_ = false;
    LatentVersion packed_from_;
    torch::Tensor weight_packed_;
    torch::Tensor cached_alpha_;
};

TORCH_MODULE(BinaryConv2d);

// ============================================================================
// BinaryActivation & ReActNet RPReLU
// ============================================================================

class BinaryActivationImpl : public torch::nn::Cloneable<BinaryActivationImpl> {
public:
    explicit BinaryActivationImpl(STEType ste_type = STEType::ApproxSign);
    void reset() override {}
    torch::Tensor forward(const torch::Tensor& input);
    STEType ste_type;
};
TORCH_MODULE(BinaryActivation);

/// ReActNet's RPReLU: shifted PReLU with learnable input & output biases per channel.
class RPReLUImpl : public torch::nn::Cloneable<RPReLUImpl> {
public:
    explicit RPReLUImpl(int64_t channels);
    void reset() override;
    torch::Tensor forward(const torch::Tensor& input);

    int64_t channels;
    torch::Tensor move1;
    torch::Tensor move2;
    torch::Tensor slope;
};
TORCH_MODULE(RPReLU);

// ============================================================================
// BiRealBasicBlock (SOTA Bi-Real Net residual block)
// ============================================================================

class BiRealBasicBlockImpl : public torch::nn::Cloneable<BiRealBasicBlockImpl> {
public:
    BiRealBasicBlockImpl(int64_t in_channels, int64_t out_channels, int64_t stride = 1);
    void reset() override;
    torch::Tensor forward(const torch::Tensor& x);
    void freeze();
    void unfreeze();

    int64_t in_channels, out_channels, stride;
    BinaryConv2d conv1{nullptr};
    torch::nn::BatchNorm2d bn1{nullptr};
    RPReLU act1{nullptr};
    BinaryConv2d conv2{nullptr};
    torch::nn::BatchNorm2d bn2{nullptr};
    RPReLU act2{nullptr};
    torch::nn::Sequential downsample{nullptr};
};
TORCH_MODULE(BiRealBasicBlock);

// ============================================================================
// BayesBinaryLinear (BayesBiNN 2.0 C++ module with packed MAP inference!)
// ============================================================================

struct BayesBinaryLinearOptions {
    BayesBinaryLinearOptions(int64_t in_features, int64_t out_features)
        : in_features_(in_features), out_features_(out_features) {}

    TORCH_ARG(int64_t, in_features);
    TORCH_ARG(int64_t, out_features);
    TORCH_ARG(bool, bias) = false;
    TORCH_ARG(double, lam_init) = 6.0;
    TORCH_ARG(double, tau) = 8.0;
    TORCH_ARG(bool, binary_activations) = false; // false=W1A32 (BitNet/BayesBiNN), true=W1A1 (XNOR-POPCNT)
    TORCH_ARG(bool, lrt) = false;
};

class BayesBinaryLinearImpl : public torch::nn::Cloneable<BayesBinaryLinearImpl> {
public:
    BayesBinaryLinearImpl(int64_t in_features, int64_t out_features)
        : BayesBinaryLinearImpl(BayesBinaryLinearOptions(in_features, out_features)) {}
    explicit BayesBinaryLinearImpl(const BayesBinaryLinearOptions& options);

    void reset() override;
    torch::Tensor forward(const torch::Tensor& input);

    void freeze();
    void unfreeze();
    void train(bool on = true) override;

    BayesBinaryLinearOptions options;
    torch::Tensor lam;
    torch::Tensor alpha;
    torch::Tensor bias;
    std::string mode = "sample"; // "sample" | "map" | "mean"
    double noise = 1.0;

private:
    bool frozen_ = false;
    LatentVersion packed_from_;
    torch::Tensor weight_packed_;
};
TORCH_MODULE(BayesBinaryLinear);

// ============================================================================
// BinaryMultiheadAttention & BinaryTransformerBlock (C++ LibTorch)
// ============================================================================

struct BinaryTransformerBlockOptions {
    BinaryTransformerBlockOptions(int64_t d_model, int64_t nhead)
        : d_model_(d_model), nhead_(nhead), d_ff_(d_model * 4) {}

    TORCH_ARG(int64_t, d_model);
    TORCH_ARG(int64_t, nhead);
    TORCH_ARG(int64_t, d_ff);
    TORCH_ARG(STEType, ste_type) = STEType::ApproxSign;
};

class BinaryTransformerBlockImpl : public torch::nn::Cloneable<BinaryTransformerBlockImpl> {
public:
    BinaryTransformerBlockImpl(int64_t d_model, int64_t nhead)
        : BinaryTransformerBlockImpl(BinaryTransformerBlockOptions(d_model, nhead)) {}
    explicit BinaryTransformerBlockImpl(const BinaryTransformerBlockOptions& options);

    void reset() override;
    torch::Tensor forward(const torch::Tensor& x, bool is_causal = false);
    void freeze();
    void unfreeze();

    BinaryTransformerBlockOptions options;
    torch::nn::LayerNorm norm1{nullptr};
    torch::nn::LayerNorm norm2{nullptr};
    BinaryLinear qkv_proj{nullptr};
    BinaryLinear out_proj{nullptr};
    BinaryLinear fc1{nullptr};
    BinaryLinear fc2{nullptr};
};
TORCH_MODULE(BinaryTransformerBlock);

// ============================================================================
// BinaryRetNetBlock (C++ LibTorch RetNet 2.0 block: Parallel & O(1) Recurrent)
// ============================================================================

struct BinaryRetNetBlockOptions {
    BinaryRetNetBlockOptions(int64_t d_model, int64_t n_heads)
        : d_model_(d_model), n_heads_(n_heads) {}

    TORCH_ARG(int64_t, d_model);
    TORCH_ARG(int64_t, n_heads);
    TORCH_ARG(int64_t, value_factor) = 2;
    TORCH_ARG(int64_t, ffn_mult) = 2;
    TORCH_ARG(double, rope_base) = 10000.0;
    TORCH_ARG(STEType, ste_type) = STEType::ApproxSign;
};

class BinaryRetNetBlockImpl : public torch::nn::Cloneable<BinaryRetNetBlockImpl> {
public:
    BinaryRetNetBlockImpl(int64_t d_model, int64_t n_heads)
        : BinaryRetNetBlockImpl(BinaryRetNetBlockOptions(d_model, n_heads)) {}
    explicit BinaryRetNetBlockImpl(const BinaryRetNetBlockOptions& options);

    void reset() override;

    /// Returns {output, new_state}. mode: "parallel" or "recurrent".
    std::pair<torch::Tensor, torch::Tensor> forward(
        const torch::Tensor& x,
        const torch::Tensor& state = torch::Tensor(),
        int64_t offset = 0,
        const std::string& mode = "parallel");

    void freeze();
    void unfreeze();

    BinaryRetNetBlockOptions options;
    torch::nn::LayerNorm norm1{nullptr};
    torch::nn::LayerNorm norm2{nullptr};
    BinaryLinear q_proj{nullptr};
    BinaryLinear k_proj{nullptr};
    BinaryLinear v_proj{nullptr};
    BinaryLinear g_proj{nullptr};
    BinaryLinear o_proj{nullptr};
    BinaryLinear ffn_up{nullptr};
    BinaryLinear ffn_down{nullptr};
    torch::Tensor log_gamma;
};
TORCH_MODULE(BinaryRetNetBlock);

} // namespace nn
} // namespace bitorch
