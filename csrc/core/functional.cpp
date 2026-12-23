#include "bitorch/functional.h"
#include "bitorch/kernels.h"

#include <ATen/ops/convolution_backward.h>
#include <c10/core/DeviceGuard.h>

namespace bitorch {
namespace functional {

namespace {

/// Autograd-tracked cast so half / bfloat16 (AMP) and double tensors work like in torch.nn.
torch::Tensor to_f32(const torch::Tensor& t) {
    TORCH_CHECK(t.is_floating_point(), "BiTorch expects floating-point tensors, got ", t.dtype());
    return t.to(torch::kFloat32);
}

c10::OptionalDeviceGuard cuda_guard(const torch::Tensor& t) {
    return c10::OptionalDeviceGuard(
        t.is_cuda() ? c10::optional<c10::Device>(t.device()) : c10::nullopt);
}

// ============================================================================
// SignSTEFn: Autograd Function for sign(x) with configurable STE
// ============================================================================
class SignSTEFn : public torch::autograd::Function<SignSTEFn> {
public:
    static torch::Tensor forward(
        torch::autograd::AutogradContext* ctx,
        const torch::Tensor& input,
        int64_t ste_type_int) {
        ctx->save_for_backward({input});
        ctx->saved_data["ste_type"] = ste_type_int;

        auto in_c = input.contiguous();
        auto out = torch::empty_like(in_c);
        if (in_c.is_cuda()) {
#ifdef BITORCH_WITH_CUDA
            kernels::sign_forward_cuda(in_c.data_ptr<float>(), out.data_ptr<float>(), in_c.numel());
#else
            TORCH_CHECK(false, "BiTorch compiled without CUDA");
#endif
        } else {
            kernels::sign_forward_cpu(in_c.data_ptr<float>(), out.data_ptr<float>(), in_c.numel());
        }
        return out;
    }

    static torch::autograd::tensor_list backward(
        torch::autograd::AutogradContext* ctx,
        torch::autograd::tensor_list grad_outputs) {
        auto saved = ctx->get_saved_variables();
        auto input = saved[0].contiguous();
        auto grad_out = grad_outputs[0].contiguous();
        auto ste_type = static_cast<STEType>(ctx->saved_data["ste_type"].toInt());

        auto grad_in = torch::empty_like(input);
        if (input.is_cuda()) {
#ifdef BITORCH_WITH_CUDA
            kernels::ste_backward_cuda(
                grad_out.data_ptr<float>(), input.data_ptr<float>(),
                grad_in.data_ptr<float>(), input.numel(), ste_type);
#else
            TORCH_CHECK(false, "BiTorch compiled without CUDA");
#endif
        } else {
            kernels::ste_backward_cpu(
                grad_out.data_ptr<float>(), input.data_ptr<float>(),
                grad_in.data_ptr<float>(), input.numel(), ste_type);
        }
        return {grad_in, torch::Tensor()};
    }
};

// ============================================================================
// BinaryLinearFn: Autograd Function for BinaryLinear
// ============================================================================
class BinaryLinearFn : public torch::autograd::Function<BinaryLinearFn> {
public:
    static torch::Tensor forward(
        torch::autograd::AutogradContext* ctx,
        const torch::Tensor& input,
        const torch::Tensor& weight,
        const torch::Tensor& bias,
        bool has_bias,
        bool weight_scale,
        int64_t ste_type_int) {

        TORCH_CHECK(input.device() == weight.device(),
                    "BiTorch binary_linear input and weight must be on the same device");
        const int64_t in_features = weight.size(1);
        TORCH_CHECK(input.dim() >= 1 && input.size(-1) == in_features,
                    "BiTorch binary_linear: input last dim (", input.size(-1),
                    ") != in_features (", in_features, ")");
        auto in_2d = input.contiguous().view({-1, in_features});
        auto a_packed = kernels::pack_tensor(in_2d);

        torch::Tensor b_packed;
        torch::Tensor alpha;
        if (weight_scale) {
            auto res = kernels::pack_tensor_with_alpha(weight);
            b_packed = res.first;
            alpha = res.second;
        } else {
            b_packed = kernels::pack_tensor(weight);
            alpha = torch::empty({0}, input.options());
        }

        c10::optional<torch::Tensor> alpha_opt = weight_scale ? c10::optional<torch::Tensor>(alpha) : c10::nullopt;
        c10::optional<torch::Tensor> bias_opt = has_bias ? c10::optional<torch::Tensor>(bias) : c10::nullopt;

        auto out_2d = kernels::bgemm(a_packed, b_packed, in_features, alpha_opt, bias_opt);

        // The CPU backward multiplies by the packed operands directly (32x smaller than FP32).
        const bool cpu = !input.is_cuda();
        ctx->save_for_backward(
            {input, weight, alpha, cpu ? a_packed : torch::Tensor(), cpu ? b_packed : torch::Tensor()});
        ctx->saved_data["has_bias"] = has_bias;
        ctx->saved_data["weight_scale"] = weight_scale;
        ctx->saved_data["ste_type"] = ste_type_int;

        std::vector<int64_t> out_shape(input.sizes().begin(), input.sizes().end());
        out_shape.back() = weight.size(0);
        return out_2d.view(out_shape);
    }

    static torch::autograd::tensor_list backward(
        torch::autograd::AutogradContext* ctx,
        torch::autograd::tensor_list grad_outputs) {
        auto saved = ctx->get_saved_variables();
        const auto& input = saved[0];
        const auto& weight = saved[1];
        const auto& alpha = saved[2];
        const bool has_bias = ctx->saved_data["has_bias"].toBool();
        const bool weight_scale = ctx->saved_data["weight_scale"].toBool();
        const auto ste_type = static_cast<STEType>(ctx->saved_data["ste_type"].toInt());

        const auto& grad_output = grad_outputs[0];
        const bool need_gi = ctx->needs_input_grad(0);
        const bool need_gw = ctx->needs_input_grad(1);
        const bool need_gb = has_bias && ctx->needs_input_grad(2);

        torch::Tensor grad_input;
        torch::Tensor grad_weight;

        if (!input.is_cuda()) {
            kernels::blinear_backward_cpu(
                grad_output, input, saved[3], saved[4], weight_scale ? alpha : torch::Tensor(), ste_type,
                need_gi, need_gw, grad_input, grad_weight);
        } else {
#ifdef BITORCH_WITH_CUDA
            if (need_gi || need_gw) {
                auto go_2d = grad_output.contiguous().view({-1, weight.size(0)});
                auto in_2d = input.contiguous().view({-1, weight.size(1)});
                auto go_scaled = (weight_scale && alpha.defined())
                    ? (go_2d * alpha.unsqueeze(0))
                    : go_2d;

                if (need_gi) {
                    auto w_c = weight.contiguous();
                    auto w_bin = torch::empty_like(w_c);
                    kernels::sign_forward_cuda(
                        w_c.data_ptr<float>(), w_bin.data_ptr<float>(), w_c.numel());
                    auto gi_raw = torch::mm(go_scaled, w_bin);
                    grad_input = torch::empty_like(gi_raw);
                    kernels::ste_backward_cuda(
                        gi_raw.data_ptr<float>(), in_2d.data_ptr<float>(),
                        grad_input.data_ptr<float>(), in_2d.numel(), ste_type);
                    grad_input = grad_input.view(input.sizes());
                }

                if (need_gw) {
                    auto x_bin = torch::empty_like(in_2d);
                    kernels::sign_forward_cuda(
                        in_2d.data_ptr<float>(), x_bin.data_ptr<float>(), in_2d.numel());
                    grad_weight = torch::mm(go_scaled.t(), x_bin);
                }
            }
#else
            TORCH_CHECK(false, "BiTorch compiled without CUDA");
#endif
        }

        torch::Tensor grad_bias;
        if (need_gb) {
            auto go_2d = grad_output.contiguous().view({-1, weight.size(0)});
            grad_bias = go_2d.sum(0);
        }

        return {grad_input, grad_weight, grad_bias, torch::Tensor(), torch::Tensor(), torch::Tensor()};
    }
};

// ============================================================================
// BinaryConv2dFn: Autograd Function for BinaryConv2d
// ============================================================================
class BinaryConv2dFn : public torch::autograd::Function<BinaryConv2dFn> {
public:
    static torch::Tensor forward(
        torch::autograd::AutogradContext* ctx,
        const torch::Tensor& input,
        const torch::Tensor& weight,
        const torch::Tensor& bias,
        bool has_bias,
        int64_t stride_h, int64_t stride_w,
        int64_t pad_h, int64_t pad_w,
        int64_t dil_h, int64_t dil_w,
        bool weight_scale,
        int64_t ste_type_int) {

        TORCH_CHECK(input.dim() == 4 && weight.dim() == 4 && input.size(1) == weight.size(1),
                    "BiTorch binary_conv2d: expected [B, ", weight.size(1), ", H, W] input, got ", input.sizes());
        const int64_t C_out = weight.size(0);
        const int64_t kH = weight.size(2);
        const int64_t kW = weight.size(3);

        // Permute [C_out, C_in, kH, kW] -> [C_out, kH, kW, C_in] for word-aligned 1-bit im2col!
        auto w_nhwc = weight.permute({0, 2, 3, 1}).contiguous().view({C_out, -1});

        torch::Tensor w_packed;
        torch::Tensor alpha;
        if (weight_scale) {
            auto res = kernels::pack_tensor_with_alpha(w_nhwc);
            w_packed = res.first;
            alpha = res.second;
        } else {
            w_packed = kernels::pack_tensor(w_nhwc);
        }

        c10::optional<torch::Tensor> alpha_opt = weight_scale ? c10::optional<torch::Tensor>(alpha) : c10::nullopt;
        c10::optional<torch::Tensor> bias_opt = has_bias ? c10::optional<torch::Tensor>(bias) : c10::nullopt;

        auto out = kernels::bconv2d_forward_packed(
            input, w_packed, C_out, kH, kW,
            stride_h, stride_w, pad_h, pad_w, dil_h, dil_w,
            alpha_opt, bias_opt);

        ctx->save_for_backward({input, weight, alpha});
        ctx->saved_data["has_bias"] = has_bias;
        ctx->saved_data["stride_h"] = stride_h;
        ctx->saved_data["stride_w"] = stride_w;
        ctx->saved_data["pad_h"] = pad_h;
        ctx->saved_data["pad_w"] = pad_w;
        ctx->saved_data["dil_h"] = dil_h;
        ctx->saved_data["dil_w"] = dil_w;
        ctx->saved_data["weight_scale"] = weight_scale;
        ctx->saved_data["ste_type"] = ste_type_int;

        return out;
    }

    static torch::autograd::tensor_list backward(
        torch::autograd::AutogradContext* ctx,
        torch::autograd::tensor_list grad_outputs) {
        auto saved = ctx->get_saved_variables();
        auto input = saved[0].contiguous();
        auto weight = saved[1].contiguous();
        const auto& alpha = saved[2];
        const bool has_bias = ctx->saved_data["has_bias"].toBool();
        const int64_t stride_h = ctx->saved_data["stride_h"].toInt();
        const int64_t stride_w = ctx->saved_data["stride_w"].toInt();
        const int64_t pad_h = ctx->saved_data["pad_h"].toInt();
        const int64_t pad_w = ctx->saved_data["pad_w"].toInt();
        const int64_t dil_h = ctx->saved_data["dil_h"].toInt();
        const int64_t dil_w = ctx->saved_data["dil_w"].toInt();
        const bool weight_scale = ctx->saved_data["weight_scale"].toBool();
        const auto ste_type = static_cast<STEType>(ctx->saved_data["ste_type"].toInt());

        const bool need_gi = ctx->needs_input_grad(0);
        const bool need_gw = ctx->needs_input_grad(1);
        const bool need_gb = has_bias && ctx->needs_input_grad(2);

        auto grad_out = grad_outputs[0].contiguous();
        auto go_scaled = (weight_scale && alpha.defined())
            ? (grad_out * alpha.view({1, -1, 1, 1}))
            : grad_out;

        torch::Tensor grad_input;
        torch::Tensor grad_weight;

        if (need_gi || need_gw) {
            torch::Tensor x_bin = need_gw ? torch::empty_like(input) : input;
            torch::Tensor w_bin = need_gi ? torch::empty_like(weight) : weight;
            if (input.is_cuda()) {
#ifdef BITORCH_WITH_CUDA
                if (need_gw) kernels::sign_forward_cuda(input.data_ptr<float>(), x_bin.data_ptr<float>(), input.numel());
                if (need_gi) kernels::sign_forward_cuda(weight.data_ptr<float>(), w_bin.data_ptr<float>(), weight.numel());
#else
                TORCH_CHECK(false, "BiTorch compiled without CUDA");
#endif
            } else {
                if (need_gw) kernels::sign_forward_cpu(input.data_ptr<float>(), x_bin.data_ptr<float>(), input.numel());
                if (need_gi) kernels::sign_forward_cpu(weight.data_ptr<float>(), w_bin.data_ptr<float>(), weight.numel());
            }

            std::array<bool, 3> mask = {need_gi, need_gw, false};
            auto grads = at::convolution_backward(
                go_scaled, x_bin, w_bin,
                c10::nullopt,
                {stride_h, stride_w},
                {pad_h, pad_w},
                {dil_h, dil_w},
                false,
                {0, 0},
                1,
                mask);

            if (need_gi) {
                auto gi_raw = std::get<0>(grads).contiguous();
                grad_input = torch::empty_like(input);
                if (input.is_cuda()) {
#ifdef BITORCH_WITH_CUDA
                    kernels::ste_backward_cuda(
                        gi_raw.data_ptr<float>(), input.data_ptr<float>(),
                        grad_input.data_ptr<float>(), input.numel(), ste_type);
#else
                    TORCH_CHECK(false, "BiTorch compiled without CUDA");
#endif
                } else {
                    kernels::ste_backward_cpu(
                        gi_raw.data_ptr<float>(), input.data_ptr<float>(),
                        grad_input.data_ptr<float>(), input.numel(), ste_type);
                }
            }
            if (need_gw) {
                grad_weight = std::get<1>(grads);
            }
        }

        torch::Tensor grad_bias;
        if (need_gb) {
            grad_bias = grad_out.sum({0, 2, 3});
        }

        return {
            grad_input, grad_weight, grad_bias,
            torch::Tensor(), torch::Tensor(), torch::Tensor(),
            torch::Tensor(), torch::Tensor(), torch::Tensor(),
            torch::Tensor(), torch::Tensor(), torch::Tensor()
        };
    }
};

} // anonymous namespace

torch::Tensor sign_ste(const torch::Tensor& input, STEType ste_type) {
    auto guard = cuda_guard(input);
    return SignSTEFn::apply(to_f32(input), static_cast<int64_t>(ste_type)).to(input.dtype());
}

torch::Tensor binary_linear(
    const torch::Tensor& input,
    const torch::Tensor& weight,
    const c10::optional<torch::Tensor>& bias,
    bool weight_scale,
    STEType ste_type) {
    const bool has_bias = bias.has_value() && bias->defined();
    auto x = to_f32(input);
    torch::Tensor bias_t = has_bias ? to_f32(*bias) : torch::empty({0}, x.options());
    auto guard = cuda_guard(x);
    return BinaryLinearFn::apply(
        x, to_f32(weight), bias_t, has_bias, weight_scale, static_cast<int64_t>(ste_type))
        .to(input.dtype());
}

torch::Tensor binary_linear_packed(
    const torch::Tensor& input,
    const torch::Tensor& weight_packed,
    int64_t in_features,
    const c10::optional<torch::Tensor>& alpha,
    const c10::optional<torch::Tensor>& bias) {
    return kernels::blinear_forward_packed(input, weight_packed, in_features, alpha, bias);
}

torch::Tensor binary_conv2d(
    const torch::Tensor& input,
    const torch::Tensor& weight,
    const c10::optional<torch::Tensor>& bias,
    int64_t stride_h, int64_t stride_w,
    int64_t pad_h, int64_t pad_w,
    int64_t dil_h, int64_t dil_w,
    bool weight_scale,
    STEType ste_type) {
    const bool has_bias = bias.has_value() && bias->defined();
    auto x = to_f32(input);
    torch::Tensor bias_t = has_bias ? to_f32(*bias) : torch::empty({0}, x.options());
    auto guard = cuda_guard(x);
    return BinaryConv2dFn::apply(
        x, to_f32(weight), bias_t, has_bias,
        stride_h, stride_w, pad_h, pad_w, dil_h, dil_w,
        weight_scale, static_cast<int64_t>(ste_type))
        .to(input.dtype());
}

torch::Tensor binary_conv2d_packed(
    const torch::Tensor& input,
    const torch::Tensor& weight_packed,
    int64_t out_channels, int64_t kH, int64_t kW,
    int64_t stride_h, int64_t stride_w,
    int64_t pad_h, int64_t pad_w,
    int64_t dil_h, int64_t dil_w,
    const c10::optional<torch::Tensor>& alpha,
    const c10::optional<torch::Tensor>& bias) {
    return kernels::bconv2d_forward_packed(
        input, weight_packed, out_channels, kH, kW,
        stride_h, stride_w, pad_h, pad_w, dil_h, dil_w,
        alpha, bias);
}

} // namespace functional
} // namespace bitorch
