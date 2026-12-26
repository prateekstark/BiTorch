#include <torch/extension.h>
#include "bitorch/bitorch.h"

namespace py = pybind11;

PYBIND11_MODULE(_C, m) {
    m.doc() = "BiTorch C++/CUDA high-performance Binary Neural Network backend";

    py::enum_<bitorch::STEType>(m, "STEType")
        .value("Clipped", bitorch::STEType::Clipped)
        .value("ApproxSign", bitorch::STEType::ApproxSign)
        .value("Identity", bitorch::STEType::Identity)
        .value("Tanh", bitorch::STEType::Tanh)
        .export_values();

    m.def("backend_info", []() {
        auto info = bitorch::get_backend_info();
        py::dict d;
        d["version"] = BITORCH_VERSION_STRING;
        d["has_avx2"] = info.has_avx2;
        d["has_popcnt"] = info.has_popcnt;
        d["has_openmp"] = info.has_openmp;
        d["has_cuda"] = info.has_cuda;
        d["cpu_threads"] = info.cpu_threads;
        return d;
    }, "Return hardware and backend capabilities");

    // Low-level bit-packing & XNOR-POPCNT GEMM
    m.def("pack_bits", &bitorch::kernels::pack_tensor,
          py::arg("input"),
          "Pack FP32 tensor along last dimension into 1-bit storage (int64 CPU / int32 CUDA)");

    m.def("pack_bits_with_alpha", &bitorch::kernels::pack_tensor_with_alpha,
          py::arg("input"),
          "Fused 1-bit packing + per-row L1 mean alpha computation");

    m.def("unpack_bits", &bitorch::kernels::unpack_tensor,
          py::arg("packed"), py::arg("orig_cols"),
          "Unpack 1-bit storage back to FP32 {-1, +1}");

    m.def("bgemm", &bitorch::kernels::bgemm,
          py::arg("a_packed"), py::arg("b_packed"), py::arg("K"),
          py::arg("alpha") = c10::nullopt,
          py::arg("bias") = c10::nullopt,
          "High-performance XNOR-POPCNT GEMM");

    // Autograd-enabled functional ops (direct C++ torch::autograd::Function!)
    m.def("sign_ste",
          [](const torch::Tensor& input, const std::string& ste) {
              return bitorch::functional::sign_ste(input, bitorch::parse_ste_type(ste));
          },
          py::arg("input"), py::arg("ste") = "approx_sign",
          "Autograd-enabled sign(x) with configurable STE");

    m.def("binary_linear",
          [](const torch::Tensor& input,
             const torch::Tensor& weight,
             const c10::optional<torch::Tensor>& bias,
             bool weight_scale,
             const std::string& ste) {
              return bitorch::functional::binary_linear(
                  input, weight, bias, weight_scale, bitorch::parse_ste_type(ste));
          },
          py::arg("input"),
          py::arg("weight"),
          py::arg("bias") = c10::nullopt,
          py::arg("weight_scale") = true,
          py::arg("ste") = "approx_sign",
          "Autograd-enabled BinaryLinear forward + fused STE backward");

    m.def("binary_linear_packed",
          &bitorch::functional::binary_linear_packed,
          py::arg("input"),
          py::arg("weight_packed"),
          py::arg("in_features"),
          py::arg("alpha") = c10::nullopt,
          py::arg("bias") = c10::nullopt,
          "Fast inference-only W1A1 BinaryLinear with pre-packed 1-bit weights");

    m.def("w1a32_linear_packed",
          &bitorch::kernels::w1a32_linear_packed,
          py::arg("input"),
          py::arg("weight_packed"),
          py::arg("in_features"),
          py::arg("alpha") = c10::nullopt,
          py::arg("bias") = c10::nullopt,
          "Fast W1A32 (1-bit packed weights x FP32 activations) linear kernel (BitNet/BayesBiNN)");

    m.def("w1a8_linear_packed",
          &bitorch::kernels::w1a8_linear_packed,
          py::arg("input"),
          py::arg("weight_packed"),
          py::arg("in_features"),
          py::arg("alpha") = c10::nullopt,
          py::arg("bias") = c10::nullopt,
          "Fast BitNet W1A8 (1-bit packed weights x per-token INT8 activations) linear kernel");

    m.def("w158a8_linear_packed",
          &bitorch::kernels::w158a8_linear_packed,
          py::arg("input"),
          py::arg("pos_packed"),
          py::arg("neg_packed"),
          py::arg("in_features"),
          py::arg("alpha") = c10::nullopt,
          py::arg("bias") = c10::nullopt,
          "Fast BitNet b1.58 Ternary W1.58A8 (ternary {-1,0,+1} weights x per-token INT8 activations) kernel");

    m.def("w1x2a8_linear_packed",
          &bitorch::kernels::w1x2a8_linear_packed,
          py::arg("input"),
          py::arg("w1_packed"),
          py::arg("w2_packed"),
          py::arg("in_features"),
          py::arg("alpha1"),
          py::arg("alpha2"),
          py::arg("bias") = c10::nullopt,
          "Fast Dual-Basis 1-bit W1x2A8 (alpha1*B1 + alpha2*B2 x per-token INT8 activations) kernel");

    m.def("quantize_int8",
          &bitorch::kernels::quantize_int8,
          py::arg("weight"),
          "Per-row INT8 quantization of a CPU weight for int8_linear: returns (weight_q, scale)");

    m.def("int8_linear",
          &bitorch::kernels::int8_linear,
          py::arg("input"),
          py::arg("weight_q"),
          py::arg("scale"),
          py::arg("in_features"),
          "INT8-weight linear kernel (inference only; weights from bitorch.functional.quantize_int8)");

    m.def("packed_linear_vjp",
          &bitorch::kernels::packed_linear_vjp,
          py::arg("grad_out"),
          py::arg("weight_packed"),
          py::arg("in_features"),
          py::arg("alpha") = c10::nullopt,
          "Input gradient of a packed linear layer: (grad_out * alpha) @ sign(W)");

    m.def("binary_conv2d",
          [](const torch::Tensor& input,
             const torch::Tensor& weight,
             const c10::optional<torch::Tensor>& bias,
             int64_t stride_h, int64_t stride_w,
             int64_t pad_h, int64_t pad_w,
             int64_t dil_h, int64_t dil_w,
             bool weight_scale,
             const std::string& ste) {
              return bitorch::functional::binary_conv2d(
                  input, weight, bias,
                  stride_h, stride_w, pad_h, pad_w, dil_h, dil_w,
                  weight_scale, bitorch::parse_ste_type(ste));
          },
          py::arg("input"),
          py::arg("weight"),
          py::arg("bias") = c10::nullopt,
          py::arg("stride_h") = 1, py::arg("stride_w") = 1,
          py::arg("pad_h") = 0, py::arg("pad_w") = 0,
          py::arg("dil_h") = 1, py::arg("dil_w") = 1,
          py::arg("weight_scale") = true,
          py::arg("ste") = "approx_sign",
          "Autograd-enabled BinaryConv2d forward + fused STE backward");

    m.def("binary_conv2d_packed",
          &bitorch::functional::binary_conv2d_packed,
          py::arg("input"),
          py::arg("weight_packed"),
          py::arg("out_channels"), py::arg("kH"), py::arg("kW"),
          py::arg("stride_h") = 1, py::arg("stride_w") = 1,
          py::arg("pad_h") = 0, py::arg("pad_w") = 0,
          py::arg("dil_h") = 1, py::arg("dil_w") = 1,
          py::arg("alpha") = c10::nullopt,
          py::arg("bias") = c10::nullopt,
          "Fast inference-only BinaryConv2d with pre-packed 1-bit weights");

    m.def("bop_flip_packed",
          &bitorch::kernels::bop_flip_packed,
          py::arg("w_packed"),
          py::arg("momentum"),
          py::arg("delta_w"),
          py::arg("in_features"),
          py::arg("gamma") = 0.05,
          py::arg("threshold") = 1e-4,
          "In-place 1-bit Bop bitwise XOR weight flipper (CPU & CUDA)");

    m.def("hebbian_ff_bop_step",
          &bitorch::kernels::hebbian_ff_bop_step,
          py::arg("x_pos"),
          py::arg("x_neg"),
          py::arg("w_packed"),
          py::arg("momentum"),
          py::arg("alpha") = c10::nullopt,
          py::arg("bias") = c10::nullopt,
          py::arg("in_features") = 0,
          py::arg("beta") = 2.0,
          py::arg("gamma") = 0.05,
          py::arg("threshold") = 1e-4,
          py::arg("lr_bias") = 1e-2,
          "Zero-autograd Pure-Bit Hebbian-FF + in-place 1-bit Bop weight flipper (CPU & CUDA)");
}
