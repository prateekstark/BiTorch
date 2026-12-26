#include <bitorch/bitorch.h>
#include <torch/torch.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <tuple>
#include <vector>

namespace {

using Clock = std::chrono::high_resolution_clock;

void sync_device(torch::Device device) {
    if (device.is_cuda()) {
        torch::cuda::synchronize();
    }
}

// Best time per call in ms for each function. The functions take turns, so other load on
// the machine affects all of them alike, and the minimum drops the samples it slowed down.
// Calls shorter than 1 ms are repeated within a sample. Set BITORCH_BENCH_SECONDS to change
// how long each comparison samples (default 3).
std::array<double, 3> best_ms(const std::array<std::function<void()>, 3>& fns, torch::Device device) {
    const char* env = std::getenv("BITORCH_BENCH_SECONDS");
    const double seconds = env ? std::atof(env) : 3.0;
    auto sample = [&](const std::function<void()>& fn, int64_t calls) {
        sync_device(device);
        auto t0 = Clock::now();
        for (int64_t i = 0; i < calls; ++i) fn();
        sync_device(device);
        return std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / static_cast<double>(calls);
    };

    std::array<int64_t, 3> calls{};
    for (size_t f = 0; f < fns.size(); ++f) {
        double once = sample(fns[f], 1);
        for (int i = 0; i < 2; ++i) once = std::min(once, sample(fns[f], 1));
        calls[f] = std::max<int64_t>(1, std::llround(1.0 / once));
    }

    std::array<double, 3> best;
    best.fill(std::numeric_limits<double>::infinity());
    const auto start = Clock::now();
    for (int round = 0;
         round < 10 || std::chrono::duration<double>(Clock::now() - start).count() < seconds; ++round) {
        for (size_t f = 0; f < fns.size(); ++f) best[f] = std::min(best[f], sample(fns[f], calls[f]));
    }
    return best;
}

// Reference PyTorch/LibTorch naive BNN Linear (what a user writes in LibTorch without BiTorch)
struct LibTorchBNNLinearImpl : torch::nn::Module {
    torch::Tensor weight, bias;
    LibTorchBNNLinearImpl(int64_t in_f, int64_t out_f) {
        weight = register_parameter("weight", torch::randn({out_f, in_f}) * 0.1f);
        bias = register_parameter("bias", torch::zeros({out_f}));
    }
    torch::Tensor forward(const torch::Tensor& x) {
        // Straight-through sign(x) & sign(w) + XNOR-Net alpha
        auto x_bin = x + (torch::where(x >= 0.0f, 1.0f, -1.0f) - x).detach();
        auto w_bin = weight + (torch::where(weight >= 0.0f, 1.0f, -1.0f) - weight).detach();
        auto alpha = weight.abs().mean(1);
        return torch::linear(x_bin, w_bin) * alpha.unsqueeze(0) + bias.unsqueeze(0);
    }
};
TORCH_MODULE(LibTorchBNNLinear);

struct LibTorchBNNConv2dImpl : torch::nn::Module {
    torch::Tensor weight, bias;
    int64_t stride_, pad_;
    LibTorchBNNConv2dImpl(int64_t cin, int64_t cout, int64_t k, int64_t s, int64_t p)
        : stride_(s), pad_(p) {
        weight = register_parameter("weight", torch::randn({cout, cin, k, k}) * 0.1f);
        bias = register_parameter("bias", torch::zeros({cout}));
    }
    torch::Tensor forward(const torch::Tensor& x) {
        auto x_bin = x + (torch::where(x >= 0.0f, 1.0f, -1.0f) - x).detach();
        auto w_bin = weight + (torch::where(weight >= 0.0f, 1.0f, -1.0f) - weight).detach();
        auto alpha = weight.abs().mean({1, 2, 3});
        return torch::conv2d(x_bin, w_bin, {}, {stride_, stride_}, {pad_, pad_})
               * alpha.view({1, -1, 1, 1}) + bias.view({1, -1, 1, 1});
    }
};
TORCH_MODULE(LibTorchBNNConv2d);

void print_header(const std::string& title) {
    std::cout << "\n========================================================================================\n";
    std::cout << " " << title << "\n";
    std::cout << "========================================================================================\n";
    std::cout << std::left << std::setw(26) << "Benchmark"
              << std::right << std::setw(12) << "LibTorch FP32"
              << std::setw(14) << "LibTorch BNN"
              << std::setw(12) << "BiTorch"
              << std::setw(12) << "vs FP32"
              << std::setw(12) << "vs BNN" << "\n";
    std::cout << std::string(88, '-') << "\n";
}

void print_row(const std::string& name, double fp32_ms, double pt_bnn_ms, double bt_ms) {
    std::cout << std::left << std::setw(26) << name
              << std::right << std::fixed << std::setprecision(3)
              << std::setw(10) << fp32_ms << "ms"
              << std::setw(12) << pt_bnn_ms << "ms"
              << std::setw(10) << bt_ms << "ms"
              << std::setprecision(2)
              << std::setw(11) << (fp32_ms / bt_ms) << "x"
              << std::setw(11) << (pt_bnn_ms / bt_ms) << "x\n";
}

void run_benchmarks(torch::Device device) {
    const bool is_cuda = device.is_cuda();
    const std::string dev_name = is_cuda ? "CUDA GPU" : "CPU (AVX2+POPCNT+OpenMP)";
    auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(device);

    // 1. Linear Inference
    print_header("C++ Linear INFERENCE — " + dev_name);
    std::vector<std::tuple<int64_t, int64_t, int64_t>> lin_shapes = {
        {1, 1024, 1024},
        {32, 1024, 1024},
        {64, 2048, 2048},
        {128, 2048, 2048},
        {128, 4096, 4096},
    };
    for (auto [M, K, N] : lin_shapes) {
        auto x = torch::randn({M, K}, opts);
        torch::nn::Linear pt_fp32(K, N);
        pt_fp32->to(device); pt_fp32->eval();

        LibTorchBNNLinear pt_bnn(K, N);
        pt_bnn->to(device); pt_bnn->eval();

        bitorch::nn::BinaryLinear bt(K, N);
        bt->to(device); bt->eval(); bt->freeze();

        torch::NoGradGuard ng;
        auto [t_fp32, t_bnn, t_bt] = best_ms({
            [&]() { pt_fp32->forward(x); },
            [&]() { pt_bnn->forward(x); },
            [&]() { bt->forward(x); },
        }, device);

        print_row("Linear(" + std::to_string(M) + "x" + std::to_string(K) + "->" + std::to_string(N) + ")",
                  t_fp32, t_bnn, t_bt);
    }

    // 2. Linear Training (Forward + Backward + SGD Step)
    print_header("C++ Linear TRAINING (Fwd+Bwd) — " + dev_name);
    std::vector<std::tuple<int64_t, int64_t, int64_t>> train_shapes = {
        {64, 1024, 1024},
        {128, 2048, 2048},
        {128, 4096, 4096},
    };
    for (auto [M, K, N] : train_shapes) {
        auto x = torch::randn({M, K}, opts);
        torch::nn::Linear pt_fp32(K, N); pt_fp32->to(device);
        LibTorchBNNLinear pt_bnn(K, N); pt_bnn->to(device);
        bitorch::nn::BinaryLinear bt(K, N); bt->to(device);

        auto [t_fp32, t_bnn, t_bt] = best_ms({
            [&]() {
                pt_fp32->zero_grad();
                pt_fp32->forward(x).sum().backward();
            },
            [&]() {
                pt_bnn->zero_grad();
                pt_bnn->forward(x).sum().backward();
            },
            [&]() {
                bt->zero_grad();
                bt->forward(x).sum().backward();
            },
        }, device);

        print_row("Train(" + std::to_string(M) + "x" + std::to_string(K) + "->" + std::to_string(N) + ")",
                  t_fp32, t_bnn, t_bt);
    }

    // 3. Conv2d Inference
    print_header("C++ Conv2d INFERENCE — " + dev_name);
    struct ConvCfg { std::string label; int64_t B, Cin, Cout, H, W, k, s, p; };
    std::vector<ConvCfg> conv_cfgs = {
        {"Conv1x1 128->128 32x32", 4, 128, 128, 32, 32, 1, 1, 0},
        {"Conv3x3 64->64 32x32",   4, 64,  64,  32, 32, 3, 1, 1},
        {"Conv3x3 128->128 16x16", 4, 128, 128, 16, 16, 3, 1, 1},
        {"Conv3x3 256->256 16x16", 4, 256, 256, 16, 16, 3, 1, 1},
        {"Conv3x3 512->512 8x8",   4, 512, 512, 8,  8,  3, 1, 1},
    };
    for (const auto& c : conv_cfgs) {
        auto x = torch::randn({c.B, c.Cin, c.H, c.W}, opts);
        torch::nn::Conv2d pt_fp32(torch::nn::Conv2dOptions(c.Cin, c.Cout, c.k).stride(c.s).padding(c.p));
        pt_fp32->to(device); pt_fp32->eval();

        LibTorchBNNConv2d pt_bnn(c.Cin, c.Cout, c.k, c.s, c.p);
        pt_bnn->to(device); pt_bnn->eval();

        bitorch::nn::BinaryConv2d bt(bitorch::nn::BinaryConv2dOptions(c.Cin, c.Cout, c.k).stride(c.s).padding(c.p));
        bt->to(device); bt->eval(); bt->freeze();

        torch::NoGradGuard ng;
        auto [t_fp32, t_bnn, t_bt] = best_ms({
            [&]() { pt_fp32->forward(x); },
            [&]() { pt_bnn->forward(x); },
            [&]() { bt->forward(x); },
        }, device);

        print_row(c.label, t_fp32, t_bnn, t_bt);
    }
}

} // namespace

int main() {
    auto info = bitorch::get_backend_info();
    std::cout << "=== BiTorch vs LibTorch C++ Benchmark Suite (v" << BITORCH_VERSION_STRING << ") ===\n";
    std::cout << "CPU: AVX2=" << info.has_avx2 << " POPCNT=" << info.has_popcnt
              << " OpenMP=" << info.has_openmp << " threads=" << info.cpu_threads
              << " | CUDA=" << info.has_cuda << "\n";

    run_benchmarks(torch::kCPU);
    if (info.has_cuda) {
        run_benchmarks(torch::kCUDA);
    }
    return 0;
}
