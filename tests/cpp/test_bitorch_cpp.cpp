#include <bitorch/bitorch.h>
#include <torch/torch.h>

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int g_passed = 0;
int g_failed = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "  [FAIL] " << msg << "\n";
        ++g_failed;
    } else {
        ++g_passed;
    }
}

torch::Tensor ref_sign(const torch::Tensor& x) {
    return torch::where(x >= 0.0f, torch::ones_like(x), -torch::ones_like(x));
}

void test_pack_unpack(torch::Device device) {
    std::cout << "[Test] pack/unpack + alpha (" << device << ")\n";
    for (int64_t cols : {1, 7, 31, 32, 33, 63, 64, 65, 128, 255, 512, 1024}) {
        auto x = torch::randn({17, cols}, torch::TensorOptions().dtype(torch::kFloat32).device(device));
        auto bt = bitorch::BinaryTensor::pack(x, /*compute_alpha=*/true);
        auto unpacked = bt.unpack(/*apply_alpha=*/false);
        auto expected = ref_sign(x);
        double max_err = (unpacked - expected).abs().max().item<double>();
        check(max_err == 0.0, "unpack exact match cols=" + std::to_string(cols));

        auto expected_alpha = x.abs().mean(1);
        double alpha_err = (bt.alpha().value() - expected_alpha).abs().max().item<double>();
        check(alpha_err < 1e-5, "alpha match cols=" + std::to_string(cols) + " err=" + std::to_string(alpha_err));
    }
    auto big = torch::randn({512, 1024}, torch::TensorOptions().dtype(torch::kFloat32).device(device));
    auto bt_big = bitorch::BinaryTensor::pack(big, false);
    check(bt_big.compression_ratio() > 31.9, "compression ratio ~32x");
}

void test_bgemm(torch::Device device) {
    std::cout << "[Test] bgemm exactness (" << device << ")\n";
    std::vector<std::tuple<int64_t, int64_t, int64_t>> shapes = {
        {1, 1, 1},
        {1, 16, 64},
        {3, 7, 65},
        {16, 32, 128},
        {33, 67, 257},
        {64, 128, 512},
        {128, 256, 2048},
    };
    for (auto [M, N, K] : shapes) {
        auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(device);
        auto A = torch::randn({M, K}, opts);
        auto B = torch::randn({N, K}, opts);
        auto bias = torch::randn({N}, opts);

        auto a_p = bitorch::kernels::pack_tensor(A);
        auto [b_p, alpha] = bitorch::kernels::pack_tensor_with_alpha(B);

        auto out = bitorch::kernels::bgemm(a_p, b_p, K, alpha, bias);
        auto ref = torch::mm(ref_sign(A), ref_sign(B).t()) * alpha.unsqueeze(0) + bias.unsqueeze(0);

        double max_err = (out - ref).abs().max().item<double>();
        check(max_err < 1e-3, "bgemm (" + std::to_string(M) + "," + std::to_string(N) + "," + std::to_string(K) + ") err=" + std::to_string(max_err));
    }
}

void test_bconv2d(torch::Device device) {
    std::cout << "[Test] bconv2d exactness (" << device << ")\n";
    struct Case { int64_t B, Cin, Cout, H, W, k, s, p; };
    std::vector<Case> cases = {
        {2, 64, 64, 8, 8, 1, 1, 0},   // 1x1 aligned fast path
        {2, 64, 64, 8, 8, 3, 1, 1},   // 3x3 aligned + padding=1
        {2, 64, 128, 8, 8, 3, 2, 1},  // 3x3 stride=2 + padding=1
        {2, 16, 32, 7, 7, 3, 1, 1},   // unaligned Cin + padding=1
        {1, 19, 23, 9, 9, 3, 1, 0},   // prime Cin, no padding
    };
    for (const auto& c : cases) {
        auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(device);
        auto x = torch::randn({c.B, c.Cin, c.H, c.W}, opts);
        auto w = torch::randn({c.Cout, c.Cin, c.k, c.k}, opts);
        auto b = torch::randn({c.Cout}, opts);

        auto out = bitorch::functional::binary_conv2d(
            x, w, b, c.s, c.s, c.p, c.p, 1, 1, /*weight_scale=*/true);

        auto alpha = w.abs().mean({1, 2, 3});
        auto ref = torch::conv2d(ref_sign(x), ref_sign(w), {}, {c.s, c.s}, {c.p, c.p})
                   * alpha.view({1, -1, 1, 1}) + b.view({1, -1, 1, 1});

        double max_err = (out - ref).abs().max().item<double>();
        check(max_err < 1e-2, "bconv2d Cin=" + std::to_string(c.Cin) + " k=" + std::to_string(c.k) + " p=" + std::to_string(c.p) + " err=" + std::to_string(max_err));
    }
}

void test_modules_and_autograd(torch::Device device) {
    std::cout << "[Test] nn::BinaryLinear, nn::BinaryConv2d, autograd, freeze, Bop (" << device << ")\n";
    auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(device);

    // BinaryLinear autograd & freeze consistency
    bitorch::nn::BinaryLinear lin(128, 64);
    lin->to(device);
    auto x = torch::randn({16, 128}, opts.requires_grad(true));
    auto y_train = lin->forward(x);
    y_train.sum().backward();
    check(x.grad().defined() && x.grad().abs().sum().item<double>() > 0.0, "BinaryLinear input grad nonzero");
    check(lin->weight.grad().defined() && lin->weight.grad().abs().sum().item<double>() > 0.0, "BinaryLinear weight grad nonzero");

    lin->eval();
    lin->freeze();
    torch::Tensor y_eval;
    {
        torch::NoGradGuard ng;
        y_eval = lin->forward(x.detach());
    }
    check((y_train.detach() - y_eval).abs().max().item<double>() < 1e-4, "BinaryLinear train vs frozen eval match");

    // BinaryConv2d autograd & freeze consistency
    bitorch::nn::BinaryConv2d conv(bitorch::nn::BinaryConv2dOptions(64, 64, 3).padding(1));
    conv->to(device);
    auto img = torch::randn({4, 64, 8, 8}, opts.requires_grad(true));
    auto c_train = conv->forward(img);
    c_train.sum().backward();
    check(img.grad().defined() && img.grad().abs().sum().item<double>() > 0.0, "BinaryConv2d input grad nonzero");
    check(conv->weight.grad().defined() && conv->weight.grad().abs().sum().item<double>() > 0.0, "BinaryConv2d weight grad nonzero");

    conv->eval();
    conv->freeze();
    torch::Tensor c_eval;
    {
        torch::NoGradGuard ng;
        c_eval = conv->forward(img.detach());
    }
    check((c_train.detach() - c_eval).abs().max().item<double>() < 1e-3, "BinaryConv2d train vs frozen eval match");

    // BiRealBasicBlock
    bitorch::nn::BiRealBasicBlock blk(64, 64, 1);
    blk->to(device);
    auto b_out = blk->forward(img.detach());
    check(b_out.sizes() == img.sizes(), "BiRealBasicBlock output shape");

    // BinaryRetNetBlock (parallel == recurrent exactness + freeze)
    bitorch::nn::BinaryRetNetBlock retnet(64, 4);
    retnet->to(device);
    retnet->eval();
    retnet->freeze();
    auto seq = torch::randn({2, 8, 64}, opts);
    {
        torch::NoGradGuard ng;
        auto [y_par, s_par] = retnet->forward(seq, torch::Tensor(), 0, "parallel");
        std::vector<torch::Tensor> rec_outs;
        torch::Tensor s_rec;
        for (int64_t t = 0; t < 8; ++t) {
            auto [yt, st] = retnet->forward(seq.narrow(1, t, 1), s_rec, t, "recurrent");
            rec_outs.push_back(yt);
            s_rec = st;
        }
        auto y_rec = torch::cat(rec_outs, 1);
        check((y_par - y_rec).abs().max().item<double>() < 1e-3, "BinaryRetNetBlock parallel == recurrent");
        check((s_par - s_rec).abs().max().item<double>() < 1e-3, "BinaryRetNetBlock state parallel == recurrent");
    }

    // Bop Optimizer
    bitorch::nn::BinaryLinear lin2(64, 32);
    lin2->to(device);
    bitorch::optim::Bop bop({lin2->weight}, bitorch::optim::BopOptions(0.5, 1e-6));
    auto x2 = torch::randn({8, 64}, opts);
    for (int step = 0; step < 3; ++step) {
        bop.zero_grad();
        auto loss = lin2->forward(x2).pow(2).mean();
        loss.backward();
        int64_t flips = bop.step();
        if (step == 0) check(flips >= 0, "Bop step ran cleanly");
    }
}

template <typename Module>
void check_cache_follows_weights(Module& m, torch::Tensor& latent, const torch::Tensor& x, const std::string& name) {
    torch::NoGradGuard ng;
    m->eval();
    m->forward(x);  // fills the packed cache
    latent.neg_();
    auto cached = m->forward(x);
    m->unfreeze();
    check(torch::equal(cached, m->forward(x)), name + ": packed cache follows in-place weight updates");
}

void test_packed_cache(torch::Device device) {
    std::cout << "[Test] packed cache invalidation, argument checks (" << device << ")\n";
    auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(device);

    bitorch::nn::BinaryLinear lin(70, 24);
    lin->to(device);
    check_cache_follows_weights(lin, lin->weight, torch::randn({3, 70}, opts), "BinaryLinear");

    bitorch::nn::BinaryConv2d conv(bitorch::nn::BinaryConv2dOptions(20, 24, 3).padding(1));
    conv->to(device);
    check_cache_follows_weights(conv, conv->weight, torch::randn({2, 20, 6, 6}, opts), "BinaryConv2d");

    bitorch::nn::BayesBinaryLinear bayes(70, 24);
    bayes->to(device);
    bayes->mode = "map";
    check_cache_follows_weights(bayes, bayes->lam, torch::randn({3, 70}, opts), "BayesBinaryLinear");

    bitorch::nn::RPReLU act(24);
    act->to(device);
    check(act->forward(torch::randn({3, 24}, opts)).sizes() == torch::IntArrayRef({3, 24}), "RPReLU keeps 2D shape");

    auto w = bitorch::kernels::pack_tensor(torch::randn({8, 64}, opts));
    const auto throws = [](auto&& fn) {
        try { fn(); } catch (const std::exception&) { return true; }
        return false;
    };
    check(throws([&] { bitorch::kernels::bgemm(w, w, 256); }), "bgemm rejects a K larger than the packed rows");
    check(throws([&] {
        bitorch::kernels::w1a8_linear_packed(torch::randn({2, 64}, opts), w, 64, torch::ones({2}, opts));
    }), "w1a8 rejects a short alpha");
    check(throws([] { bitorch::parse_ste_type("cliped"); }), "unknown STE names are rejected");
}

} // namespace

int main() {
    torch::manual_seed(42);
    auto info = bitorch::get_backend_info();
    std::cout << "=== BiTorch C++ Test Suite (v" << BITORCH_VERSION_STRING << ") ===\n";
    std::cout << "AVX2=" << info.has_avx2 << " POPCNT=" << info.has_popcnt
              << " OpenMP=" << info.has_openmp << " threads=" << info.cpu_threads
              << " CUDA=" << info.has_cuda << "\n\n";

    test_pack_unpack(torch::kCPU);
    test_bgemm(torch::kCPU);
    test_bconv2d(torch::kCPU);
    test_modules_and_autograd(torch::kCPU);
    test_packed_cache(torch::kCPU);

    if (info.has_cuda) {
        test_pack_unpack(torch::kCUDA);
        test_bgemm(torch::kCUDA);
        test_bconv2d(torch::kCUDA);
        test_modules_and_autograd(torch::kCUDA);
        test_packed_cache(torch::kCUDA);
    }

    std::cout << "\nSummary: " << g_passed << " passed, " << g_failed << " failed.\n";
    return (g_failed == 0) ? 0 : 1;
}
