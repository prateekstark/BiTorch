// Native C++/CUDA Block-Wise Local BayesBiNN 2.0 RetNet LM on TinyShakespeare.
//
// Zero global backpropagation across layers: each RetNet block detaches its
// input, computes a local next-token cross-entropy loss, updates ONLY its own
// Bayesian 1-bit posteriors via bitorch::optim::BayesBiNN2, and immediately
// frees its activation graph (O(1) activation VRAM in depth).
//
// Inference & text generation run on frozen 1-bit packed MAP weights via
// BiTorch's custom CUDA/AVX2 W1A32 kernels.

#include <bitorch/bitorch.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fcntl.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#ifdef BITORCH_WITH_CUDA
#include <c10/cuda/CUDACachingAllocator.h>
#include <cuda_runtime.h>
#endif

namespace {

class MappedTokens {
public:
    explicit MappedTokens(const std::string& path) {
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) throw std::runtime_error("Failed to open token file: " + path);
        struct stat st {};
        if (::fstat(fd_, &st) != 0) {
            ::close(fd_);
            throw std::runtime_error("Failed to stat token file: " + path);
        }
        size_bytes_ = static_cast<size_t>(st.st_size);
        num_tokens_ = size_bytes_ / sizeof(uint16_t);
        void* p = ::mmap(nullptr, size_bytes_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (p == MAP_FAILED) {
            ::close(fd_);
            throw std::runtime_error("Failed to mmap token file: " + path);
        }
        data_ = static_cast<const uint16_t*>(p);
    }
    ~MappedTokens() {
        if (data_ != nullptr) ::munmap(const_cast<uint16_t*>(data_), size_bytes_);
        if (fd_ >= 0) ::close(fd_);
    }
    size_t size() const { return num_tokens_; }
    const uint16_t* data() const { return data_; }
private:
    int fd_ = -1;
    size_t size_bytes_ = 0;
    size_t num_tokens_ = 0;
    const uint16_t* data_ = nullptr;
};

struct CharTokenizer {
    std::vector<char> itos;
    std::array<int, 256> stoi;

    std::vector<uint16_t> load_and_encode(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("Failed to open text file: " + path);
        std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        if (text.empty()) throw std::runtime_error("Empty text file: " + path);

        std::array<bool, 256> seen{};
        for (unsigned char c : text) seen[c] = true;
        stoi.fill(-1);
        itos.clear();
        for (int c = 0; c < 256; ++c) {
            if (seen[c]) {
                stoi[c] = static_cast<int>(itos.size());
                itos.push_back(static_cast<char>(c));
            }
        }
        std::vector<uint16_t> tokens(text.size());
        for (size_t i = 0; i < text.size(); ++i) {
            tokens[i] = static_cast<uint16_t>(stoi[static_cast<unsigned char>(text[i])]);
        }
        return tokens;
    }

    std::vector<int64_t> encode(const std::string& s) const {
        std::vector<int64_t> out;
        out.reserve(s.size());
        for (unsigned char c : s) {
            if (stoi[c] >= 0) out.push_back(stoi[c]);
        }
        return out;
    }

    std::string decode(const std::vector<int64_t>& ids) const {
        std::string out;
        out.reserve(ids.size());
        for (int64_t id : ids) {
            if (id >= 0 && static_cast<size_t>(id) < itos.size()) out.push_back(itos[id]);
        }
        return out;
    }
};

void sample_batch(
    const uint16_t* data,
    size_t len,
    int64_t batch_size,
    int64_t seq_len,
    std::mt19937_64& rng,
    const torch::Device& device,
    torch::Tensor& x_out,
    torch::Tensor& y_out) {
    auto x_cpu = torch::empty({batch_size, seq_len}, torch::kInt64);
    auto y_cpu = torch::empty({batch_size, seq_len}, torch::kInt64);
    auto* xp = x_cpu.data_ptr<int64_t>();
    auto* yp = y_cpu.data_ptr<int64_t>();
    std::uniform_int_distribution<size_t> dist(0, len - static_cast<size_t>(seq_len) - 2);
    for (int64_t b = 0; b < batch_size; ++b) {
        size_t s = dist(rng);
        for (int64_t t = 0; t < seq_len; ++t) {
            xp[b * seq_len + t] = static_cast<int64_t>(data[s + t]);
            yp[b * seq_len + t] = static_cast<int64_t>(data[s + t + 1]);
        }
    }
    x_out = x_cpu.to(device);
    y_out = y_cpu.to(device);
}

torch::Tensor rms_norm(const torch::Tensor& x, const torch::Tensor& weight, float eps = 1e-5f) {
    auto rms = x.pow(2).mean(-1, /*keepdim=*/true).add(eps).rsqrt();
    return x * rms * weight;
}

torch::Tensor apply_rotary(const torch::Tensor& x, const torch::Tensor& cos, const torch::Tensor& sin) {
    auto chunks = x.chunk(2, -1);
    auto rot = torch::cat({-chunks[1], chunks[0]}, -1);
    return x * cos + rot * sin;
}

struct BayesRetNetBlock {
    int64_t d_model, n_heads, head_dim_qk, head_dim_v, d_v;

    torch::Tensor norm1_w, norm2_w, gn_w, head_norm_w;
    torch::Tensor local_head_w, local_head_b;

    bitorch::nn::BayesBinaryLinear q_proj{nullptr};
    bitorch::nn::BayesBinaryLinear k_proj{nullptr};
    bitorch::nn::BayesBinaryLinear v_proj{nullptr};
    bitorch::nn::BayesBinaryLinear g_proj{nullptr};
    bitorch::nn::BayesBinaryLinear o_proj{nullptr};
    bitorch::nn::BayesBinaryLinear ffn_up{nullptr};
    bitorch::nn::BayesBinaryLinear ffn_down{nullptr};

    std::vector<bitorch::nn::BayesBinaryLinear*> bayes_layers;

    BayesRetNetBlock(
        int64_t d,
        int64_t heads,
        int64_t v_factor,
        int64_t ffn_mult,
        int64_t vocab_size,
        double lam_init,
        double tau_init,
        const torch::Device& device)
        : d_model(d),
          n_heads(heads),
          head_dim_qk(d / heads),
          head_dim_v((d * v_factor) / heads),
          d_v(d * v_factor) {
        auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(device).requires_grad(true);
        norm1_w = torch::ones({d}, opts);
        norm2_w = torch::ones({d}, opts);
        gn_w = torch::ones({head_dim_v}, opts);
        head_norm_w = torch::ones({d}, opts);
        local_head_w = (torch::randn({vocab_size, d}, torch::TensorOptions().dtype(torch::kFloat32).device(device)) *
                        (1.0f / std::sqrt(static_cast<float>(d))))
                           .requires_grad_(true);
        local_head_b = torch::zeros({vocab_size}, opts);

        auto mk = [&](int64_t in_f, int64_t out_f) {
            auto m = bitorch::nn::BayesBinaryLinear(
                bitorch::nn::BayesBinaryLinearOptions(in_f, out_f)
                    .bias(false)
                    .lam_init(lam_init)
                    .tau(tau_init)
                    .binary_activations(false));
            m->to(device);
            return m;
        };

        q_proj = mk(d, d);
        k_proj = mk(d, d);
        v_proj = mk(d, d * v_factor);
        g_proj = mk(d, d * v_factor);
        o_proj = mk(d * v_factor, d);
        ffn_up = mk(d, d * ffn_mult);
        ffn_down = mk(d * ffn_mult, d);

        bayes_layers = {&q_proj, &k_proj, &v_proj, &g_proj, &o_proj, &ffn_up, &ffn_down};
    }

    torch::Tensor forward(
        const torch::Tensor& x,
        const torch::Tensor& cos,
        const torch::Tensor& sin,
        const torch::Tensor& decay_mask) {
        const int64_t B = x.size(0);
        const int64_t T = x.size(1);

        auto h = rms_norm(x, norm1_w);
        auto q = q_proj->forward(h).view({B, T, n_heads, head_dim_qk}).transpose(1, 2);
        auto k = k_proj->forward(h).view({B, T, n_heads, head_dim_qk}).transpose(1, 2);
        auto v = v_proj->forward(h).view({B, T, n_heads, head_dim_v}).transpose(1, 2);
        auto g = torch::silu(g_proj->forward(h));

        q = apply_rotary(q, cos, sin);
        k = apply_rotary(k, cos, sin);

        auto scores = torch::matmul(q, k.transpose(-2, -1)) * (1.0f / std::sqrt(static_cast<float>(head_dim_qk)));
        scores = scores * decay_mask;
        auto denom = scores.abs().sum(-1, /*keepdim=*/true).clamp_min(1.0f);
        scores = scores / denom;

        auto ctx = torch::matmul(scores, v);
        ctx = rms_norm(ctx, gn_w);
        ctx = ctx.transpose(1, 2).contiguous().view({B, T, d_v});
        auto attn_out = o_proj->forward(ctx * g);

        auto x1 = x + attn_out;
        auto ffn_in = rms_norm(x1, norm2_w);
        auto ffn_out = ffn_down->forward(torch::gelu(ffn_up->forward(ffn_in)));
        return x1 + ffn_out;
    }

    torch::Tensor local_logits(const torch::Tensor& h) const {
        return torch::matmul(rms_norm(h, head_norm_w), local_head_w.t()) + local_head_b;
    }

    void set_schedule(double tau, double noise, const std::string& mode, bool training) {
        for (auto* l : bayes_layers) {
            (*l)->options.tau(tau);
            (*l)->noise = noise;
            (*l)->mode = mode;
            (*l)->train(training);
        }
    }

    void collect_params(std::vector<torch::Tensor>& bin_p, std::vector<torch::Tensor>& real_p) {
        for (auto* l : bayes_layers) {
            bin_p.push_back((*l)->lam);
            real_p.push_back((*l)->alpha);
        }
        real_p.push_back(norm1_w);
        real_p.push_back(norm2_w);
        real_p.push_back(gn_w);
        real_p.push_back(head_norm_w);
        real_p.push_back(local_head_w);
        real_p.push_back(local_head_b);
    }

    int64_t binary_param_count() const {
        int64_t total = 0;
        for (const auto* l : bayes_layers) total += (*l)->lam.numel();
        return total;
    }
};

struct BayesRetNetLM {
    int64_t vocab_size, d_model, n_layers, n_heads;
    torch::Tensor embed_w;
    std::vector<std::unique_ptr<BayesRetNetBlock>> blocks;
    torch::Tensor cos_cache, sin_cache, decay_mask;

    BayesRetNetLM(
        int64_t vocab,
        int64_t d,
        int64_t layers,
        int64_t heads,
        int64_t v_factor,
        int64_t ffn_mult,
        int64_t seq_len,
        double lam_init,
        double tau_init,
        const torch::Device& device)
        : vocab_size(vocab), d_model(d), n_layers(layers), n_heads(heads) {
        embed_w = (torch::randn({vocab, d}, torch::TensorOptions().dtype(torch::kFloat32).device(device)) * 0.05f)
                      .requires_grad_(true);
        for (int64_t i = 0; i < layers; ++i) {
            blocks.push_back(std::make_unique<BayesRetNetBlock>(
                d, heads, v_factor, ffn_mult, vocab, lam_init, tau_init, device));
        }

        const int64_t hd = d / heads;
        auto inv_freq = 1.0 / torch::pow(10000.0, torch::arange(0, hd, 2, torch::kFloat64) / static_cast<double>(hd));
        auto pos = torch::arange(0, seq_len, torch::kFloat64);
        auto freqs = pos.unsqueeze(1) * inv_freq.unsqueeze(0);
        auto emb = torch::cat({freqs, freqs}, -1);
        cos_cache = emb.cos().to(torch::kFloat32).to(device).view({1, 1, seq_len, hd});
        sin_cache = emb.sin().to(torch::kFloat32).to(device).view({1, 1, seq_len, hd});

        auto idx = torch::arange(0, seq_len, torch::kFloat64);
        auto dist = idx.unsqueeze(1) - idx.unsqueeze(0);
        auto causal = (dist >= 0);
        auto h_idx = torch::arange(0, heads, torch::kFloat64);
        auto log_gamma = torch::log1p(-torch::pow(2.0, -5.0 - h_idx));
        auto mask = torch::exp(log_gamma.view({heads, 1, 1}) * dist.clamp_min(0.0).unsqueeze(0));
        mask = mask * causal.to(torch::kFloat64).unsqueeze(0);
        decay_mask = mask.to(torch::kFloat32).to(device).unsqueeze(0);
    }

    void set_schedule(double tau, double noise, const std::string& mode, bool training) {
        for (auto& b : blocks) b->set_schedule(tau, noise, mode, training);
    }

    torch::Tensor forward_eval(const torch::Tensor& input_ids) {
        const int64_t T = input_ids.size(1);
        auto cos_t = (T == cos_cache.size(2)) ? cos_cache : cos_cache.narrow(2, 0, T);
        auto sin_t = (T == sin_cache.size(2)) ? sin_cache : sin_cache.narrow(2, 0, T);
        auto mask_t = (T == decay_mask.size(2)) ? decay_mask : decay_mask.narrow(2, 0, T).narrow(3, 0, T);

        auto h = torch::embedding(embed_w, input_ids);
        for (auto& b : blocks) {
            h = b->forward(h, cos_t, sin_t, mask_t);
        }
        return blocks.back()->local_logits(h);
    }

    int64_t total_binary_params() const {
        int64_t total = 0;
        for (const auto& b : blocks) total += b->binary_param_count();
        return total;
    }

    std::vector<torch::Tensor> all_state_tensors() {
        std::vector<torch::Tensor> ts;
        ts.push_back(embed_w);
        for (auto& b : blocks) {
            for (auto* l : b->bayes_layers) {
                ts.push_back((*l)->lam);
                ts.push_back((*l)->alpha);
            }
            ts.push_back(b->norm1_w);
            ts.push_back(b->norm2_w);
            ts.push_back(b->gn_w);
            ts.push_back(b->head_norm_w);
            ts.push_back(b->local_head_w);
            ts.push_back(b->local_head_b);
        }
        return ts;
    }

    void save_checkpoint(const std::string& path) {
        torch::NoGradGuard ng;
        std::vector<torch::Tensor> cpu_ts;
        for (const auto& t : all_state_tensors()) cpu_ts.push_back(t.detach().cpu());
        torch::save(cpu_ts, path);
    }

    void load_checkpoint(const std::string& path) {
        torch::NoGradGuard ng;
        std::vector<torch::Tensor> loaded;
        torch::load(loaded, path);
        auto dst = all_state_tensors();
        if (loaded.size() != dst.size()) {
            throw std::runtime_error("Checkpoint tensor count mismatch");
        }
        for (size_t i = 0; i < dst.size(); ++i) {
            dst[i].copy_(loaded[i].to(dst[i].device()));
        }
    }
};

double eval_map_loss(
    BayesRetNetLM& model,
    const uint16_t* val_data,
    size_t val_len,
    int64_t batch_size,
    int64_t seq_len,
    const torch::Device& device,
    int64_t n_batches = 16) {
    torch::NoGradGuard ng;
    model.set_schedule(/*tau=*/0.1, /*noise=*/0.0, /*mode=*/"map", /*training=*/false);
    std::mt19937_64 rng(12345);
    double sum_loss = 0.0;
    for (int64_t i = 0; i < n_batches; ++i) {
        torch::Tensor xb, yb;
        sample_batch(val_data, val_len, batch_size, seq_len, rng, device, xb, yb);
        auto logits = model.forward_eval(xb);
        auto loss = torch::nn::functional::cross_entropy(
            logits.reshape({-1, model.vocab_size}), yb.reshape({-1}));
        sum_loss += loss.item<double>();
    }
    return sum_loss / static_cast<double>(n_batches);
}

std::string generate_map_text(
    BayesRetNetLM& model,
    const CharTokenizer& tok,
    const std::string& prompt,
    int64_t max_new_tokens,
    int64_t max_ctx,
    double temperature,
    const torch::Device& device) {
    torch::NoGradGuard ng;
    model.set_schedule(/*tau=*/0.1, /*noise=*/0.0, /*mode=*/"map", /*training=*/false);
    auto ids = tok.encode(prompt);
    if (ids.empty()) ids.push_back(0);
    for (int64_t i = 0; i < max_new_tokens; ++i) {
        int64_t start = std::max<int64_t>(0, static_cast<int64_t>(ids.size()) - max_ctx);
        int64_t len = static_cast<int64_t>(ids.size()) - start;
        auto ctx = torch::empty({1, len}, torch::kInt64);
        auto* cp = ctx.data_ptr<int64_t>();
        for (int64_t j = 0; j < len; ++j) cp[j] = ids[static_cast<size_t>(start + j)];
        auto logits = model.forward_eval(ctx.to(device));
        auto last = logits.select(1, len - 1).squeeze(0);
        int64_t next_id = 0;
        if (temperature <= 0.0) {
            next_id = last.argmax().item<int64_t>();
        } else {
            auto probs = torch::softmax(last / static_cast<float>(temperature), 0);
            next_id = torch::multinomial(probs, 1).item<int64_t>();
        }
        ids.push_back(next_id);
    }
    return tok.decode(ids);
}

double get_peak_cuda_mb() {
#ifdef BITORCH_WITH_CUDA
    auto stats = c10::cuda::CUDACachingAllocator::getDeviceStats(0);
    return static_cast<double>(stats.allocated_bytes[0].peak) / (1024.0 * 1024.0);
#else
    return 0.0;
#endif
}

void reset_peak_cuda() {
#ifdef BITORCH_WITH_CUDA
    c10::cuda::CUDACachingAllocator::emptyCache();
    c10::cuda::CUDACachingAllocator::resetPeakStats(0);
#endif
}

} // anonymous namespace

int main(int argc, char** argv) {
    std::string text_file = "/tmp/tinyshakespeare/input.txt";
    std::string data_dir;
    int64_t vocab_size_arg = 4096;
    int64_t steps = 1500;
    double min_minutes = 0.0;
    int64_t batch_size = 32;
    int64_t seq_len = 128;
    int64_t d_model = 256;
    int64_t n_layers = 6;
    int64_t n_heads = 4;
    double lr = 3e-3;
    double lr_binary = 1e-2;
    double lam_init = 2.0;
    double tau_start = 1.0;
    double tau_end = 0.1;
    int64_t log_every = 150;
    int64_t gen_every = 500;
    int64_t save_every = 500;
    int64_t gen_tokens = 250;
    int64_t seed = 42;
    std::string save_ckpt;
    std::string load_ckpt;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto next_val = [&](const std::string& name) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("Missing value for " + name);
            return argv[++i];
        };
        if (arg == "--text-file") text_file = next_val(arg);
        else if (arg == "--data-dir") data_dir = next_val(arg);
        else if (arg == "--vocab-size") vocab_size_arg = std::stoll(next_val(arg));
        else if (arg == "--steps") steps = std::stoll(next_val(arg));
        else if (arg == "--min-minutes") min_minutes = std::stod(next_val(arg));
        else if (arg == "--batch-size") batch_size = std::stoll(next_val(arg));
        else if (arg == "--seq-len") seq_len = std::stoll(next_val(arg));
        else if (arg == "--d-model") d_model = std::stoll(next_val(arg));
        else if (arg == "--n-layers") n_layers = std::stoll(next_val(arg));
        else if (arg == "--n-heads") n_heads = std::stoll(next_val(arg));
        else if (arg == "--lr") lr = std::stod(next_val(arg));
        else if (arg == "--lr-binary") lr_binary = std::stod(next_val(arg));
        else if (arg == "--log-every") log_every = std::stoll(next_val(arg));
        else if (arg == "--gen-every") gen_every = std::stoll(next_val(arg));
        else if (arg == "--save-every") save_every = std::stoll(next_val(arg));
        else if (arg == "--gen-tokens") gen_tokens = std::stoll(next_val(arg));
        else if (arg == "--save-ckpt") save_ckpt = next_val(arg);
        else if (arg == "--load-ckpt") load_ckpt = next_val(arg);
        else if (arg == "--seed") seed = std::stoll(next_val(arg));
    }

    torch::manual_seed(seed);
    const bool use_cuda = torch::cuda::is_available();
    torch::Device device(use_cuda ? torch::kCUDA : torch::kCPU);

    const bool is_bin_mode = !data_dir.empty();
    CharTokenizer tok;
    std::vector<uint16_t> text_tokens;
    std::unique_ptr<MappedTokens> train_map, val_map;
    const uint16_t* train_ptr = nullptr;
    const uint16_t* val_ptr = nullptr;
    size_t n_train = 0, n_val = 0;
    int64_t vocab_size = vocab_size_arg;

    if (is_bin_mode) {
        train_map = std::make_unique<MappedTokens>(data_dir + "/train.bin");
        val_map = std::make_unique<MappedTokens>(data_dir + "/val.bin");
        train_ptr = train_map->data();
        n_train = train_map->size();
        val_ptr = val_map->data();
        n_val = val_map->size();
    } else {
        text_tokens = tok.load_and_encode(text_file);
        vocab_size = static_cast<int64_t>(tok.itos.size());
        n_train = (text_tokens.size() * 9) / 10;
        train_ptr = text_tokens.data();
        val_ptr = text_tokens.data() + n_train;
        n_val = text_tokens.size() - n_train;
    }

    BayesRetNetLM model(
        vocab_size, d_model, n_layers, n_heads, /*v_factor=*/2, /*ffn_mult=*/2,
        seq_len, lam_init, tau_start, device);

    if (!load_ckpt.empty()) {
        model.load_checkpoint(load_ckpt);
        std::cout << "Loaded checkpoint from " << load_ckpt << "\n";
    }

    // One independent BayesBiNN2 optimizer per block (ZERO global backprop across layers!)
    std::vector<std::unique_ptr<bitorch::optim::BayesBiNN2>> block_opts;
    for (int64_t l = 0; l < n_layers; ++l) {
        std::vector<torch::Tensor> bin_p, real_p;
        if (l == 0) real_p.push_back(model.embed_w);
        model.blocks[l]->collect_params(bin_p, real_p);
        auto opts = bitorch::optim::BayesBiNN2Options(lr)
                        .lr_binary(lr_binary)
                        .weight_decay(1e-4)
                        .lam_max(8.0)
                        .natural(false);
        block_opts.push_back(std::make_unique<bitorch::optim::BayesBiNN2>(bin_p, real_p, opts));
    }

    const int64_t bin_params = model.total_binary_params();
    std::cout << "=== BiTorch Native C++ Block-Wise Local BayesBiNN 2.0 ===\n";
    std::cout << "Dataset: " << (is_bin_mode ? data_dir : text_file)
              << " | Train tokens: " << n_train << " | Val tokens: " << n_val << "\n";
    std::cout << "Device: " << (use_cuda ? "CUDA" : "CPU")
              << " | Arch: d=" << d_model << ", L=" << n_layers << ", H=" << n_heads
              << " | Vocab: " << vocab_size << "\n";
    std::cout << std::fixed << std::setprecision(2)
              << "1-bit Binary Params: " << bin_params << " (" << (bin_params / 1e6) << "M)"
              << " -> Packed MAP size: " << (bin_params / 8.0 / (1024.0 * 1024.0)) << " MB\n";
    std::cout << "Training: Block-Wise Local Loss (NO global backprop between layers, O(1) depth VRAM)\n";

    const double val0 = eval_map_loss(model, val_ptr, n_val, std::min<int64_t>(batch_size, 16), seq_len, device);
    std::cout << std::setprecision(4)
              << "\n[Step    0] 1-bit MAP Val Loss = " << val0
              << " | Val PPL = " << std::setprecision(2) << std::exp(std::min(val0, 20.0)) << "\n";

    if (use_cuda) reset_peak_cuda();

    std::mt19937_64 rng(static_cast<uint64_t>(seed));
    const int64_t tokens_per_step = batch_size * seq_len;
    double running_loss = 0.0;
    int64_t accum_count = 0;
    double last_val = val0;
    auto t_start = std::chrono::steady_clock::now();

    int64_t step = 0;
    while (true) {
        const double elapsed_now = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        if (step >= steps && elapsed_now >= min_minutes * 60.0) break;
        ++step;
        const double progress = std::min(1.0, static_cast<double>(step) / static_cast<double>(steps));
        const double sched = 0.1 + 0.45 * (1.0 + std::cos(M_PI * progress));
        // Anneal BayesBiNN2 temperature tau: tau_start -> tau_end, noise: 1.0 -> 0.1
        const double tau_now = tau_start * std::pow(tau_end / tau_start, progress);
        const double noise_now = std::max(0.1, 1.0 - 0.9 * progress);

        model.set_schedule(tau_now, noise_now, "sample", /*training=*/true);

        torch::Tensor xb, yb;
        sample_batch(train_ptr, n_train, batch_size, seq_len, rng, device, xb, yb);
        auto y_flat = yb.reshape({-1});

        // Forward + local block-wise update (detached between every block!)
        torch::Tensor h = torch::embedding(model.embed_w, xb);
        double last_block_loss = 0.0;

        for (int64_t l = 0; l < n_layers; ++l) {
            block_opts[l]->options().lr(lr * sched);
            block_opts[l]->options().lr_binary(lr_binary * sched);
            block_opts[l]->zero_grad();

            torch::Tensor h_in = (l == 0) ? h : h.detach();
            torch::Tensor h_out = model.blocks[l]->forward(
                h_in, model.cos_cache, model.sin_cache, model.decay_mask);
            auto logits_l = model.blocks[l]->local_logits(h_out);
            auto loss_l = torch::nn::functional::cross_entropy(
                logits_l.reshape({-1, vocab_size}), y_flat);
            loss_l.backward();
            block_opts[l]->step();

            if (l == n_layers - 1) {
                last_block_loss = loss_l.item<double>();
            }
            h = h_out.detach(); // Break graph completely before next block!
        }

        running_loss += last_block_loss;
        ++accum_count;

        if (step % log_every == 0 || step == steps) {
#ifdef BITORCH_WITH_CUDA
            if (use_cuda) cudaDeviceSynchronize();
#endif
            const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            const double avg_train = running_loss / static_cast<double>(accum_count);
            running_loss = 0.0;
            accum_count = 0;

            last_val = eval_map_loss(model, val_ptr, n_val, std::min<int64_t>(batch_size, 16), seq_len, device);
            const double val_ppl = std::exp(std::min(last_val, 20.0));
            const double tok_s = static_cast<double>(step * tokens_per_step) / elapsed;
            const double peak_mb = use_cuda ? get_peak_cuda_mb() : 0.0;
            auto pstats = block_opts.back()->posterior_stats();

            std::cout << "[Step " << std::setw(4) << step << "/" << steps << "] "
                      << "Train = " << std::fixed << std::setprecision(4) << avg_train
                      << " | 1-bit MAP Val = " << last_val
                      << " | PPL = " << std::setw(6) << std::setprecision(2) << val_ppl
                      << " | tau=" << std::setprecision(2) << tau_now
                      << " | |lam|=" << pstats.lam_abs
                      << " | " << std::setw(6) << std::setprecision(0) << tok_s << " tok/s"
                      << " | Peak VRAM = " << std::setprecision(1) << peak_mb << " MB\n"
                      << std::flush;
        }

        if (!save_ckpt.empty() && save_every > 0 && (step % save_every == 0)) {
            model.save_checkpoint(save_ckpt);
        }

        if (!is_bin_mode && gen_every > 0 && gen_tokens > 0 && (step % gen_every == 0) && step < steps) {
            std::cout << "\n--- 1-bit MAP Sample @ Step " << step << " (temp=0.8) ---\n"
                      << generate_map_text(model, tok, "ROMEO:\n", gen_tokens, seq_len, 0.8, device)
                      << "\n----------------------------------------------\n"
                      << std::flush;
        }
    }

    if (!save_ckpt.empty()) {
        model.save_checkpoint(save_ckpt);
        std::cout << "Saved checkpoint to " << save_ckpt << "\n";
    }

    const double total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    const double peak_mb = use_cuda ? get_peak_cuda_mb() : 0.0;

    std::cout << "\n========================================================================\n";
    std::cout << "Finished " << step << " steps (" << (step * tokens_per_step) << " tokens) in "
              << std::fixed << std::setprecision(1) << total_s << "s (" << (total_s / 60.0) << " min)\n";
    std::cout << "1-bit MAP Val Loss: " << std::setprecision(4) << val0 << " -> " << last_val
              << " | Val PPL: " << std::setprecision(2) << std::exp(val0)
              << " -> " << std::exp(last_val) << "\n";
    std::cout << "Peak GPU VRAM (O(1) depth): " << std::setprecision(1) << peak_mb << " MB\n";
    std::cout << "========================================================================\n";

    if (!is_bin_mode && gen_tokens > 0) {
        std::cout << "\n--- Final 1-bit MAP Sample (temp=0.8) ---\n"
                  << generate_map_text(model, tok, "ROMEO:\n", gen_tokens, seq_len, 0.8, device)
                  << "\n-----------------------------------------\n";
    } else if (is_bin_mode && gen_tokens > 0) {
        torch::NoGradGuard ng;
        model.set_schedule(/*tau=*/0.1, /*noise=*/0.0, /*mode=*/"map", /*training=*/false);
        std::vector<int64_t> ids = {0}; // start from BOS/EOS token 0
        for (int64_t i = 0; i < gen_tokens; ++i) {
            int64_t start = std::max<int64_t>(0, static_cast<int64_t>(ids.size()) - seq_len);
            int64_t len = static_cast<int64_t>(ids.size()) - start;
            auto ctx = torch::empty({1, len}, torch::kInt64);
            auto* cp = ctx.data_ptr<int64_t>();
            for (int64_t j = 0; j < len; ++j) cp[j] = ids[static_cast<size_t>(start + j)];
            auto logits = model.forward_eval(ctx.to(device));
            auto last = logits.select(1, len - 1).squeeze(0);
            auto probs = torch::softmax(last / 0.8f, 0);
            ids.push_back(torch::multinomial(probs, 1).item<int64_t>());
        }
        std::cout << "\nGENERATED_IDS:";
        for (int64_t id : ids) std::cout << " " << id;
        std::cout << "\n";
    }
    return 0;
}
