// Native C++/CUDA zero-autograd training of a 100.05M-parameter BinaryRetNetLM
// on real TinyStories using BiTorch's 1-bit packed kernels + BiLOZO optimizer.
//
// Build:
//   cd build && cmake --build . -j$(nproc) --target train_100m_zero_autograd
// Run:
//   TINYSTORIES_DIR=/path/to/tinystories ./build/train_100m_zero_autograd \
//       --steps 300 --batch-size 4 --seq-len 64 --lr 3e-4 --mode w1a8

#include <bitorch/bitorch.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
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

// ============================================================================
// Zero-Copy POSIX mmap Token Dataset (uint16_t)
// ============================================================================
class MappedTokens {
public:
    explicit MappedTokens(const std::string& path) {
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) {
            throw std::runtime_error("Failed to open token file: " + path);
        }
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
        if (data_ != nullptr) {
            ::munmap(const_cast<uint16_t*>(data_), size_bytes_);
        }
        if (fd_ >= 0) {
            ::close(fd_);
        }
    }

    size_t size() const { return num_tokens_; }
    const uint16_t* data() const { return data_; }

private:
    int fd_ = -1;
    size_t size_bytes_ = 0;
    size_t num_tokens_ = 0;
    const uint16_t* data_ = nullptr;
};

struct TokenSpan {
    const uint16_t* ptr = nullptr;
    size_t len = 0;
    size_t size() const { return len; }
    const uint16_t* data() const { return ptr; }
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
    const TokenSpan& ds,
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
    const uint16_t* raw = ds.data();

    std::uniform_int_distribution<size_t> dist(0, ds.size() - static_cast<size_t>(seq_len) - 2);
    for (int64_t b = 0; b < batch_size; ++b) {
        size_t s = dist(rng);
        for (int64_t t = 0; t < seq_len; ++t) {
            xp[b * seq_len + t] = static_cast<int64_t>(raw[s + t]);
            yp[b * seq_len + t] = static_cast<int64_t>(raw[s + t + 1]);
        }
    }
    x_out = x_cpu.to(device, /*non_blocking=*/false);
    y_out = y_cpu.to(device, /*non_blocking=*/false);
}

// ============================================================================
// Pure C++ 1-Bit Packed BinaryLoRALinear (Zero FP32 Base Weights in VRAM!)
// ============================================================================
enum class KernelMode { W1A8, W1A32, W1A1 };

struct BinaryLoRALinear {
    int64_t in_features;
    int64_t out_features;
    int64_t rank;
    float scaling;
    KernelMode mode;

    torch::Tensor w_packed; // int32 (CUDA) or int64 (CPU) — 1 bit/weight!
    torch::Tensor alpha;    // [out_features] FP32
    torch::Tensor lora_A;   // [rank, in_features] FP32
    torch::Tensor lora_B;   // [out_features, rank] FP32

    BinaryLoRALinear(
        int64_t in_f,
        int64_t out_f,
        int64_t r,
        float lora_alpha,
        KernelMode m,
        const torch::Device& device)
        : in_features(in_f),
          out_features(out_f),
          rank(r),
          scaling(lora_alpha / static_cast<float>(r)),
          mode(m) {
        torch::NoGradGuard ng;
        // Pack immediately and discard transient FP32 weight so peak memory stays tiny
        auto w_init = torch::randn({out_f, in_f}, torch::TensorOptions().dtype(torch::kFloat32).device(device)) *
                      (1.0f / std::sqrt(static_cast<float>(in_f)));
        auto [wp, al] = bitorch::kernels::pack_tensor_with_alpha(w_init);
        w_packed = std::move(wp);
        alpha = std::move(al);

        auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(device);
        lora_A = torch::randn({r, in_f}, opts) * (1.0f / std::sqrt(static_cast<float>(in_f)));
        lora_B = torch::zeros({out_f, r}, opts);
    }

    torch::Tensor forward(const torch::Tensor& x) const {
        torch::Tensor base;
        if (mode == KernelMode::W1A8) {
            base = bitorch::kernels::w1a8_linear_packed(x, w_packed, in_features, alpha, c10::nullopt);
        } else if (mode == KernelMode::W1A32) {
            base = bitorch::kernels::w1a32_linear_packed(x, w_packed, in_features, alpha, c10::nullopt);
        } else {
            base = bitorch::kernels::blinear_forward_packed(x, w_packed, in_features, alpha, c10::nullopt);
        }
        auto h = torch::matmul(x, lora_A.t());
        auto lora = torch::matmul(h, lora_B.t()) * scaling;
        return base + lora;
    }

    int64_t base_param_count() const { return in_features * out_features; }

    size_t packed_bytes() const {
        return static_cast<size_t>(w_packed.numel() * w_packed.element_size()) +
               static_cast<size_t>(alpha.numel() * alpha.element_size()) +
               static_cast<size_t>((lora_A.numel() + lora_B.numel()) * lora_A.element_size());
    }

    void collect_trainable(std::vector<torch::Tensor>& out) {
        out.push_back(lora_A);
        out.push_back(lora_B);
    }
};

// ============================================================================
// Pure C++ RMSNorm, RoPE, and 100M BinaryRetNetLM
// ============================================================================
torch::Tensor rms_norm(const torch::Tensor& x, const torch::Tensor& weight, float eps = 1e-5f) {
    auto rms = x.pow(2).mean(-1, /*keepdim=*/true).add_(eps).rsqrt();
    return x * rms * weight;
}

torch::Tensor apply_rotary(const torch::Tensor& x, const torch::Tensor& cos, const torch::Tensor& sin) {
    auto chunks = x.chunk(2, -1);
    auto rot = torch::cat({-chunks[1], chunks[0]}, -1);
    return x * cos + rot * sin;
}

struct RetNetBlock {
    int64_t d_model;
    int64_t n_heads;
    int64_t head_dim_qk;
    int64_t head_dim_v;
    int64_t d_v;

    torch::Tensor norm1_w;
    torch::Tensor norm2_w;
    torch::Tensor gn_w;

    BinaryLoRALinear q_proj, k_proj, v_proj, g_proj, o_proj;
    BinaryLoRALinear ffn_up, ffn_down;

    RetNetBlock(
        int64_t d,
        int64_t heads,
        int64_t v_factor,
        int64_t ffn_mult,
        int64_t lora_rank,
        KernelMode mode,
        const torch::Device& device)
        : d_model(d),
          n_heads(heads),
          head_dim_qk(d / heads),
          head_dim_v((d * v_factor) / heads),
          d_v(d * v_factor),
          norm1_w(torch::ones({d}, torch::TensorOptions().dtype(torch::kFloat32).device(device))),
          norm2_w(torch::ones({d}, torch::TensorOptions().dtype(torch::kFloat32).device(device))),
          gn_w(torch::ones({head_dim_v}, torch::TensorOptions().dtype(torch::kFloat32).device(device))),
          q_proj(d, d, lora_rank, 16.0f, mode, device),
          k_proj(d, d, lora_rank, 16.0f, mode, device),
          v_proj(d, d * v_factor, lora_rank, 16.0f, mode, device),
          g_proj(d, d * v_factor, lora_rank, 16.0f, mode, device),
          o_proj(d * v_factor, d, lora_rank, 16.0f, mode, device),
          ffn_up(d, d * ffn_mult, lora_rank, 16.0f, mode, device),
          ffn_down(d * ffn_mult, d, lora_rank, 16.0f, mode, device) {}

    torch::Tensor forward(
        const torch::Tensor& x,
        const torch::Tensor& cos,
        const torch::Tensor& sin,
        const torch::Tensor& decay_mask) const {
        const int64_t B = x.size(0);
        const int64_t T = x.size(1);

        auto h = rms_norm(x, norm1_w);
        auto q = q_proj.forward(h).view({B, T, n_heads, head_dim_qk}).transpose(1, 2);
        auto k = k_proj.forward(h).view({B, T, n_heads, head_dim_qk}).transpose(1, 2);
        auto v = v_proj.forward(h).view({B, T, n_heads, head_dim_v}).transpose(1, 2);
        auto g = torch::silu(g_proj.forward(h));

        q = apply_rotary(q, cos, sin);
        k = apply_rotary(k, cos, sin);

        auto scores = torch::matmul(q, k.transpose(-2, -1)) * (1.0f / std::sqrt(static_cast<float>(head_dim_qk)));
        scores = scores * decay_mask;
        auto denom = scores.abs().sum(-1, /*keepdim=*/true).clamp_min(1.0f);
        scores = scores / denom;

        auto ctx = torch::matmul(scores, v); // [B, H, T, Dv]
        ctx = rms_norm(ctx, gn_w);
        ctx = ctx.transpose(1, 2).contiguous().view({B, T, d_v});
        auto attn_out = o_proj.forward(ctx * g);

        auto x1 = x + attn_out;
        auto ffn_in = rms_norm(x1, norm2_w);
        auto ffn_out = ffn_down.forward(torch::gelu(ffn_up.forward(ffn_in)));
        return x1 + ffn_out;
    }

    int64_t base_param_count() const {
        return q_proj.base_param_count() + k_proj.base_param_count() +
               v_proj.base_param_count() + g_proj.base_param_count() +
               o_proj.base_param_count() + ffn_up.base_param_count() +
               ffn_down.base_param_count() + norm1_w.numel() + norm2_w.numel() + gn_w.numel();
    }

    size_t packed_bytes() const {
        return q_proj.packed_bytes() + k_proj.packed_bytes() +
               v_proj.packed_bytes() + g_proj.packed_bytes() +
               o_proj.packed_bytes() + ffn_up.packed_bytes() +
               ffn_down.packed_bytes() +
               static_cast<size_t>((norm1_w.numel() + norm2_w.numel() + gn_w.numel()) * 4);
    }

    void collect_trainable(std::vector<torch::Tensor>& out) {
        out.push_back(norm1_w);
        out.push_back(norm2_w);
        out.push_back(gn_w);
        q_proj.collect_trainable(out);
        k_proj.collect_trainable(out);
        v_proj.collect_trainable(out);
        g_proj.collect_trainable(out);
        o_proj.collect_trainable(out);
        ffn_up.collect_trainable(out);
        ffn_down.collect_trainable(out);
    }
};

struct BinaryRetNet100M {
    int64_t vocab_size;
    int64_t d_model;
    int64_t n_layers;
    int64_t n_heads;

    torch::Tensor embed_w;      // [vocab_size, d_model] (tied with lm_head)
    torch::Tensor lm_head_b;    // [vocab_size]
    torch::Tensor final_norm_w; // [d_model]
    std::vector<RetNetBlock> blocks;

    // Precomputed RoPE + Multi-Scale Causal Decay cache
    torch::Tensor cos_cache;
    torch::Tensor sin_cache;
    torch::Tensor decay_mask;

    BinaryRetNet100M(
        int64_t vocab,
        int64_t d,
        int64_t layers,
        int64_t heads,
        int64_t v_factor,
        int64_t ffn_mult,
        int64_t lora_rank,
        int64_t seq_len,
        KernelMode mode,
        const torch::Device& device)
        : vocab_size(vocab), d_model(d), n_layers(layers), n_heads(heads) {
        torch::NoGradGuard ng;
        auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(device);
        embed_w = torch::randn({vocab, d}, opts) * 0.02f;
        lm_head_b = torch::zeros({vocab}, opts);
        final_norm_w = torch::ones({d}, opts);

        blocks.reserve(layers);
        for (int64_t i = 0; i < layers; ++i) {
            blocks.emplace_back(d, heads, v_factor, ffn_mult, lora_rank, mode, device);
        }

        // Precompute RoPE tables [1, 1, T, head_dim_qk]
        const int64_t hd = d / heads;
        auto inv_freq = 1.0 / torch::pow(10000.0, torch::arange(0, hd, 2, torch::kFloat64) / static_cast<double>(hd));
        auto pos = torch::arange(0, seq_len, torch::kFloat64);
        auto freqs = pos.unsqueeze(1) * inv_freq.unsqueeze(0); // [T, hd/2]
        auto emb = torch::cat({freqs, freqs}, -1);             // [T, hd]
        cos_cache = emb.cos().to(torch::kFloat32).to(device).view({1, 1, seq_len, hd});
        sin_cache = emb.sin().to(torch::kFloat32).to(device).view({1, 1, seq_len, hd});

        // Precompute RetNet multi-scale causal decay mask [1, H, T, T]
        auto idx = torch::arange(0, seq_len, torch::kFloat64);
        auto dist = idx.unsqueeze(1) - idx.unsqueeze(0); // [T, T]
        auto causal = (dist >= 0);
        auto h_idx = torch::arange(0, heads, torch::kFloat64);
        auto log_gamma = torch::log1p(-torch::pow(2.0, -5.0 - h_idx)); // [H]
        auto mask = torch::exp(log_gamma.view({heads, 1, 1}) * dist.clamp_min(0.0).unsqueeze(0));
        mask = mask * causal.to(torch::kFloat64).unsqueeze(0);
        decay_mask = mask.to(torch::kFloat32).to(device).unsqueeze(0); // [1, H, T, T]
    }

    torch::Tensor forward_hidden(const torch::Tensor& input_ids) const {
        const int64_t T = input_ids.size(1);
        auto cos_t = (T == cos_cache.size(2)) ? cos_cache : cos_cache.narrow(2, 0, T);
        auto sin_t = (T == sin_cache.size(2)) ? sin_cache : sin_cache.narrow(2, 0, T);
        auto mask_t = (T == decay_mask.size(2)) ? decay_mask : decay_mask.narrow(2, 0, T).narrow(3, 0, T);

        auto x = torch::embedding(embed_w, input_ids);
        for (const auto& blk : blocks) {
            x = blk.forward(x, cos_t, sin_t, mask_t);
        }
        return rms_norm(x, final_norm_w);
    }

    torch::Tensor forward(const torch::Tensor& input_ids) const {
        auto h = forward_hidden(input_ids);
        return torch::matmul(h, embed_w.t()) + lm_head_b;
    }

    int64_t base_param_count() const {
        int64_t total = embed_w.numel() + lm_head_b.numel() + final_norm_w.numel();
        for (const auto& b : blocks) total += b.base_param_count();
        return total;
    }

    size_t total_model_bytes() const {
        size_t total = static_cast<size_t>((embed_w.numel() + lm_head_b.numel() + final_norm_w.numel()) * 4);
        for (const auto& b : blocks) total += b.packed_bytes();
        return total;
    }

    /// Collect all hidden-layer parameters (10 RetNet blocks: 70 BinaryLoRA + 30 norms)
    /// for BiLOZO zeroth-order optimization.
    std::vector<torch::Tensor> backbone_parameters() {
        std::vector<torch::Tensor> params;
        params.push_back(final_norm_w);
        for (auto& b : blocks) b.collect_trainable(params);
        return params;
    }
};

double eval_val_loss(
    const BinaryRetNet100M& model,
    const TokenSpan& val_ds,
    int64_t batch_size,
    int64_t seq_len,
    const torch::Device& device,
    int64_t n_batches = 12) {
    torch::NoGradGuard ng;
    std::mt19937_64 rng(12345);
    double sum_loss = 0.0;
    for (int64_t i = 0; i < n_batches; ++i) {
        torch::Tensor xb, yb;
        sample_batch(val_ds, batch_size, seq_len, rng, device, xb, yb);
        auto logits = model.forward(xb);
        auto loss = torch::nn::functional::cross_entropy(
            logits.reshape({-1, model.vocab_size}), yb.reshape({-1}));
        sum_loss += loss.item<double>();
    }
    return sum_loss / static_cast<double>(n_batches);
}

std::string generate_text(
    const BinaryRetNet100M& model,
    const CharTokenizer& tok,
    const std::string& prompt,
    int64_t max_new_tokens,
    int64_t max_ctx,
    double temperature,
    const torch::Device& device) {
    torch::NoGradGuard ng;
    auto ids = tok.encode(prompt);
    if (ids.empty()) ids.push_back(0);
    for (int64_t i = 0; i < max_new_tokens; ++i) {
        int64_t start = std::max<int64_t>(0, static_cast<int64_t>(ids.size()) - max_ctx);
        int64_t len = static_cast<int64_t>(ids.size()) - start;
        auto ctx = torch::empty({1, len}, torch::kInt64);
        auto* cp = ctx.data_ptr<int64_t>();
        for (int64_t j = 0; j < len; ++j) cp[j] = ids[static_cast<size_t>(start + j)];
        auto logits = model.forward(ctx.to(device));
        auto last = logits.select(1, len - 1).squeeze(0); // [V]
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
    std::string data_dir;
    std::string text_file;
    if (const char* env_dir = std::getenv("TINYSTORIES_DIR")) {
        data_dir = env_dir;
    }
    int64_t steps = 300;
    int64_t batch_size = 4;
    int64_t seq_len = 64;
    int64_t d_model = 896;
    int64_t n_layers = 10;
    int64_t n_heads = 8;
    double lr = 3e-4;
    double head_lr_base = 3e-3;
    double eps = 1e-3;
    int64_t zo_rank = 4;
    int64_t lora_rank = 8;
    int64_t lazy_interval = 50;
    double momentum = 0.5;
    int64_t log_every = 50;
    int64_t gen_every = 0;
    int64_t gen_tokens = 200;
    int64_t seed = 42;
    std::string mode_str = "w1a8";

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto next_val = [&](const std::string& name) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("Missing value for " + name);
            return argv[++i];
        };
        if (arg == "--data-dir") data_dir = next_val(arg);
        else if (arg == "--text-file") text_file = next_val(arg);
        else if (arg == "--steps") steps = std::stoll(next_val(arg));
        else if (arg == "--batch-size") batch_size = std::stoll(next_val(arg));
        else if (arg == "--seq-len") seq_len = std::stoll(next_val(arg));
        else if (arg == "--d-model") d_model = std::stoll(next_val(arg));
        else if (arg == "--n-layers") n_layers = std::stoll(next_val(arg));
        else if (arg == "--n-heads") n_heads = std::stoll(next_val(arg));
        else if (arg == "--lr") lr = std::stod(next_val(arg));
        else if (arg == "--head-lr") head_lr_base = std::stod(next_val(arg));
        else if (arg == "--eps") eps = std::stod(next_val(arg));
        else if (arg == "--zo-rank") zo_rank = std::stoll(next_val(arg));
        else if (arg == "--lora-rank") lora_rank = std::stoll(next_val(arg));
        else if (arg == "--lazy-interval") lazy_interval = std::stoll(next_val(arg));
        else if (arg == "--momentum") momentum = std::stod(next_val(arg));
        else if (arg == "--log-every") log_every = std::stoll(next_val(arg));
        else if (arg == "--gen-every") gen_every = std::stoll(next_val(arg));
        else if (arg == "--gen-tokens") gen_tokens = std::stoll(next_val(arg));
        else if (arg == "--seed") seed = std::stoll(next_val(arg));
        else if (arg == "--mode") mode_str = next_val(arg);
    }

    if (text_file.empty() && data_dir.empty()) {
        std::cerr << "Error: pass --text-file <input.txt> or --data-dir <dir> (or set TINYSTORIES_DIR)\n";
        return 1;
    }

    KernelMode mode = KernelMode::W1A8;
    if (mode_str == "w1a32") mode = KernelMode::W1A32;
    else if (mode_str == "w1a1") mode = KernelMode::W1A1;

    torch::manual_seed(seed);
    const bool use_cuda = torch::cuda::is_available();
    torch::Device device(use_cuda ? torch::kCUDA : torch::kCPU);

    std::unique_ptr<MappedTokens> train_map, val_map;
    std::vector<uint16_t> text_tokens;
    CharTokenizer char_tok;
    TokenSpan train_ds, val_ds;
    int64_t vocab_size = 4096;
    const bool is_char_mode = !text_file.empty();

    if (is_char_mode) {
        text_tokens = char_tok.load_and_encode(text_file);
        vocab_size = static_cast<int64_t>(char_tok.itos.size());
        const size_t n_train = (text_tokens.size() * 9) / 10;
        train_ds = {text_tokens.data(), n_train};
        val_ds = {text_tokens.data() + n_train, text_tokens.size() - n_train};
    } else {
        train_map = std::make_unique<MappedTokens>(data_dir + "/train.bin");
        val_map = std::make_unique<MappedTokens>(data_dir + "/val.bin");
        train_ds = {train_map->data(), train_map->size()};
        val_ds = {val_map->data(), val_map->size()};
    }

    std::cout << "=== BiTorch Native C++ Zero-Autograd Training ===\n";
    std::cout << "Device: " << (use_cuda ? "CUDA" : "CPU")
              << " | Mode: " << mode_str
              << " | Vocab: " << vocab_size
              << " | Train tokens: " << train_ds.size()
              << " | Val tokens: " << val_ds.size() << "\n";

    BinaryRetNet100M model(
        /*vocab=*/vocab_size,
        /*d=*/d_model,
        /*layers=*/n_layers,
        /*heads=*/n_heads,
        /*v_factor=*/2,
        /*ffn_mult=*/2,
        /*lora_rank=*/lora_rank,
        /*seq_len=*/seq_len,
        mode,
        device);

    auto trainable = model.backbone_parameters();
    int64_t zo_params = 0;
    for (const auto& p : trainable) zo_params += p.numel();
    const int64_t base_params = model.base_param_count();

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "Base parameters:     " << base_params << " (" << (base_params / 1e6) << "M)\n";
    std::cout << "Packed model size:   " << (model.total_model_bytes() / (1024.0 * 1024.0))
              << " MB (vs " << (base_params * 4.0 / (1024.0 * 1024.0)) << " MB FP32)\n";
    std::cout << "Backbone ZO params:  " << zo_params << " (" << (zo_params / 1e6) << "M)"
              << " + Local Head (" << ((model.embed_w.numel() + model.lm_head_b.numel()) / 1e6) << "M)\n";

    auto opt_opts = bitorch::optim::BiLOZOOptions(lr)
                        .eps(eps)
                        .rank(zo_rank)
                        .lazy_interval(lazy_interval)
                        .momentum(momentum)
                        .grad_clip(5.0)
                        .seed(seed);
    bitorch::optim::BiLOZO opt(trainable, opt_opts);

    // Local zero-autograd Adam state for the tied output head (embed_w, lm_head_b)
    // Computes exact local softmax gradient e = (softmax(logits) - y) / (B*T) with ZERO backprop!
    auto head_m_w = torch::zeros_like(model.embed_w);
    auto head_v_w = torch::zeros_like(model.embed_w);
    auto head_m_b = torch::zeros_like(model.lm_head_b);
    auto head_v_b = torch::zeros_like(model.lm_head_b);
    const double b1 = 0.9, b2 = 0.999, adam_eps = 1e-8;

    const double val_loss0 = eval_val_loss(model, val_ds, batch_size, seq_len, device);
    const double val_ppl0 = std::exp(std::min(val_loss0, 20.0));
    std::cout << std::setprecision(4)
              << "\n[Step    0] Val Loss = " << val_loss0
              << " | Val PPL = " << std::setprecision(1) << val_ppl0 << "\n";

    if (use_cuda) reset_peak_cuda();

    std::mt19937_64 rng(static_cast<uint64_t>(seed));
    const int64_t tokens_per_step = batch_size * seq_len;
    double running_loss = 0.0;
    double last_val_loss = val_loss0;
    double last_val_ppl = val_ppl0;
    int64_t accum_count = 0;

    auto t_start = std::chrono::steady_clock::now();

    for (int64_t step = 1; step <= steps; ++step) {
        torch::NoGradGuard ng;
        const double progress = static_cast<double>(step) / static_cast<double>(steps);
        const double sched = 0.1 + 0.45 * (1.0 + std::cos(M_PI * progress));
        opt.options().lr(lr * sched);

        torch::Tensor xb, yb;
        sample_batch(train_ds, batch_size, seq_len, rng, device, xb, yb);

        // 1. Update all 10 hidden RetNet layers via BiLOZO (zero autograd!)
        torch::Tensor h_last;
        auto closure = [&]() -> double {
            h_last = model.forward_hidden(xb);
            auto logits = torch::matmul(h_last, model.embed_w.t()) + model.lm_head_b;
            auto loss = torch::nn::functional::cross_entropy(
                logits.reshape({-1, model.vocab_size}), yb.reshape({-1}));
            return loss.item<double>();
        };

        const double loss = opt.step(closure);

        // 2. Local analytical output-head update (zero backprop, zero autograd!)
        {
            auto h_flat = h_last.reshape({-1, model.d_model}); // [N, D]
            auto y_flat = yb.reshape({-1});                    // [N]
            const int64_t N = h_flat.size(0);
            auto logits = torch::matmul(h_flat, model.embed_w.t()) + model.lm_head_b; // [N, V]
            auto err = torch::softmax(logits, -1);
            // Subtract 1.0 at target token indices: err[n, y[n]] -= 1
            err.scatter_add_(1, y_flat.unsqueeze(1), -torch::ones({N, 1}, err.options()));
            err.div_(static_cast<float>(N));

            auto g_w = torch::matmul(err.t(), h_flat); // [V, D]
            auto g_b = err.sum(0);                     // [V]

            const double bc1 = 1.0 - std::pow(b1, static_cast<double>(step));
            const double bc2 = 1.0 - std::pow(b2, static_cast<double>(step));
            const double h_lr = head_lr_base * sched;

            head_m_w.mul_(b1).add_(g_w, 1.0 - b1);
            head_v_w.mul_(b2).addcmul_(g_w, g_w, 1.0 - b2);
            model.embed_w.addcdiv_(head_m_w / bc1, (head_v_w / bc2).sqrt().add_(adam_eps), -h_lr);

            head_m_b.mul_(b1).add_(g_b, 1.0 - b1);
            head_v_b.mul_(b2).addcmul_(g_b, g_b, 1.0 - b2);
            model.lm_head_b.addcdiv_(head_m_b / bc1, (head_v_b / bc2).sqrt().add_(adam_eps), -h_lr);
        }

        running_loss += loss;
        ++accum_count;

        if (step % log_every == 0 || step == steps) {
#ifdef BITORCH_WITH_CUDA
            if (use_cuda) cudaDeviceSynchronize();
#endif
            auto t_now = std::chrono::steady_clock::now();
            const double elapsed = std::chrono::duration<double>(t_now - t_start).count();
            const double avg_train = running_loss / static_cast<double>(accum_count);
            running_loss = 0.0;
            accum_count = 0;

            const int64_t eval_bs = std::min<int64_t>(batch_size, 16);
            last_val_loss = eval_val_loss(model, val_ds, eval_bs, seq_len, device);
            last_val_ppl = std::exp(std::min(last_val_loss, 20.0));
            const double tok_s = static_cast<double>(step * tokens_per_step) / elapsed;
            const double ms_step = (elapsed * 1000.0) / static_cast<double>(step);
            const double peak_mb = use_cuda ? get_peak_cuda_mb() : 0.0;

            std::cout << "[Step " << std::setw(4) << step << "/" << steps << "] "
                      << "Train = " << std::fixed << std::setprecision(4) << avg_train
                      << " | Val = " << last_val_loss
                      << " | PPL = " << std::setw(7) << std::setprecision(1) << last_val_ppl
                      << " | " << std::setw(5) << std::setprecision(1) << ms_step << " ms/step"
                      << " | " << std::setw(5) << std::setprecision(0) << tok_s << " tok/s"
                      << " | Peak VRAM = " << std::setprecision(1) << peak_mb << " MB\n"
                      << std::flush;
        }

        if (is_char_mode && gen_every > 0 && gen_tokens > 0 && (step % gen_every == 0) && step < steps) {
            std::cout << "\n--- Sample @ Step " << step << " (temp=0.8) ---\n"
                      << generate_text(model, char_tok, "ROMEO:\n", gen_tokens, seq_len, 0.8, device)
                      << "\n-----------------------------------------\n"
                      << std::flush;
        }
    }

    // Verify zero autograd: no tensor ever received a gradient
    int64_t grad_count = 0;
    for (const auto& p : trainable) {
        if (p.grad().defined()) ++grad_count;
    }

#ifdef BITORCH_WITH_CUDA
    if (use_cuda) cudaDeviceSynchronize();
#endif
    const double total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    const double peak_mb = use_cuda ? get_peak_cuda_mb() : 0.0;

    std::cout << "\n========================================================================\n";
    std::cout << "Finished " << steps << " steps (" << (steps * tokens_per_step) << " tokens) in "
              << std::fixed << std::setprecision(1) << total_s << "s ("
              << (total_s * 1000.0 / steps) << " ms/step)\n";
    std::cout << "Autograd check: " << grad_count << " tensors with .grad (strictly zero-autograd)\n";
    std::cout << "Val Loss: " << std::setprecision(4) << val_loss0 << " -> " << last_val_loss
              << " | Val PPL: " << std::setprecision(1) << val_ppl0 << " -> " << last_val_ppl << "\n";
    std::cout << "Optimizer state: " << std::setprecision(2)
              << (opt.state_memory_bytes() / (1024.0 * 1024.0)) << " MB"
              << " | Peak GPU VRAM: " << std::setprecision(1) << peak_mb << " MB\n";
    std::cout << "========================================================================\n";

    if (is_char_mode && gen_tokens > 0) {
        std::cout << "\n--- Sample Generation (temp=0.8, 0-autograd trained) ---\n";
        std::cout << generate_text(model, char_tok, "ROMEO:\n", gen_tokens, seq_len, 0.8, device) << "\n";
        std::cout << "--------------------------------------------------------\n";
    }
    return 0;
}
