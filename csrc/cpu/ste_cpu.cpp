#include "bitorch/kernels.h"

#include <cmath>
#include <cstring>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

namespace bitorch {
namespace kernels {

void sign_forward_cpu(const float* x, float* out, int64_t n) {
    const bool use_omp = (n >= 65536);

    #pragma omp parallel for schedule(static) if(use_omp)
    for (int64_t i = 0; i < n; i += 8) {
#if defined(__AVX2__)
        if (i + 8 <= n) {
            __m256 v = _mm256_loadu_ps(x + i);
            __m256 mask = _mm256_cmp_ps(v, _mm256_setzero_ps(), _CMP_GE_OQ);
            __m256 res = _mm256_blendv_ps(_mm256_set1_ps(-1.0f), _mm256_set1_ps(1.0f), mask);
            _mm256_storeu_ps(out + i, res);
            continue;
        }
#endif
        int64_t end = (i + 8 <= n) ? (i + 8) : n;
        for (int64_t j = i; j < end; ++j) {
            out[j] = (x[j] >= 0.0f) ? 1.0f : -1.0f;
        }
    }
}

void ste_backward_cpu(
    const float* grad_out,
    const float* x,
    float* grad_x,
    int64_t n,
    STEType ste_type) {
    const bool use_omp = (n >= 65536);

    if (ste_type == STEType::Identity) {
        if (grad_x != grad_out) {
            std::memcpy(grad_x, grad_out, static_cast<size_t>(n) * sizeof(float));
        }
        return;
    }

    if (ste_type == STEType::Clipped) {
        #pragma omp parallel for schedule(static) if(use_omp)
        for (int64_t i = 0; i < n; i += 8) {
#if defined(__AVX2__)
            if (i + 8 <= n) {
                __m256 vx = _mm256_loadu_ps(x + i);
                __m256 vg = _mm256_loadu_ps(grad_out + i);
                __m256 vabs = _mm256_and_ps(vx, _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF)));
                __m256 mask = _mm256_cmp_ps(vabs, _mm256_set1_ps(1.0f), _CMP_LE_OQ);
                __m256 res = _mm256_and_ps(vg, mask);
                _mm256_storeu_ps(grad_x + i, res);
                continue;
            }
#endif
            int64_t end = (i + 8 <= n) ? (i + 8) : n;
            for (int64_t j = i; j < end; ++j) {
                grad_x[j] = (std::fabs(x[j]) <= 1.0f) ? grad_out[j] : 0.0f;
            }
        }
        return;
    }

    if (ste_type == STEType::ApproxSign) {
        // Bi-Real Net polynomial STE: d/dx = 2 - 2|x| if |x| <= 1 else 0
        #pragma omp parallel for schedule(static) if(use_omp)
        for (int64_t i = 0; i < n; i += 8) {
#if defined(__AVX2__)
            if (i + 8 <= n) {
                __m256 vx = _mm256_loadu_ps(x + i);
                __m256 vg = _mm256_loadu_ps(grad_out + i);
                __m256 vabs = _mm256_and_ps(vx, _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF)));
                __m256 vtwo = _mm256_set1_ps(2.0f);
                __m256 vzero = _mm256_setzero_ps();
                // max(0, 2 - 2*|x|)
                __m256 deriv = _mm256_max_ps(vzero, _mm256_sub_ps(vtwo, _mm256_mul_ps(vtwo, vabs)));
                _mm256_storeu_ps(grad_x + i, _mm256_mul_ps(vg, deriv));
                continue;
            }
#endif
            int64_t end = (i + 8 <= n) ? (i + 8) : n;
            for (int64_t j = i; j < end; ++j) {
                float ax = std::fabs(x[j]);
                grad_x[j] = (ax <= 1.0f) ? grad_out[j] * (2.0f - 2.0f * ax) : 0.0f;
            }
        }
        return;
    }

    // Tanh STE: d/dx = 1 - tanh^2(x)
    #pragma omp parallel for schedule(static) if(use_omp)
    for (int64_t i = 0; i < n; ++i) {
        float t = std::tanh(x[i]);
        grad_x[i] = grad_out[i] * (1.0f - t * t);
    }
}

void scale_cols_cpu(
    const float* input,
    const float* scale,
    float* output,
    int64_t M,
    int64_t N) {
    const bool use_omp = (M * N >= 32768 && M >= 4);
    #pragma omp parallel for schedule(static) if(use_omp)
    for (int64_t m = 0; m < M; ++m) {
        const float* in_row = input + m * N;
        float* out_row = output + m * N;
        int64_t n = 0;
#if defined(__AVX2__)
        for (; n + 8 <= N; n += 8) {
            __m256 vi = _mm256_loadu_ps(in_row + n);
            __m256 vs = _mm256_loadu_ps(scale + n);
            _mm256_storeu_ps(out_row + n, _mm256_mul_ps(vi, vs));
        }
#endif
        for (; n < N; ++n) {
            out_row[n] = in_row[n] * scale[n];
        }
    }
}

namespace {

/// Bit-transpose a packed [rows, words(cols)] int64 tensor into [cols, words(rows)].
torch::Tensor transpose_packed(const torch::Tensor& packed, int64_t cols) {
    const int64_t rows = packed.size(0);
    auto out = torch::empty({cols, num_words_u64(rows)}, packed.options());
    transpose_bits_cpu(
        reinterpret_cast<const uint64_t*>(packed.data_ptr<int64_t>()),
        reinterpret_cast<uint64_t*>(out.data_ptr<int64_t>()), rows, cols);
    return out;
}

/// a [M, K] @ sign(bits)  with bits stored transposed as [N, words(K)].
torch::Tensor mm_bits(const torch::Tensor& a, const torch::Tensor& bits_t) {
    auto out = torch::empty({a.size(0), bits_t.size(0)}, a.options());
    w1a32_gemm_cpu(
        a.data_ptr<float>(), reinterpret_cast<const uint64_t*>(bits_t.data_ptr<int64_t>()),
        out.data_ptr<float>(), nullptr, nullptr, a.size(0), bits_t.size(0), a.size(1));
    return out;
}

} // anonymous namespace

void blinear_backward_cpu(
    const torch::Tensor& grad_output,
    const torch::Tensor& input,
    const torch::Tensor& input_packed,
    const torch::Tensor& weight_packed,
    const torch::Tensor& alpha,
    STEType ste_type,
    bool needs_input_grad,
    bool needs_weight_grad,
    torch::Tensor& grad_input,
    torch::Tensor& grad_weight) {

    if (!needs_input_grad && !needs_weight_grad) {
        return;
    }
    const int64_t N = weight_packed.size(0);
    const int64_t K = input.size(-1);

    auto go = grad_output.contiguous().view({-1, N});
    if (alpha.defined()) {
        auto scaled = torch::empty_like(go);
        scale_cols_cpu(
            go.data_ptr<float>(), alpha.data_ptr<float>(), scaled.data_ptr<float>(), go.size(0), N);
        go = scaled;
    }

    if (needs_input_grad) {
        auto in_c = input.contiguous();
        grad_input = mm_bits(go, transpose_packed(weight_packed, K)).view(input.sizes());
        ste_backward_cpu(
            grad_input.data_ptr<float>(), in_c.data_ptr<float>(), grad_input.data_ptr<float>(),
            in_c.numel(), ste_type);
    }
    if (needs_weight_grad) {
        grad_weight = mm_bits(go.t().contiguous(), transpose_packed(input_packed, K));
    }
}

torch::Tensor packed_linear_vjp_cpu(
    const torch::Tensor& go, const torch::Tensor& weight_packed, int64_t in_features) {
    return mm_bits(go, transpose_packed(weight_packed, in_features));
}

} // namespace kernels
} // namespace bitorch
