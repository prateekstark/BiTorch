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

void blinear_backward_cpu(
    const torch::Tensor& grad_output,
    const torch::Tensor& input,
    const torch::Tensor& weight,
    const torch::Tensor& alpha,
    bool use_weight_scale,
    STEType ste_type,
    bool needs_input_grad,
    bool needs_weight_grad,
    torch::Tensor& grad_input,
    torch::Tensor& grad_weight) {

    if (!needs_input_grad && !needs_weight_grad) {
        return;
    }

    auto go_2d = grad_output.contiguous().view({-1, weight.size(0)});
    auto in_2d = input.contiguous().view({-1, weight.size(1)});
    const int64_t M = go_2d.size(0);
    const int64_t N = weight.size(0);
    const int64_t K = weight.size(1);

    // 1. Scale grad_output by alpha (fused AVX2)
    torch::Tensor go_scaled;
    if (use_weight_scale && alpha.defined()) {
        go_scaled = torch::empty_like(go_2d);
        scale_cols_cpu(
            go_2d.data_ptr<float>(),
            alpha.contiguous().data_ptr<float>(),
            go_scaled.data_ptr<float>(),
            M, N);
    } else {
        go_scaled = go_2d;
    }

    // 2. Compute grad_input ONLY if needed
    if (needs_input_grad) {
        auto w_c = weight.contiguous();
        auto w_bin = torch::empty_like(w_c);
        sign_forward_cpu(w_c.data_ptr<float>(), w_bin.data_ptr<float>(), N * K);

        auto gi_raw = torch::mm(go_scaled, w_bin);
        grad_input = torch::empty_like(gi_raw);
        ste_backward_cpu(
            gi_raw.data_ptr<float>(),
            in_2d.data_ptr<float>(),
            grad_input.data_ptr<float>(),
            M * K,
            ste_type);
        grad_input = grad_input.view(input.sizes());
    }

    // 3. Compute grad_weight ONLY if needed
    if (needs_weight_grad) {
        auto x_bin = torch::empty_like(in_2d);
        sign_forward_cpu(in_2d.data_ptr<float>(), x_bin.data_ptr<float>(), M * K);
        grad_weight = torch::mm(go_scaled.t(), x_bin);
    }
}

} // namespace kernels
} // namespace bitorch
