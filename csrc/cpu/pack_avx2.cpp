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

BackendInfo get_backend_info() {
    BackendInfo info;
#if defined(__AVX2__)
    info.has_avx2 = true;
#endif
#if defined(__POPCNT__)
    info.has_popcnt = true;
#endif
#ifdef _OPENMP
    info.has_openmp = true;
    info.cpu_threads = omp_get_max_threads();
#else
    info.cpu_threads = 1;
#endif
#ifdef BITORCH_WITH_CUDA
    info.has_cuda = torch::cuda::is_available();
#else
    info.has_cuda = false;
#endif
    return info;
}

namespace kernels {

static inline void pack_row_avx2(const float* __restrict__ in,
                                 uint64_t* __restrict__ out,
                                 int64_t cols) {
    const int64_t full_words = cols / 64;
    const int64_t rem = cols % 64;

#if defined(__AVX2__)
    const __m256 vzero = _mm256_setzero_ps();
    for (int64_t w = 0; w < full_words; ++w) {
        const float* p = in + w * 64;
        uint64_t m0 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(p + 0),  vzero, _CMP_GE_OQ)));
        uint64_t m1 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(p + 8),  vzero, _CMP_GE_OQ)));
        uint64_t m2 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(p + 16), vzero, _CMP_GE_OQ)));
        uint64_t m3 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(p + 24), vzero, _CMP_GE_OQ)));
        uint64_t m4 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(p + 32), vzero, _CMP_GE_OQ)));
        uint64_t m5 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(p + 40), vzero, _CMP_GE_OQ)));
        uint64_t m6 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(p + 48), vzero, _CMP_GE_OQ)));
        uint64_t m7 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(p + 56), vzero, _CMP_GE_OQ)));
        out[w] = m0 | (m1 << 8) | (m2 << 16) | (m3 << 24)
               | (m4 << 32) | (m5 << 40) | (m6 << 48) | (m7 << 56);
    }
#else
    for (int64_t w = 0; w < full_words; ++w) {
        const float* p = in + w * 64;
        uint64_t bits = 0;
        for (int b = 0; b < 64; ++b) {
            if (p[b] >= 0.0f) bits |= (uint64_t(1) << b);
        }
        out[w] = bits;
    }
#endif

    if (rem > 0) {
        const float* p = in + full_words * 64;
        uint64_t bits = 0;
        int64_t b = 0;
#if defined(__AVX2__)
        for (; b + 8 <= rem; b += 8) {
            uint64_t m = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(p + b), vzero, _CMP_GE_OQ)));
            bits |= (m << b);
        }
#endif
        for (; b < rem; ++b) {
            if (p[b] >= 0.0f) bits |= (uint64_t(1) << b);
        }
        out[full_words] = bits;
    }
}

void pack_bits_cpu(
    const float* input,
    uint64_t* output,
    int64_t rows,
    int64_t cols) {
    const int64_t k_words = num_words_u64(cols);
    const bool use_omp = (rows * cols >= 16384 && rows >= 4);

    #pragma omp parallel for schedule(static) if(use_omp)
    for (int64_t r = 0; r < rows; ++r) {
        pack_row_avx2(input + r * cols, output + r * k_words, cols);
    }
}

void pack_bits_with_alpha_cpu(
    const float* input,
    uint64_t* output,
    float* alpha,
    int64_t rows,
    int64_t cols) {
    const int64_t k_words = num_words_u64(cols);
    const int64_t full_words = cols / 64;
    const int64_t rem = cols % 64;
    const float inv_cols = (cols > 0) ? (1.0f / static_cast<float>(cols)) : 0.0f;
    const bool use_omp = (rows * cols >= 16384 && rows >= 4);

    #pragma omp parallel for schedule(static) if(use_omp)
    for (int64_t r = 0; r < rows; ++r) {
        const float* in = input + r * cols;
        uint64_t* out = output + r * k_words;
        float abs_sum = 0.0f;

#if defined(__AVX2__)
        const __m256 vzero = _mm256_setzero_ps();
        const __m256 vabs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
        __m256 vsum0 = _mm256_setzero_ps();
        __m256 vsum1 = _mm256_setzero_ps();

        for (int64_t w = 0; w < full_words; ++w) {
            const float* p = in + w * 64;
            __m256 v0 = _mm256_loadu_ps(p + 0);
            __m256 v1 = _mm256_loadu_ps(p + 8);
            __m256 v2 = _mm256_loadu_ps(p + 16);
            __m256 v3 = _mm256_loadu_ps(p + 24);
            __m256 v4 = _mm256_loadu_ps(p + 32);
            __m256 v5 = _mm256_loadu_ps(p + 40);
            __m256 v6 = _mm256_loadu_ps(p + 48);
            __m256 v7 = _mm256_loadu_ps(p + 56);

            vsum0 = _mm256_add_ps(vsum0, _mm256_and_ps(v0, vabs_mask));
            vsum1 = _mm256_add_ps(vsum1, _mm256_and_ps(v1, vabs_mask));
            vsum0 = _mm256_add_ps(vsum0, _mm256_and_ps(v2, vabs_mask));
            vsum1 = _mm256_add_ps(vsum1, _mm256_and_ps(v3, vabs_mask));
            vsum0 = _mm256_add_ps(vsum0, _mm256_and_ps(v4, vabs_mask));
            vsum1 = _mm256_add_ps(vsum1, _mm256_and_ps(v5, vabs_mask));
            vsum0 = _mm256_add_ps(vsum0, _mm256_and_ps(v6, vabs_mask));
            vsum1 = _mm256_add_ps(vsum1, _mm256_and_ps(v7, vabs_mask));

            uint64_t m0 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(v0, vzero, _CMP_GE_OQ)));
            uint64_t m1 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(v1, vzero, _CMP_GE_OQ)));
            uint64_t m2 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(v2, vzero, _CMP_GE_OQ)));
            uint64_t m3 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(v3, vzero, _CMP_GE_OQ)));
            uint64_t m4 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(v4, vzero, _CMP_GE_OQ)));
            uint64_t m5 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(v5, vzero, _CMP_GE_OQ)));
            uint64_t m6 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(v6, vzero, _CMP_GE_OQ)));
            uint64_t m7 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(v7, vzero, _CMP_GE_OQ)));

            out[w] = m0 | (m1 << 8) | (m2 << 16) | (m3 << 24)
                   | (m4 << 32) | (m5 << 40) | (m6 << 48) | (m7 << 56);
        }

        vsum0 = _mm256_add_ps(vsum0, vsum1);
        __m128 hi = _mm256_extractf128_ps(vsum0, 1);
        __m128 lo = _mm256_castps256_ps128(vsum0);
        __m128 s4 = _mm_add_ps(lo, hi);
        __m128 shuf = _mm_movehdup_ps(s4);
        __m128 s2 = _mm_add_ps(s4, shuf);
        shuf = _mm_movehl_ps(shuf, s2);
        abs_sum = _mm_cvtss_f32(_mm_add_ss(s2, shuf));
#else
        for (int64_t w = 0; w < full_words; ++w) {
            const float* p = in + w * 64;
            uint64_t bits = 0;
            for (int b = 0; b < 64; ++b) {
                float val = p[b];
                abs_sum += std::fabs(val);
                if (val >= 0.0f) bits |= (uint64_t(1) << b);
            }
            out[w] = bits;
        }
#endif

        if (rem > 0) {
            const float* p = in + full_words * 64;
            uint64_t bits = 0;
            for (int64_t b = 0; b < rem; ++b) {
                float val = p[b];
                abs_sum += std::fabs(val);
                if (val >= 0.0f) bits |= (uint64_t(1) << b);
            }
            out[full_words] = bits;
        }

        alpha[r] = abs_sum * inv_cols;
    }
}

void unpack_bits_cpu(
    const uint64_t* input,
    float* output,
    int64_t rows,
    int64_t cols) {
    const int64_t k_words = num_words_u64(cols);
    const bool use_omp = (rows * cols >= 16384 && rows >= 4);

    #pragma omp parallel for schedule(static) if(use_omp)
    for (int64_t r = 0; r < rows; ++r) {
        const uint64_t* in = input + r * k_words;
        float* out = output + r * cols;
        for (int64_t w = 0; w < k_words; ++w) {
            uint64_t bits = in[w];
            int64_t base = w * 64;
            int64_t limit = (base + 64 <= cols) ? 64 : (cols - base);
            for (int64_t b = 0; b < limit; ++b) {
                out[base + b] = ((bits >> b) & 1ULL) ? 1.0f : -1.0f;
            }
        }
    }
}

} // namespace kernels
} // namespace bitorch
