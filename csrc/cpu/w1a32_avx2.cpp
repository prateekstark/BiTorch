#include "bitorch/kernels.h"

#include <algorithm>
#include <array>
#include <cstdint>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

namespace bitorch {
namespace kernels {

namespace {

#if defined(__AVX2__)
// Precomputed 8KB L1-resident lookup table mapping each 8-bit weight byte to 8 IEEE-754 sign masks.
// bit == 1 -> +1.0f (mask 0x00000000); bit == 0 -> -1.0f (mask 0x80000000).
struct SignMaskTable {
    alignas(32) uint32_t masks[256][8];
    constexpr SignMaskTable() : masks{} {
        for (int byte = 0; byte < 256; ++byte) {
            for (int bit = 0; bit < 8; ++bit) {
                masks[byte][bit] = ((byte >> bit) & 1) ? 0x00000000u : 0x80000000u;
            }
        }
    }
};

static constexpr SignMaskTable kSignLut{};

static inline float hsum256_ps(__m256 v) {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 s4 = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(s4);
    __m128 s2 = _mm_add_ps(s4, shuf);
    shuf = _mm_movehl_ps(shuf, s2);
    return _mm_cvtss_f32(_mm_add_ss(s2, shuf));
}

// Compute 4 output channels [n..n+3] for 1 input row a_row (reuses each loaded va 4x!)
static inline void dot_1x4_w1a32_avx2(
    const float* __restrict__ a,
    const uint8_t* __restrict__ b0,
    const uint8_t* __restrict__ b1,
    const uint8_t* __restrict__ b2,
    const uint8_t* __restrict__ b3,
    int64_t K,
    float out[4]) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();

    const int64_t full_bytes = K / 8;
    for (int64_t kb = 0; kb < full_bytes; ++kb) {
        __m256 va = _mm256_loadu_ps(a + kb * 8);
        __m256 s0 = _mm256_load_ps(reinterpret_cast<const float*>(kSignLut.masks[b0[kb]]));
        __m256 s1 = _mm256_load_ps(reinterpret_cast<const float*>(kSignLut.masks[b1[kb]]));
        __m256 s2 = _mm256_load_ps(reinterpret_cast<const float*>(kSignLut.masks[b2[kb]]));
        __m256 s3 = _mm256_load_ps(reinterpret_cast<const float*>(kSignLut.masks[b3[kb]]));
        acc0 = _mm256_add_ps(acc0, _mm256_xor_ps(va, s0));
        acc1 = _mm256_add_ps(acc1, _mm256_xor_ps(va, s1));
        acc2 = _mm256_add_ps(acc2, _mm256_xor_ps(va, s2));
        acc3 = _mm256_add_ps(acc3, _mm256_xor_ps(va, s3));
    }

    float r0 = hsum256_ps(acc0);
    float r1 = hsum256_ps(acc1);
    float r2 = hsum256_ps(acc2);
    float r3 = hsum256_ps(acc3);

    const int64_t rem = K % 8;
    if (rem > 0) {
        const float* at = a + full_bytes * 8;
        uint8_t tb0 = b0[full_bytes];
        uint8_t tb1 = b1[full_bytes];
        uint8_t tb2 = b2[full_bytes];
        uint8_t tb3 = b3[full_bytes];
        for (int64_t bit = 0; bit < rem; ++bit) {
            float v = at[bit];
            r0 += ((tb0 >> bit) & 1) ? v : -v;
            r1 += ((tb1 >> bit) & 1) ? v : -v;
            r2 += ((tb2 >> bit) & 1) ? v : -v;
            r3 += ((tb3 >> bit) & 1) ? v : -v;
        }
    }
    out[0] = r0; out[1] = r1; out[2] = r2; out[3] = r3;
}

static inline float dot_1x1_w1a32_avx2(
    const float* __restrict__ a,
    const uint8_t* __restrict__ b,
    int64_t K) {
    __m256 acc = _mm256_setzero_ps();
    const int64_t full_bytes = K / 8;
    for (int64_t kb = 0; kb < full_bytes; ++kb) {
        __m256 va = _mm256_loadu_ps(a + kb * 8);
        __m256 sm = _mm256_load_ps(reinterpret_cast<const float*>(kSignLut.masks[b[kb]]));
        acc = _mm256_add_ps(acc, _mm256_xor_ps(va, sm));
    }
    float res = hsum256_ps(acc);
    const int64_t rem = K % 8;
    if (rem > 0) {
        const float* at = a + full_bytes * 8;
        uint8_t tb = b[full_bytes];
        for (int64_t bit = 0; bit < rem; ++bit) {
            res += ((tb >> bit) & 1) ? at[bit] : -at[bit];
        }
    }
    return res;
}
#endif

} // anonymous namespace

void w1a32_gemm_cpu(
    const float* A,
    const uint64_t* B_packed,
    float* C,
    const float* alpha,
    const float* bias,
    int64_t M,
    int64_t N,
    int64_t K) {
    if (M == 0 || N == 0) return;
    const int64_t K_words = num_words_u64(K);
    const int64_t B_row_bytes = K_words * 8;
    const uint8_t* B_bytes = reinterpret_cast<const uint8_t*>(B_packed);

    const bool use_omp = (M * N * K >= 65536);

    if (M >= 4) {
        #pragma omp parallel for schedule(static) if(use_omp)
        for (int64_t m = 0; m < M; ++m) {
            const float* a_row = A + m * K;
            float* c_row = C + m * N;
            int64_t n = 0;
#if defined(__AVX2__)
            for (; n + 4 <= N; n += 4) {
                float out[4];
                dot_1x4_w1a32_avx2(
                    a_row,
                    B_bytes + (n + 0) * B_row_bytes,
                    B_bytes + (n + 1) * B_row_bytes,
                    B_bytes + (n + 2) * B_row_bytes,
                    B_bytes + (n + 3) * B_row_bytes,
                    K, out);
                for (int j = 0; j < 4; ++j) {
                    const float al = alpha ? alpha[n + j] : 1.0f;
                    const float bi = bias ? bias[n + j] : 0.0f;
                    c_row[n + j] = out[j] * al + bi;
                }
            }
#endif
            for (; n < N; ++n) {
#if defined(__AVX2__)
                float sum = dot_1x1_w1a32_avx2(a_row, B_bytes + n * B_row_bytes, K);
#else
                float sum = 0.0f;
                const uint64_t* b_row = B_packed + n * K_words;
                for (int64_t k = 0; k < K; ++k) {
                    bool bit = (b_row[k >> 6] >> (k & 63)) & 1ULL;
                    sum += bit ? a_row[k] : -a_row[k];
                }
#endif
                const float al = alpha ? alpha[n] : 1.0f;
                const float bi = bias ? bias[n] : 0.0f;
                c_row[n] = sum * al + bi;
            }
        }
    } else {
        // Small-batch (e.g. M=1 Transformer autoregressive token decoding): parallelize over N!
        const int64_t n_blocks = N / 4;
        #pragma omp parallel for schedule(static) if(use_omp && n_blocks >= 4)
        for (int64_t nb = 0; nb < n_blocks; ++nb) {
            const int64_t n = nb * 4;
            for (int64_t m = 0; m < M; ++m) {
                const float* a_row = A + m * K;
                float* c_row = C + m * N;
#if defined(__AVX2__)
                float out[4];
                dot_1x4_w1a32_avx2(
                    a_row,
                    B_bytes + (n + 0) * B_row_bytes,
                    B_bytes + (n + 1) * B_row_bytes,
                    B_bytes + (n + 2) * B_row_bytes,
                    B_bytes + (n + 3) * B_row_bytes,
                    K, out);
                for (int j = 0; j < 4; ++j) {
                    const float al = alpha ? alpha[n + j] : 1.0f;
                    const float bi = bias ? bias[n + j] : 0.0f;
                    c_row[n + j] = out[j] * al + bi;
                }
#else
                for (int j = 0; j < 4; ++j) {
                    float sum = 0.0f;
                    const uint64_t* b_row = B_packed + (n + j) * K_words;
                    for (int64_t k = 0; k < K; ++k) {
                        bool bit = (b_row[k >> 6] >> (k & 63)) & 1ULL;
                        sum += bit ? a_row[k] : -a_row[k];
                    }
                    const float al = alpha ? alpha[n + j] : 1.0f;
                    const float bi = bias ? bias[n + j] : 0.0f;
                    c_row[n + j] = sum * al + bi;
                }
#endif
            }
        }
        for (int64_t n = n_blocks * 4; n < N; ++n) {
            for (int64_t m = 0; m < M; ++m) {
                const float* a_row = A + m * K;
#if defined(__AVX2__)
                float sum = dot_1x1_w1a32_avx2(a_row, B_bytes + n * B_row_bytes, K);
#else
                float sum = 0.0f;
                const uint64_t* b_row = B_packed + n * K_words;
                for (int64_t k = 0; k < K; ++k) {
                    bool bit = (b_row[k >> 6] >> (k & 63)) & 1ULL;
                    sum += bit ? a_row[k] : -a_row[k];
                }
#endif
                const float al = alpha ? alpha[n] : 1.0f;
                const float bi = bias ? bias[n] : 0.0f;
                C[m * N + n] = sum * al + bi;
            }
        }
    }
}

} // namespace kernels
} // namespace bitorch
