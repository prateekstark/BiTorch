#include "bitorch/kernels.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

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
// Precomputed 4KB L1-resident LUT: maps each 8-bit weight byte to 8 int16_t values in {-1, +1}.
struct Int16SignTable {
    alignas(16) int16_t vals[256][8];
    constexpr Int16SignTable() : vals{} {
        for (int byte = 0; byte < 256; ++byte) {
            for (int bit = 0; bit < 8; ++bit) {
                vals[byte][bit] = ((byte >> bit) & 1) ? int16_t(1) : int16_t(-1);
            }
        }
    }
};

static constexpr Int16SignTable kInt16SignLut{};

static inline int32_t hsum256_epi32(__m256i v) {
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i s4 = _mm_add_epi32(lo, hi);
    __m128i s2 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(1, 0, 3, 2)));
    __m128i s1 = _mm_add_epi32(s2, _mm_shuffle_epi32(s2, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s1);
}

// 1x4 AVX2 W1A8 microkernel using _mm256_madd_epi16 (16 INT8x1-bit MACs per vpmaddwd!)
static inline void dot_1x4_w1a8_avx2(
    const int8_t* __restrict__ q,
    const uint8_t* __restrict__ b0,
    const uint8_t* __restrict__ b1,
    const uint8_t* __restrict__ b2,
    const uint8_t* __restrict__ b3,
    int64_t K,
    int32_t out[4]) {
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();
    __m256i acc2 = _mm256_setzero_si256();
    __m256i acc3 = _mm256_setzero_si256();

    const int64_t full_16 = K / 16;
    for (int64_t kb = 0; kb < full_16; ++kb) {
        const int64_t byte_idx = kb * 2;
        __m128i q8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q + kb * 16));
        __m256i q16 = _mm256_cvtepi8_epi16(q8);

        auto load_w16 = [](const uint8_t* b, int64_t idx) -> __m256i {
            __m128i lo = _mm_load_si128(reinterpret_cast<const __m128i*>(kInt16SignLut.vals[b[idx]]));
            __m128i hi = _mm_load_si128(reinterpret_cast<const __m128i*>(kInt16SignLut.vals[b[idx + 1]]));
            return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
        };

        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(q16, load_w16(b0, byte_idx)));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(q16, load_w16(b1, byte_idx)));
        acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(q16, load_w16(b2, byte_idx)));
        acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(q16, load_w16(b3, byte_idx)));
    }

    int32_t r0 = hsum256_epi32(acc0);
    int32_t r1 = hsum256_epi32(acc1);
    int32_t r2 = hsum256_epi32(acc2);
    int32_t r3 = hsum256_epi32(acc3);

    for (int64_t k = full_16 * 16; k < K; ++k) {
        int32_t qv = static_cast<int32_t>(q[k]);
        int64_t bi = k >> 3;
        int bit = k & 7;
        r0 += ((b0[bi] >> bit) & 1) ? qv : -qv;
        r1 += ((b1[bi] >> bit) & 1) ? qv : -qv;
        r2 += ((b2[bi] >> bit) & 1) ? qv : -qv;
        r3 += ((b3[bi] >> bit) & 1) ? qv : -qv;
    }
    out[0] = r0; out[1] = r1; out[2] = r2; out[3] = r3;
}

static inline int32_t dot_1x1_w1a8_avx2(
    const int8_t* __restrict__ q,
    const uint8_t* __restrict__ b,
    int64_t K) {
    __m256i acc = _mm256_setzero_si256();
    const int64_t full_16 = K / 16;
    for (int64_t kb = 0; kb < full_16; ++kb) {
        const int64_t byte_idx = kb * 2;
        __m128i q8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q + kb * 16));
        __m256i q16 = _mm256_cvtepi8_epi16(q8);
        __m128i lo = _mm_load_si128(reinterpret_cast<const __m128i*>(kInt16SignLut.vals[b[byte_idx]]));
        __m128i hi = _mm_load_si128(reinterpret_cast<const __m128i*>(kInt16SignLut.vals[b[byte_idx + 1]]));
        __m256i w16 = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(q16, w16));
    }
    int32_t r = hsum256_epi32(acc);
    for (int64_t k = full_16 * 16; k < K; ++k) {
        int32_t qv = static_cast<int32_t>(q[k]);
        r += ((b[k >> 3] >> (k & 7)) & 1) ? qv : -qv;
    }
    return r;
}
#endif

// Per-row AbsMax symmetric INT8 quantization: q = round(clamp(x / scale, -127, 127))
static void quantize_rows_int8_cpu(
    const float* __restrict__ A,
    int8_t* __restrict__ Q,
    float* __restrict__ scales,
    int64_t M,
    int64_t K) {
    #pragma omp parallel for schedule(static) if(M * K >= 16384 && M >= 4)
    for (int64_t m = 0; m < M; ++m) {
        const float* row = A + m * K;
        int8_t* qrow = Q + m * K;
        float max_abs = 0.0f;
#if defined(__AVX2__)
        const __m256 vmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
        __m256 vmax = _mm256_setzero_ps();
        int64_t k = 0;
        for (; k + 8 <= K; k += 8) {
            vmax = _mm256_max_ps(vmax, _mm256_and_ps(_mm256_loadu_ps(row + k), vmask));
        }
        __m128 hi = _mm256_extractf128_ps(vmax, 1);
        __m128 lo = _mm256_castps256_ps128(vmax);
        __m128 m4 = _mm_max_ps(lo, hi);
        __m128 m2 = _mm_max_ps(m4, _mm_movehdup_ps(m4));
        max_abs = _mm_cvtss_f32(_mm_max_ss(m2, _mm_movehl_ps(m2, m2)));
        for (; k < K; ++k) max_abs = std::max(max_abs, std::fabs(row[k]));
#else
        for (int64_t k = 0; k < K; ++k) max_abs = std::max(max_abs, std::fabs(row[k]));
#endif
        const float s = (max_abs > 1e-8f) ? (max_abs / 127.0f) : 1.0f;
        const float inv_s = (max_abs > 1e-8f) ? (127.0f / max_abs) : 0.0f;
        scales[m] = s;
        for (int64_t k = 0; k < K; ++k) {
            float v = std::round(row[k] * inv_s);
            v = std::max(-127.0f, std::min(127.0f, v));
            qrow[k] = static_cast<int8_t>(v);
        }
    }
}

} // anonymous namespace

void w1a8_gemm_cpu(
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

    static thread_local std::vector<int8_t> Q_buf;
    static thread_local std::vector<float> scale_buf;
    Q_buf.resize(static_cast<size_t>(M * K));
    scale_buf.resize(static_cast<size_t>(M));

    int8_t* Q_ptr = Q_buf.data();
    float* s_ptr = scale_buf.data();
    quantize_rows_int8_cpu(A, Q_ptr, s_ptr, M, K);

    const bool use_omp = (M * N * K >= 65536);

    if (M >= 4) {
        #pragma omp parallel for schedule(static) if(use_omp)
        for (int64_t m = 0; m < M; ++m) {
            const int8_t* q_row = Q_ptr + m * K;
            const float sm = s_ptr[m];
            float* c_row = C + m * N;
            int64_t n = 0;
#if defined(__AVX2__)
            for (; n + 4 <= N; n += 4) {
                int32_t out[4];
                dot_1x4_w1a8_avx2(
                    q_row,
                    B_bytes + (n + 0) * B_row_bytes,
                    B_bytes + (n + 1) * B_row_bytes,
                    B_bytes + (n + 2) * B_row_bytes,
                    B_bytes + (n + 3) * B_row_bytes,
                    K, out);
                for (int j = 0; j < 4; ++j) {
                    const float al = alpha ? alpha[n + j] : 1.0f;
                    const float bi = bias ? bias[n + j] : 0.0f;
                    c_row[n + j] = static_cast<float>(out[j]) * (sm * al) + bi;
                }
            }
#endif
            for (; n < N; ++n) {
#if defined(__AVX2__)
                int32_t acc = dot_1x1_w1a8_avx2(q_row, B_bytes + n * B_row_bytes, K);
#else
                int32_t acc = 0;
                const uint64_t* b_row = B_packed + n * K_words;
                for (int64_t k = 0; k < K; ++k) {
                    bool bit = (b_row[k >> 6] >> (k & 63)) & 1ULL;
                    acc += bit ? static_cast<int32_t>(q_row[k]) : -static_cast<int32_t>(q_row[k]);
                }
#endif
                const float al = alpha ? alpha[n] : 1.0f;
                const float bi = bias ? bias[n] : 0.0f;
                c_row[n] = static_cast<float>(acc) * (sm * al) + bi;
            }
        }
    } else {
        const int64_t n_blocks = N / 4;
        #pragma omp parallel for schedule(static) if(use_omp && n_blocks >= 4)
        for (int64_t nb = 0; nb < n_blocks; ++nb) {
            const int64_t n = nb * 4;
            for (int64_t m = 0; m < M; ++m) {
                const int8_t* q_row = Q_ptr + m * K;
                const float sm = s_ptr[m];
                float* c_row = C + m * N;
#if defined(__AVX2__)
                int32_t out[4];
                dot_1x4_w1a8_avx2(
                    q_row,
                    B_bytes + (n + 0) * B_row_bytes,
                    B_bytes + (n + 1) * B_row_bytes,
                    B_bytes + (n + 2) * B_row_bytes,
                    B_bytes + (n + 3) * B_row_bytes,
                    K, out);
                for (int j = 0; j < 4; ++j) {
                    const float al = alpha ? alpha[n + j] : 1.0f;
                    const float bi = bias ? bias[n + j] : 0.0f;
                    c_row[n + j] = static_cast<float>(out[j]) * (sm * al) + bi;
                }
#else
                for (int j = 0; j < 4; ++j) {
                    int32_t acc = 0;
                    const uint64_t* b_row = B_packed + (n + j) * K_words;
                    for (int64_t k = 0; k < K; ++k) {
                        bool bit = (b_row[k >> 6] >> (k & 63)) & 1ULL;
                        acc += bit ? static_cast<int32_t>(q_row[k]) : -static_cast<int32_t>(q_row[k]);
                    }
                    const float al = alpha ? alpha[n + j] : 1.0f;
                    const float bi = bias ? bias[n + j] : 0.0f;
                    c_row[n + j] = static_cast<float>(acc) * (sm * al) + bi;
                }
#endif
            }
        }
        for (int64_t n = n_blocks * 4; n < N; ++n) {
            for (int64_t m = 0; m < M; ++m) {
                const int8_t* q_row = Q_ptr + m * K;
                const float sm = s_ptr[m];
#if defined(__AVX2__)
                int32_t acc = dot_1x1_w1a8_avx2(q_row, B_bytes + n * B_row_bytes, K);
#else
                int32_t acc = 0;
                const uint64_t* b_row = B_packed + n * K_words;
                for (int64_t k = 0; k < K; ++k) {
                    bool bit = (b_row[k >> 6] >> (k & 63)) & 1ULL;
                    acc += bit ? static_cast<int32_t>(q_row[k]) : -static_cast<int32_t>(q_row[k]);
                }
#endif
                const float al = alpha ? alpha[n] : 1.0f;
                const float bi = bias ? bias[n] : 0.0f;
                C[m * N + n] = static_cast<float>(acc) * (sm * al) + bi;
            }
        }
    }
}

} // namespace kernels
} // namespace bitorch
