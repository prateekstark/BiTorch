#include "bitorch/kernels.h"

#include <algorithm>
#include <cstdint>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#if defined(__POPCNT__)
#include <nmmintrin.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

namespace bitorch {
namespace kernels {

namespace {

static inline int32_t popcnt64(uint64_t x) {
#if defined(__POPCNT__)
    return static_cast<int32_t>(_mm_popcnt_u64(x));
#else
    return __builtin_popcountll(x);
#endif
}

#if defined(__AVX2__)
// Vectorized 256-bit popcount using vpshufb nibble lookup (4x uint64_t = 256 bits)
static inline __m256i popcnt256_lookup(__m256i v, __m256i lookup, __m256i low_mask) {
    __m256i lo = _mm256_and_si256(v, low_mask);
    __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), low_mask);
    __m256i pop_lo = _mm256_shuffle_epi8(lookup, lo);
    __m256i pop_hi = _mm256_shuffle_epi8(lookup, hi);
    return _mm256_sad_epu8(_mm256_add_epi8(pop_lo, pop_hi), _mm256_setzero_si256());
}

// Carry-Save Adder (CSA) for Harley-Seal AVX2 popcount
static inline void csa256(__m256i& h, __m256i& l, __m256i a, __m256i b, __m256i c) {
    __m256i u = _mm256_xor_si256(a, b);
    h = _mm256_or_si256(_mm256_and_si256(a, b), _mm256_and_si256(u, c));
    l = _mm256_xor_si256(u, c);
}

static inline int32_t hsum_epi64(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i sum = _mm_add_epi64(lo, hi);
    int64_t s0 = _mm_cvtsi128_si64(sum);
    int64_t s1 = _mm_extract_epi64(sum, 1);
    return static_cast<int32_t>(s0 + s1);
}

// Compute XOR-popcount of two uint64_t arrays of length K_words using AVX2 Harley-Seal CSA
// Processes 32 uint64_t (2048 bits) per Harley-Seal iteration -> ~3-4x faster than scalar popcnt!
static inline int32_t xnor_popcnt_vec_avx2(
    const uint64_t* __restrict__ a,
    const uint64_t* __restrict__ b,
    int64_t K_words) {
    int64_t k = 0;
    const __m256i lookup = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4);
    const __m256i low_mask = _mm256_set1_epi8(0x0F);

    __m256i total = _mm256_setzero_si256();

    // Harley-Seal 16-vector (64 uint64_t = 4096 bits) loop when K_words >= 32
    if (K_words >= 32) {
        __m256i ones = _mm256_setzero_si256();
        __m256i twos = _mm256_setzero_si256();
        __m256i fours = _mm256_setzero_si256();
        __m256i eights = _mm256_setzero_si256();

        for (; k + 32 <= K_words; k += 32) {
            auto load_xor = [&](int64_t offset) -> __m256i {
                return _mm256_xor_si256(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + offset)),
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + offset)));
            };
            __m256i twosA, twosB, foursA, foursB;
            csa256(twosA, ones, ones, load_xor(k + 0),  load_xor(k + 4));
            csa256(twosB, ones, ones, load_xor(k + 8),  load_xor(k + 12));
            csa256(foursA, twos, twos, twosA, twosB);
            csa256(twosA, ones, ones, load_xor(k + 16), load_xor(k + 20));
            csa256(twosB, ones, ones, load_xor(k + 24), load_xor(k + 28));
            csa256(foursB, twos, twos, twosA, twosB);
            csa256(eights, fours, fours, foursA, foursB);
            total = _mm256_add_epi64(total, popcnt256_lookup(eights, lookup, low_mask));
        }

        total = _mm256_slli_epi64(total, 3);
        total = _mm256_add_epi64(total, _mm256_slli_epi64(popcnt256_lookup(fours, lookup, low_mask), 2));
        total = _mm256_add_epi64(total, _mm256_slli_epi64(popcnt256_lookup(twos, lookup, low_mask), 1));
        total = _mm256_add_epi64(total, popcnt256_lookup(ones, lookup, low_mask));
    }

    // 4-word (256-bit) AVX2 vpshufb tail
    for (; k + 4 <= K_words; k += 4) {
        __m256i x = _mm256_xor_si256(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + k)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + k)));
        total = _mm256_add_epi64(total, popcnt256_lookup(x, lookup, low_mask));
    }

    int32_t acc = hsum_epi64(total);
    for (; k < K_words; ++k) {
        acc += popcnt64(a[k] ^ b[k]);
    }
    return acc;
}

// 4x4 register-blocked AVX2 vpshufb microkernel!
// Computes 16 output elements C[m..m+3, n..n+3] simultaneously, reusing every
// loaded A and B vector 4x in registers (4x reduction in memory traffic!).
static inline void microkernel_4x4_avx2(
    const uint64_t* __restrict__ A,
    const uint64_t* __restrict__ B,
    float* __restrict__ C,
    const float* __restrict__ alpha,
    const float* __restrict__ bias,
    int64_t m, int64_t n, int64_t N, int64_t K, int64_t K_words) {

    const uint64_t* a0 = A + (m + 0) * K_words;
    const uint64_t* a1 = A + (m + 1) * K_words;
    const uint64_t* a2 = A + (m + 2) * K_words;
    const uint64_t* a3 = A + (m + 3) * K_words;

    const uint64_t* b0 = B + (n + 0) * K_words;
    const uint64_t* b1 = B + (n + 1) * K_words;
    const uint64_t* b2 = B + (n + 2) * K_words;
    const uint64_t* b3 = B + (n + 3) * K_words;

    int32_t acc[4][4] = {{0}};

    if (K_words >= 4) {
        const __m256i lookup = _mm256_setr_epi8(
            0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
            0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4);
        const __m256i low_mask = _mm256_set1_epi8(0x0F);
        const __m256i zero = _mm256_setzero_si256();

        // Accumulate 8-bit popcounts up to 30 iterations (max 30*8=240 < 255) before psadbw!
        // That cuts psadbw instructions by 30x!
        __m256i vtot[4][4];
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j)
                vtot[i][j] = zero;

        int64_t k = 0;
        while (k + 4 <= K_words) {
            int64_t chunk_end = std::min(k + 120, K_words & ~int64_t(3)); // up to 30 iters * 4 words
            __m256i vacc8[4][4];
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j)
                    vacc8[i][j] = zero;

            for (; k < chunk_end; k += 4) {
                __m256i va0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a0 + k));
                __m256i va1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a1 + k));
                __m256i va2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a2 + k));
                __m256i va3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a3 + k));

                const uint64_t* bs[4] = {b0 + k, b1 + k, b2 + k, b3 + k};
                for (int j = 0; j < 4; ++j) {
                    __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bs[j]));
                    auto accum = [&](__m256i va, __m256i& dst) {
                        __m256i x = _mm256_xor_si256(va, vb);
                        __m256i lo = _mm256_and_si256(x, low_mask);
                        __m256i hi = _mm256_and_si256(_mm256_srli_epi16(x, 4), low_mask);
                        __m256i p = _mm256_add_epi8(
                            _mm256_shuffle_epi8(lookup, lo),
                            _mm256_shuffle_epi8(lookup, hi));
                        dst = _mm256_add_epi8(dst, p);
                    };
                    accum(va0, vacc8[0][j]);
                    accum(va1, vacc8[1][j]);
                    accum(va2, vacc8[2][j]);
                    accum(va3, vacc8[3][j]);
                }
            }
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j)
                    vtot[i][j] = _mm256_add_epi64(vtot[i][j], _mm256_sad_epu8(vacc8[i][j], zero));
        }

        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j)
                acc[i][j] = hsum_epi64(vtot[i][j]);

        // Scalar tail for remaining < 4 words
        for (; k < K_words; ++k) {
            uint64_t wa0 = a0[k], wa1 = a1[k], wa2 = a2[k], wa3 = a3[k];
            uint64_t wb0 = b0[k], wb1 = b1[k], wb2 = b2[k], wb3 = b3[k];
            acc[0][0] += popcnt64(wa0 ^ wb0); acc[0][1] += popcnt64(wa0 ^ wb1);
            acc[0][2] += popcnt64(wa0 ^ wb2); acc[0][3] += popcnt64(wa0 ^ wb3);
            acc[1][0] += popcnt64(wa1 ^ wb0); acc[1][1] += popcnt64(wa1 ^ wb1);
            acc[1][2] += popcnt64(wa1 ^ wb2); acc[1][3] += popcnt64(wa1 ^ wb3);
            acc[2][0] += popcnt64(wa2 ^ wb0); acc[2][1] += popcnt64(wa2 ^ wb1);
            acc[2][2] += popcnt64(wa2 ^ wb2); acc[2][3] += popcnt64(wa2 ^ wb3);
            acc[3][0] += popcnt64(wa3 ^ wb0); acc[3][1] += popcnt64(wa3 ^ wb1);
            acc[3][2] += popcnt64(wa3 ^ wb2); acc[3][3] += popcnt64(wa3 ^ wb3);
        }
    } else {
        // Small K (< 256): hardware 64-bit POPCNT 4x4 unrolled
        for (int64_t k = 0; k < K_words; ++k) {
            uint64_t wa0 = a0[k], wa1 = a1[k], wa2 = a2[k], wa3 = a3[k];
            uint64_t wb0 = b0[k], wb1 = b1[k], wb2 = b2[k], wb3 = b3[k];
            acc[0][0] += popcnt64(wa0 ^ wb0); acc[0][1] += popcnt64(wa0 ^ wb1);
            acc[0][2] += popcnt64(wa0 ^ wb2); acc[0][3] += popcnt64(wa0 ^ wb3);
            acc[1][0] += popcnt64(wa1 ^ wb0); acc[1][1] += popcnt64(wa1 ^ wb1);
            acc[1][2] += popcnt64(wa1 ^ wb2); acc[1][3] += popcnt64(wa1 ^ wb3);
            acc[2][0] += popcnt64(wa2 ^ wb0); acc[2][1] += popcnt64(wa2 ^ wb1);
            acc[2][2] += popcnt64(wa2 ^ wb2); acc[2][3] += popcnt64(wa2 ^ wb3);
            acc[3][0] += popcnt64(wa3 ^ wb0); acc[3][1] += popcnt64(wa3 ^ wb1);
            acc[3][2] += popcnt64(wa3 ^ wb2); acc[3][3] += popcnt64(wa3 ^ wb3);
        }
    }

    const float Kf = static_cast<float>(K);
    const float al0 = alpha ? alpha[n + 0] : 1.0f;
    const float al1 = alpha ? alpha[n + 1] : 1.0f;
    const float al2 = alpha ? alpha[n + 2] : 1.0f;
    const float al3 = alpha ? alpha[n + 3] : 1.0f;
    const float bi0 = bias ? bias[n + 0] : 0.0f;
    const float bi1 = bias ? bias[n + 1] : 0.0f;
    const float bi2 = bias ? bias[n + 2] : 0.0f;
    const float bi3 = bias ? bias[n + 3] : 0.0f;

    for (int i = 0; i < 4; ++i) {
        float* c_row = C + (m + i) * N + n;
        c_row[0] = (Kf - 2.0f * static_cast<float>(acc[i][0])) * al0 + bi0;
        c_row[1] = (Kf - 2.0f * static_cast<float>(acc[i][1])) * al1 + bi1;
        c_row[2] = (Kf - 2.0f * static_cast<float>(acc[i][2])) * al2 + bi2;
        c_row[3] = (Kf - 2.0f * static_cast<float>(acc[i][3])) * al3 + bi3;
    }
}
#endif

} // anonymous namespace

void bgemm_cpu(
    const uint64_t* A_packed,
    const uint64_t* B_packed,
    float* C,
    const float* alpha,
    const float* bias,
    int64_t M,
    int64_t N,
    int64_t K) {
    const int64_t K_words = num_words_u64(K);
    const float Kf = static_cast<float>(K);

    // Tile sizes chosen to keep A_tile and B_tile hot in L1/L2 cache
    constexpr int64_t BM = 64;
    constexpr int64_t BN = 64;

    const int64_t num_m_tiles = (M + BM - 1) / BM;
    const int64_t num_n_tiles = (N + BN - 1) / BN;
    const int64_t total_tiles = num_m_tiles * num_n_tiles;
    const bool use_omp = (M * N * K_words >= 8192) && (total_tiles >= 2 || M >= 8);

    if (total_tiles >= 4) {
        #pragma omp parallel for schedule(static) if(use_omp)
        for (int64_t tile = 0; tile < total_tiles; ++tile) {
            const int64_t m0 = (tile / num_n_tiles) * BM;
            const int64_t n0 = (tile % num_n_tiles) * BN;
            const int64_t m_end = std::min(m0 + BM, M);
            const int64_t n_end = std::min(n0 + BN, N);

            int64_t m = m0;
#if defined(__AVX2__)
            for (; m + 4 <= m_end; m += 4) {
                int64_t n = n0;
                for (; n + 4 <= n_end; n += 4) {
                    microkernel_4x4_avx2(A_packed, B_packed, C, alpha, bias, m, n, N, K, K_words);
                }
                for (; n < n_end; ++n) {
                    const float al = alpha ? alpha[n] : 1.0f;
                    const float bi = bias ? bias[n] : 0.0f;
                    for (int64_t ii = 0; ii < 4; ++ii) {
                        int32_t p = xnor_popcnt_vec_avx2(
                            A_packed + (m + ii) * K_words, B_packed + n * K_words, K_words);
                        C[(m + ii) * N + n] = (Kf - 2.0f * static_cast<float>(p)) * al + bi;
                    }
                }
            }
#endif
            for (; m < m_end; ++m) {
                const uint64_t* a_row = A_packed + m * K_words;
                float* c_row = C + m * N;
                for (int64_t n = n0; n < n_end; ++n) {
#if defined(__AVX2__)
                    int32_t p = xnor_popcnt_vec_avx2(a_row, B_packed + n * K_words, K_words);
#else
                    int32_t p = 0;
                    const uint64_t* b_row = B_packed + n * K_words;
                    for (int64_t k = 0; k < K_words; ++k) p += popcnt64(a_row[k] ^ b_row[k]);
#endif
                    const float al = alpha ? alpha[n] : 1.0f;
                    const float bi = bias ? bias[n] : 0.0f;
                    c_row[n] = (Kf - 2.0f * static_cast<float>(p)) * al + bi;
                }
            }
        }
    } else {
        // Fine-grained parallelism over M (or N when M is small, e.g. batch size 1 inference!)
        if (M >= 4) {
            #pragma omp parallel for schedule(static) if(use_omp)
            for (int64_t m_blk = 0; m_blk < M; m_blk += 4) {
                if (m_blk + 4 <= M) {
                    int64_t n = 0;
#if defined(__AVX2__)
                    for (; n + 4 <= N; n += 4) {
                        microkernel_4x4_avx2(A_packed, B_packed, C, alpha, bias, m_blk, n, N, K, K_words);
                    }
#endif
                    for (; n < N; ++n) {
                        const float al = alpha ? alpha[n] : 1.0f;
                        const float bi = bias ? bias[n] : 0.0f;
                        for (int64_t ii = 0; ii < 4; ++ii) {
#if defined(__AVX2__)
                            int32_t p = xnor_popcnt_vec_avx2(
                                A_packed + (m_blk + ii) * K_words, B_packed + n * K_words, K_words);
#else
                            int32_t p = 0;
                            for (int64_t k = 0; k < K_words; ++k)
                                p += popcnt64(A_packed[(m_blk + ii) * K_words + k] ^ B_packed[n * K_words + k]);
#endif
                            C[(m_blk + ii) * N + n] = (Kf - 2.0f * static_cast<float>(p)) * al + bi;
                        }
                    }
                } else {
                    for (int64_t m = m_blk; m < M; ++m) {
                        const uint64_t* a_row = A_packed + m * K_words;
                        float* c_row = C + m * N;
                        for (int64_t n = 0; n < N; ++n) {
#if defined(__AVX2__)
                            int32_t p = xnor_popcnt_vec_avx2(a_row, B_packed + n * K_words, K_words);
#else
                            int32_t p = 0;
                            for (int64_t k = 0; k < K_words; ++k) p += popcnt64(a_row[k] ^ B_packed[n * K_words + k]);
#endif
                            const float al = alpha ? alpha[n] : 1.0f;
                            const float bi = bias ? bias[n] : 0.0f;
                            c_row[n] = (Kf - 2.0f * static_cast<float>(p)) * al + bi;
                        }
                    }
                }
            }
        } else {
            // Small M (e.g., M=1 single-sample inference): parallelize across N!
            const bool use_omp_n = (M * N * K_words >= 4096) && (N >= 16);
            #pragma omp parallel for schedule(static) if(use_omp_n)
            for (int64_t n = 0; n < N; ++n) {
                const uint64_t* b_row = B_packed + n * K_words;
                const float al = alpha ? alpha[n] : 1.0f;
                const float bi = bias ? bias[n] : 0.0f;
                for (int64_t m = 0; m < M; ++m) {
#if defined(__AVX2__)
                    int32_t p = xnor_popcnt_vec_avx2(A_packed + m * K_words, b_row, K_words);
#else
                    int32_t p = 0;
                    const uint64_t* a_row = A_packed + m * K_words;
                    for (int64_t k = 0; k < K_words; ++k) p += popcnt64(a_row[k] ^ b_row[k]);
#endif
                    C[m * N + n] = (Kf - 2.0f * static_cast<float>(p)) * al + bi;
                }
            }
        }
    }
}

} // namespace kernels
} // namespace bitorch
