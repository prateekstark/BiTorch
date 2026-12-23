#include "bitorch/kernels.h"
#include "panel_avx2.h"

#include <algorithm>
#include <cstdint>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace bitorch {
namespace kernels {

namespace {

#if defined(__AVX2__)

// Three activations and three weight bits are handled by one table lookup: a group's table holds
// the 8 signed sums +-a0 +-a1 +-a2, and `vpermps` picks one per output row using the low 3 bits of
// each 32-bit lane. A 32-bit weight word therefore takes 11 lookups (10 x 3 bits + 1 x 2 bits),
// each covering 8 output rows.
constexpr int kGroups = 11;
constexpr int64_t kPanel = 8;                     // output rows per word-interleaved panel
constexpr int64_t kBlock = 32;                    // output rows handled together (4 panels)
constexpr int64_t kWordFloats = kGroups * 8;      // table floats per 32 activations
constexpr int64_t kChunkWords = 16;               // 512 activations: 5.5 KB of tables per row

void build_tables(const float* a, int64_t words, float* out) {
    const float n = -0.0f;
    const __m256 s0 = _mm256_setr_ps(n, 0, n, 0, n, 0, n, 0);
    const __m256 s1 = _mm256_setr_ps(n, n, 0, 0, n, n, 0, 0);
    const __m256 s2 = _mm256_setr_ps(n, n, n, n, 0, 0, 0, 0);
    for (int64_t w = 0; w < words; ++w, a += 32) {
        for (int g = 0; g < kGroups; ++g, out += 8) {
            const float* x = a + 3 * g;
            __m256 t = _mm256_add_ps(_mm256_xor_ps(_mm256_broadcast_ss(x), s0),
                                     _mm256_xor_ps(_mm256_broadcast_ss(x + 1), s1));
            if (g < kGroups - 1) t = _mm256_add_ps(t, _mm256_xor_ps(_mm256_broadcast_ss(x + 2), s2));
            _mm256_store_ps(out, t);
        }
    }
}

/// acc[r * stride + 0..8P-1] += dot products of R activation rows with P weight panels.
/// Panel p is at weights + p * panel_stride. R * P >= 4 keeps the adders' latency hidden.
template <int R, int P>
void lut_kernel(
    const uint32_t* weights, int64_t panel_stride, const float* tables, int64_t table_stride,
    int64_t words, float* acc, int64_t acc_stride) {
    __m256 sum[R][P];
#pragma GCC unroll 4
    for (int r = 0; r < R; ++r) {
#pragma GCC unroll 4
        for (int p = 0; p < P; ++p) sum[r][p] = _mm256_loadu_ps(acc + r * acc_stride + p * kPanel);
    }
    for (int64_t w = 0; w < words; ++w) {
        __m256i bits[P];
#pragma GCC unroll 4
        for (int p = 0; p < P; ++p) {
            bits[p] = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(weights + p * panel_stride + w * kPanel));
        }
        const float* t = tables + w * kWordFloats;
#pragma GCC unroll 11
        for (int g = 0; g < kGroups; ++g, t += 8) {
#pragma GCC unroll 4
            for (int p = 0; p < P; ++p) {
#pragma GCC unroll 4
                for (int r = 0; r < R; ++r) {
                    sum[r][p] = _mm256_add_ps(
                        sum[r][p], _mm256_permutevar8x32_ps(_mm256_load_ps(t + r * table_stride), bits[p]));
                }
                bits[p] = _mm256_srli_epi32(bits[p], 3);
            }
        }
    }
#pragma GCC unroll 4
    for (int r = 0; r < R; ++r) {
#pragma GCC unroll 4
        for (int p = 0; p < P; ++p) _mm256_storeu_ps(acc + r * acc_stride + p * kPanel, sum[r][p]);
    }
}

/// One chunk of 32 weight rows (4 panels) against `rows` activation rows.
void lut_rows(
    const uint32_t* weights, int64_t panel_stride, const float* tables, int64_t table_stride,
    int64_t rows, int64_t words, float* acc, int64_t acc_stride) {
    int64_t r = 0;
    for (; r + 4 <= rows; r += 4) {
        for (int p = 0; p < 4; p += 2) {
            lut_kernel<4, 2>(weights + p * panel_stride, panel_stride, tables + r * table_stride, table_stride,
                             words, acc + r * acc_stride + p * kPanel, acc_stride);
        }
    }
    for (; r < rows; ++r) {
        lut_kernel<1, 4>(weights, panel_stride, tables + r * table_stride, table_stride,
                         words, acc + r * acc_stride, acc_stride);
    }
}

void gemm_lut(
    const float* A, const uint8_t* B, float* C, const float* alpha, const float* bias,
    int64_t M, int64_t N, int64_t K) {
    const int64_t row_bytes = num_words_u64(K) * 8;
    const int64_t words = num_words_u32(K);
    const int64_t blocks = (N + kBlock - 1) / kBlock;
    const int64_t table_stride = words * kWordFloats;

    const auto prepare_row = [&](int64_t m, float* tables) {
        const int64_t full = K / 32;
        const float* a = A + m * K;
        build_tables(a, full, tables);
        if (full < words) {
            float tail[32] = {};
            std::copy(a + full * 32, a + K, tail);
            build_tables(tail, 1, tables + full * kWordFloats);
        }
    };
    const auto interleave = [&](int64_t blk, int64_t w0, int64_t count, uint32_t* out, int64_t panel_stride) {
        for (int64_t p = 0; p < 4; ++p) {
            const int64_t n0 = std::min(N, blk * kBlock + p * kPanel);
            panel::interleave_words(
                B + n0 * row_bytes + w0 * 4, row_bytes, std::min(kPanel, N - n0), count, out + p * panel_stride);
        }
    };
    const auto finish = [&](int64_t m, int64_t blk, const float* acc) {
        const int64_t n = blk * kBlock;
        panel::store_scaled(acc, 0.0f, 1.0f, 1.0f, alpha ? alpha + n : nullptr, bias ? bias + n : nullptr,
                            C + m * N + n, std::min(kBlock, N - n));
    };

#ifdef _OPENMP
    const int64_t threads = omp_in_parallel() ? 1 : omp_get_max_threads();
#else
    const int64_t threads = 1;
#endif
    const bool use_omp = M * N * K >= 131072;

    if (M >= 4 * threads) {
        // Keep the tables of four rows in cache and stream the re-laid out weights past them.
        const int64_t panel_stride = words * kPanel;
        uint32_t* weights = scratch<uint32_t, struct W1A32Weights>(blocks * 4 * panel_stride);
        #pragma omp parallel if(use_omp)
        {
            #pragma omp for schedule(static)
            for (int64_t b = 0; b < blocks; ++b) {
                interleave(b, 0, words, weights + b * 4 * panel_stride, panel_stride);
            }
            #pragma omp for schedule(dynamic)
            for (int64_t m0 = 0; m0 < M; m0 += 4) {
                const int64_t rows = std::min<int64_t>(4, M - m0);
                const int64_t acc_stride = blocks * kBlock;
                float* tables = align32(scratch<float, struct W1A32Tables>(4 * table_stride + 8));
                float* acc = scratch<float, struct W1A32Acc>(4 * acc_stride);
                std::fill_n(acc, rows * acc_stride, 0.0f);
                for (int64_t r = 0; r < rows; ++r) prepare_row(m0 + r, tables + r * table_stride);
                for (int64_t w0 = 0; w0 < words; w0 += kChunkWords) {
                    for (int64_t b = 0; b < blocks; ++b) {
                        lut_rows(weights + b * 4 * panel_stride + w0 * kPanel, panel_stride,
                                 tables + w0 * kWordFloats, table_stride, rows,
                                 std::min(kChunkWords, words - w0), acc + b * kBlock, acc_stride);
                    }
                }
                for (int64_t r = 0; r < rows; ++r) {
                    for (int64_t b = 0; b < blocks; ++b) finish(m0 + r, b, acc + r * acc_stride + b * kBlock);
                }
            }
        }
        return;
    }

    // Few rows (e.g. token-by-token decoding): share their tables, split the weights between
    // threads, and re-lay out each weight chunk in L1 right before its only use.
    float* tables = align32(scratch<float, struct W1A32SharedTables>(M * table_stride + 8));
    #pragma omp parallel if(use_omp)
    {
        #pragma omp for schedule(static)
        for (int64_t m = 0; m < M; ++m) prepare_row(m, tables + m * table_stride);
        #pragma omp for schedule(static)
        for (int64_t b = 0; b < blocks; ++b) {
            constexpr int64_t kStride = kChunkWords * kPanel;
            alignas(32) uint32_t weights[4 * kStride];
            float* acc = scratch<float, struct W1A32Acc>(M * kBlock);
            std::fill_n(acc, M * kBlock, 0.0f);
            for (int64_t w0 = 0; w0 < words; w0 += kChunkWords) {
                const int64_t count = std::min(kChunkWords, words - w0);
                interleave(b, w0, count, weights, kStride);
                lut_rows(weights, kStride, tables + w0 * kWordFloats, table_stride, M, count, acc, kBlock);
            }
            for (int64_t m = 0; m < M; ++m) finish(m, b, acc + m * kBlock);
        }
    }
}

#endif // __AVX2__

/// Reference kernel for builds without AVX2.
[[maybe_unused]] void gemm_scalar(
    const float* A, const uint64_t* B, float* C, const float* alpha, const float* bias,
    int64_t M, int64_t N, int64_t K) {
    const int64_t words = num_words_u64(K);
    #pragma omp parallel for schedule(static) if(M * N * K >= 65536)
    for (int64_t m = 0; m < M; ++m) {
        const float* a = A + m * K;
        for (int64_t n = 0; n < N; ++n) {
            const uint64_t* b = B + n * words;
            float acc = 0.0f;
            for (int64_t k = 0; k < K; ++k) acc += ((b[k >> 6] >> (k & 63)) & 1) ? a[k] : -a[k];
            C[m * N + n] = acc * (alpha ? alpha[n] : 1.0f) + (bias ? bias[n] : 0.0f);
        }
    }
}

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
#if defined(__AVX2__)
    gemm_lut(A, reinterpret_cast<const uint8_t*>(B_packed), C, alpha, bias, M, N, K);
#else
    gemm_scalar(A, B_packed, C, alpha, bias, M, N, K);
#endif
}

} // namespace kernels
} // namespace bitorch
