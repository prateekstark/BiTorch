#include "bitorch/kernels.h"
#include "panel_avx2.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace bitorch {
namespace kernels {

namespace {

#if defined(__AVX2__)

// Four INT8 activations and four weight bits are handled by one table lookup. For a group with
// activations q0..q3 the entry for weight nibble i is
//     T[i] = sum_j max(q_j * s_j(i), 0)        with s_j(i) = +1 / -1 for bit j of i set / clear,
// so 0 <= T[i] <= 508 and sum_j q_j * s_j(i) = 2 * T[i] - sum_j |q_j|. The 9-bit entries are split
// into a 5-bit low and a 4-bit high table so both can be accumulated in bytes. Results are exact.
constexpr int kLowBits = 5;
constexpr int64_t kTableBytes = 32;    // 16 low + 16 high entries per group
constexpr int64_t kChunkCols = 64;     // 512 activations: 4 KB of tables per row
constexpr int kFlushCols = 4;          // 8 lookups * 31 = 248 fits in a byte

/// Build the tables for `groups` groups of 4 activations; returns sum |q|.
int32_t build_tables(const int8_t* q, int64_t groups, uint8_t* out) {
    // Byte j of dword i selects +q_j (bit j of i set) or -q_j.
    alignas(32) static const auto kSigns = [] {
        struct { int8_t v[64]; } s{};
        for (int i = 0; i < 16; ++i) {
            for (int j = 0; j < 4; ++j) s.v[i * 4 + j] = ((i >> j) & 1) ? 1 : -1;
        }
        return s;
    }();
    const __m256i sign_a = _mm256_load_si256(reinterpret_cast<const __m256i*>(kSigns.v));
    const __m256i sign_b = _mm256_load_si256(reinterpret_cast<const __m256i*>(kSigns.v + 32));
    const __m256i ones8 = _mm256_set1_epi8(1);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i zero = _mm256_setzero_si256();
    const __m256i low = _mm256_set1_epi16((1 << kLowBits) - 1);
    __m256i abs_total = zero;
    for (int64_t g = 0; g < groups; ++g) {
        int32_t group;
        std::memcpy(&group, q + 4 * g, 4);
        const __m256i v = _mm256_set1_epi32(group);
        abs_total = _mm256_add_epi64(abs_total, _mm256_sad_epu8(_mm256_abs_epi8(v), zero));
        const auto half = [&](__m256i signs) {
            const __m256i pos = _mm256_max_epi8(_mm256_sign_epi8(v, signs), zero);
            return _mm256_madd_epi16(_mm256_maddubs_epi16(pos, ones8), ones16);
        };
        // packs interleaves 128-bit lanes: [0-3, 8-11 | 4-7, 12-15] -> restore order.
        const __m256i t = _mm256_permute4x64_epi64(
            _mm256_packs_epi32(half(sign_a), half(sign_b)), _MM_SHUFFLE(3, 1, 2, 0));
        const __m256i packed = _mm256_packus_epi16(
            _mm256_and_si256(t, low), _mm256_srli_epi16(t, kLowBits));
        _mm256_store_si256(reinterpret_cast<__m256i*>(out + g * kTableBytes),
                           _mm256_permute4x64_epi64(packed, _MM_SHUFFLE(3, 1, 2, 0)));
    }
    // Every group was counted twice per 128-bit lane pair of dwords, i.e. 8 times in total.
    alignas(32) int64_t lanes[4];
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), abs_total);
    return static_cast<int32_t>((lanes[0] + lanes[1] + lanes[2] + lanes[3]) / 8);
}

/// acc[r][0..31] += sum_g T_r[g][weight nibble g] for R activation rows and one weight panel.
template <int R>
void lut_kernel(const uint8_t* panel, const uint8_t* const* tables, int64_t cols, int32_t* const* acc) {
    const __m256i low4 = _mm256_set1_epi8(0x0F);
    const __m256i low16 = _mm256_set1_epi16(0x00FF);
    __m256i even[R][2], odd[R][2];
    for (int r = 0; r < R; ++r) {
        even[r][0] = even[r][1] = odd[r][0] = odd[r][1] = _mm256_setzero_si256();
    }
    for (int64_t c = 0; c < cols;) {
        const int64_t end = std::min<int64_t>(c + kFlushCols, cols);
        __m256i sum[R][2];
        for (int r = 0; r < R; ++r) sum[r][0] = sum[r][1] = _mm256_setzero_si256();
        for (; c < end; ++c) {
            const __m256i w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(panel + c * panel::kRows));
            const __m256i lo = _mm256_and_si256(w, low4);
            const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(w, 4), low4);
#pragma GCC unroll 4
            for (int r = 0; r < R; ++r) {
                const uint8_t* t = tables[r] + c * 2 * kTableBytes;
                const auto lookup = [&](int64_t off, __m256i index) {
                    return _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(
                        _mm_load_si128(reinterpret_cast<const __m128i*>(t + off))), index);
                };
                sum[r][0] = _mm256_add_epi8(_mm256_add_epi8(sum[r][0], lookup(0, lo)), lookup(32, hi));
                sum[r][1] = _mm256_add_epi8(_mm256_add_epi8(sum[r][1], lookup(16, lo)), lookup(48, hi));
            }
        }
#pragma GCC unroll 4
        for (int r = 0; r < R; ++r) {
            for (int h = 0; h < 2; ++h) {
                even[r][h] = _mm256_add_epi16(even[r][h], _mm256_and_si256(sum[r][h], low16));
                odd[r][h] = _mm256_add_epi16(odd[r][h], _mm256_srli_epi16(sum[r][h], 8));
            }
        }
    }
    // kChunkCols * 2 lookups * 508 < 2^16, so low + (high << 5) still fits in 16 bits.
    static_assert(kChunkCols * 2 * 508 < 65536);
    for (int r = 0; r < R; ++r) {
        panel::add_even_odd(
            _mm256_add_epi16(even[r][0], _mm256_slli_epi16(even[r][1], kLowBits)),
            _mm256_add_epi16(odd[r][0], _mm256_slli_epi16(odd[r][1], kLowBits)), acc[r]);
    }
}

/// One chunk of a weight panel against `rows` activation rows; acc rows are `stride` apart.
void lut_rows(
    const uint8_t* panel, const uint8_t* tables, int64_t table_stride,
    int64_t rows, int64_t cols, int32_t* acc, int64_t acc_stride) {
    int64_t r = 0;
    for (; r + 4 <= rows; r += 4) {
        const uint8_t* t[4];
        int32_t* a[4];
        for (int i = 0; i < 4; ++i) {
            t[i] = tables + (r + i) * table_stride;
            a[i] = acc + (r + i) * acc_stride;
        }
        lut_kernel<4>(panel, t, cols, a);
    }
    for (; r < rows; ++r) {
        const uint8_t* t = tables + r * table_stride;
        int32_t* a = acc + r * acc_stride;
        lut_kernel<1>(panel, &t, cols, &a);
    }
}

void gemm_lut(
    const float* A, const uint8_t* B, float* C, const float* alpha, const float* bias,
    int64_t M, int64_t N, int64_t K) {
    const int64_t row_bytes = num_words_u64(K) * 8;
    const int64_t panels = (N + panel::kRows - 1) / panel::kRows;
    const int64_t table_stride = row_bytes * 2 * kTableBytes;

    struct Row {
        float scale;
        int32_t abs_sum;
    };
    const auto prepare_row = [&](int64_t m, uint8_t* tables) {
        // Pad to whole words with q = 0: padding weight bits then contribute nothing.
        int8_t* q = scratch<int8_t, struct W1A8Quantized>(row_bytes * 8);
        const float scale = quantize_row(A + m * K, q, K);
        std::fill(q + K, q + row_bytes * 8, int8_t(0));
        return Row{scale, build_tables(q, row_bytes * 2, tables)};
    };
    const auto interleave = [&](int64_t p, int64_t c0, int64_t cols, uint8_t* out) {
        const int64_t n0 = p * panel::kRows;
        panel::interleave_bytes(B + n0 * row_bytes, row_bytes, std::min(panel::kRows, N - n0), c0, cols, out);
    };
    const auto finish = [&](int64_t m, int64_t p, Row row, const int32_t* acc) {
        const int64_t n = p * panel::kRows;
        panel::store_scaled(
            acc, -static_cast<float>(row.abs_sum), 2.0f, row.scale,
            alpha ? alpha + n : nullptr, bias ? bias + n : nullptr,
            C + m * N + n, std::min(panel::kRows, N - n));
    };

#ifdef _OPENMP
    const int64_t threads = omp_in_parallel() ? 1 : omp_get_max_threads();
#else
    const int64_t threads = 1;
#endif
    const bool use_omp = M * N * K >= 262144;

    if (M >= 4 * threads) {
        // Tables are 64x larger than the weights they cover, so keep those of four rows in cache
        // and stream the (once re-laid out) weights past them.
        uint8_t* weights = scratch<uint8_t, struct W1A8Weights>(panels * row_bytes * panel::kRows);
        #pragma omp parallel if(use_omp)
        {
            #pragma omp for schedule(static)
            for (int64_t p = 0; p < panels; ++p) {
                interleave(p, 0, row_bytes, weights + p * row_bytes * panel::kRows);
            }
            #pragma omp for schedule(dynamic)
            for (int64_t m0 = 0; m0 < M; m0 += 4) {
                const int64_t rows = std::min<int64_t>(4, M - m0);
                const int64_t acc_stride = panels * panel::kRows;
                uint8_t* tables = align32(scratch<uint8_t, struct W1A8Tables>(4 * table_stride + 32));
                int32_t* acc = scratch<int32_t, struct W1A8Acc>(4 * acc_stride);
                std::fill_n(acc, rows * acc_stride, 0);
                Row info[4];
                for (int64_t r = 0; r < rows; ++r) info[r] = prepare_row(m0 + r, tables + r * table_stride);
                for (int64_t c0 = 0; c0 < row_bytes; c0 += kChunkCols) {
                    for (int64_t p = 0; p < panels; ++p) {
                        lut_rows(weights + (p * row_bytes + c0) * panel::kRows,
                                 tables + c0 * 2 * kTableBytes, table_stride, rows,
                                 std::min(kChunkCols, row_bytes - c0), acc + p * panel::kRows, acc_stride);
                    }
                }
                for (int64_t r = 0; r < rows; ++r) {
                    for (int64_t p = 0; p < panels; ++p) {
                        finish(m0 + r, p, info[r], acc + r * acc_stride + p * panel::kRows);
                    }
                }
            }
        }
        return;
    }

    // Few rows (e.g. token-by-token decoding): share their tables, split the weights between
    // threads, and re-lay out each weight chunk in L1 right before its only use.
    uint8_t* tables = align32(scratch<uint8_t, struct W1A8SharedTables>(M * table_stride + 32));
    std::vector<Row> info(static_cast<size_t>(M));
    #pragma omp parallel if(use_omp)
    {
        #pragma omp for schedule(static)
        for (int64_t m = 0; m < M; ++m) info[m] = prepare_row(m, tables + m * table_stride);
        #pragma omp for schedule(static)
        for (int64_t p = 0; p < panels; ++p) {
            alignas(32) uint8_t weights[kChunkCols * panel::kRows];
            int32_t* acc = scratch<int32_t, struct W1A8Acc>(M * panel::kRows);
            std::fill_n(acc, M * panel::kRows, 0);
            for (int64_t c0 = 0; c0 < row_bytes; c0 += kChunkCols) {
                const int64_t cols = std::min(kChunkCols, row_bytes - c0);
                interleave(p, c0, cols, weights);
                lut_rows(weights, tables + c0 * 2 * kTableBytes, table_stride, M, cols, acc, panel::kRows);
            }
            for (int64_t m = 0; m < M; ++m) finish(m, p, info[m], acc + m * panel::kRows);
        }
    }
}

#endif // __AVX2__

#if defined(__ARM_NEON) || defined(__aarch64__)
// ARM64 NEON vqtbl1q_u8 LUT kernel: exact hardware twin of AVX2 vpshufb!
// Processes 16 output rows simultaneously in 128-bit NEON registers.
namespace neon_lut {

constexpr int64_t kRows = 16;
constexpr int kLowBits = 5;
constexpr int64_t kTableBytes = 32; // 16 low + 16 high entries per 4-activation group
constexpr int64_t kChunkCols = 64;

inline int32_t build_tables_neon(const int8_t* q, int64_t groups, uint8_t* out) {
    int32_t abs_total = 0;
    for (int64_t g = 0; g < groups; ++g) {
        const int32_t q0 = q[4 * g + 0], q1 = q[4 * g + 1], q2 = q[4 * g + 2], q3 = q[4 * g + 3];
        abs_total += std::abs(q0) + std::abs(q1) + std::abs(q2) + std::abs(q3);
        uint8_t* lo_t = out + g * kTableBytes;
        uint8_t* hi_t = lo_t + 16;
        for (int i = 0; i < 16; ++i) {
            int32_t s = 0;
            const int32_t v0 = (i & 1) ? q0 : -q0;
            const int32_t v1 = (i & 2) ? q1 : -q1;
            const int32_t v2 = (i & 4) ? q2 : -q2;
            const int32_t v3 = (i & 8) ? q3 : -q3;
            if (v0 > 0) s += v0;
            if (v1 > 0) s += v1;
            if (v2 > 0) s += v2;
            if (v3 > 0) s += v3;
            lo_t[i] = static_cast<uint8_t>(s & ((1 << kLowBits) - 1));
            hi_t[i] = static_cast<uint8_t>(s >> kLowBits);
        }
    }
    return abs_total;
}

inline void interleave_16(const uint8_t* src, int64_t row_bytes, int64_t rows, int64_t col0, int64_t cols, uint8_t* out) {
    for (int64_t c = 0; c < cols; ++c) {
        uint8_t* dst = out + c * kRows;
        for (int64_t r = 0; r < rows; ++r) dst[r] = src[r * row_bytes + col0 + c];
        for (int64_t r = rows; r < kRows; ++r) dst[r] = 0;
    }
}

inline void lut_panel_neon(const uint8_t* panel, const uint8_t* tables, int64_t cols, int32_t* acc) {
    const uint8x16_t low4 = vdupq_n_u8(0x0F);
    uint16x8_t lo_0 = vdupq_n_u16(0), lo_1 = vdupq_n_u16(0);
    uint16x8_t hi_0 = vdupq_n_u16(0), hi_1 = vdupq_n_u16(0);
    for (int64_t c = 0; c < cols;) {
        const int64_t end = std::min<int64_t>(c + 4, cols);
        uint8x16_t sum_lo = vdupq_n_u8(0), sum_hi = vdupq_n_u8(0);
        for (; c < end; ++c) {
            const uint8x16_t w = vld1q_u8(panel + c * kRows);
            const uint8x16_t idx_lo = vandq_u8(w, low4);
            const uint8x16_t idx_hi = vshrq_n_u8(w, 4);
            const uint8_t* t = tables + c * 2 * kTableBytes;
            sum_lo = vaddq_u8(sum_lo, vqtbl1q_u8(vld1q_u8(t + 0), idx_lo));
            sum_hi = vaddq_u8(sum_hi, vqtbl1q_u8(vld1q_u8(t + 16), idx_lo));
            sum_lo = vaddq_u8(sum_lo, vqtbl1q_u8(vld1q_u8(t + 32), idx_hi));
            sum_hi = vaddq_u8(sum_hi, vqtbl1q_u8(vld1q_u8(t + 48), idx_hi));
        }
        lo_0 = vaddw_u8(lo_0, vget_low_u8(sum_lo));
        lo_1 = vaddw_u8(lo_1, vget_high_u8(sum_lo));
        hi_0 = vaddw_u8(hi_0, vget_low_u8(sum_hi));
        hi_1 = vaddw_u8(hi_1, vget_high_u8(sum_hi));
    }
    const uint16x8_t total_0 = vaddq_u16(lo_0, vshlq_n_u16(hi_0, kLowBits));
    const uint16x8_t total_1 = vaddq_u16(lo_1, vshlq_n_u16(hi_1, kLowBits));
    uint16_t tmp[16];
    vst1q_u16(tmp, total_0);
    vst1q_u16(tmp + 8, total_1);
    for (int i = 0; i < 16; ++i) acc[i] += static_cast<int32_t>(tmp[i]);
}

template <bool IsTernary>
void gemm_lut_dual_neon(
    const float* A, const uint8_t* B0, const uint8_t* B1, float* C,
    const float* alpha1, const float* alpha2, const float* bias,
    int64_t M, int64_t N, int64_t K) {
    const int64_t row_bytes = num_words_u64(K) * 8;
    const int64_t panels = (N + kRows - 1) / kRows;
    const int64_t table_stride = row_bytes * 2 * kTableBytes;
    std::vector<uint8_t> tables(static_cast<size_t>(M * table_stride));
    std::vector<float> scales(static_cast<size_t>(M));
    std::vector<int32_t> abs_sums(static_cast<size_t>(M));

    #pragma omp parallel if(M * N * K >= 262144)
    {
        #pragma omp for schedule(static)
        for (int64_t m = 0; m < M; ++m) {
            std::vector<int8_t> q(static_cast<size_t>(row_bytes * 8), 0);
            scales[m] = quantize_row(A + m * K, q.data(), K);
            abs_sums[m] = build_tables_neon(q.data(), row_bytes * 2, tables.data() + m * table_stride);
        }
        #pragma omp for schedule(static)
        for (int64_t p = 0; p < panels; ++p) {
            uint8_t w0[kChunkCols * kRows];
            uint8_t w1[kChunkCols * kRows];
            std::vector<int32_t> acc0(static_cast<size_t>(M * kRows), 0);
            std::vector<int32_t> acc1(static_cast<size_t>(M * kRows), 0);
            const int64_t n0 = p * kRows;
            const int64_t rows = std::min(kRows, N - n0);
            for (int64_t c0 = 0; c0 < row_bytes; c0 += kChunkCols) {
                const int64_t cols = std::min(kChunkCols, row_bytes - c0);
                interleave_16(B0 + n0 * row_bytes, row_bytes, rows, c0, cols, w0);
                interleave_16(B1 + n0 * row_bytes, row_bytes, rows, c0, cols, w1);
                for (int64_t m = 0; m < M; ++m) {
                    const uint8_t* tm = tables.data() + m * table_stride + c0 * 2 * kTableBytes;
                    lut_panel_neon(w0, tm, cols, acc0.data() + m * kRows);
                    lut_panel_neon(w1, tm, cols, acc1.data() + m * kRows);
                }
            }
            for (int64_t m = 0; m < M; ++m) {
                for (int64_t j = 0; j < rows; ++j) {
                    const float a1 = alpha1 ? alpha1[n0 + j] : 1.0f;
                    const float bi = bias ? bias[n0 + j] : 0.0f;
                    if constexpr (IsTernary) {
                        const float dot = static_cast<float>(acc0[m * kRows + j] - acc1[m * kRows + j]);
                        C[m * N + n0 + j] = dot * scales[m] * a1 + bi;
                    } else {
                        const float a2 = alpha2 ? alpha2[n0 + j] : 1.0f;
                        const float abs_f = static_cast<float>(abs_sums[m]);
                        const float d0 = 2.0f * static_cast<float>(acc0[m * kRows + j]) - abs_f;
                        const float d1 = 2.0f * static_cast<float>(acc1[m * kRows + j]) - abs_f;
                        C[m * N + n0 + j] = scales[m] * (a1 * d0 + a2 * d1) + bi;
                    }
                }
            }
        }
    }
}

void gemm_lut_neon(
    const float* A, const uint8_t* B, float* C, const float* alpha, const float* bias,
    int64_t M, int64_t N, int64_t K) {
    const int64_t row_bytes = num_words_u64(K) * 8;
    const int64_t panels = (N + kRows - 1) / kRows;
    const int64_t table_stride = row_bytes * 2 * kTableBytes;
    std::vector<uint8_t> tables(static_cast<size_t>(M * table_stride));
    std::vector<float> scales(static_cast<size_t>(M));
    std::vector<int32_t> abs_sums(static_cast<size_t>(M));

    #pragma omp parallel if(M * N * K >= 262144)
    {
        #pragma omp for schedule(static)
        for (int64_t m = 0; m < M; ++m) {
            std::vector<int8_t> q(static_cast<size_t>(row_bytes * 8), 0);
            scales[m] = quantize_row(A + m * K, q.data(), K);
            abs_sums[m] = build_tables_neon(q.data(), row_bytes * 2, tables.data() + m * table_stride);
        }
        #pragma omp for schedule(static)
        for (int64_t p = 0; p < panels; ++p) {
            uint8_t wbuf[kChunkCols * kRows];
            std::vector<int32_t> acc(static_cast<size_t>(M * kRows), 0);
            const int64_t n0 = p * kRows;
            const int64_t rows = std::min(kRows, N - n0);
            for (int64_t c0 = 0; c0 < row_bytes; c0 += kChunkCols) {
                const int64_t cols = std::min(kChunkCols, row_bytes - c0);
                interleave_16(B + n0 * row_bytes, row_bytes, rows, c0, cols, wbuf);
                for (int64_t m = 0; m < M; ++m) {
                    lut_panel_neon(wbuf, tables.data() + m * table_stride + c0 * 2 * kTableBytes,
                                   cols, acc.data() + m * kRows);
                }
            }
            for (int64_t m = 0; m < M; ++m) {
                for (int64_t j = 0; j < rows; ++j) {
                    const float dot = 2.0f * static_cast<float>(acc[m * kRows + j]) - static_cast<float>(abs_sums[m]);
                    C[m * N + n0 + j] = dot * scales[m] * (alpha ? alpha[n0 + j] : 1.0f) + (bias ? bias[n0 + j] : 0.0f);
                }
            }
        }
    }
}

} // namespace neon_lut
#endif // __ARM_NEON || __aarch64__

/// Reference kernel for builds without AVX2 or ARM NEON.
[[maybe_unused]] void gemm_scalar(
    const float* A, const uint64_t* B, float* C, const float* alpha, const float* bias,
    int64_t M, int64_t N, int64_t K) {
    const int64_t words = num_words_u64(K);
    #pragma omp parallel for schedule(static) if(M * N * K >= 65536)
    for (int64_t m = 0; m < M; ++m) {
        std::vector<int8_t> q(static_cast<size_t>(K));
        const float scale = quantize_row(A + m * K, q.data(), K);
        for (int64_t n = 0; n < N; ++n) {
            const uint64_t* b = B + n * words;
            int32_t acc = 0;
            for (int64_t k = 0; k < K; ++k) acc += ((b[k >> 6] >> (k & 63)) & 1) ? q[k] : -q[k];
            C[m * N + n] = static_cast<float>(acc) * scale * (alpha ? alpha[n] : 1.0f) + (bias ? bias[n] : 0.0f);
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
#if defined(__AVX2__)
    gemm_lut(A, reinterpret_cast<const uint8_t*>(B_packed), C, alpha, bias, M, N, K);
#elif defined(__ARM_NEON) || defined(__aarch64__)
    neon_lut::gemm_lut_neon(A, reinterpret_cast<const uint8_t*>(B_packed), C, alpha, bias, M, N, K);
#else
    gemm_scalar(A, B_packed, C, alpha, bias, M, N, K);
#endif
}

namespace {

#if defined(__AVX2__)
/// Fused 2-plane LUT GEMM on CPU: quantizes & builds LUT tables ONCE, evaluates both B0 and B1.
/// If `is_ternary == true`:  C[m, n] = s_m * alpha1[n] * (LUT(B0) - LUT(B1)) + bias[n]
/// If `is_ternary == false`: C[m, n] = s_m * (alpha1[n]*(2*LUT(B0)-|q|) + alpha2[n]*(2*LUT(B1)-|q|)) + bias[n]
template <bool IsTernary>
void gemm_lut_dual(
    const float* A, const uint8_t* B0, const uint8_t* B1, float* C,
    const float* alpha1, const float* alpha2, const float* bias,
    int64_t M, int64_t N, int64_t K) {
    const int64_t row_bytes = num_words_u64(K) * 8;
    const int64_t panels = (N + panel::kRows - 1) / panel::kRows;
    const int64_t table_stride = row_bytes * 2 * kTableBytes;

    struct Row {
        float scale;
        int32_t abs_sum;
    };
    const auto prepare_row = [&](int64_t m, uint8_t* tables) {
        int8_t* q = scratch<int8_t, struct W1DualQuantized>(row_bytes * 8);
        const float scale = quantize_row(A + m * K, q, K);
        std::fill(q + K, q + row_bytes * 8, int8_t(0));
        return Row{scale, build_tables(q, row_bytes * 2, tables)};
    };
    const auto interleave = [&](const uint8_t* B, int64_t p, int64_t c0, int64_t cols, uint8_t* out) {
        const int64_t n0 = p * panel::kRows;
        panel::interleave_bytes(B + n0 * row_bytes, row_bytes, std::min(panel::kRows, N - n0), c0, cols, out);
    };
    const auto finish = [&](int64_t m, int64_t p, Row row, const int32_t* acc0, const int32_t* acc1) {
        const int64_t n0 = p * panel::kRows;
        const int64_t cnt = std::min(panel::kRows, N - n0);
        float* c = C + m * N + n0;
        if constexpr (IsTernary) {
            alignas(32) int32_t diff[panel::kRows];
            for (int64_t j = 0; j < cnt; ++j) diff[j] = acc0[j] - acc1[j];
            panel::store_scaled(
                diff, 0.0f, 1.0f, row.scale,
                alpha1 ? alpha1 + n0 : nullptr, bias ? bias + n0 : nullptr, c, cnt);
        } else {
            const float abs_f = static_cast<float>(row.abs_sum);
            for (int64_t j = 0; j < cnt; ++j) {
                const float d0 = 2.0f * static_cast<float>(acc0[j]) - abs_f;
                const float d1 = 2.0f * static_cast<float>(acc1[j]) - abs_f;
                const float a1 = alpha1 ? alpha1[n0 + j] : 1.0f;
                const float a2 = alpha2 ? alpha2[n0 + j] : 1.0f;
                const float bi = bias ? bias[n0 + j] : 0.0f;
                c[j] = row.scale * (a1 * d0 + a2 * d1) + bi;
            }
        }
    };

#ifdef _OPENMP
    const int64_t threads = omp_in_parallel() ? 1 : omp_get_max_threads();
#else
    const int64_t threads = 1;
#endif
    const bool use_omp = M * N * K >= 262144;

    if (M >= 4 * threads) {
        // Large batch / prefill: interleave both weight planes ONCE, then stream past 4-row L1 tables.
        uint8_t* w0_all = scratch<uint8_t, struct W1DualW0All>(panels * row_bytes * panel::kRows);
        uint8_t* w1_all = scratch<uint8_t, struct W1DualW1All>(panels * row_bytes * panel::kRows);
        #pragma omp parallel if(use_omp)
        {
            #pragma omp for schedule(static)
            for (int64_t p = 0; p < panels; ++p) {
                interleave(B0, p, 0, row_bytes, w0_all + p * row_bytes * panel::kRows);
                interleave(B1, p, 0, row_bytes, w1_all + p * row_bytes * panel::kRows);
            }
            #pragma omp for schedule(dynamic)
            for (int64_t m0 = 0; m0 < M; m0 += 4) {
                const int64_t rows = std::min<int64_t>(4, M - m0);
                const int64_t acc_stride = panels * panel::kRows;
                uint8_t* tables = align32(scratch<uint8_t, struct W1DualTables>(4 * table_stride + 32));
                int32_t* acc0 = scratch<int32_t, struct W1DualAcc0>(4 * acc_stride);
                int32_t* acc1 = scratch<int32_t, struct W1DualAcc1>(4 * acc_stride);
                std::fill_n(acc0, rows * acc_stride, 0);
                std::fill_n(acc1, rows * acc_stride, 0);
                Row info[4];
                for (int64_t r = 0; r < rows; ++r) info[r] = prepare_row(m0 + r, tables + r * table_stride);
                for (int64_t c0 = 0; c0 < row_bytes; c0 += kChunkCols) {
                    const int64_t cols = std::min(kChunkCols, row_bytes - c0);
                    for (int64_t p = 0; p < panels; ++p) {
                        lut_rows(w0_all + (p * row_bytes + c0) * panel::kRows,
                                 tables + c0 * 2 * kTableBytes, table_stride, rows,
                                 cols, acc0 + p * panel::kRows, acc_stride);
                        lut_rows(w1_all + (p * row_bytes + c0) * panel::kRows,
                                 tables + c0 * 2 * kTableBytes, table_stride, rows,
                                 cols, acc1 + p * panel::kRows, acc_stride);
                    }
                }
                for (int64_t r = 0; r < rows; ++r) {
                    for (int64_t p = 0; p < panels; ++p) {
                        finish(m0 + r, p, info[r],
                               acc0 + r * acc_stride + p * panel::kRows,
                               acc1 + r * acc_stride + p * panel::kRows);
                    }
                }
            }
        }
        return;
    }

    uint8_t* tables = align32(scratch<uint8_t, struct W1DualSharedTables>(M * table_stride + 32));
    std::vector<Row> info(static_cast<size_t>(M));
    #pragma omp parallel if(use_omp)
    {
        #pragma omp for schedule(static)
        for (int64_t m = 0; m < M; ++m) info[m] = prepare_row(m, tables + m * table_stride);
        #pragma omp for schedule(static)
        for (int64_t p = 0; p < panels; ++p) {
            alignas(32) uint8_t w0[kChunkCols * panel::kRows];
            alignas(32) uint8_t w1[kChunkCols * panel::kRows];
            int32_t* acc0 = scratch<int32_t, struct W1DualAcc0>(M * panel::kRows);
            int32_t* acc1 = scratch<int32_t, struct W1DualAcc1>(M * panel::kRows);
            std::fill_n(acc0, M * panel::kRows, 0);
            std::fill_n(acc1, M * panel::kRows, 0);
            for (int64_t c0 = 0; c0 < row_bytes; c0 += kChunkCols) {
                const int64_t cols = std::min(kChunkCols, row_bytes - c0);
                interleave(B0, p, c0, cols, w0);
                interleave(B1, p, c0, cols, w1);
                lut_rows(w0, tables + c0 * 2 * kTableBytes, table_stride, M, cols, acc0, panel::kRows);
                lut_rows(w1, tables + c0 * 2 * kTableBytes, table_stride, M, cols, acc1, panel::kRows);
            }
            for (int64_t m = 0; m < M; ++m) {
                finish(m, p, info[m], acc0 + m * panel::kRows, acc1 + m * panel::kRows);
            }
        }
    }
}
#endif // __AVX2__

template <bool IsTernary>
[[maybe_unused]] void gemm_dual_scalar(
    const float* A, const uint64_t* B0, const uint64_t* B1, float* C,
    const float* alpha1, const float* alpha2, const float* bias,
    int64_t M, int64_t N, int64_t K) {
    const int64_t words = num_words_u64(K);
    #pragma omp parallel for schedule(static) if(M * N * K >= 65536)
    for (int64_t m = 0; m < M; ++m) {
        std::vector<int8_t> q(static_cast<size_t>(K));
        const float scale = quantize_row(A + m * K, q.data(), K);
        for (int64_t n = 0; n < N; ++n) {
            const uint64_t* b0 = B0 + n * words;
            const uint64_t* b1 = B1 + n * words;
            if constexpr (IsTernary) {
                int32_t acc = 0;
                for (int64_t k = 0; k < K; ++k) {
                    const int p = (b0[k >> 6] >> (k & 63)) & 1;
                    const int g = (b1[k >> 6] >> (k & 63)) & 1;
                    acc += (p - g) * q[k];
                }
                C[m * N + n] = static_cast<float>(acc) * scale * (alpha1 ? alpha1[n] : 1.0f) + (bias ? bias[n] : 0.0f);
            } else {
                int32_t d0 = 0, d1 = 0;
                for (int64_t k = 0; k < K; ++k) {
                    d0 += ((b0[k >> 6] >> (k & 63)) & 1) ? q[k] : -q[k];
                    d1 += ((b1[k >> 6] >> (k & 63)) & 1) ? q[k] : -q[k];
                }
                const float a1 = alpha1 ? alpha1[n] : 1.0f;
                const float a2 = alpha2 ? alpha2[n] : 1.0f;
                C[m * N + n] = scale * (a1 * static_cast<float>(d0) + a2 * static_cast<float>(d1)) + (bias ? bias[n] : 0.0f);
            }
        }
    }
}

} // anonymous namespace

void w158a8_gemm_cpu(
    const float* A,
    const uint64_t* B_pos,
    const uint64_t* B_neg,
    float* C,
    const float* alpha,
    const float* bias,
    int64_t M,
    int64_t N,
    int64_t K) {
    if (M == 0 || N == 0) return;
#if defined(__AVX2__)
    gemm_lut_dual<true>(
        A, reinterpret_cast<const uint8_t*>(B_pos), reinterpret_cast<const uint8_t*>(B_neg),
        C, alpha, nullptr, bias, M, N, K);
#elif defined(__ARM_NEON) || defined(__aarch64__)
    neon_lut::gemm_lut_dual_neon<true>(
        A, reinterpret_cast<const uint8_t*>(B_pos), reinterpret_cast<const uint8_t*>(B_neg),
        C, alpha, nullptr, bias, M, N, K);
#else
    gemm_dual_scalar<true>(A, B_pos, B_neg, C, alpha, nullptr, bias, M, N, K);
#endif
}

void w1x2a8_gemm_cpu(
    const float* A,
    const uint64_t* B1_packed,
    const uint64_t* B2_packed,
    float* C,
    const float* alpha1,
    const float* alpha2,
    const float* bias,
    int64_t M,
    int64_t N,
    int64_t K) {
    if (M == 0 || N == 0) return;
#if defined(__AVX2__)
    gemm_lut_dual<false>(
        A, reinterpret_cast<const uint8_t*>(B1_packed), reinterpret_cast<const uint8_t*>(B2_packed),
        C, alpha1, alpha2, bias, M, N, K);
#elif defined(__ARM_NEON) || defined(__aarch64__)
    neon_lut::gemm_lut_dual_neon<false>(
        A, reinterpret_cast<const uint8_t*>(B1_packed), reinterpret_cast<const uint8_t*>(B2_packed),
        C, alpha1, alpha2, bias, M, N, K);
#else
    gemm_dual_scalar<false>(A, B1_packed, B2_packed, C, alpha1, alpha2, bias, M, N, K);
#endif
}

} // namespace kernels
} // namespace bitorch
