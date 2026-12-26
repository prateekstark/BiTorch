#include "bitorch/kernels.h"
#include "panel_avx2.h"

#include <algorithm>
#include <cstdint>
#include <type_traits>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace bitorch {
namespace kernels {

namespace {

inline float scaled(int32_t diff, float K, const float* alpha, const float* bias, int64_t n) {
    return (K - 2.0f * static_cast<float>(diff)) * (alpha ? alpha[n] : 1.0f) + (bias ? bias[n] : 0.0f);
}

#if defined(__AVX512F__) && defined(__AVX512VPOPCNTDQ__)
/// Native AVX-512 VPOPCNTDQ path: 512 binary MACs per single hardware instruction!
inline int32_t xor_popcount_avx512(const uint64_t* a, const uint64_t* b, int64_t words) {
    __m512i acc = _mm512_setzero_si512();
    int64_t k = 0;
    for (; k + 8 <= words; k += 8) {
        __m512i va = _mm512_loadu_si512(a + k);
        __m512i vb = _mm512_loadu_si512(b + k);
        acc = _mm512_add_epi64(acc, _mm512_popcnt_epi64(_mm512_xor_si512(va, vb)));
    }
    int64_t total = _mm512_reduce_add_epi64(acc);
    for (; k < words; ++k) total += __builtin_popcountll(a[k] ^ b[k]);
    return static_cast<int32_t>(total);
}
#endif

#if defined(__AVX2__)

inline __m256i nibble_popcount_table() {
    return _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4);
}

inline __m256i popcnt256(__m256i v) {
    const __m256i table = nibble_popcount_table();
    const __m256i low = _mm256_set1_epi8(0x0F);
    const __m256i lo = _mm256_shuffle_epi8(table, _mm256_and_si256(v, low));
    const __m256i hi = _mm256_shuffle_epi8(table, _mm256_and_si256(_mm256_srli_epi16(v, 4), low));
    return _mm256_sad_epu8(_mm256_add_epi8(lo, hi), _mm256_setzero_si256());
}

/// Carry-save adder: a + b + c = 2 * h + l, bitwise.
inline void csa(__m256i& h, __m256i& l, __m256i a, __m256i b, __m256i c) {
    const __m256i u = _mm256_xor_si256(a, b);
    h = _mm256_or_si256(_mm256_and_si256(a, b), _mm256_and_si256(u, c));
    l = _mm256_xor_si256(u, c);
}

/// popcount(a ^ b) with a Harley-Seal carry-save tree. Needs no weight re-layout, so it is
/// the better choice when only one or two rows of A would share an interleaved panel.
inline int32_t xor_popcount(const uint64_t* a, const uint64_t* b, int64_t words) {
    const auto load = [&](int64_t i) {
        return _mm256_xor_si256(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i)));
    };
    __m256i total = _mm256_setzero_si256();
    int64_t k = 0;
    if (words >= 32) {
        __m256i ones = _mm256_setzero_si256(), twos = ones, fours = ones;
        for (; k + 32 <= words; k += 32) {
            __m256i twos_a, twos_b, fours_a, fours_b, eights;
            csa(twos_a, ones, ones, load(k), load(k + 4));
            csa(twos_b, ones, ones, load(k + 8), load(k + 12));
            csa(fours_a, twos, twos, twos_a, twos_b);
            csa(twos_a, ones, ones, load(k + 16), load(k + 20));
            csa(twos_b, ones, ones, load(k + 24), load(k + 28));
            csa(fours_b, twos, twos, twos_a, twos_b);
            csa(eights, fours, fours, fours_a, fours_b);
            total = _mm256_add_epi64(total, popcnt256(eights));
        }
        total = _mm256_slli_epi64(total, 3);
        total = _mm256_add_epi64(total, _mm256_slli_epi64(popcnt256(fours), 2));
        total = _mm256_add_epi64(total, _mm256_slli_epi64(popcnt256(twos), 1));
        total = _mm256_add_epi64(total, popcnt256(ones));
    }
    for (; k + 4 <= words; k += 4) total = _mm256_add_epi64(total, popcnt256(load(k)));
    const __m128i s = _mm_add_epi64(_mm256_castsi256_si128(total), _mm256_extracti128_si256(total, 1));
    int64_t acc = _mm_cvtsi128_si64(s) + _mm_extract_epi64(s, 1);
    for (; k < words; ++k) acc += __builtin_popcountll(a[k] ^ b[k]);
    return static_cast<int32_t>(acc);
}

/// entries[x][i] = popcount(lo(x) ^ i) | popcount(hi(x) ^ i) << 4: the Hamming distances of
/// two activation nibbles (from two rows of A) to weight nibble i, in one byte.
struct PairDistanceTable {
    alignas(64) uint8_t entries[256][16];
    constexpr PairDistanceTable() : entries{} {
        const auto count = [](int d) { return (d & 1) + ((d >> 1) & 1) + ((d >> 2) & 1) + ((d >> 3) & 1); };
        for (int x = 0; x < 256; ++x) {
            for (int i = 0; i < 16; ++i) {
                entries[x][i] = static_cast<uint8_t>(count((x & 15) ^ i) | (count((x >> 4) ^ i) << 4));
            }
        }
    }
};
constexpr PairDistanceTable kPairDistance{};

/// acc[r][0..31] += Hamming distance of activation row r to a 32-row weight panel, for the
/// 2 * P rows whose nibbles are zipped in off[0..P-1] (see zip_rows).
template <int P>
void lut_kernel(const uint8_t* panel, const uint16_t* const* off, int64_t cols, int32_t* acc) {
    const uint8_t* table = &kPairDistance.entries[0][0];
    const __m256i low = _mm256_set1_epi8(0x0F);
    const __m256i low16 = _mm256_set1_epi16(0x00FF);
    const auto lookup = [table](uint16_t o, __m256i index) {
        const __m128i entry = _mm_load_si128(reinterpret_cast<const __m128i*>(table + o));
        return _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(entry), index);
    };
    __m256i even[2 * P], odd[2 * P];
    for (int r = 0; r < 2 * P; ++r) even[r] = odd[r] = _mm256_setzero_si256();

    for (int64_t c = 0; c < cols;) {
        const int64_t end = std::min<int64_t>(c + 30, cols);  // 30 * 8 = 240 fits in a byte
        __m256i sum[2 * P];
        for (int r = 0; r < 2 * P; ++r) sum[r] = _mm256_setzero_si256();
        const auto spill = [&](int p, __m256i pair) {
            sum[2 * p] = _mm256_add_epi8(sum[2 * p], _mm256_and_si256(pair, low));
            sum[2 * p + 1] = _mm256_add_epi8(
                sum[2 * p + 1], _mm256_and_si256(_mm256_srli_epi16(pair, 4), low));
        };
        // A 4-bit count holds three lookups (3 * 4 = 12), so split pairs every 1.5 columns.
        for (; c + 3 <= end; c += 3) {
            __m256i lo[3], hi[3];
#pragma GCC unroll 3
            for (int i = 0; i < 3; ++i) {
                const __m256i w = _mm256_load_si256(
                    reinterpret_cast<const __m256i*>(panel + (c + i) * panel::kRows));
                lo[i] = _mm256_and_si256(w, low);
                hi[i] = _mm256_and_si256(_mm256_srli_epi16(w, 4), low);
            }
#pragma GCC unroll 4
            for (int p = 0; p < P; ++p) {
                const uint16_t* o = off[p] + 2 * c;
                spill(p, _mm256_add_epi8(_mm256_add_epi8(lookup(o[0], lo[0]), lookup(o[1], hi[0])), lookup(o[2], lo[1])));
                spill(p, _mm256_add_epi8(_mm256_add_epi8(lookup(o[3], hi[1]), lookup(o[4], lo[2])), lookup(o[5], hi[2])));
            }
        }
        for (; c < end; ++c) {
            const __m256i w = _mm256_load_si256(reinterpret_cast<const __m256i*>(panel + c * panel::kRows));
            const __m256i lo = _mm256_and_si256(w, low);
            const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(w, 4), low);
            for (int p = 0; p < P; ++p) {
                spill(p, _mm256_add_epi8(lookup(off[p][2 * c], lo), lookup(off[p][2 * c + 1], hi)));
            }
        }
        for (int r = 0; r < 2 * P; ++r) {
            even[r] = _mm256_add_epi16(even[r], _mm256_and_si256(sum[r], low16));
            odd[r] = _mm256_add_epi16(odd[r], _mm256_srli_epi16(sum[r], 8));
        }
    }
    for (int r = 0; r < 2 * P; ++r) panel::add_even_odd(even[r], odd[r], acc + r * panel::kRows);
}

/// Table offsets for a pair of activation rows: out[2c + {0,1}] covers the {low, high} nibbles
/// of byte c, with row `a` in the low half of the table index and row `b` in the high half.
void zip_rows(const uint8_t* a, const uint8_t* b, int64_t bytes, uint16_t* out) {
    for (int64_t c = 0; c < bytes; ++c) {
        out[2 * c] = static_cast<uint16_t>(((a[c] & 0x0F) | ((b[c] & 0x0F) << 4)) << 4);
        out[2 * c + 1] = static_cast<uint16_t>(((a[c] >> 4) | (b[c] & 0xF0)) << 4);
    }
}

constexpr int64_t kChunkCols = 256;  // an 8 KB weight panel stays in L1 next to the table

/// One panel of 32 weight rows against activation row pairs [p0, p1).
void lut_task(
    const uint16_t* offsets, const uint8_t* B, float* C, const float* alpha, const float* bias,
    int64_t p0, int64_t p1, int64_t n0, int64_t M, int64_t N, int64_t K, int64_t row_bytes) {
    alignas(32) uint8_t weights[(kChunkCols) * panel::kRows];
    const int64_t acc_size = (p1 - p0) * 2 * panel::kRows;
    int32_t* acc = scratch<int32_t, struct BgemmAcc>(acc_size);
    std::fill_n(acc, acc_size, 0);
    const int64_t rows = std::min(panel::kRows, N - n0);

    for (int64_t c0 = 0; c0 < row_bytes; c0 += kChunkCols) {
        const int64_t cols = std::min(kChunkCols, row_bytes - c0);
        panel::interleave_bytes(B + n0 * row_bytes, row_bytes, rows, c0, cols, weights);
        const auto run = [&]<int P>(std::integral_constant<int, P>, int64_t pair) {
            const uint16_t* off[P];
            for (int i = 0; i < P; ++i) off[i] = offsets + ((pair + i) * row_bytes + c0) * 2;
            lut_kernel<P>(weights, off, cols, acc + (pair - p0) * 2 * panel::kRows);
        };
        int64_t pair = p0;
        for (; pair + 4 <= p1; pair += 4) run(std::integral_constant<int, 4>{}, pair);
        for (; pair < p1; ++pair) run(std::integral_constant<int, 1>{}, pair);
    }
    for (int64_t m = 2 * p0; m < std::min(2 * p1, M); ++m) {
        panel::store_scaled(
            acc + (m - 2 * p0) * panel::kRows, static_cast<float>(K), -2.0f, 1.0f,
            alpha ? alpha + n0 : nullptr, bias ? bias + n0 : nullptr, C + m * N + n0, rows);
    }
}

void bgemm_lut(
    const uint64_t* A, const uint64_t* B, float* C, const float* alpha, const float* bias,
    int64_t M, int64_t N, int64_t K) {
    const int64_t row_bytes = num_words_u64(K) * 8;
    const uint8_t* A_bytes = reinterpret_cast<const uint8_t*>(A);
    const uint8_t* B_bytes = reinterpret_cast<const uint8_t*>(B);

    const int64_t pairs = (M + 1) / 2;
    uint16_t* offsets = scratch<uint16_t, struct BgemmOffsets>(pairs * row_bytes * 2);

    // Tasks are (block of row pairs) x (weight panel); blocks bound the activation working set.
    constexpr int64_t kBlockPairs = 64;
    const int64_t blocks = (pairs + kBlockPairs - 1) / kBlockPairs;
    const int64_t panels = (N + panel::kRows - 1) / panel::kRows;

    #pragma omp parallel if(M * N * row_bytes >= 65536)
    {
        #pragma omp for schedule(static)
        for (int64_t p = 0; p < pairs; ++p) {
            const uint8_t* a = A_bytes + 2 * p * row_bytes;
            zip_rows(a, 2 * p + 1 < M ? a + row_bytes : a, row_bytes, offsets + p * row_bytes * 2);
        }
        #pragma omp for collapse(2) schedule(dynamic)
        for (int64_t blk = 0; blk < blocks; ++blk) {
            for (int64_t pan = 0; pan < panels; ++pan) {
                lut_task(offsets, B_bytes, C, alpha, bias,
                         blk * kBlockPairs, std::min(pairs, (blk + 1) * kBlockPairs),
                         pan * panel::kRows, M, N, K, row_bytes);
            }
        }
    }
}

#elif defined(__ARM_NEON) || defined(__aarch64__)

/// ARM64 NEON hardware vector popcount (vcntq_u8): 128 binary MACs per instruction!
inline int32_t xor_popcount(const uint64_t* a, const uint64_t* b, int64_t words) {
    const uint8_t* ab = reinterpret_cast<const uint8_t*>(a);
    const uint8_t* bb = reinterpret_cast<const uint8_t*>(b);
    const int64_t bytes = words * 8;
    int64_t k = 0;
    uint32x4_t acc32 = vdupq_n_u32(0);
    // Accumulate 16-byte chunks into 16-bit lanes (flush every 16 chunks to avoid overflow)
    for (; k + 16 <= bytes;) {
        const int64_t end = std::min(k + 256, bytes & ~int64_t(15));
        uint16x8_t sum16 = vdupq_n_u16(0);
        for (; k < end; k += 16) {
            uint8x16_t x = veorq_u8(vld1q_u8(ab + k), vld1q_u8(bb + k));
            sum16 = vpadalq_u8(sum16, vcntq_u8(x));
        }
        acc32 = vpadalq_u16(acc32, sum16);
    }
    int32_t total = static_cast<int32_t>(
        vgetq_lane_u32(acc32, 0) + vgetq_lane_u32(acc32, 1) +
        vgetq_lane_u32(acc32, 2) + vgetq_lane_u32(acc32, 3));
    for (; k < bytes; ++k) total += __builtin_popcount(ab[k] ^ bb[k]);
    return total;
}

#else

inline int32_t xor_popcount(const uint64_t* a, const uint64_t* b, int64_t words) {
    int32_t acc = 0;
    for (int64_t k = 0; k < words; ++k) acc += __builtin_popcountll(a[k] ^ b[k]);
    return acc;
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
    if (M == 0 || N == 0) return;
#if defined(__AVX2__)
    if (M >= 6 && N >= 8) {
        bgemm_lut(A_packed, B_packed, C, alpha, bias, M, N, K);
        return;
    }
#endif
    // Few activation rows (e.g. single-sample inference): walk the weights once.
    const int64_t words = num_words_u64(K);
    const float Kf = static_cast<float>(K);
    #pragma omp parallel for schedule(static) if(M * N * words >= 4096 && N >= 16)
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t m = 0; m < M; ++m) {
#if defined(__AVX512F__) && defined(__AVX512VPOPCNTDQ__)
            const int32_t diff = xor_popcount_avx512(A_packed + m * words, B_packed + n * words, words);
#else
            const int32_t diff = xor_popcount(A_packed + m * words, B_packed + n * words, words);
#endif
            C[m * N + n] = scaled(diff, Kf, alpha, bias, n);
        }
    }
}

} // namespace kernels
} // namespace bitorch
