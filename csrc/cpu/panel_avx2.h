#pragma once

// Building blocks shared by the table-lookup GEMM kernels (bgemm / w1a8 / w1a32).
//
// Row-major packed weights are re-laid out so that one SIMD load holds the same bit
// positions of many output rows; those bits then index small per-activation-group tables
// with an in-register shuffle. All output rows in a panel advance together, so the inner
// loops have no horizontal sums and their speed does not depend on K.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace bitorch {
namespace kernels {

/// Per-thread buffer reused across calls (`Tag` keeps users apart). A function, because OpenMP
/// workers never pass the declaration of a thread_local local to the enclosing function.
template <typename T, typename Tag>
T* scratch(int64_t n) {
    static thread_local std::vector<T> buf;
    if (buf.size() < static_cast<size_t>(n)) buf.resize(static_cast<size_t>(n));
    return buf.data();
}

template <typename T>
T* align32(T* p) {
    return reinterpret_cast<T*>((reinterpret_cast<uintptr_t>(p) + 31) & ~uintptr_t(31));
}

/// Symmetric per-row INT8 quantization: q = round(x * 127 / max|x|), ties to even as on CUDA.
/// Returns the scale that maps q back to x.
inline float quantize_row(const float* x, int8_t* q, int64_t K) {
    float max_abs = 0.0f;
    int64_t k = 0;
#if defined(__AVX2__)
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    __m256 vmax = _mm256_setzero_ps();
    for (; k + 8 <= K; k += 8) {
        vmax = _mm256_max_ps(vmax, _mm256_and_ps(_mm256_loadu_ps(x + k), abs_mask));
    }
    alignas(32) float lanes[8];
    _mm256_store_ps(lanes, vmax);
    for (float v : lanes) max_abs = std::max(max_abs, v);
#endif
    for (; k < K; ++k) max_abs = std::max(max_abs, std::fabs(x[k]));

    const bool zero = !(max_abs > 1e-8f);
    const float inv = zero ? 0.0f : 127.0f / max_abs;
    k = 0;
#if defined(__AVX2__)
    const __m256 vinv = _mm256_set1_ps(inv);
    const __m256i order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    const __m256i lo = _mm256_set1_epi8(-127);
    for (; k + 32 <= K; k += 32) {
        const auto load = [&](int64_t o) {
            return _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + k + o), vinv));
        };
        const __m256i a = _mm256_packs_epi32(load(0), load(8));
        const __m256i b = _mm256_packs_epi32(load(16), load(24));
        const __m256i v = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(a, b), order);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q + k), _mm256_max_epi8(v, lo));
    }
#endif
    for (; k < K; ++k) {
        q[k] = static_cast<int8_t>(std::max(-127.0f, std::min(127.0f, std::nearbyintf(x[k] * inv))));
    }
    return zero ? 1.0f : max_abs / 127.0f;
}

} // namespace kernels
} // namespace bitorch

#if defined(__AVX2__)
namespace bitorch {
namespace kernels {
namespace panel {

/// Rows per byte-interleaved panel (one ymm of bytes).
inline constexpr int64_t kRows = 32;

/// Transpose bytes [col0, col0 + cols) of `rows` (<= 32) packed rows into out[col][row].
/// `cols` must be a multiple of 8. Missing rows are filled with zeros.
inline void interleave_bytes(
    const uint8_t* src, int64_t row_bytes, int64_t rows, int64_t col0, int64_t cols, uint8_t* out) {
    alignas(32) static const uint8_t kZeros[16] = {};
    for (int64_t c = 0; c < cols; c += 16) {
        const bool half = cols - c < 16;
        __m256i v[16], t[16];
        for (int64_t r = 0; r < 16; ++r) {
            const uint8_t* lo = r < rows ? src + r * row_bytes + col0 + c : kZeros;
            const uint8_t* hi = r + 16 < rows ? src + (r + 16) * row_bytes + col0 + c : kZeros;
            const auto load = [half](const uint8_t* p) {
                const auto* q = reinterpret_cast<const __m128i*>(p);
                return half ? _mm_loadl_epi64(q) : _mm_loadu_si128(q);
            };
            v[r] = _mm256_inserti128_si256(_mm256_castsi128_si256(load(lo)), load(hi), 1);
        }
        // Four perfect shuffles transpose a 16x16 byte block (in each 128-bit lane).
        for (int round = 0; round < 2; ++round) {
            for (int i = 0; i < 8; ++i) {
                t[2 * i] = _mm256_unpacklo_epi8(v[i], v[i + 8]);
                t[2 * i + 1] = _mm256_unpackhi_epi8(v[i], v[i + 8]);
            }
            for (int i = 0; i < 8; ++i) {
                v[2 * i] = _mm256_unpacklo_epi8(t[i], t[i + 8]);
                v[2 * i + 1] = _mm256_unpackhi_epi8(t[i], t[i + 8]);
            }
        }
        const int n = half ? 8 : 16;
        for (int i = 0; i < n; ++i) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + (c + i) * kRows), v[i]);
        }
    }
}

/// Transpose `rows` (<= 8) packed rows of `words` uint32 into out[word][row].
inline void interleave_words(
    const uint8_t* src, int64_t row_bytes, int64_t rows, int64_t words, uint32_t* out) {
    const int64_t full = rows == 8 ? words / 8 * 8 : 0;
    for (int64_t w = 0; w < full; w += 8) {
        __m256i v[8], t[8];
        for (int r = 0; r < 4; ++r) {
            const auto load = [&](int row, int64_t off) {
                return _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + row * row_bytes + (w + off) * 4));
            };
            v[r] = _mm256_inserti128_si256(_mm256_castsi128_si256(load(r, 0)), load(r + 4, 0), 1);
            v[r + 4] = _mm256_inserti128_si256(_mm256_castsi128_si256(load(r, 4)), load(r + 4, 4), 1);
        }
        for (int h = 0; h < 8; h += 4) {
            t[0] = _mm256_unpacklo_epi32(v[h], v[h + 1]);
            t[1] = _mm256_unpackhi_epi32(v[h], v[h + 1]);
            t[2] = _mm256_unpacklo_epi32(v[h + 2], v[h + 3]);
            t[3] = _mm256_unpackhi_epi32(v[h + 2], v[h + 3]);
            auto* dst = reinterpret_cast<__m256i*>(out + (w + h) * 8);
            _mm256_storeu_si256(dst + 0, _mm256_unpacklo_epi64(t[0], t[2]));
            _mm256_storeu_si256(dst + 1, _mm256_unpackhi_epi64(t[0], t[2]));
            _mm256_storeu_si256(dst + 2, _mm256_unpacklo_epi64(t[1], t[3]));
            _mm256_storeu_si256(dst + 3, _mm256_unpackhi_epi64(t[1], t[3]));
        }
    }
    for (int64_t w = full; w < words; ++w) {
        for (int64_t r = 0; r < 8; ++r) {
            uint32_t bits = 0;
            if (r < rows) std::memcpy(&bits, src + r * row_bytes + w * 4, 4);
            out[w * 8 + r] = bits;
        }
    }
}

/// acc[j] += 16-bit counters kept as separate even / odd rows.
inline void add_even_odd(__m256i even, __m256i odd, int32_t* acc) {
    const __m256i a = _mm256_unpacklo_epi16(even, odd);  // rows 0-7, 16-23
    const __m256i b = _mm256_unpackhi_epi16(even, odd);  // rows 8-15, 24-31
    const __m128i parts[4] = {
        _mm256_castsi256_si128(a), _mm256_castsi256_si128(b),
        _mm256_extracti128_si256(a, 1), _mm256_extracti128_si256(b, 1)};
    for (int i = 0; i < 4; ++i) {
        auto* p = reinterpret_cast<__m256i*>(acc + i * 8);
        _mm256_storeu_si256(p, _mm256_add_epi32(_mm256_loadu_si256(p), _mm256_cvtepu16_epi32(parts[i])));
    }
}

inline __m256 load_as_float(const int32_t* p) {
    return _mm256_cvtepi32_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)));
}
inline __m256 load_as_float(const float* p) { return _mm256_loadu_ps(p); }

/// c[j] = (base + slope * v[j]) * scale * alpha[j] + bias[j] for j < count (<= 32).
/// With integer base, slope and v the first factor is exact (below 2^24), so keep `scale` out of it.
template <typename T>
void store_scaled(
    const T* v, float base, float slope, float scale, const float* alpha, const float* bias, float* c, int64_t count) {
    const __m256 vbase = _mm256_set1_ps(base);
    const __m256 vslope = _mm256_set1_ps(slope);
    const __m256 vscale = _mm256_set1_ps(scale);
    alignas(32) static const int32_t kMask[16] = {-1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0};
    for (int64_t j = 0; j < count; j += 8) {
        const int64_t left = count - j;
        const __m256i mask = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(kMask + (left >= 8 ? 0 : 8 - left)));
        __m256 y = _mm256_fmadd_ps(load_as_float(v + j), vslope, vbase);
        y = _mm256_mul_ps(y, alpha ? _mm256_mul_ps(vscale, _mm256_maskload_ps(alpha + j, mask)) : vscale);
        if (bias) y = _mm256_add_ps(y, _mm256_maskload_ps(bias + j, mask));
        if (left >= 8) {
            _mm256_storeu_ps(c + j, y);
        } else {
            _mm256_maskstore_ps(c + j, mask, y);
        }
    }
}

} // namespace panel
} // namespace kernels
} // namespace bitorch
#endif // __AVX2__
