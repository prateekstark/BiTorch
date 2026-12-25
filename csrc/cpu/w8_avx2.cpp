#include "bitorch/kernels.h"
#include "panel_avx2.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace bitorch {
namespace kernels {

namespace {

struct W8Activations;

/// Quantize one activation row to INT16 with |q| <= q_max, zero-padded to K_pad entries.
/// Returns the scale that maps q back to x (NaN if x holds a NaN or infinity).
float quantize_row_i16(const float* x, int16_t* q, int64_t K, int64_t K_pad, float q_max) {
    float max_abs = 0.0f;
    float probe = 0.0f;  // stays 0 for finite inputs
    for (int64_t k = 0; k < K; ++k) {
        max_abs = std::max(max_abs, std::fabs(x[k]));
        probe += x[k] * 0.0f;
    }
    if (probe != 0.0f) {  // NaN
        std::fill(q, q + K_pad, int16_t{0});
        return std::numeric_limits<float>::quiet_NaN();
    }
    const float inv = max_abs > 1e-30f ? q_max / max_abs : 0.0f;
    for (int64_t k = 0; k < K; ++k) {
        const float v = std::nearbyintf(x[k] * inv);
        q[k] = static_cast<int16_t>(std::max(-q_max, std::min(q_max, v)));
    }
    std::fill(q + K, q + K_pad, int16_t{0});
    return max_abs / q_max;
}

/// dot[r] = sum_k W[r, k] * q[k] for R consecutive rows; K_pad is a multiple of 16.
template <int R>
void dot_rows(const int8_t* W, const int16_t* q, int64_t K_pad, int32_t* dot) {
#if defined(__AVX2__)
    __m256i acc[R];
    for (int r = 0; r < R; ++r) acc[r] = _mm256_setzero_si256();
    for (int64_t k = 0; k < K_pad; k += 16) {
        const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + k));
        for (int r = 0; r < R; ++r) {
            const __m256i w = _mm256_cvtepi8_epi16(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(W + r * K_pad + k)));
            acc[r] = _mm256_add_epi32(acc[r], _mm256_madd_epi16(w, a));
        }
    }
    for (int r = 0; r < R; ++r) {
        __m128i s = _mm_add_epi32(_mm256_castsi256_si128(acc[r]), _mm256_extracti128_si256(acc[r], 1));
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
        dot[r] = _mm_cvtsi128_si32(s);
    }
#else
    for (int r = 0; r < R; ++r) {
        int32_t s = 0;
        for (int64_t k = 0; k < K_pad; ++k) s += int32_t(W[r * K_pad + k]) * int32_t(q[k]);
        dot[r] = s;
    }
#endif
}

} // namespace

void quantize_int8_cpu(const float* W, int8_t* W_q, float* scale, int64_t N, int64_t K) {
    const int64_t K_pad = (K + 15) / 16 * 16;
    #pragma omp parallel for schedule(static) if (N * K > 200000)
    for (int64_t n = 0; n < N; ++n) {
        int8_t* q = W_q + n * K_pad;
        scale[n] = quantize_row(W + n * K, q, K);
        std::fill(q + K, q + K_pad, int8_t{0});
    }
}

void w8_gemm_cpu(
    const float* A,
    const int8_t* W,
    const float* scale,
    float* C,
    int64_t M,
    int64_t N,
    int64_t K) {
    if (M == 0 || N == 0) return;
    const int64_t K_pad = (K + 15) / 16 * 16;
    // Largest activation range for which the 32-bit dot products cannot overflow.
    const float q_max = static_cast<float>(std::min<int64_t>(
        32767, std::numeric_limits<int32_t>::max() / (127 * std::max<int64_t>(K, 1))));

    int16_t* q = scratch<int16_t, W8Activations>(M * K_pad);
    float* a_scale = scratch<float, W8Activations>(M);
    for (int64_t m = 0; m < M; ++m) {
        a_scale[m] = quantize_row_i16(A + m * K, q + m * K_pad, K, K_pad, q_max);
    }

    // The weights usually exceed the last-level cache, so make one pass over them for all of A.
    constexpr int64_t kBlock = 64;
    #pragma omp parallel for schedule(static) if (M * N * K > 200000)
    for (int64_t n0 = 0; n0 < N; n0 += kBlock) {
        const int64_t n1 = std::min(N, n0 + kBlock);
        for (int64_t m = 0; m < M; ++m) {
            const int16_t* qm = q + m * K_pad;
            const auto store = [&](int64_t n, int32_t dot) {
                C[m * N + n] = static_cast<float>(dot) * (a_scale[m] * scale[n]);
            };
            int64_t n = n0;
            for (; n + 4 <= n1; n += 4) {
                int32_t dot[4];
                dot_rows<4>(W + n * K_pad, qm, K_pad, dot);
                for (int r = 0; r < 4; ++r) store(n + r, dot[r]);
            }
            for (; n < n1; ++n) {
                int32_t dot;
                dot_rows<1>(W + n * K_pad, qm, K_pad, &dot);
                store(n, dot);
            }
        }
    }
}

} // namespace kernels
} // namespace bitorch
