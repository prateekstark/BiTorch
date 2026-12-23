#include "bitorch/kernels.h"
#include "panel_avx2.h"

#include <algorithm>
#include <cstring>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace bitorch {
namespace kernels {

namespace {

struct ConvShape {
    int64_t C_in, H, W, C_out, kH, kW;
    int64_t stride_h, stride_w, pad_h, pad_w, dil_h, dil_w;
    int64_t H_out, W_out;

    int64_t hw_in() const { return H * W; }
    int64_t hw_out() const { return H_out * W_out; }
    int64_t spatial() const { return kH * kW; }
    int64_t K() const { return C_in * kH * kW; }
    bool padded() const { return pad_h > 0 || pad_w > 0; }
};

/// OR the first `bits` bits of `src` (bits past them are 0) into `dst` starting at `offset`.
inline void append_bits(uint64_t* dst, int64_t offset, const uint64_t* src, int64_t bits) {
    uint64_t* d = dst + offset / 64;
    const int shift = static_cast<int>(offset % 64);
    const int64_t words = num_words_u64(bits);
    if (shift == 0) {
        for (int64_t i = 0; i < words; ++i) d[i] |= src[i];
        return;
    }
    for (int64_t i = 0; i < words; ++i) {
        d[i] |= src[i] << shift;
        const uint64_t carry = src[i] >> (64 - shift);
        if (carry != 0) d[i + 1] |= carry;  // d[i + 1] exists whenever a set bit lands there
    }
}

/// Number of set bits in [begin, begin + count) of a packed row.
inline int32_t popcount_range(const uint64_t* row, int64_t begin, int64_t count) {
    int32_t ones = 0;
    while (count > 0) {
        const int64_t bit = begin % 64;
        const int64_t take = std::min<int64_t>(64 - bit, count);
        uint64_t w = row[begin / 64] >> bit;
        if (take < 64) w &= (uint64_t(1) << take) - 1;
        ones += __builtin_popcountll(w);
        begin += take;
        count -= take;
    }
    return ones;
}

/// sums[s * C_out + o] = sum of the +-1 weights of output channel o at kernel position s.
void weight_spatial_sums(const uint64_t* w_packed, const ConvShape& c, float* sums) {
    const int64_t words = num_words_u64(c.K());
    #pragma omp parallel for schedule(static) if(c.C_out * c.K() >= 262144)
    for (int64_t o = 0; o < c.C_out; ++o) {
        for (int64_t s = 0; s < c.spatial(); ++s) {
            const int32_t ones = popcount_range(w_packed + o * words, s * c.C_in, c.C_in);
            sums[s * c.C_out + o] = static_cast<float>(2 * ones - c.C_in);
        }
    }
}

/// Cache-blocked transpose [HW, C] -> [C, HW].
void transpose_hwc_to_chw(const float* __restrict__ src, float* __restrict__ dst, int64_t HW, int64_t C) {
    #pragma omp parallel for schedule(static) if(C * HW >= 16384)
    for (int64_t o0 = 0; o0 < C; o0 += 8) {
        const int64_t o_end = std::min(o0 + 8, C);
        int64_t p = 0;
#if defined(__AVX2__)
        if (o_end - o0 == 8) {
            for (; p + 8 <= HW; p += 8) {
                __m256 r[8], t[8];
                for (int i = 0; i < 4; ++i) {
                    const float* a = src + (p + i) * C + o0;
                    const float* b = src + (p + i + 4) * C + o0;
                    r[i] = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(a)), _mm_loadu_ps(b), 1);
                    r[i + 4] = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(a + 4)), _mm_loadu_ps(b + 4), 1);
                }
                for (int h = 0; h < 8; h += 4) {
                    t[0] = _mm256_unpacklo_ps(r[h], r[h + 1]);
                    t[1] = _mm256_unpackhi_ps(r[h], r[h + 1]);
                    t[2] = _mm256_unpacklo_ps(r[h + 2], r[h + 3]);
                    t[3] = _mm256_unpackhi_ps(r[h + 2], r[h + 3]);
                    _mm256_storeu_ps(dst + (o0 + h + 0) * HW + p, _mm256_shuffle_ps(t[0], t[2], 0x44));
                    _mm256_storeu_ps(dst + (o0 + h + 1) * HW + p, _mm256_shuffle_ps(t[0], t[2], 0xEE));
                    _mm256_storeu_ps(dst + (o0 + h + 2) * HW + p, _mm256_shuffle_ps(t[1], t[3], 0x44));
                    _mm256_storeu_ps(dst + (o0 + h + 3) * HW + p, _mm256_shuffle_ps(t[1], t[3], 0xEE));
                }
            }
        }
#endif
        for (; p < HW; ++p) {
            for (int64_t o = o0; o < o_end; ++o) dst[o * HW + p] = src[p * C + o];
        }
    }
}

/// Gather the packed channel bits under the kernel window of every output pixel:
/// pixels [HW_in, words(C_in)] -> cols [HW_out, words(K)]. Padding is filled with +1 bits
/// and compensated for in subtract_padding().
void bit_im2col(const uint64_t* pixels, uint64_t* cols, const ConvShape& c) {
    const int64_t c_words = num_words_u64(c.C_in);
    const int64_t k_words = num_words_u64(c.K());
    const bool aligned = c.C_in % 64 == 0;
    uint64_t* ones = scratch<uint64_t, struct ConvOnes>(c_words);
    std::fill_n(ones, c_words, ~uint64_t(0));
    if (!aligned) ones[c_words - 1] = (uint64_t(1) << (c.C_in % 64)) - 1;

    #pragma omp parallel for schedule(static) if(c.hw_out() * k_words >= 2048)
    for (int64_t oh = 0; oh < c.H_out; ++oh) {
        uint64_t* dst = cols + oh * c.W_out * k_words;
        if (!aligned) std::fill_n(dst, c.W_out * k_words, uint64_t(0));
        for (int64_t ow = 0; ow < c.W_out; ++ow, dst += k_words) {
            int64_t s = 0;
            for (int64_t kh = 0; kh < c.kH; ++kh) {
                const int64_t ih = oh * c.stride_h - c.pad_h + kh * c.dil_h;
                for (int64_t kw = 0; kw < c.kW; ++kw, ++s) {
                    const int64_t iw = ow * c.stride_w - c.pad_w + kw * c.dil_w;
                    const bool inside = ih >= 0 && ih < c.H && iw >= 0 && iw < c.W;
                    const uint64_t* src = inside ? pixels + (ih * c.W + iw) * c_words : ones;
                    if (aligned) {
                        for (int64_t i = 0; i < c_words; ++i) dst[s * c_words + i] = src[i];
                    } else {
                        append_bits(dst, s * c.C_in, src, c.C_in);
                    }
                }
            }
        }
    }
}

/// Zero padding contributes 0, but bit_im2col() filled it with +1: remove those weight sums.
void subtract_padding(float* out, const float* sums, const float* alpha, const ConvShape& c) {
    #pragma omp parallel for schedule(static) if(c.hw_out() * c.C_out >= 32768)
    for (int64_t oh = 0; oh < c.H_out; ++oh) {
        for (int64_t ow = 0; ow < c.W_out; ++ow) {
            float* row = out + (oh * c.W_out + ow) * c.C_out;
            for (int64_t kh = 0; kh < c.kH; ++kh) {
                const int64_t ih = oh * c.stride_h - c.pad_h + kh * c.dil_h;
                const bool row_outside = ih < 0 || ih >= c.H;
                for (int64_t kw = 0; kw < c.kW; ++kw) {
                    const int64_t iw = ow * c.stride_w - c.pad_w + kw * c.dil_w;
                    if (!row_outside && iw >= 0 && iw < c.W) continue;
                    const float* sum = sums + (kh * c.kW + kw) * c.C_out;
                    if (alpha) {
                        for (int64_t o = 0; o < c.C_out; ++o) row[o] -= alpha[o] * sum[o];
                    } else {
                        for (int64_t o = 0; o < c.C_out; ++o) row[o] -= sum[o];
                    }
                }
            }
        }
    }
}

void conv_image(
    const float* input, const uint64_t* w_packed, const float* alpha, const float* bias,
    const float* sums, float* output, const ConvShape& c) {
    // Pack each channel plane, then bit-transpose so every pixel holds its channel bits.
    uint64_t* planes = scratch<uint64_t, struct ConvPlanes>(c.C_in * num_words_u64(c.hw_in()));
    uint64_t* pixels = scratch<uint64_t, struct ConvPixels>(c.hw_in() * num_words_u64(c.C_in));
    pack_bits_cpu(input, planes, c.C_in, c.hw_in());
    transpose_bits_cpu(planes, pixels, c.C_in, c.hw_in());

    const bool pointwise = c.spatial() == 1 && c.stride_h == 1 && c.stride_w == 1 && !c.padded();
    const uint64_t* cols = pixels;
    if (!pointwise) {
        uint64_t* gathered = scratch<uint64_t, struct ConvCols>(c.hw_out() * num_words_u64(c.K()));
        bit_im2col(pixels, gathered, c);
        cols = gathered;
    }

    float* out_hwc = scratch<float, struct ConvOut>(c.hw_out() * c.C_out);
    bgemm_cpu(cols, w_packed, out_hwc, alpha, bias, c.hw_out(), c.C_out, c.K());
    if (c.padded()) subtract_padding(out_hwc, sums, alpha, c);
    transpose_hwc_to_chw(out_hwc, output, c.hw_out(), c.C_out);
}

} // anonymous namespace

void bconv2d_forward_cpu(
    const float* input,
    const uint64_t* w_packed,
    const float* alpha,
    const float* bias,
    float* output,
    int64_t B, int64_t C_in, int64_t H, int64_t W,
    int64_t C_out, int64_t kH, int64_t kW,
    int64_t stride_h, int64_t stride_w,
    int64_t pad_h, int64_t pad_w,
    int64_t dil_h, int64_t dil_w) {

    ConvShape c{C_in, H, W, C_out, kH, kW, stride_h, stride_w, pad_h, pad_w, dil_h, dil_w, 0, 0};
    c.H_out = (H + 2 * pad_h - dil_h * (kH - 1) - 1) / stride_h + 1;
    c.W_out = (W + 2 * pad_w - dil_w * (kW - 1) - 1) / stride_w + 1;

    float* sums = nullptr;
    if (c.padded()) {
        sums = scratch<float, struct ConvWeightSums>(c.spatial() * C_out);
        weight_spatial_sums(w_packed, c, sums);
    }
    const auto run = [&](int64_t b) {
        conv_image(input + b * C_in * c.hw_in(), w_packed, alpha, bias, sums, output + b * C_out * c.hw_out(), c);
    };

    // One image per thread scales best; images that would leave threads idle are run one at a
    // time with parallelism inside.
#ifdef _OPENMP
    const int64_t threads = omp_in_parallel() ? 1 : omp_get_max_threads();
#else
    const int64_t threads = 1;
#endif
    const int64_t whole = B / threads * threads;
    #pragma omp parallel for schedule(dynamic) if(threads > 1 && whole > 0 && whole * c.hw_out() * C_out * c.K() >= 4194304)
    for (int64_t b = 0; b < whole; ++b) run(b);
    for (int64_t b = whole; b < B; ++b) run(b);
}

} // namespace kernels
} // namespace bitorch
