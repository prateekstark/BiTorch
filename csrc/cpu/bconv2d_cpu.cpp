#include "bitorch/kernels.h"

#include <algorithm>
#include <cstring>
#include <vector>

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

// Fast AVX2 contiguous NCHW [C_in, HW] -> HWC bit-packed [HW, C_in/64]
// Reads 8 contiguous spatial pixels per channel with _mm256_loadu_ps -> zero strided cache misses!
static void pack_nchw_to_hwc_aligned64(
    const float* __restrict__ in_b,
    uint64_t* __restrict__ out_hwc,
    int64_t C_in,
    int64_t HW_in) {
    const int64_t c_words = C_in / 64;
    const int64_t p_blocks = HW_in / 8;

    #pragma omp parallel for schedule(static) if(HW_in * c_words >= 1024)
    for (int64_t pb = 0; pb < p_blocks; ++pb) {
        const int64_t p0 = pb * 8;
#if defined(__AVX2__)
        const __m256 vzero = _mm256_setzero_ps();
#endif
        for (int64_t cw = 0; cw < c_words; ++cw) {
            uint64_t acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            const int64_t c0 = cw * 64;
            for (int64_t bit = 0; bit < 64; ++bit) {
                const float* row = in_b + (c0 + bit) * HW_in + p0;
#if defined(__AVX2__)
                uint32_t m = static_cast<uint32_t>(
                    _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(row), vzero, _CMP_GE_OQ)));
                const uint64_t bmask = uint64_t(1) << bit;
                if (m & 1u)   acc[0] |= bmask;
                if (m & 2u)   acc[1] |= bmask;
                if (m & 4u)   acc[2] |= bmask;
                if (m & 8u)   acc[3] |= bmask;
                if (m & 16u)  acc[4] |= bmask;
                if (m & 32u)  acc[5] |= bmask;
                if (m & 64u)  acc[6] |= bmask;
                if (m & 128u) acc[7] |= bmask;
#else
                const uint64_t bmask = uint64_t(1) << bit;
                for (int k = 0; k < 8; ++k) {
                    if (row[k] >= 0.0f) acc[k] |= bmask;
                }
#endif
            }
            for (int k = 0; k < 8; ++k) {
                out_hwc[(p0 + k) * c_words + cw] = acc[k];
            }
        }
    }

    // Tail pixels (< 8)
    for (int64_t p = p_blocks * 8; p < HW_in; ++p) {
        uint64_t* dst = out_hwc + p * c_words;
        for (int64_t cw = 0; cw < c_words; ++cw) {
            uint64_t bits = 0;
            const int64_t c0 = cw * 64;
            for (int64_t bit = 0; bit < 64; ++bit) {
                if (in_b[(c0 + bit) * HW_in + p] >= 0.0f) {
                    bits |= (uint64_t(1) << bit);
                }
            }
            dst[cw] = bits;
        }
    }
}

// Cache-blocked transpose [HW_out, C_out] -> [C_out, HW_out]
static void transpose_hwc_to_chw(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int64_t HW,
    int64_t C) {
    constexpr int64_t BLK = 16;
    #pragma omp parallel for schedule(static) if(C * HW >= 8192)
    for (int64_t o0 = 0; o0 < C; o0 += BLK) {
        const int64_t o_end = std::min(o0 + BLK, C);
        for (int64_t p0 = 0; p0 < HW; p0 += BLK) {
            const int64_t p_end = std::min(p0 + BLK, HW);
            for (int64_t o = o0; o < o_end; ++o) {
                float* drow = dst + o * HW;
                for (int64_t p = p0; p < p_end; ++p) {
                    drow[p] = src[p * C + o];
                }
            }
        }
    }
}

static void compute_weight_spatial_sums(
    const uint64_t* w_packed,
    int64_t C_out, int64_t C_in, int64_t kH, int64_t kW,
    std::vector<int32_t>& w_sums) {
    const int64_t K = kH * kW * C_in;
    const int64_t K_words = num_words_u64(K);
    const int64_t spatial = kH * kW;
    w_sums.resize(static_cast<size_t>(C_out * spatial));

    if (C_in % 64 == 0) {
        const int64_t c_words = C_in / 64;
        #pragma omp parallel for schedule(static) if(C_out * spatial >= 256)
        for (int64_t o = 0; o < C_out; ++o) {
            const uint64_t* w_row = w_packed + o * K_words;
            for (int64_t s = 0; s < spatial; ++s) {
                int32_t ones = 0;
                const uint64_t* blk = w_row + s * c_words;
                for (int64_t cw = 0; cw < c_words; ++cw) {
                    ones += popcnt64(blk[cw]);
                }
                w_sums[o * spatial + s] = 2 * ones - static_cast<int32_t>(C_in);
            }
        }
    } else {
        #pragma omp parallel for schedule(static) if(C_out * spatial >= 256)
        for (int64_t o = 0; o < C_out; ++o) {
            const uint64_t* w_row = w_packed + o * K_words;
            for (int64_t s = 0; s < spatial; ++s) {
                int64_t bit_start = s * C_in;
                int32_t ones = 0;
                for (int64_t c = 0; c < C_in; ++c) {
                    int64_t bit_idx = bit_start + c;
                    ones += static_cast<int32_t>((w_row[bit_idx >> 6] >> (bit_idx & 63)) & 1ULL);
                }
                w_sums[o * spatial + s] = 2 * ones - static_cast<int32_t>(C_in);
            }
        }
    }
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

    const int64_t H_out = (H + 2 * pad_h - dil_h * (kH - 1) - 1) / stride_h + 1;
    const int64_t W_out = (W + 2 * pad_w - dil_w * (kW - 1) - 1) / stride_w + 1;
    const int64_t HW_in = H * W;
    const int64_t HW_out = H_out * W_out;
    const int64_t K = C_in * kH * kW;
    const int64_t K_words = num_words_u64(K);

    // Thread-local scratch buffers eliminate repeated heap malloc/free overhead
    static thread_local std::vector<int32_t> w_sums;
    static thread_local std::vector<uint64_t> col_packed;
    static thread_local std::vector<float> out_nhwc;
    static thread_local std::vector<uint64_t> in_hwc_packed;
    static thread_local std::vector<float> in_hwc_fp32;

    const bool has_padding = (pad_h > 0 || pad_w > 0);
    if (has_padding) {
        compute_weight_spatial_sums(w_packed, C_out, C_in, kH, kW, w_sums);
    }

    const bool aligned_cin = (C_in % 64 == 0);
    const bool is_1x1_direct = (kH == 1 && kW == 1 && stride_h == 1 && stride_w == 1 && !has_padding);

    if (!is_1x1_direct || !aligned_cin) {
        col_packed.resize(static_cast<size_t>(HW_out * K_words));
    }
    out_nhwc.resize(static_cast<size_t>(HW_out * C_out));

    if (aligned_cin) {
        in_hwc_packed.resize(static_cast<size_t>(HW_in * (C_in / 64)));
    } else {
        in_hwc_fp32.resize(static_cast<size_t>(HW_in * C_in));
    }

    // Capture raw pointers from master thread's thread_local scratch buffers
    // BEFORE entering OpenMP parallel regions (worker threads have separate TLS!).
    uint64_t* col_ptr = col_packed.data();
    float* out_nhwc_ptr = out_nhwc.data();
    uint64_t* in_hwc_packed_ptr = in_hwc_packed.data();
    float* in_hwc_fp32_ptr = in_hwc_fp32.data();
    const int32_t* w_sums_ptr = w_sums.data();

    for (int64_t b = 0; b < B; ++b) {
        const float* in_b = input + b * C_in * HW_in;
        float* out_b = output + b * C_out * HW_out;

        if (aligned_cin) {
            const int64_t c_words = C_in / 64;
            pack_nchw_to_hwc_aligned64(in_b, in_hwc_packed_ptr, C_in, HW_in);

            if (is_1x1_direct) {
                bgemm_cpu(
                    in_hwc_packed_ptr, w_packed, out_nhwc_ptr,
                    alpha, bias, HW_out, C_out, K);
            } else {
                #pragma omp parallel for schedule(static) if(HW_out >= 64)
                for (int64_t oh = 0; oh < H_out; ++oh) {
                    for (int64_t ow = 0; ow < W_out; ++ow) {
                        uint64_t* col_row = col_ptr + (oh * W_out + ow) * K_words;
                        int64_t s = 0;
                        for (int64_t kh = 0; kh < kH; ++kh) {
                            const int64_t ih = oh * stride_h - pad_h + kh * dil_h;
                            for (int64_t kw = 0; kw < kW; ++kw, ++s) {
                                const int64_t iw = ow * stride_w - pad_w + kw * dil_w;
                                uint64_t* dst = col_row + s * c_words;
                                if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
                                    std::memcpy(dst, in_hwc_packed_ptr + (ih * W + iw) * c_words,
                                                static_cast<size_t>(c_words) * sizeof(uint64_t));
                                } else {
                                    std::memset(dst, 0xFF, static_cast<size_t>(c_words) * sizeof(uint64_t));
                                }
                            }
                        }
                    }
                }

                bgemm_cpu(
                    col_ptr, w_packed, out_nhwc_ptr,
                    alpha, bias, HW_out, C_out, K);
            }
        } else {
            #pragma omp parallel for schedule(static) if(HW_in * C_in >= 8192)
            for (int64_t p = 0; p < HW_in; ++p) {
                float* dst = in_hwc_fp32_ptr + p * C_in;
                for (int64_t c = 0; c < C_in; ++c) {
                    dst[c] = in_b[c * HW_in + p];
                }
            }

            if (is_1x1_direct) {
                pack_bits_cpu(in_hwc_fp32_ptr, col_ptr, HW_out, K);
            } else {
                #pragma omp parallel if(HW_out >= 32)
                {
                    std::vector<float> patch_buf(static_cast<size_t>(K));
                    #pragma omp for schedule(static)
                    for (int64_t oh = 0; oh < H_out; ++oh) {
                        for (int64_t ow = 0; ow < W_out; ++ow) {
                            float* dst = patch_buf.data();
                            for (int64_t kh = 0; kh < kH; ++kh) {
                                const int64_t ih = oh * stride_h - pad_h + kh * dil_h;
                                for (int64_t kw = 0; kw < kW; ++kw) {
                                    const int64_t iw = ow * stride_w - pad_w + kw * dil_w;
                                    if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
                                        std::memcpy(dst, in_hwc_fp32_ptr + (ih * W + iw) * C_in,
                                                    static_cast<size_t>(C_in) * sizeof(float));
                                    } else {
                                        std::fill(dst, dst + C_in, 1.0f);
                                    }
                                    dst += C_in;
                                }
                            }
                            pack_bits_cpu(patch_buf.data(),
                                          col_ptr + (oh * W_out + ow) * K_words,
                                          1, K);
                        }
                    }
                }
            }

            bgemm_cpu(
                col_ptr, w_packed, out_nhwc_ptr,
                alpha, bias, HW_out, C_out, K);
        }

        if (has_padding) {
            const int64_t spatial = kH * kW;
            #pragma omp parallel for schedule(static) if(HW_out >= 64)
            for (int64_t oh = 0; oh < H_out; ++oh) {
                for (int64_t ow = 0; ow < W_out; ++ow) {
                    const int64_t ih_min = oh * stride_h - pad_h;
                    const int64_t ih_max = ih_min + (kH - 1) * dil_h;
                    const int64_t iw_min = ow * stride_w - pad_w;
                    const int64_t iw_max = iw_min + (kW - 1) * dil_w;
                    if (ih_min >= 0 && ih_max < H && iw_min >= 0 && iw_max < W) {
                        continue;
                    }
                    float* out_row = out_nhwc_ptr + (oh * W_out + ow) * C_out;
                    for (int64_t kh = 0; kh < kH; ++kh) {
                        const int64_t ih = ih_min + kh * dil_h;
                        for (int64_t kw = 0; kw < kW; ++kw) {
                            const int64_t iw = iw_min + kw * dil_w;
                            if (ih < 0 || ih >= H || iw < 0 || iw >= W) {
                                const int64_t s = kh * kW + kw;
                                for (int64_t o = 0; o < C_out; ++o) {
                                    const float al = alpha ? alpha[o] : 1.0f;
                                    out_row[o] -= al * static_cast<float>(w_sums_ptr[o * spatial + s]);
                                }
                            }
                        }
                    }
                }
            }
        }

        transpose_hwc_to_chw(out_nhwc_ptr, out_b, HW_out, C_out);
    }
}

} // namespace kernels
} // namespace bitorch
