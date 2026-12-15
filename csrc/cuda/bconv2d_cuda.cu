#include "bitorch/kernels.h"

#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>

namespace bitorch {
namespace kernels {

namespace {

// 100% Coalesced Shared-Memory 32x32 NCHW -> NHWC Bit-Pack Kernel (for C_in % 32 == 0)
// Reads 32 contiguous spatial pixels per warp -> transposes in shared memory (bank-conflict-free)
// -> packs 32 channels into 1 uint32_t via __ballot_sync!
__global__ void pack_nchw_to_nhwc_coalesced_kernel(
    const float* __restrict__ input,
    uint32_t* __restrict__ out_nhwc,
    int64_t B, int64_t C_in, int64_t HW_in, int64_t c_words) {

    __shared__ uint8_t tile[32][33]; // [c_local][p_local], +1 avoids bank conflicts

    const int tx = threadIdx.x; // 0..31
    const int ty = threadIdx.y; // 0..7 (4 iterations cover 32 rows)

    const int64_t b = blockIdx.z;
    const int64_t cw = blockIdx.y;      // channel word 0..c_words-1
    const int64_t p_base = static_cast<int64_t>(blockIdx.x) * 32;
    const int64_t c_base = cw * 32;

    const float* in_b = input + b * C_in * HW_in;
    const int64_t p_read = p_base + tx;

    // 1. Coalesced global reads across spatial dimension (tx = 0..31)
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int c_loc = ty + r * 8;
        uint8_t bit = 0;
        if (p_read < HW_in) {
            bit = (in_b[(c_base + c_loc) * HW_in + p_read] >= 0.0f) ? 1 : 0;
        }
        tile[c_loc][tx] = bit;
    }
    __syncthreads();

    // 2. Pack 32 channels (tx = lane 0..31) for each pixel p_loc into 1 uint32_t via __ballot_sync
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int p_loc = ty + r * 8;
        const int64_t p_out = p_base + p_loc;
        uint32_t packed = __ballot_sync(0xFFFFFFFFu, tile[tx][p_loc]);
        if (tx == 0 && p_out < HW_in) {
            out_nhwc[(b * HW_in + p_out) * c_words + cw] = packed;
        }
    }
}

// Fast word-aligned 1-bit im2col from already-packed [B, HW_in, C_words] -> [B*HW_out, K_words]
// 32x less global memory traffic than FP32 im2col!
__global__ void word_im2col_kernel(
    const uint32_t* __restrict__ in_packed,
    uint32_t* __restrict__ col_packed,
    int64_t B, int64_t H, int64_t W, int64_t c_words,
    int64_t kH, int64_t kW,
    int64_t stride_h, int64_t stride_w,
    int64_t pad_h, int64_t pad_w,
    int64_t dil_h, int64_t dil_w,
    int64_t H_out, int64_t W_out,
    int64_t K_words) {

    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t HW_out = H_out * W_out;
    const int64_t total = B * HW_out * K_words;
    if (idx >= total) return;

    const int64_t row = idx / K_words;
    const int64_t kw_word = idx % K_words;

    const int64_t b = row / HW_out;
    const int64_t rem = row % HW_out;
    const int64_t oh = rem / W_out;
    const int64_t ow = rem % W_out;

    const int64_t s = kw_word / c_words;
    const int64_t cw = kw_word % c_words;
    const int64_t kh = s / kW;
    const int64_t kw = s % kW;

    const int64_t ih = oh * stride_h - pad_h + kh * dil_h;
    const int64_t iw = ow * stride_w - pad_w + kw * dil_w;

    if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
        col_packed[idx] = in_packed[((b * H + ih) * W + iw) * c_words + cw];
    } else {
        col_packed[idx] = 0xFFFFFFFFu;
    }
}

// General bit_im2col for unaligned C_in (not a multiple of 32)
__global__ void bit_im2col_general_kernel(
    const float* __restrict__ input,
    uint32_t* __restrict__ col_packed,
    int64_t B, int64_t C_in, int64_t H, int64_t W,
    int64_t kH, int64_t kW,
    int64_t stride_h, int64_t stride_w,
    int64_t pad_h, int64_t pad_w,
    int64_t dil_h, int64_t dil_w,
    int64_t H_out, int64_t W_out,
    int64_t K, int64_t K_words) {

    const int64_t warp_id = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t total_rows = B * H_out * W_out;
    const int64_t total_words = total_rows * K_words;
    if (warp_id >= total_words) return;

    const int64_t row = warp_id / K_words;
    const int64_t word = warp_id % K_words;
    const int64_t k_idx = word * 32 + lane;

    const int64_t HW_out = H_out * W_out;
    const int64_t b = row / HW_out;
    const int64_t rem_hw = row % HW_out;
    const int64_t oh = rem_hw / W_out;
    const int64_t ow = rem_hw % W_out;

    int bit = 0;
    if (k_idx < K) {
        const int64_t s = k_idx / C_in;
        const int64_t c = k_idx % C_in;
        const int64_t kh = s / kW;
        const int64_t kw = s % kW;

        const int64_t ih = oh * stride_h - pad_h + kh * dil_h;
        const int64_t iw = ow * stride_w - pad_w + kw * dil_w;

        if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
            float val = input[((b * C_in + c) * H + ih) * W + iw];
            bit = (val >= 0.0f) ? 1 : 0;
        } else {
            bit = 1;
        }
    }

    uint32_t packed = __ballot_sync(0xFFFFFFFFu, bit);
    if (lane == 0) {
        col_packed[row * K_words + word] = packed;
    }
}

__global__ void weight_spatial_sums_kernel(
    const uint32_t* __restrict__ w_packed,
    int32_t* __restrict__ w_sums,
    int64_t C_out, int64_t C_in, int64_t spatial, int64_t K_words) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= C_out * spatial) return;
    const int64_t o = idx / spatial;
    const int64_t s = idx % spatial;
    const uint32_t* w_row = w_packed + o * K_words;
    const int64_t bit_start = s * C_in;

    int32_t ones = 0;
    if ((C_in & 31) == 0) {
        const int64_t c_words = C_in >> 5;
        const uint32_t* blk = w_row + s * c_words;
        for (int64_t cw = 0; cw < c_words; ++cw) {
            ones += __popc(blk[cw]);
        }
    } else {
        for (int64_t c = 0; c < C_in; ++c) {
            const int64_t bi = bit_start + c;
            ones += static_cast<int32_t>((w_row[bi >> 5] >> (bi & 31)) & 1u);
        }
    }
    w_sums[idx] = 2 * ones - static_cast<int32_t>(C_in);
}

// Coalesced 32x32 shared-memory transpose [B, HW_out, C_out] -> [B, C_out, HW_out]
// + exact border zero-padding correction!
__global__ void conv_epilogue_transpose_coalesced_kernel(
    const float* __restrict__ out_nhwc,
    float* __restrict__ output,
    const int32_t* __restrict__ w_sums,
    const float* __restrict__ alpha,
    int64_t B, int64_t C_out, int64_t H, int64_t W,
    int64_t H_out, int64_t W_out,
    int64_t kH, int64_t kW,
    int64_t stride_h, int64_t stride_w,
    int64_t pad_h, int64_t pad_w,
    int64_t dil_h, int64_t dil_w,
    bool has_padding) {

    __shared__ float tile[32][33]; // [hw_loc][c_loc]

    const int tx = threadIdx.x; // 0..31
    const int ty = threadIdx.y; // 0..7
    const int64_t b = blockIdx.z;
    const int64_t c_base = static_cast<int64_t>(blockIdx.x) * 32;
    const int64_t hw_base = static_cast<int64_t>(blockIdx.y) * 32;
    const int64_t HW_out = H_out * W_out;

    // 1. Coalesced read from out_nhwc [b, hw, c] across c (tx = 0..31)
    const int64_t c_read = c_base + tx;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int hw_loc = ty + r * 8;
        const int64_t hw = hw_base + hw_loc;
        float val = 0.0f;
        if (hw < HW_out && c_read < C_out) {
            val = out_nhwc[(b * HW_out + hw) * C_out + c_read];
            if (has_padding) {
                const int64_t oh = hw / W_out;
                const int64_t ow = hw % W_out;
                const int64_t ih_min = oh * stride_h - pad_h;
                const int64_t ih_max = ih_min + (kH - 1) * dil_h;
                const int64_t iw_min = ow * stride_w - pad_w;
                const int64_t iw_max = iw_min + (kW - 1) * dil_w;
                if (ih_min < 0 || ih_max >= H || iw_min < 0 || iw_max >= W) {
                    const int64_t spatial = kH * kW;
                    int32_t corr = 0;
                    for (int64_t kh = 0; kh < kH; ++kh) {
                        const int64_t ih = ih_min + kh * dil_h;
                        for (int64_t kw = 0; kw < kW; ++kw) {
                            const int64_t iw = iw_min + kw * dil_w;
                            if (ih < 0 || ih >= H || iw < 0 || iw >= W) {
                                corr += w_sums[c_read * spatial + kh * kW + kw];
                            }
                        }
                    }
                    const float al = alpha ? alpha[c_read] : 1.0f;
                    val -= al * static_cast<float>(corr);
                }
            }
        }
        tile[hw_loc][tx] = val;
    }
    __syncthreads();

    // 2. Coalesced write to output [b, c, hw] across hw (tx = 0..31)
    const int64_t hw_write = hw_base + tx;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int c_loc = ty + r * 8;
        const int64_t c_out = c_base + c_loc;
        if (c_out < C_out && hw_write < HW_out) {
            output[(b * C_out + c_out) * HW_out + hw_write] = tile[tx][c_loc];
        }
    }
}

} // anonymous namespace

void bconv2d_forward_cuda(
    const float* input,
    const uint32_t* w_packed,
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
    const int64_t M = B * HW_out;
    const int64_t K = C_in * kH * kW;
    const int64_t K_words = num_words_u32(K);
    if (M == 0 || C_out == 0) return;

    auto stream = c10::cuda::getCurrentCUDAStream();
    auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    auto opts_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    const bool has_padding = (pad_h > 0 || pad_w > 0);
    const bool aligned_cin = ((C_in & 31) == 0);
    const bool is_1x1_direct = (kH == 1 && kW == 1 && stride_h == 1 && stride_w == 1 && !has_padding);

    torch::Tensor col_packed;
    if (aligned_cin) {
        const int64_t c_words = C_in >> 5;
        auto in_packed = torch::empty({B * HW_in, c_words}, opts_i32);
        dim3 block(32, 8);
        dim3 grid(
            static_cast<unsigned int>((HW_in + 31) / 32),
            static_cast<unsigned int>(c_words),
            static_cast<unsigned int>(B));
        pack_nchw_to_nhwc_coalesced_kernel<<<grid, block, 0, stream>>>(
            input,
            reinterpret_cast<uint32_t*>(in_packed.data_ptr<int32_t>()),
            B, C_in, HW_in, c_words);

        if (is_1x1_direct) {
            // Zero-copy 1x1 conv fast path!
            col_packed = in_packed;
        } else {
            col_packed = torch::empty({M, K_words}, opts_i32);
            constexpr int THREADS = 256;
            const int64_t total = M * K_words;
            const int64_t blocks = (total + THREADS - 1) / THREADS;
            word_im2col_kernel<<<static_cast<unsigned int>(blocks), THREADS, 0, stream>>>(
                reinterpret_cast<const uint32_t*>(in_packed.data_ptr<int32_t>()),
                reinterpret_cast<uint32_t*>(col_packed.data_ptr<int32_t>()),
                B, H, W, c_words, kH, kW,
                stride_h, stride_w, pad_h, pad_w, dil_h, dil_w,
                H_out, W_out, K_words);
        }
    } else {
        col_packed = torch::empty({M, K_words}, opts_i32);
        constexpr int THREADS = 256;
        constexpr int WARPS_PER_BLOCK = THREADS / 32;
        const int64_t total_words = M * K_words;
        const int64_t blocks = (total_words + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
        bit_im2col_general_kernel<<<static_cast<unsigned int>(blocks), THREADS, 0, stream>>>(
            input,
            reinterpret_cast<uint32_t*>(col_packed.data_ptr<int32_t>()),
            B, C_in, H, W, kH, kW, stride_h, stride_w, pad_h, pad_w, dil_h, dil_w,
            H_out, W_out, K, K_words);
    }

    // 2. Shared-memory tiled XNOR-POPCNT GEMM
    auto out_nhwc = torch::empty({M, C_out}, opts_f32);
    bgemm_cuda(
        reinterpret_cast<const uint32_t*>(col_packed.data_ptr<int32_t>()),
        w_packed,
        out_nhwc.data_ptr<float>(),
        alpha, bias,
        M, C_out, K);

    // 3. Coalesced shared-memory transpose + exact zero-padding border correction
    torch::Tensor w_sums;
    const int32_t* w_sums_ptr = nullptr;
    if (has_padding) {
        const int64_t spatial = kH * kW;
        w_sums = torch::empty({C_out * spatial}, opts_i32);
        constexpr int THREADS = 256;
        const int64_t blocks = (C_out * spatial + THREADS - 1) / THREADS;
        weight_spatial_sums_kernel<<<static_cast<unsigned int>(blocks), THREADS, 0, stream>>>(
            w_packed, w_sums.data_ptr<int32_t>(), C_out, C_in, spatial, K_words);
        w_sums_ptr = w_sums.data_ptr<int32_t>();
    }

    {
        dim3 block(32, 8);
        dim3 grid(
            static_cast<unsigned int>((C_out + 31) / 32),
            static_cast<unsigned int>((HW_out + 31) / 32),
            static_cast<unsigned int>(B));
        conv_epilogue_transpose_coalesced_kernel<<<grid, block, 0, stream>>>(
            out_nhwc.data_ptr<float>(), output, w_sums_ptr, alpha,
            B, C_out, H, W, H_out, W_out, kH, kW,
            stride_h, stride_w, pad_h, pad_w, dil_h, dil_w, has_padding);
    }
}

} // namespace kernels
} // namespace bitorch
