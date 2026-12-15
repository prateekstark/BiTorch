#include "bitorch/kernels.h"

#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include <cmath>

namespace bitorch {
namespace kernels {

namespace {

// Warp-ballot bit packing: each warp (32 threads) packs 32 consecutive floats -> 1 uint32_t
__global__ void pack_bits_kernel(
    const float* __restrict__ input,
    uint32_t* __restrict__ output,
    int64_t rows,
    int64_t cols,
    int64_t k_words) {
    const int64_t warp_id = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t total_words = rows * k_words;
    if (warp_id >= total_words) return;

    const int64_t row = warp_id / k_words;
    const int64_t word = warp_id % k_words;
    const int64_t col = word * 32 + lane;

    int bit = 0;
    if (col < cols) {
        bit = (input[row * cols + col] >= 0.0f) ? 1 : 0;
    }
    uint32_t packed = __ballot_sync(0xFFFFFFFFu, bit);
    if (lane == 0) {
        output[row * k_words + word] = packed;
    }
}

// Fused pack + L1 alpha: 1 block (up to 256 threads = 8 warps) per row
__global__ void pack_bits_with_alpha_kernel(
    const float* __restrict__ input,
    uint32_t* __restrict__ output,
    float* __restrict__ alpha,
    int64_t rows,
    int64_t cols,
    int64_t k_words) {
    const int64_t row = blockIdx.x;
    if (row >= rows) return;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp_in_block = tid >> 5;
    const int num_warps = blockDim.x >> 5;

    const float* in_row = input + row * cols;
    uint32_t* out_row = output + row * k_words;

    float local_abs_sum = 0.0f;

    for (int64_t w = warp_in_block; w < k_words; w += num_warps) {
        const int64_t col = w * 32 + lane;
        int bit = 0;
        if (col < cols) {
            float v = in_row[col];
            local_abs_sum += fabsf(v);
            bit = (v >= 0.0f) ? 1 : 0;
        }
        uint32_t packed = __ballot_sync(0xFFFFFFFFu, bit);
        if (lane == 0) {
            out_row[w] = packed;
        }
    }

    // Warp reduction for local_abs_sum
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_abs_sum += __shfl_down_sync(0xFFFFFFFFu, local_abs_sum, offset);
    }

    __shared__ float warp_sums[32];
    if (lane == 0) {
        warp_sums[warp_in_block] = local_abs_sum;
    }
    __syncthreads();

    if (warp_in_block == 0) {
        float sum = (lane < num_warps) ? warp_sums[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum += __shfl_down_sync(0xFFFFFFFFu, sum, offset);
        }
        if (lane == 0) {
            alpha[row] = (cols > 0) ? (sum / static_cast<float>(cols)) : 0.0f;
        }
    }
}

__global__ void unpack_bits_kernel(
    const uint32_t* __restrict__ input,
    float* __restrict__ output,
    int64_t rows,
    int64_t cols,
    int64_t k_words) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = rows * cols;
    if (idx >= total) return;

    const int64_t row = idx / cols;
    const int64_t col = idx % cols;
    const uint32_t word = input[row * k_words + (col >> 5)];
    output[idx] = ((word >> (col & 31)) & 1u) ? 1.0f : -1.0f;
}

} // anonymous namespace

void pack_bits_cuda(
    const float* input,
    uint32_t* output,
    int64_t rows,
    int64_t cols) {
    const int64_t k_words = num_words_u32(cols);
    const int64_t total_words = rows * k_words;
    if (total_words == 0) return;

    constexpr int THREADS = 256; // 8 warps per block
    constexpr int WARPS_PER_BLOCK = THREADS / 32;
    const int64_t blocks = (total_words + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    auto stream = c10::cuda::getCurrentCUDAStream();
    pack_bits_kernel<<<static_cast<unsigned int>(blocks), THREADS, 0, stream>>>(
        input, output, rows, cols, k_words);
}

void pack_bits_with_alpha_cuda(
    const float* input,
    uint32_t* output,
    float* alpha,
    int64_t rows,
    int64_t cols) {
    if (rows == 0) return;
    const int64_t k_words = num_words_u32(cols);
    constexpr int THREADS = 256;
    auto stream = c10::cuda::getCurrentCUDAStream();
    pack_bits_with_alpha_kernel<<<static_cast<unsigned int>(rows), THREADS, 0, stream>>>(
        input, output, alpha, rows, cols, k_words);
}

void unpack_bits_cuda(
    const uint32_t* input,
    float* output,
    int64_t rows,
    int64_t cols) {
    const int64_t total = rows * cols;
    if (total == 0) return;
    const int64_t k_words = num_words_u32(cols);
    constexpr int THREADS = 256;
    const int64_t blocks = (total + THREADS - 1) / THREADS;
    auto stream = c10::cuda::getCurrentCUDAStream();
    unpack_bits_kernel<<<static_cast<unsigned int>(blocks), THREADS, 0, stream>>>(
        input, output, rows, cols, k_words);
}

} // namespace kernels
} // namespace bitorch
