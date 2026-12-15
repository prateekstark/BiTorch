#include <cstdint>
#include <cmath>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>

namespace bitorch {
namespace kernels {

namespace {

// In-place 1-bit Bop weight flipper on CUDA:
// Each warp (32 threads) updates 32 consecutive weights in a row, updates EMA momentum,
// computes flip mask via __ballot_sync, and XOR-flips the packed uint32_t word in 1 instruction!
__global__ void bop_flip_packed_cuda_kernel(
    uint32_t* __restrict__ w_packed,
    float* __restrict__ momentum,
    const float* __restrict__ delta_w,
    int64_t rows,
    int64_t cols,
    int64_t k_words,
    float gamma,
    float threshold,
    unsigned long long* __restrict__ flip_counter) {

    const int64_t warp_id = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t total_words = rows * k_words;
    if (warp_id >= total_words) return;

    const int64_t row = warp_id / k_words;
    const int64_t word = warp_id % k_words;
    const int64_t col = word * 32 + lane;

    uint32_t cur_word = w_packed[row * k_words + word];
    int do_flip = 0;

    if (col < cols) {
        const int64_t idx = row * cols + col;
        float m = (1.0f - gamma) * momentum[idx] + gamma * delta_w[idx];
        momentum[idx] = m;

        float w_sign = ((cur_word >> lane) & 1u) ? 1.0f : -1.0f;
        if (fabsf(m) >= threshold && (m * w_sign) > 0.0f) {
            do_flip = 1;
        }
    }

    uint32_t flip_mask = __ballot_sync(0xFFFFFFFFu, do_flip);
    if (lane == 0 && flip_mask != 0u) {
        w_packed[row * k_words + word] = cur_word ^ flip_mask;
        atomicAdd(flip_counter, static_cast<unsigned long long>(__popc(flip_mask)));
    }
}

} // anonymous namespace

int64_t bop_flip_packed_cuda(
    uint32_t* w_packed,
    float* momentum,
    const float* delta_w,
    int64_t rows,
    int64_t cols,
    float gamma,
    float threshold) {
    const int64_t k_words = (cols + 31) / 32;
    const int64_t total_words = rows * k_words;
    if (total_words == 0) return 0;

    unsigned long long* d_count = nullptr;
    cudaMalloc(&d_count, sizeof(unsigned long long));
    cudaMemsetAsync(d_count, 0, sizeof(unsigned long long), c10::cuda::getCurrentCUDAStream());

    constexpr int THREADS = 256;
    constexpr int WARPS_PER_BLOCK = THREADS / 32;
    const int64_t blocks = (total_words + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    auto stream = c10::cuda::getCurrentCUDAStream();

    bop_flip_packed_cuda_kernel<<<static_cast<unsigned int>(blocks), THREADS, 0, stream>>>(
        w_packed, momentum, delta_w, rows, cols, k_words, gamma, threshold, d_count);

    unsigned long long h_count = 0;
    cudaMemcpyAsync(&h_count, d_count, sizeof(unsigned long long), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    cudaFree(d_count);
    return static_cast<int64_t>(h_count);
}

} // namespace kernels
} // namespace bitorch
