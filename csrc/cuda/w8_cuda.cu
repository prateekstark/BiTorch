#include <cstdint>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>

namespace bitorch {
namespace kernels {

namespace {

constexpr int kLanes = 32;        // weight rows per panel, one per thread of a warp
constexpr int kWarps = 8;         // panels per block
constexpr int kTile = 1024;       // activations held in shared memory at a time

// One warp computes the 32 outputs of a panel. Word w of the panel is 32 consecutive uint32
// (4 weights of each row), so every weight load of a warp is one contiguous 128-byte segment.
__global__ void w8_gemm_kernel(
    const float* __restrict__ A,
    const uint32_t* __restrict__ W,
    const float* __restrict__ scale,
    float* __restrict__ C,
    int64_t N, int64_t K, int64_t K_words, int64_t panels) {
    __shared__ float x[kTile];
    const int tid = threadIdx.x;
    const int lane = tid & (kLanes - 1);
    const int64_t m = blockIdx.y;
    const int64_t panel = static_cast<int64_t>(blockIdx.x) * kWarps + (tid / kLanes);
    const int64_t n = panel * kLanes + lane;
    const float* a = A + m * K;
    const uint32_t* w = W + panel * K_words * kLanes + lane;

    float acc = 0.0f;
    for (int64_t k0 = 0; k0 < K; k0 += kTile) {
        for (int i = tid; i < kTile; i += kWarps * kLanes) {
            x[i] = k0 + i < K ? a[k0 + i] : 0.0f;
        }
        __syncthreads();
        if (panel < panels) {
            const int64_t w0 = k0 / 4;
            const int words = static_cast<int>(K_words - w0 < kTile / 4 ? K_words - w0 : kTile / 4);
            for (int i = 0; i < words; ++i) {
                const uint32_t v = w[(w0 + i) * kLanes];
                acc += static_cast<float>(static_cast<int8_t>(v)) * x[4 * i];
                acc += static_cast<float>(static_cast<int8_t>(v >> 8)) * x[4 * i + 1];
                acc += static_cast<float>(static_cast<int8_t>(v >> 16)) * x[4 * i + 2];
                acc += static_cast<float>(static_cast<int8_t>(v >> 24)) * x[4 * i + 3];
            }
        }
        __syncthreads();
    }
    if (n < N) C[m * N + n] = acc * scale[n];
}

} // anonymous namespace

void w8_gemm_cuda(
    const float* A,
    const uint32_t* W,
    const float* scale,
    float* C,
    int64_t M,
    int64_t N,
    int64_t K) {
    if (M == 0 || N == 0) return;
    const int64_t panels = (N + kLanes - 1) / kLanes;
    auto stream = c10::cuda::getCurrentCUDAStream();
    dim3 block(kWarps * kLanes);
    for (int64_t m0 = 0; m0 < M; m0 += 65535) {  // grid dimension limit
        const int64_t rows = M - m0 < 65535 ? M - m0 : 65535;
        dim3 grid(static_cast<unsigned int>((panels + kWarps - 1) / kWarps), static_cast<unsigned int>(rows));
        w8_gemm_kernel<<<grid, block, 0, stream>>>(
            A + m0 * K, W, scale, C + m0 * N, N, K, (K + 3) / 4, panels);
    }
}

} // namespace kernels
} // namespace bitorch
