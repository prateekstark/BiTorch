#include <cstdint>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>

namespace bitorch {
namespace kernels {

namespace {

// Fast W1A32 CUDA kernel (FP32 A [M, K] x 1-bit packed B [N, ceil(K/32)]):
// Each block computes a 16x64 output tile using 16x16=256 threads (each thread computes 4 outputs along N).
// Loads 32 FP32 activations into shared memory per tile and unpacks 32 binary weights from 1 uint32_t!
constexpr int W1_BM = 16;
constexpr int W1_BN = 64;
constexpr int W1_BK = 32; // 1 uint32_t of weights = 32 binary weights!

__device__ __forceinline__ float apply_sign_bit(float val, uint32_t bit) {
    // bit == 1 -> +val; bit == 0 -> -val
    uint32_t sign_xor = (bit ^ 1u) << 31;
    return __uint_as_float(__float_as_uint(val) ^ sign_xor);
}

__global__ void w1a32_gemm_kernel(
    const float* __restrict__ A,
    const uint32_t* __restrict__ B_packed,
    float* __restrict__ C,
    const float* __restrict__ alpha,
    const float* __restrict__ bias,
    int64_t M, int64_t N, int64_t K, int64_t K_words) {

    __shared__ float As[W1_BM][W1_BK + 1];

    const int tx = threadIdx.x; // 0..15 (along N/4)
    const int ty = threadIdx.y; // 0..15 (along M)
    const int64_t gm = static_cast<int64_t>(blockIdx.y) * W1_BM + ty;
    const int64_t gn_base = static_cast<int64_t>(blockIdx.x) * W1_BN + tx * 4;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (int64_t kw = 0; kw < K_words; ++kw) {
        const int64_t k_base = kw * 32;
        // Cooperative load of As[16][32]: each thread loads 2 floats
        const int k0 = tx * 2;
        const int k1 = k0 + 1;
        As[ty][k0] = (gm < M && k_base + k0 < K) ? A[gm * K + k_base + k0] : 0.0f;
        As[ty][k1] = (gm < M && k_base + k1 < K) ? A[gm * K + k_base + k1] : 0.0f;
        __syncthreads();

        uint32_t w0 = (gn_base + 0 < N) ? B_packed[(gn_base + 0) * K_words + kw] : 0u;
        uint32_t w1 = (gn_base + 1 < N) ? B_packed[(gn_base + 1) * K_words + kw] : 0u;
        uint32_t w2 = (gn_base + 2 < N) ? B_packed[(gn_base + 2) * K_words + kw] : 0u;
        uint32_t w3 = (gn_base + 3 < N) ? B_packed[(gn_base + 3) * K_words + kw] : 0u;

        const int valid_k = (k_base + 32 <= K) ? 32 : static_cast<int>(K - k_base);
        if (gm >= M) {
            // Row past the end of a small batch: nothing to accumulate.
        } else if (valid_k == 32) {
            #pragma unroll
            for (int bit = 0; bit < 32; ++bit) {
                float a = As[ty][bit];
                acc0 += apply_sign_bit(a, (w0 >> bit) & 1u);
                acc1 += apply_sign_bit(a, (w1 >> bit) & 1u);
                acc2 += apply_sign_bit(a, (w2 >> bit) & 1u);
                acc3 += apply_sign_bit(a, (w3 >> bit) & 1u);
            }
        } else {
            for (int bit = 0; bit < valid_k; ++bit) {
                float a = As[ty][bit];
                acc0 += apply_sign_bit(a, (w0 >> bit) & 1u);
                acc1 += apply_sign_bit(a, (w1 >> bit) & 1u);
                acc2 += apply_sign_bit(a, (w2 >> bit) & 1u);
                acc3 += apply_sign_bit(a, (w3 >> bit) & 1u);
            }
        }
        __syncthreads();
    }

    if (gm < M) {
        float accs[4] = {acc0, acc1, acc2, acc3};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int64_t gn = gn_base + j;
            if (gn < N) {
                const float al = alpha ? alpha[gn] : 1.0f;
                const float bi = bias ? bias[gn] : 0.0f;
                C[gm * N + gn] = accs[j] * al + bi;
            }
        }
    }
}

} // anonymous namespace

void w1a32_gemm_cuda(
    const float* A,
    const uint32_t* B_packed,
    float* C,
    const float* alpha,
    const float* bias,
    int64_t M,
    int64_t N,
    int64_t K) {
    if (M == 0 || N == 0) return;
    const int64_t K_words = (K + 31) / 32;
    dim3 block(16, 16);
    dim3 grid(
        static_cast<unsigned int>((N + W1_BN - 1) / W1_BN),
        static_cast<unsigned int>((M + W1_BM - 1) / W1_BM));
    auto stream = c10::cuda::getCurrentCUDAStream();
    w1a32_gemm_kernel<<<grid, block, 0, stream>>>(
        A, B_packed, C, alpha, bias, M, N, K, K_words);
}

} // namespace kernels
} // namespace bitorch
