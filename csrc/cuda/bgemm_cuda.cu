#include "bitorch/kernels.h"

#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>

namespace bitorch {
namespace kernels {

namespace {

// High-performance shared-memory tiled, 4x4 register-blocked XNOR-POPCNT GEMM
// Block computes 64x64 output tile using 16x16 = 256 threads (each thread computes 4x4 outputs).
// Uses __popc() on uint32_t words -> 32 MACs per single hardware instruction!
constexpr int BM = 64;
constexpr int BN = 64;
constexpr int BK = 16; // 16 uint32_t = 512 binary MACs per shared-memory tile
constexpr int TM = 4;
constexpr int TN = 4;

__global__ void bgemm_tiled_kernel(
    const uint32_t* __restrict__ A,
    const uint32_t* __restrict__ B,
    float* __restrict__ C,
    const float* __restrict__ alpha,
    const float* __restrict__ bias,
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t K_words) {

    // +1 padding avoids shared-memory bank conflicts
    __shared__ uint32_t As[BM][BK + 1];
    __shared__ uint32_t Bs[BN][BK + 1];

    const int tx = threadIdx.x; // 0..15
    const int ty = threadIdx.y; // 0..15
    const int tid = ty * 16 + tx; // 0..255

    const int64_t block_m = static_cast<int64_t>(blockIdx.y) * BM;
    const int64_t block_n = static_cast<int64_t>(blockIdx.x) * BN;

    int32_t acc[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < TN; ++j)
            acc[i][j] = 0;

    // Cooperative load indices: 256 threads load 64x16 = 1024 uint32_t (4 loads per thread)
    const int load_col = tid & 15;       // 0..15 (BK)
    const int load_row_base = tid >> 4;  // 0..15 (stride 16 -> 4 iterations cover 64 rows)

    for (int64_t k0 = 0; k0 < K_words; k0 += BK) {
        const int64_t k_idx = k0 + load_col;
        const bool k_valid = (k_idx < K_words);

        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row_s = load_row_base + r * 16;
            const int64_t gm = block_m + row_s;
            const int64_t gn = block_n + row_s;
            As[row_s][load_col] = (gm < M && k_valid) ? A[gm * K_words + k_idx] : 0u;
            Bs[row_s][load_col] = (gn < N && k_valid) ? B[gn * K_words + k_idx] : 0u;
        }
        __syncthreads();

        const int row_base = ty * TM;
        const int col_base = tx * TN;

        if (block_m + row_base < M) {  // small batches leave most row groups empty
            #pragma unroll
            for (int k = 0; k < BK; ++k) {
                uint32_t a_reg[TM];
                uint32_t b_reg[TN];

                #pragma unroll
                for (int i = 0; i < TM; ++i) a_reg[i] = As[row_base + i][k];
                #pragma unroll
                for (int j = 0; j < TN; ++j) b_reg[j] = Bs[col_base + j][k];

                #pragma unroll
                for (int i = 0; i < TM; ++i) {
                    #pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        acc[i][j] += __popc(a_reg[i] ^ b_reg[j]);
                    }
                }
            }
        }
        __syncthreads();
    }

    const float Kf = static_cast<float>(K);
    const int row_base = ty * TM;
    const int col_base = tx * TN;

    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int64_t gm = block_m + row_base + i;
        if (gm < M) {
            #pragma unroll
            for (int j = 0; j < TN; ++j) {
                const int64_t gn = block_n + col_base + j;
                if (gn < N) {
                    const float al = alpha ? alpha[gn] : 1.0f;
                    const float bi = bias ? bias[gn] : 0.0f;
                    C[gm * N + gn] = (Kf - 2.0f * static_cast<float>(acc[i][j])) * al + bi;
                }
            }
        }
    }
}

} // anonymous namespace

void bgemm_cuda(
    const uint32_t* A_packed,
    const uint32_t* B_packed,
    float* C,
    const float* alpha,
    const float* bias,
    int64_t M,
    int64_t N,
    int64_t K) {
    if (M == 0 || N == 0) return;
    const int64_t K_words = num_words_u32(K);

    dim3 block(16, 16);
    dim3 grid(
        static_cast<unsigned int>((N + BN - 1) / BN),
        static_cast<unsigned int>((M + BM - 1) / BM));

    auto stream = c10::cuda::getCurrentCUDAStream();
    bgemm_tiled_kernel<<<grid, block, 0, stream>>>(
        A_packed, B_packed, C, alpha, bias, M, N, K, K_words);
}

} // namespace kernels
} // namespace bitorch
