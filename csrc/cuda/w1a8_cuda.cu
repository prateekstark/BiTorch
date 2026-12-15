#include <cstdint>
#include <cmath>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>

namespace bitorch {
namespace kernels {

namespace {

// Per-row AbsMax symmetric INT8 quantization on CUDA (1 block per row)
__global__ void quantize_rows_int8_cuda_kernel(
    const float* __restrict__ A,
    int8_t* __restrict__ Q,
    float* __restrict__ scales,
    int64_t M,
    int64_t K) {
    const int64_t row = blockIdx.x;
    if (row >= M) return;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int num_warps = blockDim.x >> 5;

    const float* a_row = A + row * K;
    float local_max = 0.0f;
    for (int64_t k = tid; k < K; k += blockDim.x) {
        local_max = fmaxf(local_max, fabsf(a_row[k]));
    }
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xFFFFFFFFu, local_max, off));
    }
    __shared__ float warp_max[32];
    if (lane == 0) warp_max[warp] = local_max;
    __syncthreads();

    __shared__ float row_inv_s;
    if (warp == 0) {
        float mval = (lane < num_warps) ? warp_max[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            mval = fmaxf(mval, __shfl_down_sync(0xFFFFFFFFu, mval, off));
        }
        if (lane == 0) {
            scales[row] = (mval > 1e-8f) ? (mval / 127.0f) : 1.0f;
            row_inv_s = (mval > 1e-8f) ? (127.0f / mval) : 0.0f;
        }
    }
    __syncthreads();

    const float inv_s = row_inv_s;
    int8_t* q_row = Q + row * K;
    for (int64_t k = tid; k < K; k += blockDim.x) {
        float v = rintf(a_row[k] * inv_s);
        v = fmaxf(-127.0f, fminf(127.0f, v));
        q_row[k] = static_cast<int8_t>(v);
    }
}

constexpr int W1A8_BM = 16;
constexpr int W1A8_BN = 64;
constexpr int W1A8_BK = 32;

__global__ void w1a8_gemm_cuda_kernel(
    const int8_t* __restrict__ Q,
    const float* __restrict__ act_scales,
    const uint32_t* __restrict__ B_packed,
    float* __restrict__ C,
    const float* __restrict__ alpha,
    const float* __restrict__ bias,
    int64_t M, int64_t N, int64_t K, int64_t K_words) {

    __shared__ int8_t Qs[W1A8_BM][W1A8_BK + 4];

    const int tx = threadIdx.x; // 0..15
    const int ty = threadIdx.y; // 0..15
    const int64_t gm = static_cast<int64_t>(blockIdx.y) * W1A8_BM + ty;
    const int64_t gn_base = static_cast<int64_t>(blockIdx.x) * W1A8_BN + tx * 4;

    int32_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;

    for (int64_t kw = 0; kw < K_words; ++kw) {
        const int64_t k_base = kw * 32;
        const int k0 = tx * 2;
        const int k1 = k0 + 1;
        Qs[ty][k0] = (gm < M && k_base + k0 < K) ? Q[gm * K + k_base + k0] : int8_t(0);
        Qs[ty][k1] = (gm < M && k_base + k1 < K) ? Q[gm * K + k_base + k1] : int8_t(0);
        __syncthreads();

        uint32_t w0 = (gn_base + 0 < N) ? B_packed[(gn_base + 0) * K_words + kw] : 0u;
        uint32_t w1 = (gn_base + 1 < N) ? B_packed[(gn_base + 1) * K_words + kw] : 0u;
        uint32_t w2 = (gn_base + 2 < N) ? B_packed[(gn_base + 2) * K_words + kw] : 0u;
        uint32_t w3 = (gn_base + 3 < N) ? B_packed[(gn_base + 3) * K_words + kw] : 0u;

        const int valid_k = (k_base + 32 <= K) ? 32 : static_cast<int>(K - k_base);
        if (valid_k == 32) {
            #pragma unroll
            for (int bit = 0; bit < 32; ++bit) {
                int32_t qv = static_cast<int32_t>(Qs[ty][bit]);
                acc0 += ((w0 >> bit) & 1u) ? qv : -qv;
                acc1 += ((w1 >> bit) & 1u) ? qv : -qv;
                acc2 += ((w2 >> bit) & 1u) ? qv : -qv;
                acc3 += ((w3 >> bit) & 1u) ? qv : -qv;
            }
        } else {
            for (int bit = 0; bit < valid_k; ++bit) {
                int32_t qv = static_cast<int32_t>(Qs[ty][bit]);
                acc0 += ((w0 >> bit) & 1u) ? qv : -qv;
                acc1 += ((w1 >> bit) & 1u) ? qv : -qv;
                acc2 += ((w2 >> bit) & 1u) ? qv : -qv;
                acc3 += ((w3 >> bit) & 1u) ? qv : -qv;
            }
        }
        __syncthreads();
    }

    if (gm < M) {
        const float sm = act_scales[gm];
        int32_t accs[4] = {acc0, acc1, acc2, acc3};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int64_t gn = gn_base + j;
            if (gn < N) {
                const float al = alpha ? alpha[gn] : 1.0f;
                const float bi = bias ? bias[gn] : 0.0f;
                C[gm * N + gn] = static_cast<float>(accs[j]) * (sm * al) + bi;
            }
        }
    }
}

} // anonymous namespace

void w1a8_gemm_cuda(
    const float* A,
    int8_t* Q_scratch,
    float* scales_scratch,
    const uint32_t* B_packed,
    float* C,
    const float* alpha,
    const float* bias,
    int64_t M,
    int64_t N,
    int64_t K) {
    if (M == 0 || N == 0) return;
    const int64_t K_words = (K + 31) / 32;
    auto stream = c10::cuda::getCurrentCUDAStream();

    quantize_rows_int8_cuda_kernel<<<static_cast<unsigned int>(M), 256, 0, stream>>>(
        A, Q_scratch, scales_scratch, M, K);

    dim3 block(16, 16);
    dim3 grid(
        static_cast<unsigned int>((N + W1A8_BN - 1) / W1A8_BN),
        static_cast<unsigned int>((M + W1A8_BM - 1) / W1A8_BM));
    w1a8_gemm_cuda_kernel<<<grid, block, 0, stream>>>(
        Q_scratch, scales_scratch, B_packed, C, alpha, bias, M, N, K, K_words);
}

} // namespace kernels
} // namespace bitorch
