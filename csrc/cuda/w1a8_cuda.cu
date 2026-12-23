#include <cstdint>
#include <cmath>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>

namespace bitorch {
namespace kernels {

namespace {

// Per-row AbsMax symmetric INT8 quantization (1 block per row), written as 8 bit planes:
// bit k of planes[row][i][word] is bit i of the two's complement q[row][32 * word + k].
__global__ void quantize_to_planes_kernel(
    const float* __restrict__ A,
    uint32_t* __restrict__ planes,
    int32_t* __restrict__ q_sums,
    float* __restrict__ scales,
    int64_t K,
    int64_t K_words) {
    const int64_t row = blockIdx.x;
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
    float mval = 0.0f;
    for (int w = 0; w < num_warps; ++w) mval = fmaxf(mval, warp_max[w]);
    const float inv_s = (mval > 1e-8f) ? (127.0f / mval) : 0.0f;

    int32_t sum = 0;
    uint32_t* out = planes + row * 8 * K_words;
    for (int64_t w = warp; w < K_words; w += num_warps) {
        const int64_t k = w * 32 + lane;
        int32_t q = 0;
        if (k < K) {
            q = static_cast<int32_t>(fmaxf(-127.0f, fminf(127.0f, rintf(a_row[k] * inv_s))));
        }
        sum += q;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t bits = __ballot_sync(0xFFFFFFFFu, (q >> i) & 1);
            if (lane == 0) out[i * K_words + w] = bits;
        }
    }
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xFFFFFFFFu, sum, off);
    __shared__ int32_t warp_sum[32];
    if (lane == 0) warp_sum[warp] = sum;
    __syncthreads();
    if (tid == 0) {
        int32_t total = 0;
        for (int w = 0; w < num_warps; ++w) total += warp_sum[w];
        q_sums[row] = total;
        scales[row] = (mval > 1e-8f) ? (mval / 127.0f) : 1.0f;
    }
}

// Each block computes 8 rows x 64 outputs. With weights s = 2w - 1 in {-1, +1},
//     sum_k q_k s_k = 2 * sum_i c_i * popc(plane_i & w) - sum_k q_k,   c = {1, 2, ..., 64, -128}.
// Threads: tx picks 4 outputs, ty picks a row and its low (even ty) or high (odd ty) 4 planes.
constexpr int BM = 8;
constexpr int BN = 64;
constexpr int BK = 16; // uint32_t words per shared-memory tile

__global__ void w1a8_planes_gemm_kernel(
    const uint32_t* __restrict__ planes,
    const int32_t* __restrict__ q_sums,
    const float* __restrict__ act_scales,
    const uint32_t* __restrict__ B,
    float* __restrict__ C,
    const float* __restrict__ alpha,
    const float* __restrict__ bias,
    int64_t M, int64_t N, int64_t K_words) {

    // +1 padding avoids shared-memory bank conflicts
    __shared__ uint32_t As[BM * 8][BK + 1];
    __shared__ uint32_t Bs[BN][BK + 1];
    __shared__ int32_t high[BM][BN];

    const int tx = threadIdx.x; // 0..15
    const int ty = threadIdx.y; // 0..15
    const int tid = ty * 16 + tx;
    const int64_t block_m = static_cast<int64_t>(blockIdx.y) * BM;
    const int64_t block_n = static_cast<int64_t>(blockIdx.x) * BN;
    const int64_t gm = block_m + (ty >> 1);
    const bool is_high = ty & 1;

    int32_t acc[4] = {0, 0, 0, 0};     // planes 0-2 of this thread's group, weighted 1, 2, 4
    int32_t top[4] = {0, 0, 0, 0};     // plane 3 of the group (weight +8, or -8 for the sign plane)

    for (int64_t k0 = 0; k0 < K_words; k0 += BK) {
        const int col = tid & 15;
        const int64_t k = k0 + col;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row_s = (tid >> 4) + r * 16;
            const int64_t a_row = block_m * 8 + row_s;
            const int64_t gn = block_n + row_s;
            As[row_s][col] = (k < K_words && a_row < M * 8) ? planes[a_row * K_words + k] : 0u;
            Bs[row_s][col] = (k < K_words && gn < N) ? B[gn * K_words + k] : 0u;
        }
        __syncthreads();
        if (gm < M) {
            #pragma unroll
            for (int w = 0; w < BK; ++w) {
                uint32_t a[4], b[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) a[i] = As[ty * 4 + i][w];
                #pragma unroll
                for (int j = 0; j < 4; ++j) b[j] = Bs[tx * 4 + j][w];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[j] += __popc(a[0] & b[j]);
                    acc[j] += __popc(a[1] & b[j]) << 1;
                    acc[j] += __popc(a[2] & b[j]) << 2;
                    top[j] += __popc(a[3] & b[j]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (is_high) high[ty >> 1][tx * 4 + j] = (acc[j] - top[j] * 8) * 16;
    }
    __syncthreads();
    if (is_high || gm >= M) return;

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int64_t gn = block_n + tx * 4 + j;
        if (gn < N) {
            const int32_t dot = 2 * (acc[j] + top[j] * 8 + high[ty >> 1][tx * 4 + j]) - q_sums[gm];
            const float al = alpha ? alpha[gn] : 1.0f;
            const float bi = bias ? bias[gn] : 0.0f;
            C[gm * N + gn] = static_cast<float>(dot) * (act_scales[gm] * al) + bi;
        }
    }
}

} // anonymous namespace

void w1a8_gemm_cuda(
    const float* A,
    uint32_t* planes_scratch,
    int32_t* q_sums_scratch,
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

    quantize_to_planes_kernel<<<static_cast<unsigned int>(M), 256, 0, stream>>>(
        A, planes_scratch, q_sums_scratch, scales_scratch, K, K_words);

    dim3 block(16, 16);
    dim3 grid(
        static_cast<unsigned int>((N + BN - 1) / BN),
        static_cast<unsigned int>((M + BM - 1) / BM));
    w1a8_planes_gemm_kernel<<<grid, block, 0, stream>>>(
        planes_scratch, q_sums_scratch, scales_scratch, B_packed, C, alpha, bias, M, N, K_words);
}

} // namespace kernels
} // namespace bitorch
