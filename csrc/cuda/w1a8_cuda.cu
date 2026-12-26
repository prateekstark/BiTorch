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

// ============================================================================
// Small-M (M <= 2) Warp-Cooperative Bit-Plane GEMV Kernel
// Each warp computes 1 output row n across all M activation rows simultaneously.
// Reads B[n, w] ONCE with 100% coalesced 32-lane transactions.
// Zero idle threads, 100% warp utilization on single-token LLM decode!
// ============================================================================
constexpr int W1A8_GEMV_WARPS = 4;

template <int MAX_M>
__global__ void w1a8_planes_gemv_kernel(
    const uint32_t* __restrict__ planes,
    const int32_t* __restrict__ q_sums,
    const float* __restrict__ act_scales,
    const uint32_t* __restrict__ B,
    float* __restrict__ C,
    const float* __restrict__ alpha,
    const float* __restrict__ bias,
    int64_t M, int64_t N, int64_t K_words) {

    const int lane = threadIdx.x; // 0..31
    const int warp = threadIdx.y; // 0..W1A8_GEMV_WARPS-1
    const int64_t n = static_cast<int64_t>(blockIdx.x) * W1A8_GEMV_WARPS + warp;
    if (n >= N) return;

    const uint32_t* b_row = B + n * K_words;
    int32_t acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0;

    for (int64_t w = lane; w < K_words; w += 32) {
        const uint32_t bw = b_row[w];
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const uint32_t* pm = planes + m * 8 * K_words + w;
                int32_t s = __popc(pm[0 * K_words] & bw);
                s += __popc(pm[1 * K_words] & bw) << 1;
                s += __popc(pm[2 * K_words] & bw) << 2;
                s += __popc(pm[3 * K_words] & bw) << 3;
                s += __popc(pm[4 * K_words] & bw) << 4;
                s += __popc(pm[5 * K_words] & bw) << 5;
                s += __popc(pm[6 * K_words] & bw) << 6;
                s -= __popc(pm[7 * K_words] & bw) << 7;
                acc[m] += s;
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                acc[m] += __shfl_down_sync(0xFFFFFFFFu, acc[m], off);
            }
        }
    }

    if (lane == 0) {
        const float al = alpha ? alpha[n] : 1.0f;
        const float bi = bias ? bias[n] : 0.0f;
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const int32_t dot = 2 * acc[m] - q_sums[m];
                C[m * N + n] = static_cast<float>(dot) * (act_scales[m] * al) + bi;
            }
        }
    }
}

// ============================================================================
// Ampere / Ada 1-Bit Tensor Core W1A8 Bit-Plane Kernel (sm_80..sm_89)
// Uses PTX mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.and.popc on
// the 8 bit-planes [M*8, K_words] x B [N, K_words] directly!
// ============================================================================
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && (__CUDA_ARCH__ < 900)
__device__ __forceinline__ void mma_b1_m16n8k256_and_popc(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    int32_t c0, int32_t c1, int32_t c2, int32_t c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.and.popc "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3));
}
#endif

// Each block computes 8 rows (= 64 bit-plane rows) x 64 outputs using 8 warps (256 threads).
// Warp layout: warp_m in 0..3 (each handles 16 bit-plane rows = 2 activation rows x 8 planes),
// warp_n in 0..1 (each handles 32 output columns = 4x m16n8).
constexpr int TC8_BM = 8;   // 8 activation rows -> 64 bit-plane rows
constexpr int TC8_BN = 64;
[[maybe_unused]] constexpr int TC8_BK = 8;   // 8 uint32_t words = 256 bits

__global__ void w1a8_bmma_kernel(
    const uint32_t* __restrict__ planes,
    const int32_t* __restrict__ q_sums,
    const float* __restrict__ act_scales,
    const uint32_t* __restrict__ B,
    float* __restrict__ C,
    const float* __restrict__ alpha,
    const float* __restrict__ bias,
    int64_t M, int64_t N, int64_t K_words) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && (__CUDA_ARCH__ < 900)
    __shared__ uint32_t As[TC8_BM * 8][TC8_BK + 1];
    __shared__ uint32_t Bs[TC8_BN][TC8_BK + 1];
    // Reduction buffer to combine 8 bit-planes per activation row
    __shared__ int32_t plane_acc[TC8_BM * 8][TC8_BN + 1];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp_id >> 1; // 0..3 -> 16 plane rows (2 activation rows)
    const int warp_n = warp_id & 1;  // 0..1 -> 32 cols

    const int64_t block_m = static_cast<int64_t>(blockIdx.y) * TC8_BM;
    const int64_t block_n = static_cast<int64_t>(blockIdx.x) * TC8_BN;

    int32_t acc[4][4] = {};

    const int load_col = tid & 7;
    const int load_row_base = tid >> 3;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;

    for (int64_t k0 = 0; k0 < K_words; k0 += TC8_BK) {
        const int64_t k_idx = k0 + load_col;
        const bool k_valid = (k_idx < K_words);
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int row_s = load_row_base + r * 32;
            const int64_t a_row = block_m * 8 + row_s;
            const int64_t gn = block_n + row_s;
            As[row_s][load_col] = (a_row < M * 8 && k_valid) ? planes[a_row * K_words + k_idx] : 0u;
            Bs[row_s][load_col] = (gn < N && k_valid) ? B[gn * K_words + k_idx] : 0u;
        }
        __syncthreads();

        const int a_r0 = warp_m * 16 + group_id;
        const int a_r1 = a_r0 + 8;
        const uint32_t a0 = As[a_r0][tid_in_grp];
        const uint32_t a1 = As[a_r1][tid_in_grp];
        const uint32_t a2 = As[a_r0][tid_in_grp + 4];
        const uint32_t a3 = As[a_r1][tid_in_grp + 4];

        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int b_row = warp_n * 32 + nt * 8 + group_id;
            const uint32_t b0 = Bs[b_row][tid_in_grp];
            const uint32_t b1 = Bs[b_row][tid_in_grp + 4];
            mma_b1_m16n8k256_and_popc(
                acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                a0, a1, a2, a3, b0, b1,
                acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3]);
        }
        __syncthreads();
    }

    // Write per-plane popc(plane & B) into shared memory
    const int pr0 = warp_m * 16 + group_id;
    const int pr1 = pr0 + 8;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int c0 = warp_n * 32 + nt * 8 + tid_in_grp * 2;
        plane_acc[pr0][c0]     = acc[nt][0];
        plane_acc[pr0][c0 + 1] = acc[nt][1];
        plane_acc[pr1][c0]     = acc[nt][2];
        plane_acc[pr1][c0 + 1] = acc[nt][3];
    }
    __syncthreads();

    // Combine 8 bit-planes per (m, n): 256 threads cover 8x64 = 512 outputs (2 per thread)
    for (int idx = tid; idx < TC8_BM * TC8_BN; idx += 256) {
        const int lm = idx / TC8_BN;
        const int ln = idx % TC8_BN;
        const int64_t gm = block_m + lm;
        const int64_t gn = block_n + ln;
        if (gm < M && gn < N) {
            const int base = lm * 8;
            int32_t s = plane_acc[base + 0][ln]
                      + (plane_acc[base + 1][ln] << 1)
                      + (plane_acc[base + 2][ln] << 2)
                      + (plane_acc[base + 3][ln] << 3)
                      + (plane_acc[base + 4][ln] << 4)
                      + (plane_acc[base + 5][ln] << 5)
                      + (plane_acc[base + 6][ln] << 6)
                      - (plane_acc[base + 7][ln] << 7);
            const int32_t dot = 2 * s - q_sums[gm];
            const float al = alpha ? alpha[gn] : 1.0f;
            const float bi = bias ? bias[gn] : 0.0f;
            C[gm * N + gn] = static_cast<float>(dot) * (act_scales[gm] * al) + bi;
        }
    }
#endif
}

// ============================================================================
// General Tiled W1A8 Bit-Plane GEMM Kernel (all NVIDIA architectures)
// Each block computes 8 rows x 64 outputs. With weights s = 2w - 1 in {-1, +1},
//     sum_k q_k s_k = 2 * sum_i c_i * popc(plane_i & w) - sum_k q_k,   c = {1, 2, ..., 64, -128}.
// Threads: tx picks 4 outputs, ty picks a row and its low (even ty) or high (odd ty) 4 planes.
// ============================================================================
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

bool device_supports_and_bmma() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    int major = 0, minor = 0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
    const int cc = major * 10 + minor;
    if (cc < 80 || cc >= 90) return false;
    cudaFuncAttributes attr{};
    if (cudaFuncGetAttributes(&attr, w1a8_bmma_kernel) != cudaSuccess) return false;
    return attr.ptxVersion >= 80 && attr.ptxVersion < 90;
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

    // Small-M warp-cooperative GEMV fast path (single/dual-token LLM decode)
    if (M <= 2) {
        dim3 block(32, W1A8_GEMV_WARPS);
        dim3 grid(static_cast<unsigned int>((N + W1A8_GEMV_WARPS - 1) / W1A8_GEMV_WARPS));
        if (M == 1) {
            w1a8_planes_gemv_kernel<1><<<grid, block, 0, stream>>>(
                planes_scratch, q_sums_scratch, scales_scratch, B_packed, C, alpha, bias, M, N, K_words);
        } else {
            w1a8_planes_gemv_kernel<2><<<grid, block, 0, stream>>>(
                planes_scratch, q_sums_scratch, scales_scratch, B_packed, C, alpha, bias, M, N, K_words);
        }
        return;
    }

    const bool use_bmma = (M >= 8 && N >= 16 && K_words >= 8 && device_supports_and_bmma());
    const int64_t tile_m = use_bmma ? TC8_BM : BM;
    const int64_t max_m_chunk = 65535LL * tile_m;
    for (int64_t m0 = 0; m0 < M; m0 += max_m_chunk) {
        const int64_t m_rows = (M - m0 < max_m_chunk) ? (M - m0) : max_m_chunk;
        if (use_bmma) {
            dim3 block(256);
            dim3 grid(
                static_cast<unsigned int>((N + TC8_BN - 1) / TC8_BN),
                static_cast<unsigned int>((m_rows + TC8_BM - 1) / TC8_BM));
            w1a8_bmma_kernel<<<grid, block, 0, stream>>>(
                planes_scratch + m0 * 8 * K_words, q_sums_scratch + m0, scales_scratch + m0,
                B_packed, C + m0 * N, alpha, bias, m_rows, N, K_words);
        } else {
            dim3 block(16, 16);
            dim3 grid(
                static_cast<unsigned int>((N + BN - 1) / BN),
                static_cast<unsigned int>((m_rows + BM - 1) / BM));
            w1a8_planes_gemm_kernel<<<grid, block, 0, stream>>>(
                planes_scratch + m0 * 8 * K_words, q_sums_scratch + m0, scales_scratch + m0,
                B_packed, C + m0 * N, alpha, bias, m_rows, N, K_words);
        }
    }
}

namespace {

// ============================================================================
// Dual-Plane Bit-Plane GEMV & Tiled Kernels for W1.58A8 (Ternary) and W1x2A8 (Dual-Basis)
// Quantizes activations into 8 bit-planes ONCE, then evaluates both B0 and B1 in one pass!
// ============================================================================
template <int MAX_M, bool IsTernary>
__global__ void w1_dual_planes_gemv_kernel(
    const uint32_t* __restrict__ planes,
    const int32_t* __restrict__ q_sums,
    const float* __restrict__ act_scales,
    const uint32_t* __restrict__ B0,
    const uint32_t* __restrict__ B1,
    float* __restrict__ C,
    const float* __restrict__ alpha1,
    const float* __restrict__ alpha2,
    const float* __restrict__ bias,
    int64_t M, int64_t N, int64_t K_words) {

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int64_t n = static_cast<int64_t>(blockIdx.x) * W1A8_GEMV_WARPS + warp;
    if (n >= N) return;

    const uint32_t* b0_row = B0 + n * K_words;
    const uint32_t* b1_row = B1 + n * K_words;
    int32_t acc0[MAX_M], acc1[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) { acc0[m] = 0; acc1[m] = 0; }

    for (int64_t w = lane; w < K_words; w += 32) {
        const uint32_t w0 = b0_row[w];
        const uint32_t w1 = b1_row[w];
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const uint32_t* pm = planes + m * 8 * K_words + w;
                const uint32_t p0 = pm[0 * K_words], p1 = pm[1 * K_words];
                const uint32_t p2 = pm[2 * K_words], p3 = pm[3 * K_words];
                const uint32_t p4 = pm[4 * K_words], p5 = pm[5 * K_words];
                const uint32_t p6 = pm[6 * K_words], p7 = pm[7 * K_words];

                int32_t s0 = __popc(p0 & w0) + (__popc(p1 & w0) << 1)
                           + (__popc(p2 & w0) << 2) + (__popc(p3 & w0) << 3)
                           + (__popc(p4 & w0) << 4) + (__popc(p5 & w0) << 5)
                           + (__popc(p6 & w0) << 6) - (__popc(p7 & w0) << 7);
                int32_t s1 = __popc(p0 & w1) + (__popc(p1 & w1) << 1)
                           + (__popc(p2 & w1) << 2) + (__popc(p3 & w1) << 3)
                           + (__popc(p4 & w1) << 4) + (__popc(p5 & w1) << 5)
                           + (__popc(p6 & w1) << 6) - (__popc(p7 & w1) << 7);
                acc0[m] += s0;
                acc1[m] += s1;
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                acc0[m] += __shfl_down_sync(0xFFFFFFFFu, acc0[m], off);
                acc1[m] += __shfl_down_sync(0xFFFFFFFFu, acc1[m], off);
            }
        }
    }

    if (lane == 0) {
        const float a1 = alpha1 ? alpha1[n] : 1.0f;
        const float a2 = alpha2 ? alpha2[n] : 1.0f;
        const float bi = bias ? bias[n] : 0.0f;
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                if constexpr (IsTernary) {
                    const int32_t dot = acc0[m] - acc1[m];
                    C[m * N + n] = static_cast<float>(dot) * (act_scales[m] * a1) + bi;
                } else {
                    const float d0 = static_cast<float>(2 * acc0[m] - q_sums[m]);
                    const float d1 = static_cast<float>(2 * acc1[m] - q_sums[m]);
                    C[m * N + n] = act_scales[m] * (a1 * d0 + a2 * d1) + bi;
                }
            }
        }
    }
}

template <bool IsTernary>
__global__ void w1_dual_planes_gemm_kernel(
    const uint32_t* __restrict__ planes,
    const int32_t* __restrict__ q_sums,
    const float* __restrict__ act_scales,
    const uint32_t* __restrict__ B0,
    const uint32_t* __restrict__ B1,
    float* __restrict__ C,
    const float* __restrict__ alpha1,
    const float* __restrict__ alpha2,
    const float* __restrict__ bias,
    int64_t M, int64_t N, int64_t K_words) {

    __shared__ uint32_t As[BM * 8][BK + 1];
    __shared__ uint32_t Bs0[BN][BK + 1];
    __shared__ uint32_t Bs1[BN][BK + 1];
    __shared__ int32_t high0[BM][BN];
    __shared__ int32_t high1[BM][BN];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * 16 + tx;
    const int64_t block_m = static_cast<int64_t>(blockIdx.y) * BM;
    const int64_t block_n = static_cast<int64_t>(blockIdx.x) * BN;
    const int64_t gm = block_m + (ty >> 1);
    const bool is_high = ty & 1;

    int32_t acc0[4] = {0, 0, 0, 0}, top0[4] = {0, 0, 0, 0};
    int32_t acc1[4] = {0, 0, 0, 0}, top1[4] = {0, 0, 0, 0};

    for (int64_t k0 = 0; k0 < K_words; k0 += BK) {
        const int col = tid & 15;
        const int64_t k = k0 + col;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row_s = (tid >> 4) + r * 16;
            const int64_t a_row = block_m * 8 + row_s;
            const int64_t gn = block_n + row_s;
            As[row_s][col]  = (k < K_words && a_row < M * 8) ? planes[a_row * K_words + k] : 0u;
            Bs0[row_s][col] = (k < K_words && gn < N) ? B0[gn * K_words + k] : 0u;
            Bs1[row_s][col] = (k < K_words && gn < N) ? B1[gn * K_words + k] : 0u;
        }
        __syncthreads();
        if (gm < M) {
            #pragma unroll
            for (int w = 0; w < BK; ++w) {
                uint32_t a[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) a[i] = As[ty * 4 + i][w];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t b0 = Bs0[tx * 4 + j][w];
                    const uint32_t b1 = Bs1[tx * 4 + j][w];
                    acc0[j] += __popc(a[0] & b0) + (__popc(a[1] & b0) << 1) + (__popc(a[2] & b0) << 2);
                    top0[j] += __popc(a[3] & b0);
                    acc1[j] += __popc(a[0] & b1) + (__popc(a[1] & b1) << 1) + (__popc(a[2] & b1) << 2);
                    top1[j] += __popc(a[3] & b1);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (is_high) {
            high0[ty >> 1][tx * 4 + j] = (acc0[j] - top0[j] * 8) * 16;
            high1[ty >> 1][tx * 4 + j] = (acc1[j] - top1[j] * 8) * 16;
        }
    }
    __syncthreads();
    if (is_high || gm >= M) return;

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int64_t gn = block_n + tx * 4 + j;
        if (gn < N) {
            const int32_t s0 = acc0[j] + top0[j] * 8 + high0[ty >> 1][tx * 4 + j];
            const int32_t s1 = acc1[j] + top1[j] * 8 + high1[ty >> 1][tx * 4 + j];
            const float a1 = alpha1 ? alpha1[gn] : 1.0f;
            const float a2 = alpha2 ? alpha2[gn] : 1.0f;
            const float bi = bias ? bias[gn] : 0.0f;
            if constexpr (IsTernary) {
                C[gm * N + gn] = static_cast<float>(s0 - s1) * (act_scales[gm] * a1) + bi;
            } else {
                const float d0 = static_cast<float>(2 * s0 - q_sums[gm]);
                const float d1 = static_cast<float>(2 * s1 - q_sums[gm]);
                C[gm * N + gn] = act_scales[gm] * (a1 * d0 + a2 * d1) + bi;
            }
        }
    }
}

template <bool IsTernary>
void w1_dual_dispatch_cuda(
    const float* A,
    uint32_t* planes_scratch,
    int32_t* q_sums_scratch,
    float* scales_scratch,
    const uint32_t* B0,
    const uint32_t* B1,
    float* C,
    const float* alpha1,
    const float* alpha2,
    const float* bias,
    int64_t M, int64_t N, int64_t K) {
    if (M == 0 || N == 0) return;
    const int64_t K_words = (K + 31) / 32;
    auto stream = c10::cuda::getCurrentCUDAStream();

    quantize_to_planes_kernel<<<static_cast<unsigned int>(M), 256, 0, stream>>>(
        A, planes_scratch, q_sums_scratch, scales_scratch, K, K_words);

    if (M <= 2) {
        dim3 block(32, W1A8_GEMV_WARPS);
        dim3 grid(static_cast<unsigned int>((N + W1A8_GEMV_WARPS - 1) / W1A8_GEMV_WARPS));
        if (M == 1) {
            w1_dual_planes_gemv_kernel<1, IsTernary><<<grid, block, 0, stream>>>(
                planes_scratch, q_sums_scratch, scales_scratch, B0, B1, C, alpha1, alpha2, bias, M, N, K_words);
        } else {
            w1_dual_planes_gemv_kernel<2, IsTernary><<<grid, block, 0, stream>>>(
                planes_scratch, q_sums_scratch, scales_scratch, B0, B1, C, alpha1, alpha2, bias, M, N, K_words);
        }
        return;
    }

    dim3 block(16, 16);
    const int64_t max_m_chunk = 65535LL * BM;
    for (int64_t m0 = 0; m0 < M; m0 += max_m_chunk) {
        const int64_t m_rows = (M - m0 < max_m_chunk) ? (M - m0) : max_m_chunk;
        dim3 grid(
            static_cast<unsigned int>((N + BN - 1) / BN),
            static_cast<unsigned int>((m_rows + BM - 1) / BM));
        w1_dual_planes_gemm_kernel<IsTernary><<<grid, block, 0, stream>>>(
            planes_scratch + m0 * 8 * K_words, q_sums_scratch + m0, scales_scratch + m0,
            B0, B1, C + m0 * N, alpha1, alpha2, bias, m_rows, N, K_words);
    }
}

} // anonymous namespace

void w158a8_gemm_cuda(
    const float* A,
    uint32_t* planes_scratch,
    int32_t* q_sums_scratch,
    float* scales_scratch,
    const uint32_t* B_pos,
    const uint32_t* B_neg,
    float* C,
    const float* alpha,
    const float* bias,
    int64_t M,
    int64_t N,
    int64_t K) {
    w1_dual_dispatch_cuda<true>(
        A, planes_scratch, q_sums_scratch, scales_scratch,
        B_pos, B_neg, C, alpha, nullptr, bias, M, N, K);
}

void w1x2a8_gemm_cuda(
    const float* A,
    uint32_t* planes_scratch,
    int32_t* q_sums_scratch,
    float* scales_scratch,
    const uint32_t* B1_packed,
    const uint32_t* B2_packed,
    float* C,
    const float* alpha1,
    const float* alpha2,
    const float* bias,
    int64_t M,
    int64_t N,
    int64_t K) {
    w1_dual_dispatch_cuda<false>(
        A, planes_scratch, q_sums_scratch, scales_scratch,
        B1_packed, B2_packed, C, alpha1, alpha2, bias, M, N, K);
}

} // namespace kernels
} // namespace bitorch
