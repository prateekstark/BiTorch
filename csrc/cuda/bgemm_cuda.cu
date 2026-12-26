#include "bitorch/kernels.h"

#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>

namespace bitorch {
namespace kernels {

namespace {

// ============================================================================
// 1. Small-M (M <= 8) Warp-Cooperative GEMV Kernel
// Each warp computes 1 output row n across all M activation rows simultaneously,
// reading B_packed[n, :] ONCE with 100% coalesced 32-lane transactions.
// ============================================================================
constexpr int GEMV_WARPS = 4; // 128 threads/block -> 4 output rows per block

template <int MAX_M>
__global__ void bgemm_gemv_kernel(
    const uint32_t* __restrict__ A,
    const uint32_t* __restrict__ B,
    float* __restrict__ C,
    const float* __restrict__ alpha,
    const float* __restrict__ bias,
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t K_words) {

    const int lane = threadIdx.x; // 0..31
    const int warp = threadIdx.y; // 0..GEMV_WARPS-1
    const int64_t n = static_cast<int64_t>(blockIdx.x) * GEMV_WARPS + warp;
    if (n >= N) return;

    const uint32_t* b_row = B + n * K_words;
    int32_t acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0;

    // Vectorized uint4 path when K_words is a multiple of 4 and pointers are 16-byte aligned
    const bool vec4 = ((K_words & 3) == 0) &&
                      ((reinterpret_cast<uintptr_t>(A) & 15) == 0) &&
                      ((reinterpret_cast<uintptr_t>(B) & 15) == 0);
    if (vec4) {
        const int64_t K_vec = K_words >> 2;
        const uint4* b_v4 = reinterpret_cast<const uint4*>(b_row);
        for (int64_t w = lane; w < K_vec; w += 32) {
            const uint4 bv = b_v4[w];
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < M) {
                    const uint4 av = reinterpret_cast<const uint4*>(A + m * K_words)[w];
                    acc[m] += __popc(av.x ^ bv.x) + __popc(av.y ^ bv.y)
                            + __popc(av.z ^ bv.z) + __popc(av.w ^ bv.w);
                }
            }
        }
    } else {
        for (int64_t w = lane; w < K_words; w += 32) {
            const uint32_t bv = b_row[w];
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < M) {
                    acc[m] += __popc(A[m * K_words + w] ^ bv);
                }
            }
        }
    }

    // Warp reduction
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
        const float Kf = static_cast<float>(K);
        const float al = alpha ? alpha[n] : 1.0f;
        const float bi = bias ? bias[n] : 0.0f;
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                C[m * N + n] = (Kf - 2.0f * static_cast<float>(acc[m])) * al + bi;
            }
        }
    }
}

// ============================================================================
// 2. Ampere / Ada 1-Bit Tensor Core BMMA Kernel (sm_80..sm_89)
// Uses PTX mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.xor.popc:
// 16 x 8 x 256 = 32,768 binary MACs per warp instruction!
// Block computes 64x64 output tile using 4x2 = 8 warps (256 threads).
// Each warp computes a 16x32 tile (4 calls to m16n8k256 along N).
// ============================================================================
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && (__CUDA_ARCH__ < 900)
__device__ __forceinline__ void mma_b1_m16n8k256_xor_popc(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    int32_t c0, int32_t c1, int32_t c2, int32_t c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.xor.popc "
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

constexpr int TC_BM = 64;
constexpr int TC_BN = 64;
[[maybe_unused]] constexpr int TC_BK = 8; // 8 uint32_t words = 256 bits per MMA step

__global__ void bgemm_bmma_kernel(
    const uint32_t* __restrict__ A,
    const uint32_t* __restrict__ B,
    float* __restrict__ C,
    const float* __restrict__ alpha,
    const float* __restrict__ bias,
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t K_words) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && (__CUDA_ARCH__ < 900)
    __shared__ uint32_t As[TC_BM][TC_BK + 1];
    __shared__ uint32_t Bs[TC_BN][TC_BK + 1];

    const int tid = threadIdx.x; // 0..255 (8 warps)
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp_id >> 1; // 0..3 -> 16 rows each
    const int warp_n = warp_id & 1;  // 0..1 -> 32 cols each (4x m16n8)

    const int64_t block_m = static_cast<int64_t>(blockIdx.y) * TC_BM;
    const int64_t block_n = static_cast<int64_t>(blockIdx.x) * TC_BN;

    int32_t acc[4][4] = {}; // 4 N-tiles of 8 cols, 4 accumulator regs per thread

    // Cooperative load: 256 threads load 64x8 = 512 uint32_t (2 loads per thread)
    const int load_col = tid & 7;
    const int load_row_base = tid >> 3; // 0..31

    const int group_id = lane >> 2;    // 0..7
    const int tid_in_grp = lane & 3;   // 0..3

    for (int64_t k0 = 0; k0 < K_words; k0 += TC_BK) {
        const int64_t k_idx = k0 + load_col;
        const bool k_valid = (k_idx < K_words);
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int row_s = load_row_base + r * 32;
            const int64_t gm = block_m + row_s;
            const int64_t gn = block_n + row_s;
            As[row_s][load_col] = (gm < M && k_valid) ? A[gm * K_words + k_idx] : 0u;
            Bs[row_s][load_col] = (gn < N && k_valid) ? B[gn * K_words + k_idx] : 0u;
        }
        __syncthreads();

        // Load A fragment for m16n8k256 (row-major):
        // a0: row = group_id,     col_word = tid_in_grp
        // a1: row = group_id + 8, col_word = tid_in_grp
        // a2: row = group_id,     col_word = tid_in_grp + 4
        // a3: row = group_id + 8, col_word = tid_in_grp + 4
        const int a_r0 = warp_m * 16 + group_id;
        const int a_r1 = a_r0 + 8;
        const uint32_t a0 = As[a_r0][tid_in_grp];
        const uint32_t a1 = As[a_r1][tid_in_grp];
        const uint32_t a2 = As[a_r0][tid_in_grp + 4];
        const uint32_t a3 = As[a_r1][tid_in_grp + 4];

        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            // B fragment for m16n8k256 (col-major B = row-major B^T stored in Bs[n][k_word]):
            // b0: col = group_id, col_word = tid_in_grp
            // b1: col = group_id, col_word = tid_in_grp + 4
            const int b_row = warp_n * 32 + nt * 8 + group_id;
            const uint32_t b0 = Bs[b_row][tid_in_grp];
            const uint32_t b1 = Bs[b_row][tid_in_grp + 4];

            mma_b1_m16n8k256_xor_popc(
                acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                a0, a1, a2, a3, b0, b1,
                acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3]);
        }
        __syncthreads();
    }

    // Store C fragment:
    // d0: (group_id,     tid_in_grp*2)
    // d1: (group_id,     tid_in_grp*2 + 1)
    // d2: (group_id + 8, tid_in_grp*2)
    // d3: (group_id + 8, tid_in_grp*2 + 1)
    const float Kf = static_cast<float>(K);
    const int64_t r0 = block_m + warp_m * 16 + group_id;
    const int64_t r1 = r0 + 8;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int64_t c0 = block_n + warp_n * 32 + nt * 8 + tid_in_grp * 2;
        const int64_t c1 = c0 + 1;
        if (c0 < N) {
            const float al = alpha ? alpha[c0] : 1.0f;
            const float bi = bias ? bias[c0] : 0.0f;
            if (r0 < M) C[r0 * N + c0] = (Kf - 2.0f * static_cast<float>(acc[nt][0])) * al + bi;
            if (r1 < M) C[r1 * N + c0] = (Kf - 2.0f * static_cast<float>(acc[nt][2])) * al + bi;
        }
        if (c1 < N) {
            const float al = alpha ? alpha[c1] : 1.0f;
            const float bi = bias ? bias[c1] : 0.0f;
            if (r0 < M) C[r0 * N + c1] = (Kf - 2.0f * static_cast<float>(acc[nt][1])) * al + bi;
            if (r1 < M) C[r1 * N + c1] = (Kf - 2.0f * static_cast<float>(acc[nt][3])) * al + bi;
        }
    }
#endif
}

// ============================================================================
// 3. General Shared-Memory Tiled, 4x4 Register-Blocked XNOR-POPCNT GEMM
// Works on ALL NVIDIA architectures (sm_50 Maxwell through sm_90+ Hopper/Blackwell).
// ============================================================================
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

bool device_supports_bmma() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    int major = 0, minor = 0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
    const int cc = major * 10 + minor;
    if (cc < 80 || cc >= 90) return false;
    // Verify the compiled kernel image itself contains sm_80..89 BMMA code (not PTX-JIT'd from < sm_80).
    cudaFuncAttributes attr{};
    if (cudaFuncGetAttributes(&attr, bgemm_bmma_kernel) != cudaSuccess) return false;
    return attr.ptxVersion >= 80 && attr.ptxVersion < 90;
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
    auto stream = c10::cuda::getCurrentCUDAStream();

    // Small-M warp-cooperative GEMV fast path (decode / low-batch)
    if (M <= 8) {
        dim3 block(32, GEMV_WARPS);
        dim3 grid(static_cast<unsigned int>((N + GEMV_WARPS - 1) / GEMV_WARPS));
        if (M == 1) {
            bgemm_gemv_kernel<1><<<grid, block, 0, stream>>>(
                A_packed, B_packed, C, alpha, bias, M, N, K, K_words);
        } else if (M <= 4) {
            bgemm_gemv_kernel<4><<<grid, block, 0, stream>>>(
                A_packed, B_packed, C, alpha, bias, M, N, K, K_words);
        } else {
            bgemm_gemv_kernel<8><<<grid, block, 0, stream>>>(
                A_packed, B_packed, C, alpha, bias, M, N, K, K_words);
        }
        return;
    }

    // Chunk M so grid.y never exceeds the CUDA 65535 hardware limit
    const bool use_bmma = (M >= 16 && N >= 16 && K_words >= 8 && device_supports_bmma());
    const int64_t tile_m = use_bmma ? TC_BM : BM;
    const int64_t max_m_chunk = 65535LL * tile_m;
    for (int64_t m0 = 0; m0 < M; m0 += max_m_chunk) {
        const int64_t m_rows = (M - m0 < max_m_chunk) ? (M - m0) : max_m_chunk;
        if (use_bmma) {
            dim3 block(256);
            dim3 grid(
                static_cast<unsigned int>((N + TC_BN - 1) / TC_BN),
                static_cast<unsigned int>((m_rows + TC_BM - 1) / TC_BM));
            bgemm_bmma_kernel<<<grid, block, 0, stream>>>(
                A_packed + m0 * K_words, B_packed, C + m0 * N, alpha, bias, m_rows, N, K, K_words);
        } else {
            dim3 block(16, 16);
            dim3 grid(
                static_cast<unsigned int>((N + BN - 1) / BN),
                static_cast<unsigned int>((m_rows + BM - 1) / BM));
            bgemm_tiled_kernel<<<grid, block, 0, stream>>>(
                A_packed + m0 * K_words, B_packed, C + m0 * N, alpha, bias, m_rows, N, K, K_words);
        }
    }
}

} // namespace kernels
} // namespace bitorch
