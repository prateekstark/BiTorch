#include <cstdint>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>

namespace bitorch {
namespace kernels {

namespace {

__device__ __forceinline__ float apply_sign_bit(float val, uint32_t bit) {
    // bit == 1 -> +val; bit == 0 -> -val
    uint32_t sign_xor = (bit ^ 1u) << 31;
    return __uint_as_float(__float_as_uint(val) ^ sign_xor);
}

// ============================================================================
// 1. Small-M (M <= 2) Warp-Cooperative W1A32 GEMV Kernel
// Loads A[0..M-1, k0..k0+1023] into shared memory once per tile, then each warp
// computes 1 output row n reading B_packed[n, w] with 100% coalesced 32-lane loads!
// ============================================================================
constexpr int W1A32_GEMV_WARPS = 8; // 256 threads/block -> 8 output rows per block
constexpr int W1A32_TILE_W = 32;    // 32 uint32_t words = 1024 floats per shared-memory tile

template <int MAX_M>
__global__ void w1a32_gemv_kernel(
    const float* __restrict__ A,
    const uint32_t* __restrict__ B_packed,
    float* __restrict__ C,
    const float* __restrict__ alpha,
    const float* __restrict__ bias,
    int64_t M, int64_t N, int64_t K, int64_t K_words) {

    __shared__ float As[MAX_M][W1A32_TILE_W][33]; // +1 padding eliminates 32-way bank conflicts!

    const int tid = threadIdx.y * 32 + threadIdx.x;
    const int lane = threadIdx.x; // 0..31
    const int warp = threadIdx.y; // 0..W1A32_GEMV_WARPS-1
    const int64_t n = static_cast<int64_t>(blockIdx.x) * W1A32_GEMV_WARPS + warp;

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    const uint32_t* b_row = (n < N) ? (B_packed + n * K_words) : nullptr;

    for (int64_t w0 = 0; w0 < K_words; w0 += W1A32_TILE_W) {
        const int64_t k0 = w0 * 32;
        // Cooperative coalesced load of A tile into shared memory
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                for (int i = tid; i < W1A32_TILE_W * 32; i += W1A32_GEMV_WARPS * 32) {
                    const int64_t k = k0 + i;
                    As[m][i >> 5][i & 31] = (k < K) ? A[m * K + k] : 0.0f;
                }
            }
        }
        __syncthreads();

        if (n < N) {
            const int64_t w = w0 + lane;
            if (w < K_words) {
                const uint32_t bw = b_row[w];
                const int64_t k_base = w * 32;
                const int valid_k = (k_base + 32 <= K) ? 32 : static_cast<int>(K - k_base);
                if (valid_k == 32) {
                    #pragma unroll
                    for (int bit = 0; bit < 32; ++bit) {
                        const uint32_t b = (bw >> bit) & 1u;
                        #pragma unroll
                        for (int m = 0; m < MAX_M; ++m) {
                            if (m < M) acc[m] += apply_sign_bit(As[m][lane][bit], b);
                        }
                    }
                } else {
                    for (int bit = 0; bit < valid_k; ++bit) {
                        const uint32_t b = (bw >> bit) & 1u;
                        #pragma unroll
                        for (int m = 0; m < MAX_M; ++m) {
                            if (m < M) acc[m] += apply_sign_bit(As[m][lane][bit], b);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (n < N) {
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
                if (m < M) C[m * N + n] = acc[m] * al + bi;
            }
        }
    }
}

// ============================================================================
// 2. Coalesced Shared-Memory Tiled W1A32 GEMM Kernel (M > 4)
// Block computes 16x64 output tile using 16x16=256 threads (each thread computes 4 outputs).
// Loads Bs[64][BK_W] cooperatively and coalesced along K_words, reusing B across all 16 M-rows!
// ============================================================================
constexpr int W1_BM = 16;
constexpr int W1_BN = 64;
constexpr int W1_BK_W = 4; // 4 uint32_t words = 128 FP32 activations per tile

__global__ void w1a32_gemm_kernel(
    const float* __restrict__ A,
    const uint32_t* __restrict__ B_packed,
    float* __restrict__ C,
    const float* __restrict__ alpha,
    const float* __restrict__ bias,
    int64_t M, int64_t N, int64_t K, int64_t K_words) {

    __shared__ float As[W1_BM][W1_BK_W * 32 + 1]; // 16 x 129 floats (~8 KB)
    __shared__ uint32_t Bs[W1_BN][W1_BK_W + 1];   // 64 x 5 uint32_t (~1.25 KB)

    const int tx = threadIdx.x; // 0..15 (along N/4)
    const int ty = threadIdx.y; // 0..15 (along M)
    const int tid = ty * 16 + tx; // 0..255

    const int64_t block_m = static_cast<int64_t>(blockIdx.y) * W1_BM;
    const int64_t block_n = static_cast<int64_t>(blockIdx.x) * W1_BN;
    const int64_t gm = block_m + ty;
    const int64_t gn_base = block_n + tx * 4;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    // Cooperative B load: 256 threads load 64x4 = 256 uint32_t (1 load/thread, coalesced along kw!)
    const int b_kw = tid & (W1_BK_W - 1); // 0..3
    const int b_n  = tid >> 2;            // 0..63

    for (int64_t kw0 = 0; kw0 < K_words; kw0 += W1_BK_W) {
        const int64_t k_tile_base = kw0 * 32;

        // Cooperative coalesced load of As[16][128]: each thread loads 8 floats along K
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int k_loc = tx + i * 16;
            const int64_t gk = k_tile_base + k_loc;
            As[ty][k_loc] = (gm < M && gk < K) ? A[gm * K + gk] : 0.0f;
        }

        // Cooperative coalesced load of Bs[64][4]
        const int64_t g_kw = kw0 + b_kw;
        const int64_t g_bn = block_n + b_n;
        Bs[b_n][b_kw] = (g_bn < N && g_kw < K_words) ? B_packed[g_bn * K_words + g_kw] : 0u;

        __syncthreads();

        if (gm < M) {
            #pragma unroll
            for (int w = 0; w < W1_BK_W; ++w) {
                const int64_t kw = kw0 + w;
                if (kw >= K_words) break;
                const uint32_t w0 = Bs[tx * 4 + 0][w];
                const uint32_t w1 = Bs[tx * 4 + 1][w];
                const uint32_t w2 = Bs[tx * 4 + 2][w];
                const uint32_t w3 = Bs[tx * 4 + 3][w];
                const int64_t k_base = kw * 32;
                const int valid_k = (k_base + 32 <= K) ? 32 : static_cast<int>(K - k_base);
                const float* a_ptr = &As[ty][w * 32];
                if (valid_k == 32) {
                    #pragma unroll
                    for (int bit = 0; bit < 32; ++bit) {
                        const float a = a_ptr[bit];
                        acc0 += apply_sign_bit(a, (w0 >> bit) & 1u);
                        acc1 += apply_sign_bit(a, (w1 >> bit) & 1u);
                        acc2 += apply_sign_bit(a, (w2 >> bit) & 1u);
                        acc3 += apply_sign_bit(a, (w3 >> bit) & 1u);
                    }
                } else {
                    for (int bit = 0; bit < valid_k; ++bit) {
                        const float a = a_ptr[bit];
                        acc0 += apply_sign_bit(a, (w0 >> bit) & 1u);
                        acc1 += apply_sign_bit(a, (w1 >> bit) & 1u);
                        acc2 += apply_sign_bit(a, (w2 >> bit) & 1u);
                        acc3 += apply_sign_bit(a, (w3 >> bit) & 1u);
                    }
                }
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
    auto stream = c10::cuda::getCurrentCUDAStream();

    // Small-M warp-cooperative GEMV fast path
    if (M <= 2) {
        dim3 block(32, W1A32_GEMV_WARPS);
        dim3 grid(static_cast<unsigned int>((N + W1A32_GEMV_WARPS - 1) / W1A32_GEMV_WARPS));
        if (M == 1) {
            w1a32_gemv_kernel<1><<<grid, block, 0, stream>>>(
                A, B_packed, C, alpha, bias, M, N, K, K_words);
        } else {
            w1a32_gemv_kernel<2><<<grid, block, 0, stream>>>(
                A, B_packed, C, alpha, bias, M, N, K, K_words);
        }
        return;
    }

    dim3 block(16, 16);
    const int64_t max_m_chunk = 65535LL * W1_BM;
    for (int64_t m0 = 0; m0 < M; m0 += max_m_chunk) {
        const int64_t m_rows = (M - m0 < max_m_chunk) ? (M - m0) : max_m_chunk;
        dim3 grid(
            static_cast<unsigned int>((N + W1_BN - 1) / W1_BN),
            static_cast<unsigned int>((m_rows + W1_BM - 1) / W1_BM));
        w1a32_gemm_kernel<<<grid, block, 0, stream>>>(
            A + m0 * K, B_packed, C + m0 * N, alpha, bias, m_rows, N, K, K_words);
    }
}

} // namespace kernels
} // namespace bitorch
