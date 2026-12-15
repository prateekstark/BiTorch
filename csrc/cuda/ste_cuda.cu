#include "bitorch/kernels.h"

#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include <cmath>

namespace bitorch {
namespace kernels {

namespace {

__global__ void sign_forward_kernel(
    const float* __restrict__ x,
    float* __restrict__ out,
    int64_t n) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = (x[idx] >= 0.0f) ? 1.0f : -1.0f;
    }
}

__global__ void ste_backward_kernel(
    const float* __restrict__ grad_out,
    const float* __restrict__ x,
    float* __restrict__ grad_x,
    int64_t n,
    int ste_type) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    const float g = grad_out[idx];
    const float v = x[idx];
    float res = g;

    if (ste_type == 0) { // Clipped
        res = (fabsf(v) <= 1.0f) ? g : 0.0f;
    } else if (ste_type == 1) { // ApproxSign (Bi-Real Net)
        float av = fabsf(v);
        res = (av <= 1.0f) ? g * (2.0f - 2.0f * av) : 0.0f;
    } else if (ste_type == 3) { // Tanh
        float t = tanhf(v);
        res = g * (1.0f - t * t);
    }
    grad_x[idx] = res;
}

} // anonymous namespace

void sign_forward_cuda(const float* x, float* out, int64_t n) {
    if (n == 0) return;
    constexpr int THREADS = 256;
    const int64_t blocks = (n + THREADS - 1) / THREADS;
    auto stream = c10::cuda::getCurrentCUDAStream();
    sign_forward_kernel<<<static_cast<unsigned int>(blocks), THREADS, 0, stream>>>(x, out, n);
}

void ste_backward_cuda(
    const float* grad_out,
    const float* x,
    float* grad_x,
    int64_t n,
    STEType ste_type) {
    if (n == 0) return;
    constexpr int THREADS = 256;
    const int64_t blocks = (n + THREADS - 1) / THREADS;
    auto stream = c10::cuda::getCurrentCUDAStream();
    ste_backward_kernel<<<static_cast<unsigned int>(blocks), THREADS, 0, stream>>>(
        grad_out, x, grad_x, n, static_cast<int>(ste_type));
}

} // namespace kernels
} // namespace bitorch
