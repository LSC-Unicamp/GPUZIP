/**
 * Helpers shared by the GPUZIP GPU tests: CUDA error check and deterministic
 * wave-like test fields.
 */
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <cuda_runtime.h>

#define CHECK_CUDA(call)                                                       \
  do {                                                                         \
    cudaError_t e_ = (call);                                                   \
    if (e_ != cudaSuccess) {                                                   \
      fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_),      \
              __FILE__, __LINE__);                                             \
      exit(2);                                                                 \
    }                                                                          \
  } while (0)

/// Deterministic pseudo-random value in [-1, 1).
__device__ float hash01(uint32_t x) {
  x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16;
  return (float)(x & 0xffffff) / (float)0x800000 - 1.0f;
}

/// A wave-like field: a smooth Gaussian-windowed plane wave that moves with
/// `ts`, plus white noise of amplitude `noise` (which sets the compressibility).
__global__ void fill_field(float *f, int n1, int n2, int n3, int ts, int which,
                           float noise) {
  size_t idx = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  size_t total = (size_t)n1 * n2 * n3;
  if (idx >= total) return;
  int i = idx % n1, j = (idx / n1) % n2, k = idx / ((size_t)n1 * n2);
  float x = (i - 0.5f * n1) / n1, y = (j - 0.5f * n2) / n2, z = (k - 0.5f * n3) / n3;
  float r2 = x * x + y * y + z * z;
  float smooth = expf(-8.0f * r2) * sinf(40.0f * sqrtf(r2) - 0.2f * ts - 0.5f * which);
  f[idx] = smooth + noise * hash01((uint32_t)(idx * 2654435761u) ^ (uint32_t)(ts * 97 + which));
}

static void make_field(float *d, int n1, int n2, int n3, int ts, int which, float noise) {
  size_t total = (size_t)n1 * n2 * n3;
  fill_field<<<(unsigned)((total + 255) / 256), 256>>>(d, n1, n2, n3, ts, which, noise);
  CHECK_CUDA(cudaGetLastError());
  CHECK_CUDA(cudaDeviceSynchronize());
}

static float max_abs_diff(const float *d_a, const float *d_b, size_t n) {
  std::vector<float> a(n), b(n);
  CHECK_CUDA(cudaMemcpy(a.data(), d_a, n * sizeof(float), cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(b.data(), d_b, n * sizeof(float), cudaMemcpyDeviceToHost));
  float m = 0.0f;
  for (size_t i = 0; i < n; i++) m = fmaxf(m, fabsf(a[i] - b[i]));
  return m;
}
