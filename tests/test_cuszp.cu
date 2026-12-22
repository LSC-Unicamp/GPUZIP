/**
 * cuSZp round trip (CompressorCuSZp): every restored value within the bound the field was compressed with.
 *
 *   test_cuszp roundtrip
 *
 * GPUZIP compresses with a bound relative to each field's largest magnitude, ErrorBound x max|x|. cuSZp
 * reconstructs each value as quantum x 2 x bound, so decompression needs that same bound; with the raw
 * ErrorBound every restored field would be scaled by 1 / max|x|. Fields whose magnitude is far from 1 (1e-3, 1e3)
 * show that; the bound in the buffer's header must be ErrorBound x max|x|, also for fields away from zero and for a
 * negative first value; an all-zero field (the first time steps of a shot) must get a nonzero bound.
 * Bounds 1e-2 to 1e-6, float.
 *
 * Built only with -DGPUZIP_TEST_CUSZP=1 (tests/CMakeLists.txt fetches cuSZp).
 */
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "CompressorCuSZp.hpp"
#include "test_common.cuh"

static int roundtrip() {
  const size_t n = (size_t)1 << 22;   // 4 Mi values (16 MiB)
  const size_t n1 = 64, n2 = 256, n3 = n / (n1 * n2);
  struct Case { const char *name; double amp, offset; bool constant; };
  const Case cases[] = {{"range 2e-3", 1e-3, 0.0, false}, {"range 2", 1.0, 0.0, false},
                        {"range 2e3, offset 5e2", 1e3, 5e2, false}, {"range 2, offset -10", 1.0, -10.0, false},
                        {"range 2, offset 10", 1.0, 10.0, false}, {"constant 5", 0.0, 5.0, true},
                        {"all zeros", 0.0, 0.0, true}};
  const double bounds[] = {1e-2, 1e-4, 1e-6};
  std::vector<float> h(n), back(n);
  float *d_in, *d_back;
  void *d_cmp;
  CHECK_CUDA(cudaMalloc(&d_in, n * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_back, n * sizeof(float)));
  int bad = 0;
  for (const Case &c : cases) {
    for (size_t i = 0; i < n; i++)
      h[i] = (float)(c.offset + (c.constant ? 0.0 : c.amp * std::sin(1e-3 * (double)i) * std::cos(3e-6 * (double)i)));
    const float mx = *std::max_element(h.begin(), h.end()), mn = *std::min_element(h.begin(), h.end());
    const double mag = std::max(std::fabs((double)mx), std::fabs((double)mn));
    CHECK_CUDA(cudaMemcpy(d_in, h.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    for (double eb : bounds) {
      CompressorCuSZp<void, void> comp(n1, n2, n3, eb, "float");
      CHECK_CUDA(cudaMalloc(&d_cmp, comp.CompressedMaxSize()));
      const size_t size = comp.Compress(d_in, d_cmp);
      CuSZpHeader head;
      CHECK_CUDA(cudaMemcpy(&head, d_cmp, sizeof(head), cudaMemcpyDeviceToHost));
      CHECK_CUDA(cudaMemset(d_back, 0xff, n * sizeof(float)));   // NaNs: a value left unwritten fails
      comp.Decompress(d_cmp, d_back, size);
      CHECK_CUDA(cudaDeviceSynchronize());
      CHECK_CUDA(cudaMemcpy(back.data(), d_back, n * sizeof(float), cudaMemcpyDeviceToHost));
      CHECK_CUDA(cudaFree(d_cmp));
      // the bound the compressor must have used, as CompressorCuSZp::effectiveBound
      const double eff = eb * (mag > 0 ? mag : 1.0);
      const double tol = (double)(float)eff + 4.0 * FLT_EPSILON * mag;   // float arithmetic in cuSZp
      double worst = 0.0;
      for (size_t i = 0; i < n; i++) {
        const double e = std::fabs((double)back[i] - (double)h[i]);
        if (!(e <= worst)) worst = std::isnan(e) ? INFINITY : e;
      }
      const bool ok = head.bound == (double)(float)eff && worst <= tol && size <= comp.CompressedMaxSize();
      printf("%-22s bound %.0e: effective %.3e (expected %.3e), largest error %.3e, %zu of %zu bytes: %s\n", c.name, eb,
             head.bound, eff, worst, size, comp.CompressedMaxSize(), ok ? "ok" : "FAIL");
      bad += !ok;
    }
  }
  CHECK_CUDA(cudaFree(d_in));
  CHECK_CUDA(cudaFree(d_back));
  printf("%s\n", bad ? "FAIL" : "PASS");
  return bad ? 1 : 0;
}

int main(int argc, char **argv) {
  const std::string t = argc > 1 ? argv[1] : "roundtrip";
  if (t == "roundtrip") return roundtrip();
  printf("usage: %s roundtrip\n", argv[0]);
  return 2;
}
