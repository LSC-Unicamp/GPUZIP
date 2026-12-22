#pragma once
#include "Compressor.hpp"
#include "cuda_utils.hpp"
#include "cuSZp.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/**
 * @brief The header GPUZIP writes in front of cuSZp's bytes.
 *
 * cuSZp reconstructs each value as quantum x 2 x bound, so decompression
 * needs the bound the field was compressed with. GPUZIP compresses with a
 * bound relative to each field's range (ErrorBound x (max - min)), which
 * only the compressing side knows; it travels in this header.
 */
struct CuSZpHeader {
  uint64_t magic;    ///< kCuSZpMagic
  double bound;      ///< the absolute bound the field was compressed with
  uint64_t elements; ///< values in the field
  uint64_t payload;  ///< cuSZp's bytes after the header
};
constexpr uint64_t kCuSZpMagic = 0x31505a5355435a47ull; // "GZCUSZP1"
/// The header's room; 256 keeps cuSZp's bytes aligned as cudaMalloc's are.
constexpr size_t kCuSZpHeaderBytes = 256;
static_assert(sizeof(CuSZpHeader) <= kCuSZpHeaderBytes, "the cuSZp header must fit its room");

/**
 * @class CompressorCuSZp
 * @brief A compressor implementation using cuSZp for floating-point data
 * compression on GPUs.
 *
 * This class provides methods for compressing and decompressing floating-point
 * data using the cuSZp library. It supports device pointers and utilizes CUDA
 * streams for execution.
 *
 * @tparam decompressType The data type used for decompression (typically
 * float).
 * @tparam compressedType The data type used for compressed storage (typically
 * unsigned char).
 *
 * @author Thiago Maltempi <maltempi@ic.unicamp.br>
 * @author Sandro Rigo <srigo@ic.unicamp.br>
 * @date November 25, 2023
 */
template <typename decompressType, typename compressedType>
class CompressorCuSZp final
    : public Compressor<decompressType, compressedType> {
public:
  /**
   * @brief Constructs a cuSZp compressor with the given dimensions and error
   * bound.
   *
   * @param n1 First dimension of the input data.
   * @param n2 Second dimension of the input data.
   * @param n3 Third dimension of the input data.
   * @param float_kind The kind of floating-point data ('float' or 'double').
   * @param error_bound The error bound for lossy compression.
   */
  explicit CompressorCuSZp(const std::size_t n1, 
                           const std::size_t n2,
                           const std::size_t n3, 
                           const double error_bound,
                           const std::string &float_kind = "float")
      : n1_(n1), n2_(n2), n3_(n3), n_(n1 * n2 * n3), error_bound_(error_bound), float_kind_(float_kind) 
  {
    if (float_kind_ != "float" && float_kind_ != "double")
    {
      throw std::invalid_argument("float_kind must be 'float' or 'double'");
    }
  }

protected:
  /**
   * @brief Compresses a floating-point buffer using cuSZp.
   *
   * @param buf_in Pointer to the input data buffer (device memory).
   * @param buf_out Pointer to the output compressed data buffer (device
   * memory).
   * @return The size of the compressed data in bytes.
   */
  size_t compress(decompressType *buf_in, compressedType *buf_out) override {
    size_t payload = 0;
    CuSZpHeader h{};
    h.magic = kCuSZpMagic;
    h.elements = n_;
    unsigned char *out = reinterpret_cast<unsigned char *>(buf_out) + kCuSZpHeaderBytes;
    if (float_kind_ == "float")
    {
      const float *in = reinterpret_cast<const float *>(buf_in);
      const float bound = (float)effectiveBound(maxFloat(in, n_), minFloat(in, n_));
      cuSZp_compress_1D_fixed_f32(reinterpret_cast<float *>(buf_in), out, n_,
                                  &payload, bound, cudaStreamDefault);
      h.bound = bound;
    }
    else if (float_kind_ == "double")
    {
      const double *in = reinterpret_cast<const double *>(buf_in);
      const double bound = effectiveBound(maxDouble(in, n_), minDouble(in, n_));
      cuSZp_compress_1D_fixed_f64(reinterpret_cast<double *>(buf_in), out, n_,
                                  &payload, bound, cudaStreamDefault);
      h.bound = bound;
    }
    else
    {
      throw std::invalid_argument("invalid argument for float_kind");
    }
    h.payload = payload;
    if (cudaMemcpy(buf_out, &h, sizeof(h), cudaMemcpyHostToDevice) != cudaSuccess)
      throw std::runtime_error("cuSZp: cannot write the header");
    return kCuSZpHeaderBytes + payload;
  }

  /**
   * @brief Decompresses a cuSZp-compressed buffer.
   *
   * The bound comes from the buffer's header: cuSZp reconstructs each value
   * as quantum x 2 x bound, so it must be the bound the field was compressed
   * with (relative to that field's range), not the configured ErrorBound.
   * The output is cleared first: cuSZp leaves the blocks it quantized to
   * zero unwritten.
   *
   * @param buf_in Pointer to the compressed data buffer (device memory).
   * @param buf_out Pointer to the output decompressed data buffer (device
   * memory).
   * @param compressed_size The size of the compressed input buffer (not used:
   * the header holds cuSZp's size).
   */
  void decompress(compressedType *buf_in, decompressType *buf_out,
                  size_t compressed_size = -1) override {
    CuSZpHeader h{};
    if (cudaMemcpy(&h, buf_in, sizeof(h), cudaMemcpyDeviceToHost) != cudaSuccess)
      throw std::runtime_error("cuSZp: cannot read the header");
    if (h.magic != kCuSZpMagic || h.elements != n_)
      throw std::runtime_error("cuSZp: not a buffer of this compressor");
    unsigned char *in = reinterpret_cast<unsigned char *>(buf_in) + kCuSZpHeaderBytes;
    // cuSZp writes only the blocks whose quantized values are not all zero; it
    // expects a zeroed output, and the output here is a field that holds data.
    const size_t elem = float_kind_ == "double" ? sizeof(double) : sizeof(float);
    if (cudaMemset(buf_out, 0, n_ * elem) != cudaSuccess)
      throw std::runtime_error("cuSZp: cannot clear the output");
    if (float_kind_ == "float")
    {
        cuSZp_decompress_1D_fixed_f32(reinterpret_cast<float *>(buf_out), in, n_,
                                     h.payload, (float)h.bound, cudaStreamDefault);
    }
    else if (float_kind_ == "double")
    {
        cuSZp_decompress_1D_fixed_f64(reinterpret_cast<double *>(buf_out), in, n_,
                                      h.payload, h.bound, cudaStreamDefault);
    }
    else
    {
      throw std::invalid_argument("invalid argument for float_kind");
    }
  }

  /**
   * @brief Gets the name of the compressor.
   *
   * @return The name of the compressor as a string.
   */
  std::string name() override { return "cuszp compressor"; }

  /**
   * @brief Gets a brief description of the compressor.
   *
   * @return A string describing the compressor.
   */
  std::string description() override { return "cuszp compressor"; }

  /**
   * @brief Gets the size of the compressed buffer. **Not supported for cuSZp.**
   *
   * @throws std::runtime_error Always throws an exception since this function
   * is not implemented.
   */
  std::size_t compressedBufferSize(compressedType *buf = nullptr) override {
    throw std::runtime_error(
        "compressedBufferSize is not supported on cuszp");
  }

  /**
   * @brief Gets the maximum possible size of a compressed buffer.
   *
   * The maximum size is calculated based on cuSZp's padding strategy, plus
   * the header that carries the bound.
   *
   * @return The maximum compressed buffer size in bytes.
   */
  std::size_t compressedMaxSize() override {
    // https://github.com/szcompressor/cuSZp/blob/f47064f4edbc00aceb36692232ac7eef3fefaf2b/examples/cuSZp_gpu_f32_api.cpp#L64
    size_t elem_size;

    if (float_kind_ == "float")
        elem_size = sizeof(float);
    else if (float_kind_ == "double")
        elem_size = sizeof(double);
    else
        throw std::invalid_argument("invalid argument for float_kind");

    return kCuSZpHeaderBytes + ((n_ + 262144 - 1) / 262144 * 262144) * elem_size;
  }

private:
  std::string float_kind_;
  const double error_bound_; ///< Error bound relative to each field's range (ErrorBound).

  /// The absolute bound a field is compressed with: ErrorBound x (max - min).
  /// A constant field (all zeros in the first time steps) has no range; then
  /// ErrorBound x |value| (or ErrorBound if the value is 0), so that cuSZp
  /// never gets a zero bound (it divides by it).
  double effectiveBound(double mx, double mn) const {
    const double b = error_bound_ * (mx - mn);
    if (b > 0.0)
      return b;
    const double mag = std::max(std::fabs(mx), std::fabs(mn));
    return error_bound_ * (mag > 0.0 ? mag : 1.0);
  }
  const size_t n1_;          ///< First dimension of input data.
  const size_t n2_;          ///< Second dimension of input data.
  const size_t n3_;          ///< Third dimension of input data.
  const size_t n_;           ///< Total number of elements in the input data.
};
