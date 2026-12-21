// Modified in 2026 by the iFLYTEK Audio Project Team for Kaldi Triton.
// cudamatrix/cu-compressed-matrix.cc

// Copyright      2018  Johns Hopkins University (author: Daniel Povey)

// See ../../COPYING for clarification regarding multiple authors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//  http://www.apache.org/licenses/LICENSE-2.0
//
// THIS CODE IS PROVIDED *AS IS* BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, EITHER EXPRESS OR IMPLIED, INCLUDING WITHOUT LIMITATION ANY IMPLIED
// WARRANTIES OR CONDITIONS OF TITLE, FITNESS FOR A PARTICULAR PURPOSE,
// MERCHANTABLITY OR NON-INFRINGEMENT.
// See the Apache 2 License for the specific language governing permissions and
// limitations under the License.


#if HAVE_CUDA == 1
#ifdef __IS_HIP_COMPILE__
#include <hip/hip_runtime_api.h>
#include <hipblas/hipblas.h>

#include "hipify.h"
#else
#include <cuda_runtime_api.h>
#include <cublas_v2.h>
#endif
#endif

#include <limits>
#include <mutex>
#include <type_traits>
#include <vector>

#include "base/timer.h"
#include "cudamatrix/cu-common.h"
#include "cudamatrix/cu-vector.h"
#include "cudamatrix/cu-device.h"
#include "cudamatrix/cu-kernels.h"
#include "cudamatrix/cu-array.h"
#include "cudamatrix/cu-compressed-matrix.h"
#if HAVE_ACCEL == 1 && HAVE_CUDA != 1
#  include "accel/accel-common.h"
#  include "accel/accel-memory.h"
#  include "accel/accel-stream.h"
#endif
// CUDA-compat gate (T-Head PPU builds with --use-cuda=yes): the generated
// C-ABI header only needs the SDK CUstream type, which the CUDA-compatible
// SDK provides, so the same include serves both pure-accel and CUDA builds.
#if (HAVE_ACCEL == 1 || HAVE_CUDA == 1) && defined(HAVE_TRITON_COMPRESS)
#  include "triton/generated/cudamatrix/triton_compress.h"
#endif

namespace kaldi {

namespace {

#if HAVE_CUDA == 1
inline CUstream TritonPerThreadStream() { return CU_STREAM_PER_THREAD; }
#else
inline void* TritonPerThreadStream() {
#if HAVE_ACCEL == 1
  return reinterpret_cast<void*>(kaldi::accel::AccelPerThreadDefaultStream());
#else
  return nullptr;
#endif
}
#endif

// Thin C-ABI wrappers shared by the pure-accel staging path below and the
// CUDA-compat direct path in CopyFromMat/CopyToMat (they contain no accel::
// calls, and TritonPerThreadStream() resolves to CU_STREAM_PER_THREAD on
// CUDA-compatible builds).
#if (HAVE_ACCEL == 1 || HAVE_CUDA == 1) && defined(HAVE_TRITON_COMPRESS)
template <typename I>
void TritonCompressBoundsCheck(const BaseFloat* /*src*/, const MatrixDim& /*dim*/,
                               I* /*dest*/, MatrixIndexT /*dest_stride*/,
                               float /*inv_scale*/) {
  KALDI_ERR << "Unsupported CuCompressedMatrix integer type";
}

template <>
void TritonCompressBoundsCheck<int8>(const BaseFloat* src, const MatrixDim& dim,
                                     int8* dest, MatrixIndexT dest_stride,
                                     float inv_scale) {
  triton_compress_bounds_check_int8(src, dim.rows, dim.cols, dim.stride,
                                    dest, dest_stride, inv_scale,
                                    TritonPerThreadStream());
}

template <>
void TritonCompressBoundsCheck<uint8>(const BaseFloat* src, const MatrixDim& dim,
                                      uint8* dest, MatrixIndexT dest_stride,
                                      float inv_scale) {
  triton_compress_bounds_check_uint8(src, dim.rows, dim.cols, dim.stride,
                                     dest, dest_stride, inv_scale,
                                     TritonPerThreadStream());
}

template <>
void TritonCompressBoundsCheck<int16>(const BaseFloat* src, const MatrixDim& dim,
                                      int16* dest, MatrixIndexT dest_stride,
                                      float inv_scale) {
  triton_compress_bounds_check_int16(src, dim.rows, dim.cols, dim.stride,
                                     dest, dest_stride, inv_scale,
                                     TritonPerThreadStream());
}

template <>
void TritonCompressBoundsCheck<uint16>(const BaseFloat* src, const MatrixDim& dim,
                                       uint16* dest, MatrixIndexT dest_stride,
                                       float inv_scale) {
  triton_compress_bounds_check_uint16(src, dim.rows, dim.cols, dim.stride,
                                      dest, dest_stride, inv_scale,
                                      TritonPerThreadStream());
}

template <typename I>
void TritonCompressNoBoundsCheck(const BaseFloat* /*src*/, const MatrixDim& /*dim*/,
                                 I* /*dest*/, MatrixIndexT /*dest_stride*/,
                                 float /*inv_scale*/) {
  KALDI_ERR << "Unsupported CuCompressedMatrix integer type";
}

template <>
void TritonCompressNoBoundsCheck<int8>(const BaseFloat* src, const MatrixDim& dim,
                                       int8* dest, MatrixIndexT dest_stride,
                                       float inv_scale) {
  triton_compress_no_bounds_check_int8(src, dim.rows, dim.cols, dim.stride,
                                       dest, dest_stride, inv_scale,
                                       TritonPerThreadStream());
}

template <>
void TritonCompressNoBoundsCheck<uint8>(const BaseFloat* src, const MatrixDim& dim,
                                        uint8* dest, MatrixIndexT dest_stride,
                                        float inv_scale) {
  triton_compress_no_bounds_check_uint8(src, dim.rows, dim.cols, dim.stride,
                                        dest, dest_stride, inv_scale,
                                        TritonPerThreadStream());
}

template <>
void TritonCompressNoBoundsCheck<int16>(const BaseFloat* src, const MatrixDim& dim,
                                        int16* dest, MatrixIndexT dest_stride,
                                        float inv_scale) {
  triton_compress_no_bounds_check_int16(src, dim.rows, dim.cols, dim.stride,
                                        dest, dest_stride, inv_scale,
                                        TritonPerThreadStream());
}

template <>
void TritonCompressNoBoundsCheck<uint16>(const BaseFloat* src, const MatrixDim& dim,
                                         uint16* dest, MatrixIndexT dest_stride,
                                         float inv_scale) {
  triton_compress_no_bounds_check_uint16(src, dim.rows, dim.cols, dim.stride,
                                         dest, dest_stride, inv_scale,
                                         TritonPerThreadStream());
}

template <typename I>
void TritonUncompress(BaseFloat* /*dest*/, const MatrixDim& /*dim*/,
                      const I* /*src*/, MatrixIndexT /*src_stride*/,
                      float /*scale*/) {
  KALDI_ERR << "Unsupported CuCompressedMatrix integer type";
}

template <>
void TritonUncompress<int8>(BaseFloat* dest, const MatrixDim& dim,
                            const int8* src, MatrixIndexT src_stride,
                            float scale) {
  triton_uncompress_int8(dest, dim.rows, dim.cols, dim.stride,
                         src, src_stride, scale, TritonPerThreadStream());
}

template <>
void TritonUncompress<uint8>(BaseFloat* dest, const MatrixDim& dim,
                             const uint8* src, MatrixIndexT src_stride,
                             float scale) {
  triton_uncompress_uint8(dest, dim.rows, dim.cols, dim.stride,
                          src, src_stride, scale, TritonPerThreadStream());
}

template <>
void TritonUncompress<int16>(BaseFloat* dest, const MatrixDim& dim,
                             const int16* src, MatrixIndexT src_stride,
                             float scale) {
  triton_uncompress_int16(dest, dim.rows, dim.cols, dim.stride,
                          src, src_stride, scale, TritonPerThreadStream());
}

template <>
void TritonUncompress<uint16>(BaseFloat* dest, const MatrixDim& dim,
                              const uint16* src, MatrixIndexT src_stride,
                              float scale) {
  triton_uncompress_uint16(dest, dim.rows, dim.cols, dim.stride,
                           src, src_stride, scale, TritonPerThreadStream());
}

// AccelTempBuffer stays pure-accel: it stages host-resident matrices through
// the accel memcpy API, which only exists on builds without a CUDA runtime.
#if HAVE_ACCEL == 1 && HAVE_CUDA != 1
template <typename Real>
class AccelTempBuffer {
 public:
  explicit AccelTempBuffer(size_t count): data_(NULL), bytes_(count * sizeof(Real)) {
    if (bytes_ != 0) {
      accel::AccelCheck(accel::AccelMalloc(reinterpret_cast<void**>(&data_), bytes_),
                        "AccelMalloc");
    }
  }
  ~AccelTempBuffer() {
    if (data_ != NULL) {
      accel::AccelCheck(accel::AccelStreamSynchronize(
                            accel::AccelPerThreadDefaultStream()),
                        "AccelStreamSynchronize temp buffer destruction");
      accel::AccelCheck(accel::AccelFree(data_), "AccelFree");
    }
  }
  Real* data() { return data_; }
  const Real* data() const { return data_; }
  size_t bytes() const { return bytes_; }

 private:
  Real* data_;
  size_t bytes_;
};
#endif  // HAVE_ACCEL && !HAVE_CUDA
#endif  // HAVE_ACCEL || HAVE_CUDA, and HAVE_TRITON_COMPRESS

}  // namespace


template <typename I>
CuCompressedMatrix<I>::CuCompressedMatrix(BaseFloat range, bool truncate):
    data_(NULL), scale_(range / std::numeric_limits<I>::max()),
    truncate_(truncate), num_rows_(0), num_cols_(0), stride_(0) {
#if HAVE_ACCEL == 1
  KALDI_ASSERT(CuDevice::Instantiate().Enabled());
#else
  KALDI_ERR << "You instantiated CuCompressedMatrix while GPU use "
      "was not compiled in.";
#endif
}

template <typename I>
void CuCompressedMatrix<I>::Destroy() {
#if HAVE_ACCEL == 1
  if (data_ != NULL) {
    // we don't bother timing this because Free() won't normally have to
    // access the GPU at all (due to caching).
    CuDevice::Instantiate().Free(data_);
    data_ = NULL;
    num_rows_ = 0;
    num_cols_ = 0;
    stride_ = 0;
  }
#endif
}

template <typename I>
void CuCompressedMatrix<I>::CopyFromMat(
    const CuMatrixBase<BaseFloat> &mat) {
#if HAVE_ACCEL == 1
  KALDI_ASSERT(CuDevice::Instantiate().Enabled());
  if (mat.NumRows() == 0)
    return;
  if (num_rows_ != mat.NumRows() || num_cols_ != mat.NumCols()) {
    Destroy();
#if HAVE_CUDA != 1 && defined(HAVE_TRITON_COMPRESS)
    triton_compress_uint8_sign_init();
#endif
    num_rows_ = mat.NumRows();
    num_cols_ = mat.NumCols();
    stride_ = ((num_cols_ + 31) / 32) * 32;
    data_ = static_cast<I*>(
        CuDevice::Instantiate().Malloc(sizeof(I) * num_rows_ * stride_));
  }

  {
    CuTimer tim;
#if HAVE_CUDA == 1
    // CUDA-compat Triton dispatch (T-Head PPU under KALDI_KERNEL_BACKEND=triton):
    // mat.Data() is already device memory on these builds, so the kernels are
    // called directly without the host-staging the pure-accel path needs.
    // Falls through to the native CUDA kernels when the backend is 'cuda' or
    // the op is not supported by the Triton path.
#if defined(HAVE_TRITON_COMPRESS)
    bool used_triton = false;
    if (kaldi::UseTritonBackend()) {
      MatrixDim src_dim = mat.Dim();
      std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
      if (scale_ == 0.0) {
        if (std::is_same<I, uint8>::value) {
          kaldi::LogTritonOpEvidence("compress", "triton_compress_uint8_sign");
          triton_compress_uint8_sign(mat.Data(), src_dim.rows, src_dim.cols,
                                     src_dim.stride,
                                     reinterpret_cast<uint8*>(data_), stride_,
                                     TritonPerThreadStream());
          used_triton = true;
        }
        // non-uint8 zero-range stays on the CUDA sign kernel (it errors in
        // the pure-accel path); used_triton remains false.
      } else if (truncate_) {
        const BaseFloat inv_scale = 1.0 / scale_;
        kaldi::LogTritonOpEvidence("compress", "triton_compress_bounds_check");
        TritonCompressBoundsCheck<I>(mat.Data(), src_dim, data_, stride_,
                                     inv_scale);
        used_triton = true;
      } else {
        const BaseFloat inv_scale = 1.0 / scale_;
        kaldi::LogTritonOpEvidence("compress", "triton_compress_no_bounds_check");
        TritonCompressNoBoundsCheck<I>(mat.Data(), src_dim, data_, stride_,
                                       inv_scale);
        used_triton = true;
      }
    }
    if (!used_triton) {
#endif  // defined(HAVE_TRITON_COMPRESS)
    dim3 dimGrid, dimBlock;
    GetBlockSizesForSimpleMatrixOperation(NumRows(), NumCols(),
                                          &dimGrid, &dimBlock);

    if (scale_ == 0.0) { // scale == 0 calls a different kernel from the others.
      cuda_mat_compress_sign(dimGrid, dimBlock, mat.Data(), mat.Dim(),
                             data_, stride_);
    } else {
      cuda_mat_compress(dimGrid, dimBlock, mat.Data(), mat.Dim(),
                        data_, stride_, float(1.0 / scale_),
                        truncate_);
    }
    CU_SAFE_CALL(cudaGetLastError());
#if defined(HAVE_TRITON_COMPRESS)
    }
#endif  // defined(HAVE_TRITON_COMPRESS)
#elif defined(HAVE_TRITON_COMPRESS)
    MatrixDim src_dim = mat.Dim();
    AccelTempBuffer<BaseFloat> d_src(static_cast<size_t>(src_dim.rows) *
                                     src_dim.stride);
    accel::AccelCheck(
        accel::AccelMemcpy(d_src.data(), mat.Data(), d_src.bytes(),
                           accel::kAccelMemcpyHostToDevice),
        "AccelMemcpy");
    if (scale_ == 0.0) {
      if (std::is_same<I, uint8>::value) {
        std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
        kaldi::LogTritonOpEvidence("compress", "triton_compress_uint8_sign");
        triton_compress_uint8_sign(d_src.data(), src_dim.rows, src_dim.cols,
                                   src_dim.stride,
                                   reinterpret_cast<uint8*>(data_), stride_,
                                   TritonPerThreadStream());
      } else {
        KALDI_ERR << "Zero-range CuCompressedMatrix sign compression requires "
                  << "uint8 storage on the MLU backend.";
      }
    } else if (truncate_) {
      const BaseFloat inv_scale = 1.0 / scale_;
      std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
      kaldi::LogTritonOpEvidence("compress", "triton_compress_bounds_check");
      TritonCompressBoundsCheck<I>(d_src.data(), src_dim, data_, stride_,
                                   inv_scale);
    } else {
      const BaseFloat inv_scale = 1.0 / scale_;
      std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
      kaldi::LogTritonOpEvidence("compress", "triton_compress_no_bounds_check");
      TritonCompressNoBoundsCheck<I>(d_src.data(), src_dim, data_, stride_,
                                     inv_scale);
    }
    SynchronizeGpu();
#else
    KALDI_ERR << "CuCompressedMatrix requires HAVE_TRITON_COMPRESS on this "
              << "accelerator backend.";
#endif

    CuDevice::Instantiate().AccuProfile(__func__, tim);
  }
#endif
}

template <typename I>
void CuCompressedMatrix<I>::CopyToMat(CuMatrixBase<BaseFloat> *mat) const {
#if HAVE_ACCEL == 1
  KALDI_ASSERT(CuDevice::Instantiate().Enabled());
  KALDI_ASSERT(mat->NumRows() == num_rows_ && mat->NumCols() == num_cols_);
  {
    CuTimer tim;
#if HAVE_CUDA == 1
    // CUDA-compat Triton dispatch: mat->Data() is already device memory, so
    // uncompress writes it directly (no host staging); falls back to the
    // native CUDA kernel when the backend is 'cuda'.
#if defined(HAVE_TRITON_COMPRESS)
    bool used_triton = false;
    if (kaldi::UseTritonBackend()) {
      BaseFloat scale = (scale_ == 0.0 ? 1.0 : scale_);
      MatrixDim dest_dim = mat->Dim();
      std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
      kaldi::LogTritonOpEvidence("compress", "triton_uncompress");
      TritonUncompress<I>(mat->Data(), dest_dim, data_, stride_, scale);
      used_triton = true;
    }
    if (!used_triton) {
#endif  // defined(HAVE_TRITON_COMPRESS)
    dim3 dimGrid, dimBlock;
    GetBlockSizesForSimpleMatrixOperation(NumRows(), NumCols(),
                                          &dimGrid, &dimBlock);
    BaseFloat scale = (scale_ == 0.0 ? 1.0 : scale_);
    cuda_mat_uncompress(dimGrid, dimBlock, mat->Data(), mat->Dim(),
                        data_, stride_, float(scale));
#if defined(HAVE_TRITON_COMPRESS)
    }
#endif  // defined(HAVE_TRITON_COMPRESS)
#elif defined(HAVE_TRITON_COMPRESS)
    BaseFloat scale = (scale_ == 0.0 ? 1.0 : scale_);
    MatrixDim dest_dim = mat->Dim();
    AccelTempBuffer<BaseFloat> d_dest(static_cast<size_t>(dest_dim.rows) *
                                      dest_dim.stride);
    {
      std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
      kaldi::LogTritonOpEvidence("compress", "triton_uncompress");
      TritonUncompress<I>(d_dest.data(), dest_dim, data_, stride_, scale);
    }
    SynchronizeGpu();
    accel::AccelCheck(
        accel::AccelMemcpy(mat->Data(), d_dest.data(), d_dest.bytes(),
                           accel::kAccelMemcpyDeviceToHost),
        "AccelMemcpy");
#else
    KALDI_ERR << "CuCompressedMatrix requires HAVE_TRITON_COMPRESS on this "
              << "accelerator backend.";
#endif
    CuDevice::Instantiate().AccuProfile(__func__, tim);
  }
#endif
}


CuCompressedMatrixBase *NewCuCompressedMatrix(CuCompressedMatrixType t,
                                              BaseFloat range,
                                              bool truncat) {
  if (t == kCompressedMatrixUint8) {
    KALDI_ASSERT(range >= 0);
    return new CuCompressedMatrix<uint8>(range, truncat);
  } else if (t == kCompressedMatrixInt8) {
    KALDI_ASSERT(range >= 0);
    return new CuCompressedMatrix<int8>(range, truncat);
  } else if (t == kCompressedMatrixUint16) {
    KALDI_ASSERT(range > 0);
    return new CuCompressedMatrix<uint16>(range, truncat);
  } else if (t == kCompressedMatrixInt16) {
    KALDI_ASSERT(range > 0);
    return new CuCompressedMatrix<int16>(range, truncat);
  } else {
    KALDI_ERR << "Unknown compressed-matrix type";
    return NULL;
  }
}



} // namespace kaldi
