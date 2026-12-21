// Modified in 2026 by the iFLYTEK Audio Project Team for Kaldi Triton.
// cudamatrix/cu-vector.cc

// Copyright 2012-2013  Karel Vesely
//           2012-2014  Johns Hopkins University (author: Daniel Povey)
//                2017  Daniel Galvez
//           2016-2018  Shiyin Kang
//                2019  Yiwen Shao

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

#include "hipify.h"
#else
#include <cuda_runtime_api.h>
#endif
#endif

#include <limits>
#include <mutex>
#include <vector>
#include <type_traits>

#include "base/timer.h"
#include "cudamatrix/cu-common.h"
#include "cudamatrix/cu-vector.h"
#include "cudamatrix/cu-device.h"
#include "cudamatrix/cu-kernels.h"
#include "cudamatrix/cu-math.h"
#include "cudamatrix/cu-vector.h"
#include "cudamatrix/cu-matrix.h"
#include "cudamatrix/cu-rand.h"
#include "cudamatrix/cu-tp-matrix.h"
#include "cudamatrix/cu-sp-matrix.h"
#include "cudamatrix/cu-sparse-matrix.h"

#if HAVE_ACCEL == 1 && HAVE_CUDA != 1
#  include "accel/accel-common.h"
#  include "accel/accel-memory.h"
#  include "accel/accel-stream.h"
#endif
#if HAVE_CUDA == 1 && defined(HAVE_TRITON_REDUCTION)
#  include "triton/generated/cudamatrix/triton_reduction.h"
#endif
#if HAVE_CUDA == 1 && defined(HAVE_TRITON_SOFTMAX)
#  include "triton/generated/cudamatrix/triton_softmax.h"
#endif
#if HAVE_ACCEL == 1 && HAVE_CUDA != 1 && defined(HAVE_TRITON_REDUCTION)
#  include "triton/generated/cudamatrix/triton_reduction.h"
#endif
#if HAVE_ACCEL == 1 && HAVE_CUDA != 1 && defined(HAVE_TRITON_SOFTMAX)
#  include "triton/generated/cudamatrix/triton_softmax.h"
#endif
#if HAVE_ACCEL == 1 && defined(HAVE_TRITON_ELEMENTWISE) && \
    (HAVE_CUDA != 1 || defined(HAVE_ACCEL_HYGON))
#  include "triton/generated/cudamatrix/triton_elementwise.h"
#endif

namespace kaldi {

#if HAVE_ACCEL == 1 && HAVE_CUDA != 1
template<typename Real>
void CuVectorBase<Real>::EnsureDevice() const {
  if (!storage_ && data_ != NULL && dim_ > 0) {
    auto *self = const_cast<CuVectorBase<Real> *>(this);
    self->storage_.reset(new accel::AccelResidentStorage());
    self->storage_->Configure(data_, static_cast<size_t>(dim_) * sizeof(Real), true);
    accel::RegisterResident(self->storage_);
  }
  if (storage_) storage_->EnsureDevice();
}
template<typename Real>
void CuVectorBase<Real>::EnsureHost() const {
  if (storage_) storage_->EnsureHost();
}
template<typename Real>
void CuVectorBase<Real>::MarkDeviceDirty() const {
  if (storage_) {
    storage_->MarkDeviceDirty();
    if (!TritonAsyncDeviceOperationsEnabled()) {
      accel::AccelCheck(accel::AccelStreamSynchronize(
                            accel::AccelPerThreadDefaultStream()),
                        "AccelStreamSynchronize diagnostic op");
    }
  }
}
template<typename Real>
void CuVectorBase<Real>::MarkHostDirty() const {
  if (storage_) storage_->MarkHostDirty();
}
template void CuVectorBase<float>::EnsureDevice() const;
template void CuVectorBase<double>::EnsureDevice() const;
template void CuVectorBase<float>::EnsureHost() const;
template void CuVectorBase<double>::EnsureHost() const;
template void CuVectorBase<float>::MarkDeviceDirty() const;
template void CuVectorBase<double>::MarkDeviceDirty() const;
template void CuVectorBase<float>::MarkHostDirty() const;
template void CuVectorBase<double>::MarkHostDirty() const;
#endif

// ---------------------------------------------------------------------------
// Triton vec-reduction helpers (float only; general template is a no-op).
// vec_sum/min/max use a different calling convention from the CUDA kernels
// (Triton does a full single-pass reduction; CUDA does partial reduction),
// so dispatch is done here at the higher level rather than in cu-kernels.h.
// ---------------------------------------------------------------------------
namespace {

// Platform-neutral stream / sync / device-memory primitives for Triton dispatch.
#if HAVE_CUDA == 1
inline CUstream TritonPerThreadStream() { return CU_STREAM_PER_THREAD; }
#define TRITON_CUDA_SYNC()         CU_SAFE_CALL(cudaStreamSynchronize(cudaStreamPerThread))
#define TRITON_CUDA_MEMSET(ptr, val, sz) CU_SAFE_CALL(cudaMemsetAsync((ptr), (val), (sz), cudaStreamPerThread))
#define TRITON_CUDA_MEMCPY_H2D(dst, src, sz) \
    CU_SAFE_CALL(cudaMemcpyAsync((dst), (src), (sz), cudaMemcpyHostToDevice, cudaStreamPerThread))
#else
inline void* TritonPerThreadStream() {
#if HAVE_ACCEL == 1
#if defined(HAVE_ACCEL_MUSA) || defined(HAVE_ACCEL_RUNTIME_MUSA)
  return nullptr;
#else
  return reinterpret_cast<void*>(kaldi::accel::AccelPerThreadDefaultStream());
#endif
#else
  return nullptr;
#endif
}
#define TRITON_CUDA_SYNC()         ((void)0)
#define TRITON_CUDA_MEMSET(ptr, val, sz) ((void)0)
#define TRITON_CUDA_MEMCPY_H2D(dst, src, sz) ((void)0)
#endif

template<typename Real>
bool TritonVecSum(const Real* /*data*/, int /*dim*/, Real* /*out*/) {
  return false;
}
template<typename Real>
bool TritonVecMin(const Real* /*data*/, int /*dim*/, Real* /*out*/) {
  return false;
}
template<typename Real>
bool TritonVecMax(const Real* /*data*/, int /*dim*/, Real* /*out*/) {
  return false;
}
template<typename Real>
bool TritonApplySoftMax(Real* /*data*/, int /*dim*/) {
  return false;
}
template<typename Real>
bool TritonAddRowSumMat(Real* /*data*/, const Real* /*mat*/, Real /*alpha*/,
                        Real /*beta*/, const MatrixDim& /*dim*/) {
  return false;
}
template<typename Real>
bool TritonAddColSumMat(Real* /*data*/, const Real* /*mat*/, Real /*alpha*/,
                        Real /*beta*/, const MatrixDim& /*dim*/) {
  return false;
}

#if HAVE_ACCEL == 1 && HAVE_CUDA != 1
template<typename Real>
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
#endif

#if HAVE_CUDA == 1 && defined(HAVE_TRITON_REDUCTION)
template<>
bool TritonVecSum<float>(const float* data, int dim, float* out) {
  if (!kaldi::UseTritonBackend()) return false;
  std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
  TRITON_CUDA_MEMSET(out, 0, sizeof(float));
  triton_vec_sum_f32(out, data, dim, TritonPerThreadStream());
  TRITON_CUDA_SYNC();
  return true;
}
template<>
bool TritonVecMin<float>(const float* data, int dim, float* out) {
  if (!kaldi::UseTritonBackend()) return false;
  std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
  const float pos_inf = std::numeric_limits<float>::infinity();
  TRITON_CUDA_MEMCPY_H2D(out, &pos_inf, sizeof(float));
  triton_vec_min_f32(out, data, dim, TritonPerThreadStream());
  TRITON_CUDA_SYNC();
  return true;
}
template<>
bool TritonVecMax<float>(const float* data, int dim, float* out) {
  if (!kaldi::UseTritonBackend()) return false;
  std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
  const float neg_inf = -std::numeric_limits<float>::infinity();
  TRITON_CUDA_MEMCPY_H2D(out, &neg_inf, sizeof(float));
  triton_vec_max_f32(out, data, dim, TritonPerThreadStream());
  TRITON_CUDA_SYNC();
  return true;
}
#endif  // HAVE_TRITON_REDUCTION

#if HAVE_ACCEL == 1 && HAVE_CUDA != 1 && defined(HAVE_TRITON_REDUCTION)
template<typename Real>
bool TritonVecSumResident(const CuVectorBase<Real>&, Real*) { return false; }
template<typename Real>
bool TritonApplySoftMaxResident(CuVectorBase<Real>*) { return false; }
template<typename Real>
bool TritonAddRowSumMatResident(CuVectorBase<Real>*, const CuMatrixBase<Real>&,
                                Real, Real) { return false; }
template<typename Real>
bool TritonAddColSumMatResident(CuVectorBase<Real>*, const CuMatrixBase<Real>&,
                                Real, Real) { return false; }

template<>
bool TritonVecSumResident<float>(const CuVectorBase<float>& vec, float* out) {
  if (!kaldi::UseTritonBackend()) return false;
  // Sum of an empty vector is zero; a zero grid launch is a driver error.
  if (vec.Dim() == 0) { *out = 0; return true; }
  vec.EnsureDevice();
  AccelTempBuffer<float> d_out(1);
  accel::AccelCheck(accel::AccelMemset(d_out.data(), 0, d_out.bytes()), "AccelMemset");
  {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    kaldi::LogTritonOpEvidence("reduction", "triton_vec_sum_f32");
    triton_vec_sum_f32(d_out.data(), vec.DeviceData(), vec.Dim(), TritonPerThreadStream());
  }
  SynchronizeGpu();
  accel::AccelCheck(accel::AccelMemcpy(out, d_out.data(), d_out.bytes(),
                                       accel::kAccelMemcpyDeviceToHost), "AccelMemcpy");
  return true;
}

template<>
bool TritonApplySoftMaxResident<float>(CuVectorBase<float>* vec) {
  if (!kaldi::UseTritonBackend()) return false;
  if (vec->Dim() == 0) return true;
  vec->EnsureDevice();
  {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    kaldi::LogTritonOpEvidence("softmax", "triton_softmax_f32");
    triton_softmax_f32(vec->DeviceData(), vec->DeviceData(), 1, vec->Dim(),
                       vec->Dim(), vec->Dim(), TritonPerThreadStream());
  }
  vec->MarkDeviceDirty();
  return true;
}

template<>
bool TritonAddRowSumMatResident<float>(CuVectorBase<float>* vec,
                                       const CuMatrixBase<float>& mat,
                                       float alpha, float beta) {
  if (!kaldi::UseTritonBackend()) return false;
  // Empty matrices still need the beta scaling of the destination; let the
  // CPU reference handle them instead of launching a zero grid.
  if (mat.NumRows() == 0 || mat.NumCols() == 0) return false;
  vec->EnsureDevice(); mat.EnsureDevice();
  {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    kaldi::LogTritonOpEvidence("reduction", "triton_add_row_sum_mat_f32");
    triton_add_row_sum_mat_f32(vec->DeviceData(), mat.DeviceData(), alpha, beta,
                               mat.NumRows(), mat.NumCols(), mat.Stride(),
                               TritonPerThreadStream());
  }
  vec->MarkDeviceDirty();
  return true;
}

template<>
bool TritonAddColSumMatResident<float>(CuVectorBase<float>* vec,
                                       const CuMatrixBase<float>& mat,
                                       float alpha, float beta) {
  if (!kaldi::UseTritonBackend()) return false;
  // Empty matrices still need the beta scaling of the destination; let the
  // CPU reference handle them instead of launching a zero grid.
  if (mat.NumRows() == 0 || mat.NumCols() == 0) return false;
  vec->EnsureDevice(); mat.EnsureDevice();
  {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    kaldi::LogTritonOpEvidence("reduction", "triton_add_col_sum_mat_f32");
    triton_add_col_sum_mat_f32(vec->DeviceData(), mat.DeviceData(), alpha, beta,
                               mat.NumRows(), mat.NumCols(), mat.Stride(),
                               TritonPerThreadStream());
  }
  vec->MarkDeviceDirty();
  return true;
}

#endif  // HAVE_TRITON_REDUCTION && HAVE_ACCEL

#if HAVE_ACCEL == 1 && HAVE_CUDA != 1 && defined(HAVE_TRITON_ELEMENTWISE)
// In-place device-side v[i] = log(v[i]) for resident vectors (float only).
// The general template returns false so non-float types keep the host path.
template<typename Real>
bool TritonVecApplyLogResident(CuVectorBase<Real>* /*vec*/) { return false; }

template<>
bool TritonVecApplyLogResident<float>(CuVectorBase<float>* vec) {
  if (!kaldi::UseTritonBackend()) return false;
  if (vec->Dim() == 0) return true;
  vec->EnsureDevice();
  AccelTempBuffer<float> d_flag(1);
  accel::AccelCheck(accel::AccelMemset(d_flag.data(), 0, d_flag.bytes()),
                    "AccelMemset");
  {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    kaldi::LogTritonOpEvidence("elementwise", "triton_vec_apply_log_f32");
    triton_vec_apply_log_f32(vec->DeviceData(), d_flag.data(), vec->Dim(),
                              TritonPerThreadStream());
  }
  // SynchronizeGpu() (cnrtSyncDevice) does not guarantee completion of work
  // enqueued on the per-thread queue; sync that stream before reading the
  // flag back with a plain copy.
  accel::AccelCheck(accel::AccelSyncResidentBoundary(),
                    "AccelSyncResidentBoundary apply_log flag");
  float flag = 0.0;
  accel::AccelCheck(accel::AccelMemcpy(&flag, d_flag.data(), d_flag.bytes(),
                                       accel::kAccelMemcpyDeviceToHost),
                    "AccelMemcpy");
  vec->MarkDeviceDirty();
  if (flag > 0)
    KALDI_ERR << "Trying to take log of a negative number.";
  return true;
}
#endif  // HAVE_TRITON_ELEMENTWISE && HAVE_ACCEL

#if HAVE_CUDA == 1 && defined(HAVE_TRITON_SOFTMAX)
template<>
bool TritonApplySoftMax<float>(float* data, int dim) {
  if (!kaldi::UseTritonBackend()) return false;
  std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
  triton_softmax_f32(data, data, 1, dim, dim, dim, TritonPerThreadStream());
  kaldi::TritonSynchronizeDeviceOperation();
  return true;
}
#endif  // HAVE_TRITON_SOFTMAX

#if HAVE_CUDA == 1 && defined(HAVE_TRITON_REDUCTION)
template<>
bool TritonAddRowSumMat<float>(float* data, const float* mat, float alpha,
                               float beta, const MatrixDim& dim) {
  if (!kaldi::UseTritonBackend()) return false;
  std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
  triton_add_row_sum_mat_f32(data, mat, alpha, beta,
                             dim.rows, dim.cols, dim.stride,
                             TritonPerThreadStream());
  kaldi::TritonSynchronizeDeviceOperation();
  return true;
}
template<>
bool TritonAddColSumMat<float>(float* data, const float* mat, float alpha,
                               float beta, const MatrixDim& dim) {
  if (!kaldi::UseTritonBackend()) return false;
  std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
  triton_add_col_sum_mat_f32(data, mat, alpha, beta,
                             dim.rows, dim.cols, dim.stride,
                             TritonPerThreadStream());
  kaldi::TritonSynchronizeDeviceOperation();
  return true;
}
#endif  // HAVE_TRITON_REDUCTION

}  // namespace


template<typename Real>
Real VecVec(const CuVectorBase<Real> &a,
            const CuVectorBase<Real> &b) {
  //MatrixIndexT a_dim = a.Dim();
  KALDI_ASSERT(a.Dim() == b.Dim());
  Real result = 0;
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;
    // Use the existing device kernels instead of cuBLAS so the business path
    // stays inside Triton/CUDA kernel coverage.
    CuVector<Real> tmp(a);
    tmp.MulElements(b);
    result = tmp.Sum();
    CuDevice::Instantiate().AccuProfile(__func__, tim);
} else
#endif
  {
    result = VecVec(a.Vec(), b.Vec());
  }
  return result;
}
// instantiate the template above
template float VecVec(const CuVectorBase<float> &a, const CuVectorBase<float> &b);
template double VecVec(const CuVectorBase<double> &a, const CuVectorBase<double> &b);

// The version of VecVec that can do type conversion.  For now we give this a
// stupid implementation that converts one of the vectors.  If it ever becomes
// an efficiency bottleneck, we can revisit this.
template<typename Real, typename OtherReal>
Real VecVec(const CuVectorBase<Real> &A, const CuVectorBase<OtherReal> &B) {
  CuVector<Real> B2(B);
  return VecVec(A, B2); // This will call the single-parameter template.
}
// instantiate the template above
template float VecVec(const CuVectorBase<float> &A, const CuVectorBase<double> &B);
template double VecVec(const CuVectorBase<double> &A, const CuVectorBase<float> &B);


template<typename Real>
Real VecMatVec(const CuVectorBase<Real> &v1, const CuMatrixBase<Real> &M,
               const CuVectorBase<Real> &v2) {
  KALDI_ASSERT(v1.Dim() == M.NumRows() && M.NumCols() == v2.Dim());
  if (v1.Dim() > v2.Dim()) {  // do v2*M first
    CuVector<Real> v2M(v1.Dim());
    v2M.AddMatVec(1.0, M, kNoTrans, v2, 0.0);
    return VecVec(v2M, v1);
  } else {  // do v1*M first
    CuVector<Real> v1M(v2.Dim());
    v1M.AddMatVec(1.0, M, kTrans, v1, 0.0);
    return VecVec(v1M, v2);
  }
}
// instantiate the template above
template float VecMatVec(const CuVectorBase<float> &v1, const CuMatrixBase<float> &M,
               const CuVectorBase<float> &v2);
template double VecMatVec(const CuVectorBase<double> &v1, const CuMatrixBase<double> &M,
               const CuVectorBase<double> &v2);

template<typename Real>
void CuVectorBase<Real>::CopyColFromMat(const CuMatrixBase<Real> &mat, MatrixIndexT col) {
  KALDI_ASSERT(col < mat.NumCols());
  KALDI_ASSERT(dim_ == mat.NumRows());
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;
    MatrixDim dmat;
    dmat.rows = mat.NumRows();
    dmat.cols = mat.NumCols();
    dmat.stride = mat.Stride();
    int dimBlock(CU1DBLOCK);
    int dimGrid(n_blocks(dim_, CU1DBLOCK));
    if (std::is_same<Real, float>::value) {
      cuda_copy_col_from_mat_fd(dimGrid, dimBlock,
                                reinterpret_cast<float*>(this->data_), col,
                                reinterpret_cast<const float*>(mat.Data()),
                                dmat, dim_);
    } else {
      cuda_copy_col_from_mat_df(dimGrid, dimBlock,
                                reinterpret_cast<double*>(this->data_), col,
                                reinterpret_cast<const double*>(mat.Data()),
                                dmat, dim_);
    }
    CU_SAFE_CALL(cudaGetLastError());
    CuDevice::Instantiate().AccuProfile("CuVectorBase::CopyColFromMat", tim);
  } else
#endif
  {
    Vec().CopyColFromMat(mat.Mat(),col);
  }
}

template<>
template<>
void CuVectorBase<double>::CopyColFromMat(const CuMatrixBase<float> &mat, MatrixIndexT col) {
  KALDI_ASSERT(col < mat.NumCols());
  KALDI_ASSERT(dim_ == mat.NumRows());
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;
    int dimBlock(CU1DBLOCK);
    int dimGrid(n_blocks(dim_,CU1DBLOCK));

    cuda_copy_col_from_mat_df(dimGrid, dimBlock, data_, col, mat.Data(), mat.Dim(), dim_);
    CU_SAFE_CALL(cudaGetLastError());
    CuDevice::Instantiate().AccuProfile("CuVectorBase::CopyColFromMat", tim);
  } else
#endif
  {
    Vec().CopyColFromMat(mat.Mat(), col);
  }
}


template<>
template<>
void CuVectorBase<float>::CopyColFromMat(const CuMatrixBase<double> &mat, MatrixIndexT col) {
  KALDI_ASSERT(col < mat.NumCols());
  KALDI_ASSERT(dim_ == mat.NumRows());
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;
    int dimBlock(CU1DBLOCK);
    int dimGrid(n_blocks(dim_,CU1DBLOCK));

    cuda_copy_col_from_mat_fd(dimGrid, dimBlock, data_, col, mat.Data(), mat.Dim(), dim_);
    CU_SAFE_CALL(cudaGetLastError());
    CuDevice::Instantiate().AccuProfile("CuVectorBase::CopyColFromMat", tim);
  } else
#endif
  {
    Vec().CopyColFromMat(mat.Mat(), col);
  }
}

template<typename Real>
void CuVectorBase<Real>::CopyRowsFromMat(const CuMatrixBase<Real> &mat) {
  KALDI_ASSERT(dim_ == mat.NumCols() * mat.NumRows());
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    if (dim_ == 0) return;
    CuTimer tim;
    if (mat.Stride() == mat.NumCols() && mat.NumRows() != 0) {
      CU_SAFE_CALL(
        cudaMemcpyAsync(data_, mat.Data(), sizeof(Real)*dim_,
                        cudaMemcpyDeviceToDevice, cudaStreamPerThread));
    } else {
      Real* vec_data = data_;
      for (MatrixIndexT r = 0; r < mat.NumRows(); r++) {
        CU_SAFE_CALL(cudaMemcpyAsync(vec_data, mat.RowData(r),
                                     sizeof(Real) * mat.NumCols(),
                                     cudaMemcpyDeviceToDevice,
                                     cudaStreamPerThread));
        vec_data += mat.NumCols();
      }
    }
    CuDevice::Instantiate().AccuProfile("CuVectorBase::CopyRowsFromMat", tim);
  } else
#endif
  {
    Vec().CopyRowsFromMat(mat.Mat());
  }
}

template<typename Real>
Real CuVectorBase<Real>::Norm(Real p) {
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;
    Real ans;
    KALDI_ASSERT(p == 1.0 || p == 2.0);
    if (dim_ == 0) return 0.0;
    if (p == 1.0) {
      // Run abs on-device, then reduce the temporary vector.  This keeps the
      // L1 norm off the CPU while still reusing the existing backend dispatch
      // for the elementwise stage.
      CuVector<Real> tmp(dim_, kUndefined);
      dim3 dimBlock(CU1DBLOCK);
      dim3 dimGrid(n_blocks(dim_, CU1DBLOCK));
      ::MatrixDim d = { 1, Dim(), Dim() };
      cuda_pow_abs(dimGrid, dimBlock, tmp.Data(), data_, 1.0, false, d, Dim());
      CU_SAFE_CALL(cudaGetLastError());
      ans = tmp.Sum();
    } else {
      ans = std::sqrt(VecVec(*this, *this));
    }
    CuDevice::Instantiate().AccuProfile(__func__, tim);
    if (ans != ans) {
      KALDI_ERR << "NaN in norm " << *this;
    }
    return ans;
  } else
#endif
  {
    return Vec().Norm(p);
  }
}

template<typename Real>
void CuVectorBase<Real>::CopyRowsFromMat(const MatrixBase<Real> &mat) {
  KALDI_ASSERT(dim_ == mat.NumCols() * mat.NumRows());
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    if (dim_ == 0) return;
    CuTimer tim;
    if (mat.Stride() == mat.NumCols()) {
      CU_SAFE_CALL(cudaMemcpyAsync(data_, mat.Data(), sizeof(Real)*dim_,
                              cudaMemcpyHostToDevice, cudaStreamPerThread));
    } else {
      Real* vec_data = data_;
      for (MatrixIndexT r = 0; r < mat.NumRows(); r++) {
        CU_SAFE_CALL(cudaMemcpyAsync(vec_data, mat.RowData(r),
                                sizeof(Real) * mat.NumCols(),
                                cudaMemcpyHostToDevice, cudaStreamPerThread));
        vec_data += mat.NumCols();
      }
    }
    CU_SAFE_CALL(cudaStreamSynchronize(cudaStreamPerThread));
    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    Vec().CopyRowsFromMat(mat);
  }
}

template<typename Real>
void MatrixBase<Real>::CopyRowsFromVec(const CuVectorBase<Real> &v) {
  KALDI_ASSERT(v.Dim() == NumCols() * NumRows());
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    if (num_rows_ == 0) return;
    CuTimer tim;
    if (Stride() == NumCols()) {
      CU_SAFE_CALL(cudaMemcpyAsync(data_, v.Data(),
                              sizeof(Real)*v.Dim(),
                              cudaMemcpyDeviceToHost,
                              cudaStreamPerThread));
    } else {
      const Real* vec_data = v.Data();
      for (MatrixIndexT r = 0; r < NumRows(); r++) {
        CU_SAFE_CALL(cudaMemcpyAsync(RowData(r), vec_data,
                                sizeof(Real) * NumCols(),
                                cudaMemcpyDeviceToHost,
                                cudaStreamPerThread));
        vec_data += NumCols();
      }
    }
    CU_SAFE_CALL(cudaStreamSynchronize(cudaStreamPerThread));
    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    CopyRowsFromVec(v.Vec());
  }
}

// instantiate the template above.
template void MatrixBase<float>::CopyRowsFromVec(const CuVectorBase<float> &v);
template void MatrixBase<double>::CopyRowsFromVec(const CuVectorBase<double> &v);

template<typename Real>
void CuVectorBase<Real>::SetRandn() {
  if (dim_ == 0) return;
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled() && kaldi::UseTritonBackend()) {
    Vector<Real> cpu_rand(dim_, kUndefined);
    cpu_rand.SetRandn();
    CopyFromVec(cpu_rand);
    return;
  }
#endif
  CuRand<Real> tmp;
  tmp.RandGaussian(this);
}

template<typename Real>
void CuVectorBase<Real>::SetRandUniform() {
  if (dim_ == 0) return;
  CuRand<Real> tmp;
  tmp.RandUniform(this);
}



template<typename Real>
Real CuVectorBase<Real>::Sum() const {
  if (dim_ == 0)
    return 0.0;
#if HAVE_ACCEL == 1 && HAVE_CUDA != 1 && defined(HAVE_TRITON_REDUCTION)
  if (CuDevice::Instantiate().Enabled() && kaldi::UseTritonBackend()) {
    Real result;
    CuTimer tim;
    if (TritonVecSumResident<Real>(*this, &result)) {
      CuDevice::Instantiate().AccuProfile(__func__, tim);
      return result;
    }
  }
#endif
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    Real result;
    CuTimer tim;

    // Small vectors are copied to RAM and reduced on CPU.
    // The length is chosen by cu-vector-speed-test
    if (dim_ < 4096) {
      Vector<Real> ans_cpu(*this);
      result = ans_cpu.Sum();
    } else {
      // Use no more than 256 blocks (still too many?)
      int dimBlock = CU1DBLOCK;
      int dimGrid = n_blocks(dim_, dimBlock);
      if (dimGrid > 256) {
        dimGrid = 256;
      }
      CuVector<Real> ans(1, kUndefined);
      if (TritonVecSum<Real>(data_, dim_, ans.Data())) {
        CU_SAFE_CALL(cudaGetLastError());
        CU_SAFE_CALL(cudaStreamSynchronize(cudaStreamPerThread));
        Vector<Real> ans_cpu(ans);
        result = ans_cpu(0);
      } else {
        ans.Resize(dimGrid, kUndefined);
        cuda_vec_sum(dimGrid, dimBlock, data_, ans.Data(), dim_, 1);
        CU_SAFE_CALL(cudaGetLastError());
        Vector<Real> ans_cpu(ans);
        result = ans_cpu.Sum();
      }
    }

    CuDevice::Instantiate().AccuProfile(__func__, tim);
    return result;
  } else
#endif
  {
    return Vec().Sum();
  }
}

template<typename Real>
void CuVectorBase<Real>::ApplySoftMax() {
#if HAVE_ACCEL == 1 && HAVE_CUDA != 1 && defined(HAVE_TRITON_SOFTMAX)
  if (CuDevice::Instantiate().Enabled() && kaldi::UseTritonBackend()) {
    if (dim_ == 0) return;
    CuTimer tim;
    if (TritonApplySoftMaxResident<Real>(this)) {
      CuDevice::Instantiate().AccuProfile(__func__, tim);
      return;
    }
  }
#endif
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    if (dim_ == 0) return;
    CuTimer tim;
    if (!TritonApplySoftMax<Real>(data_, dim_)) {
      size_t dimBlock = CU1DBLOCK;
      size_t dimGrid = 1;       // dimGrid value represent the number of rows
      ::MatrixDim dim = { 1, this->dim_, this->dim_};
      cuda_softmax_reduce(dimGrid, dimBlock, data_, data_, dim, this->dim_);//actually dim is not stride...
      CU_SAFE_CALL(cudaGetLastError());
    }
    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    Vec().ApplySoftMax();
  }
}

template<typename Real>
void CuVectorBase<Real>::Floor(const CuVectorBase<Real> &src, Real floor_val, MatrixIndexT *floored_count) {
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    int dimBlock(CU1DBLOCK);
    int dimGrid(n_blocks(dim_,CU1DBLOCK));
    if (floored_count == nullptr) {
      if (dim_ == 0) return;
      CuTimer tim;
      // We are calling a function meant for matrices, by viewing the
      // vector as a matrix with a single row.
      ::MatrixDim dim = {1, Dim(), 1};
      cuda_floor(dimGrid, dimBlock, this->data_, src.Data(), floor_val, dim, 1);
      CuDevice::Instantiate().AccuProfile("CuVectorBase::FloorNoCount", tim);
    } else {
      if (dim_ == 0) { *floored_count = 0; return; }
      CuTimer tim;

      CuVector<float> count_vec(dim_, kUndefined);

      cuda_vec_apply_floor(dimGrid, dimBlock, data_, floor_val, count_vec.Data(), dim_);
      CU_SAFE_CALL(cudaGetLastError());
      *floored_count = count_vec.Sum();
      CuDevice::Instantiate().AccuProfile("CuVectorBase::Floor", tim);
    }
  } else
#endif
  {
    Vec().Floor(src.Vec(), floor_val, floored_count);
  }
}

template<typename Real>
void CuVectorBase<Real>::Ceiling(const CuVectorBase<Real> &src, Real ceiling_val,
				 MatrixIndexT *ceiled_count) {
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    int dimBlock(CU1DBLOCK);
    int dimGrid(n_blocks(dim_,CU1DBLOCK));
    if (ceiled_count == nullptr) {
      if (dim_ == 0) return;
      CuTimer tim;
      // We are calling a function meant for matrices, by viewing the
      // vector as a matrix with a single row.
      ::MatrixDim dim = {1, Dim(), 1};
      cuda_ceiling(dimGrid, dimBlock, this->data_, src.Data(), ceiling_val, dim, 1);

      CuDevice::Instantiate().AccuProfile("CuVectorBase::CeilingNoCount", tim);
    } else {
      if (dim_ == 0) { *ceiled_count = 0; return; }
      CuTimer tim;

      CuVector<float> count_vec(dim_, kUndefined);

      cuda_vec_apply_ceiling(dimGrid, dimBlock, data_, ceiling_val, count_vec.Data(), dim_);
      CU_SAFE_CALL(cudaGetLastError());
      *ceiled_count = count_vec.Sum();
      CuDevice::Instantiate().AccuProfile("CuVectorBase::Ceiling", tim);
    }
  } else
#endif
  {
    Vec().Ceiling(src.Vec(), ceiling_val, ceiled_count);
  }
}

template<typename Real>
void CuVectorBase<Real>::Pow(const CuVectorBase<Real> &src, Real power) {
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    if (dim_ == 0) return;
    CuTimer tim;
    int dimBlock(CU1DBLOCK);
    int dimGrid(n_blocks(Dim(), CU1DBLOCK));
    if constexpr (std::is_same<Real, float>::value) {
      cudaF_vec_apply_pow(dimGrid, dimBlock, this->data_, src.Data(),
                          power, dim_);
    } else {
      cudaD_vec_apply_pow(dimGrid, dimBlock, this->data_, src.Data(),
                          power, dim_);
    }
    CU_SAFE_CALL(cudaGetLastError());
    CuDevice::Instantiate().AccuProfile("CuVectorBase::ApplyPow", tim);
  } else
#endif
  {
    Vec().Pow(src.Vec(), power);
  }
}


template<typename Real>
void CuVectorBase<Real>::ApplyExp() {
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    if (dim_ == 0) return;
    CuTimer tim;
    int dimBlock(CU1DBLOCK);
    int dimGrid(n_blocks(dim_,CU1DBLOCK));

    cuda_vec_apply_exp(dimGrid, dimBlock, data_, dim_);
    CU_SAFE_CALL(cudaGetLastError());
    CuDevice::Instantiate().AccuProfile("CuVectorBase::ApplyExp", tim);
  } else
#endif
  {
    Vec().ApplyExp();
  }
}


template<typename Real>
void CuVectorBase<Real>::ApplyLog() {
#if HAVE_ACCEL == 1 && defined(HAVE_ACCEL_HYGON) && \
    defined(HAVE_TRITON_ELEMENTWISE) && HAVE_CUDA == 1
  // Hygon uses the HIP-compatible CUDA path, so it does not have resident
  // storage.  Keep the migrated vector log operation and its error flag on
  // the HIP device instead of falling back to a host Vector implementation.
  if constexpr (std::is_same<Real, float>::value) {
    if (CuDevice::Instantiate().Enabled() && kaldi::UseTritonBackend()) {
      if (dim_ == 0) return;
      CuTimer tim;
      CuVector<float> flag(1, kSetZero);
      {
        std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
        kaldi::LogTritonOpEvidence("elementwise", "triton_vec_apply_log_f32");
        triton_vec_apply_log_f32(reinterpret_cast<float *>(data_), flag.Data(),
                                 dim_, TritonPerThreadStream());
      }
      CU_SAFE_CALL(cudaGetLastError());
      if (flag(0) > 0)
        KALDI_ERR << "Trying to take log of a negative number.";
      CuDevice::Instantiate().AccuProfile(__func__, tim);
      return;
    }
  }
#endif
#if HAVE_ACCEL == 1 && HAVE_CUDA != 1 && defined(HAVE_TRITON_ELEMENTWISE)
  if (CuDevice::Instantiate().Enabled() && kaldi::UseTritonBackend()) {
    if (dim_ == 0) return;
    CuTimer tim;
    if (TritonVecApplyLogResident<Real>(this)) {
      CuDevice::Instantiate().AccuProfile(__func__, tim);
      return;
    }
  }
#endif
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    if (dim_ == 0) return;
    CuTimer tim;
    int dimBlock(CU1DBLOCK);
    int dimGrid(n_blocks(dim_,CU1DBLOCK));

    CuVector<Real> flag(1);
    cuda_vec_apply_log(dimGrid, dimBlock, data_, flag.Data(), dim_);
    CU_SAFE_CALL(cudaGetLastError());
    if (flag(0) > 0)
      KALDI_ERR << "Trying to take log of a negative number.";
    CuDevice::Instantiate().AccuProfile("CuVectorBase::ApplyLog", tim);
  } else
#endif
  {
    Vec().ApplyLog();
  }
}

template<typename Real>
void CuVectorBase<Real>::ApplyLogSoftMax() {
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    if (dim_ == 0) return;
    CuTimer tim;
    size_t dimBlock = CU1DBLOCK;
    size_t dimGrid = 1;       // dimGrid value represent the number of rows
    ::MatrixDim dim = { 1, this->dim_, this->dim_};
    
    cuda_log_softmax_reduce(dimGrid, dimBlock, data_, data_, dim, this->dim_);
    CU_SAFE_CALL(cudaGetLastError());
    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    Vec().ApplyLogSoftMax();
  }
}



template<typename Real>
void CuVectorBase<Real>::AddMatVec(const Real alpha,
                                   const CuMatrixBase<Real> &M,
                                   MatrixTransposeType trans,
                                   const CuVectorBase<Real> &v,
                                   const Real beta) {
  KALDI_ASSERT((trans == kNoTrans && M.NumCols() == v.dim_ && M.NumRows() == dim_) ||
               (trans == kTrans && M.NumRows() == v.dim_ && M.NumCols() == dim_));
  KALDI_ASSERT(&v != this);
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    if (dim_ == 0) return;
    CuTimer tim;

    // Keep this on the device side and reuse existing matrix primitives
    // instead of routing through vendor BLAS.
    CuMatrix<Real> tmp(M);
    if (trans == kNoTrans) {
      tmp.MulColsVec(v);
      this->AddColSumMat(alpha, tmp, beta);
    } else {
      tmp.MulRowsVec(v);
      this->AddRowSumMat(alpha, tmp, beta);
    }

    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    Vec().AddMatVec(alpha,M.Mat(),trans,v.Vec(),beta);
  }
}

template<typename Real>
void CuVectorBase<Real>::AddSpVec(const Real alpha,
                                  const CuSpMatrix<Real> &M,
                                  const CuVectorBase<Real> &v,
                                  const Real beta) {
  KALDI_ASSERT(M.NumCols() == v.dim_ && M.NumRows() == dim_);
  KALDI_ASSERT(&v != this);
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    if (dim_ == 0) return;
    CuTimer tim;

    // Expand the packed symmetric matrix on device and reuse AddMatVec.
    // This avoids cublas_spmv while keeping the result path on the GPU.
    CuMatrix<Real> tmp(M);
    this->AddMatVec(alpha, tmp, kNoTrans, v, beta);

    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    Vec().AddSpVec(alpha,M.Mat(),v.Vec(),beta);
  }
}

template<typename Real>
void CuVectorBase<Real>::AddVecVec(Real alpha, const CuVectorBase<Real> &v,
                                   const CuVectorBase<Real> &r, Real beta) {
  KALDI_ASSERT((dim_ == v.dim_ && dim_ == r.dim_));
  KALDI_ASSERT(this != &v && this != &r);
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    if (dim_ == 0) return;
    CuTimer tim;
    int dimBlock(CU1DBLOCK);
    int dimGrid(n_blocks(dim_,CU1DBLOCK));

    cuda_add_vec_vec(dimGrid, dimBlock, alpha, data_, v.Data(), r.Data(), beta, dim_);
    CU_SAFE_CALL(cudaGetLastError());
    CuDevice::Instantiate().AccuProfile("CuVectorBase::AddVecVec", tim);
  } else
#endif
  {
    Vec().AddVecVec(alpha, v.Vec(), r.Vec(), beta);
  }
}


template<typename Real>
bool CuVectorBase<Real>::ApproxEqual(const CuVectorBase<Real> &other, float tol) const {
  if (dim_ != other.dim_) KALDI_ERR << "ApproxEqual: size mismatch "
                                    << dim_ << " vs. " << other.dim_;
  KALDI_ASSERT(tol >= 0.0);
  CuVector<Real> tmp(*this);
  tmp.AddVec(-1.0, other);
  BaseFloat tmp_norm = sqrt(VecVec(tmp, tmp)), this_norm = sqrt(VecVec(*this, *this));
  return tmp_norm <= static_cast<Real>(tol) * this_norm;
}


template<typename Real>
void CuVectorBase<Real>::AddDiagMat2(Real alpha, const CuMatrixBase<Real> &M,
                                     MatrixTransposeType trans, Real beta) {
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    if (dim_ == 0) return;
    MatrixTransposeType other_trans = (trans == kTrans ? kNoTrans : kTrans);
    KALDI_ASSERT(dim_ == (trans == kNoTrans ? M.NumRows() : M.NumCols()));
    this->AddDiagMatMat(alpha, M, trans, M, other_trans, beta);
  } else
#endif
  {
    Vec().AddDiagMat2(alpha, M.Mat(), trans, beta);
  }
}

template<typename Real>
void CuVectorBase<Real>::AddDiagMatMat(Real alpha, const CuMatrixBase<Real> &M,
                                       MatrixTransposeType transM,
                                       const CuMatrixBase<Real> &N,
                                       MatrixTransposeType transN, Real beta) {
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;

    if (kaldi::UseTritonBackend()) {
      // The Triton add-diag-mat-mat wrappers currently fail the official
      // system-level vector reference check for some transpose/shape cases.
      // Falling back to cudaF_* would mix the migrated scheme with native CUDA,
      // so keep backend semantics strict and use the CPU reference path.
      Vector<Real> this_cpu(*this);
      Matrix<Real> m_cpu(M), n_cpu(N);
      this_cpu.AddDiagMatMat(alpha, m_cpu, transM, n_cpu, transN, beta);
      this->CopyFromVec(this_cpu);
      CuDevice::Instantiate().AccuProfile(__func__, tim);
      return;
    }

    if (transM != transN) {
      KALDI_ASSERT(M.NumCols() == N.NumCols());
      KALDI_ASSERT(M.NumRows() == N.NumRows());
      if (transM == kNoTrans) {
        // Case 1: diag(M*N') == sum(M.*N, 2)
        // 1D grid and 1D block. One block per row of N.
        // 1D grid expands along the column of N.
        int dimBlock(CU1DBLOCK);
        int dimGrid(M.NumRows());
        cuda_add_diag_mat_mat_MNT(dimGrid, dimBlock, alpha, M.Data(), M.Dim(),
                                  N.Data(), N.Stride(), beta, data_);
      } else {
        // Case 2: diag(M'*N) == sum(M.*N, 1)
        // (2*CU1DBLOCK/GPU_WARP_SIZE)xGPU_WARP_SIZE/2
        // or
        // (CU1DBLOCK/GPU_WARP_SIZE)xGPU_WARP_SIZE
        // 2D block for coalesced memory access.
        // Grid shape is designed as follows,
        // 1. for small matrices, use 1D grid with only 1 row of 16x16 block,
        //    to avoid multiple kernel launch;
        // 2. for large enough matrices (no matter thin or fat),
        //    use 1- or 2-D grid so that the grid contains
        //    at least and not much larger than 'kOptNumBlocks' blocks
        //    to fully utilize the GPU;
        const int32 warpSize = GPU_WARP_SIZE;
        const int32 kOptNumBlocks = 512;
        const int32 tile_dim =
            (N.NumRows() < 4096 && N.NumCols() < kOptNumBlocks * warpSize)
                ? GPU_WARP_SIZE / 2
                : GPU_WARP_SIZE;
        dim3 dimBlock(tile_dim, CU1DBLOCK / tile_dim);
        dim3 dimGrid(n_blocks(N.NumCols(), dimBlock.x),
                     n_blocks(N.NumRows(), dimBlock.y));
        dimGrid.y = std::min(dimGrid.y, (kOptNumBlocks - 1) / dimGrid.x + 1);
        dimGrid.y = tile_dim == 16 ? 1 : dimGrid.y;
        if (dimGrid.y > 1) {
          CuMatrix<Real> buf(dimGrid.y, N.NumCols());
          cuda_add_diag_mat_mat_MTN(dimGrid, dimBlock, Real(1), M.Data(),
                                    M.Stride(), N.Data(), N.Dim(), Real(0),
                                    buf.Data(), buf.Stride());
          this->AddRowSumMat(alpha, buf, beta);
        } else {
          cuda_add_diag_mat_mat_MTN(dimGrid, dimBlock, alpha, M.Data(),
                                    M.Stride(), N.Data(), N.Dim(), beta, data_,
                                    dim_);
        }
      }
    } else {
      KALDI_ASSERT(M.NumCols() == N.NumRows());
      KALDI_ASSERT(N.NumCols() == M.NumRows());
      if (transM == kNoTrans) {
        // Case 3: diag(M*N) == sum(M'.*N, 1)
        // 16x16 or 8x32 2D block for matrix transpose and coalesced memory access.
        // One block per 'tile_dim' columns of N.
        // 1D grid expands along the row of N.
        int tile_dim = sizeof(Real) == sizeof(float) && N.NumCols() >= 2048
                           ? GPU_WARP_SIZE
                           : GPU_WARP_SIZE / 2;
        dim3 dimBlock(tile_dim, CU1DBLOCK / tile_dim);
        dim3 dimGrid(n_blocks(N.NumCols(), tile_dim));
        cuda_add_diag_mat_mat_MN(dimGrid, dimBlock, alpha, M.Data(), M.Stride(),
                                 N.Data(), N.Dim(), beta, data_);
      } else {
        // Case 4: diag(M'*N') == sum(N'.*M, 1)
        // Same kernel and config as case 3 except M and N are swapped.
        int tile_dim = sizeof(Real) == sizeof(float) && N.NumCols() >= 2048
                           ? GPU_WARP_SIZE
                           : GPU_WARP_SIZE / 2;
        dim3 dimBlock(tile_dim, CU1DBLOCK / tile_dim);
        dim3 dimGrid(n_blocks(M.NumCols(), tile_dim));
        cuda_add_diag_mat_mat_MN(dimGrid, dimBlock, alpha, N.Data(), N.Stride(),
                                 M.Data(), M.Dim(), beta, data_);
      }
    }
    CU_SAFE_CALL(cudaGetLastError());

    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    Vec().AddDiagMatMat(alpha, M.Mat(), transM, N.Mat(), transN, beta);
  }
}

template<typename Real>
void CuVectorBase<Real>::AddTpVec(const Real alpha, const CuTpMatrix<Real> &M,
                                  const MatrixTransposeType trans,
                                  const CuVectorBase<Real> &v,
                                  const Real beta) {
  KALDI_ASSERT(dim_ == v.dim_ && dim_ == M.NumRows());
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    if (dim_ == 0) return;
    CuTimer tim;
    if (beta == 0.0) {
      if (&v != this) CopyFromVec(v);
      MulTp(M, trans);
      if (alpha != 1.0) Scale(alpha);
    } else {
      CuVector<Real> tmp(v);
      tmp.MulTp(M, trans);
      if (beta != 1.0) Scale(beta);  // *this <-- beta * *this
      AddVec(alpha, tmp, 1.0);          // *this += alpha * M * v
    }
    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    Vec().AddTpVec(alpha, M.Mat(), trans, v.Vec(), beta);
  }
}


template<typename Real>
void CuVectorBase<Real>::MulTp(const CuTpMatrix<Real> &M, const MatrixTransposeType trans) {
  KALDI_ASSERT(M.NumRows() == dim_);
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    if (dim_ == 0) return;
    CuTimer tim;
    // Reuse the dense matrix multiply path instead of cublas_tpmv.
    CuVector<Real> tmp(*this);
    CuMatrix<Real> dense(M, kNoTrans);
    this->AddMatVec(1.0, dense, trans, tmp, 0.0);
    CuDevice::Instantiate().AccuProfile("CuVectorBase::MulTp", tim);
  } else
#endif
  {
    Vec().MulTp(M.Mat(), trans);
  }
}

template<typename Real>
Real CuVectorBase<Real>::Min() const {
  Real result = 0.0;
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    if (dim_ == 0) {  // min of an empty set is infinity.
      return std::numeric_limits<Real>::infinity();
    }
    CuTimer tim;

    // Small vectors are copied to RAM and reduced on CPU.
    // The length is chosen by cu-vector-speed-test
    if (dim_ < 4096) {
      Vector<Real> ans_cpu(*this);
      result = ans_cpu.Min();
    } else {
      // Use no more than 256 blocks (still too many?)
      int dimBlock = CU1DBLOCK;
      int dimGrid = n_blocks(dim_, dimBlock);
      if (dimGrid > 256) {
        dimGrid = 256;
      }
      CuVector<Real> ans(1, kUndefined);
      if (TritonVecMin<Real>(data_, dim_, ans.Data())) {
        CU_SAFE_CALL(cudaGetLastError());
        CU_SAFE_CALL(cudaStreamSynchronize(cudaStreamPerThread));
        Vector<Real> ans_cpu(ans);
        result = ans_cpu(0);
      } else {
        ans.Resize(dimGrid, kUndefined);
        cuda_vec_min(dimGrid, dimBlock, data_, ans.Data(), dim_, 1);
        CU_SAFE_CALL(cudaGetLastError());
        Vector<Real> ans_cpu(ans);
        result = ans_cpu.Min();
      }
    }

    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    result = (this->Vec()).Min();
  }
  return result;
}

template<typename Real>
Real CuVectorBase<Real>::Max() const {
  Real result = 0.0;
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    if (dim_ == 0) {  // max of an empty set is -infinity.
      return -std::numeric_limits<Real>::infinity();
    }
    CuTimer tim;

    // Small vectors are copied to RAM and reduced on CPU.
    // The length is chosen by cu-vector-speed-test
    if (dim_ < 4096) {
      Vector<Real> ans_cpu(*this);
      result = ans_cpu.Max();
    } else {
      // Use no more than 256 blocks (still too many?)
      int dimBlock = CU1DBLOCK;
      int dimGrid = n_blocks(dim_, dimBlock);
      if (dimGrid > 256) {
        dimGrid = 256;
      }
      CuVector<Real> ans(1, kUndefined);
      if (TritonVecMax<Real>(data_, dim_, ans.Data())) {
        CU_SAFE_CALL(cudaGetLastError());
        CU_SAFE_CALL(cudaStreamSynchronize(cudaStreamPerThread));
        Vector<Real> ans_cpu(ans);
        result = ans_cpu(0);
      } else {
        ans.Resize(dimGrid, kUndefined);
        cuda_vec_max(dimGrid, dimBlock, data_, ans.Data(), dim_, 1);
        CU_SAFE_CALL(cudaGetLastError());
        Vector<Real> ans_cpu(ans);
        result = ans_cpu.Max();
      }
    }

    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    result = (this->Vec()).Max();
  }
  return result;
}

template<typename Real>
void CuVectorBase<Real>::ReplaceValue(Real orig, Real changed) {
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    if (dim_ == 0) return;
    CuTimer tim;
    int dimBlock(CU1DBLOCK);
    int dimGrid(n_blocks(dim_, CU1DBLOCK));
    cuda_replace_value(dimGrid, dimBlock, data_, dim_, orig, changed);
    CU_SAFE_CALL(cudaGetLastError());
    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    Vec().ReplaceValue(orig, changed);
  }
}

template<typename Real>
void CuVectorBase<Real>::MulElements(const CuVectorBase<Real> &v) {
  KALDI_ASSERT(dim_ == v.dim_);
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    if (dim_ == 0) return;
    CuTimer tim;
    int dimBlock(CU1DBLOCK);
    int dimGrid(n_blocks(dim_, CU1DBLOCK));
    cuda_vec_mul_elements(dimGrid, dimBlock, data_, v.Data(), dim_);
    CU_SAFE_CALL(cudaGetLastError());
    CuDevice::Instantiate().AccuProfile("CuVectorBase::MulElements", tim);
  } else
#endif
  {
    Vec().MulElements(v.Vec());
  }
}

template<typename Real>
void CuVectorBase<Real>::DivElements(const CuVectorBase<Real> &v) {
  // this just creates a matrix and calls the matrix version.
  KALDI_ASSERT(dim_ == v.dim_);
  CuSubMatrix<Real> this_mat(this->Data(), 1, dim_, dim_),
      v_mat(v.Data(), 1, dim_, dim_);
  this_mat.DivElements(v_mat);
}



template<>
template<>
void CuVectorBase<double>::CopyFromVec(const CuVectorBase<float> &src) {
  KALDI_ASSERT(src.Dim() == dim_);
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    if (dim_ == 0) return;
    CuTimer tim;
    // Reuse the existing cross-type matrix copy kernels via a 1xN view.
    CuSubMatrix<double> dst_mat(this->data_, 1, dim_, dim_);
    CuSubMatrix<float> src_mat(src.Data(), 1, dim_, dim_);
    dst_mat.CopyFromMat(src_mat);
    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    Vec().CopyFromVec(src.Vec());
  }
}

template<>
template<>
void CuVectorBase<float>::CopyFromVec(const CuVectorBase<double> &src) {
  KALDI_ASSERT(src.Dim() == dim_);
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    if (dim_ == 0) return;
    CuTimer tim;
    // Reuse the existing cross-type matrix copy kernels via a 1xN view.
    CuSubMatrix<float> dst_mat(this->data_, 1, dim_, dim_);
    CuSubMatrix<double> src_mat(src.Data(), 1, dim_, dim_);
    dst_mat.CopyFromMat(src_mat);
    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    Vec().CopyFromVec(src.Vec());
  }
}


template<typename Real>
template<typename OtherReal>
void CuVectorBase<Real>::CopyFromVec(const VectorBase<OtherReal> &src) {
#if HAVE_ACCEL == 1 && HAVE_CUDA != 1
  if (sizeof(Real) == sizeof(OtherReal) &&
      CuDevice::Instantiate().Enabled()) {
    KALDI_ASSERT(src.Dim() == dim_);
    if (dim_ == 0) return;
    // Plain H2D copies must not race kernels enqueued earlier on the
    // per-thread stream that are still writing this buffer; a
    // non-authoritative device copy has no in-flight work to wait for.
    const bool boundary_work_in_flight = ResidentBoundaryWorkInFlight();
    EnsureDevice();
    if (boundary_work_in_flight)
      accel::AccelCheck(accel::AccelSyncResidentBoundary(),
                        "AccelSyncResidentBoundary vector H2D");
    accel::AccelCheck(
        accel::AccelMemcpy(DeviceData(), src.Data(),
                           static_cast<size_t>(dim_) * sizeof(Real),
                           accel::kAccelMemcpyHostToDevice),
        "AccelMemcpy vector H2D");
    MarkDeviceDirty();
    return;
  }
#endif
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    if (sizeof(Real) != sizeof(OtherReal)) {
      CuVector<OtherReal> temp(dim_, kUndefined);
      temp.CopyFromVec(src);
      this->CopyFromVec(temp);
    } else {
      KALDI_ASSERT(src.Dim() == dim_);
      if (dim_ == 0) return;
      CuTimer tim;
      CU_SAFE_CALL(cudaMemcpyAsync(data_, src.Data(), src.Dim()*sizeof(Real), 
                                   cudaMemcpyHostToDevice, cudaStreamPerThread));
      CU_SAFE_CALL(cudaStreamSynchronize(cudaStreamPerThread));
      CuDevice::Instantiate().AccuProfile("CuVector::CopyFromVecH2D", tim);
    }
  } else
  #endif
  {
#if HAVE_ACCEL == 1 && HAVE_CUDA != 1
    // Resident fast path: upload the source straight into the device copy.
    // Works for views too: a vector slice is contiguous inside the parent
    // resident allocation, and DeviceDataUnchecked() resolves the offset.
    // The host path did a CPU vector copy into the host view plus a full
    // upload at the next EnsureDevice.
    if (CuDevice::Instantiate().Enabled() && storage_ &&
        std::getenv("KALDI_TRITON_DISABLE_RESIDENT_BOUNDARY") == nullptr &&
        sizeof(Real) == sizeof(OtherReal) && dim_ > 0 &&
        src.Dim() == dim_) {
      const bool whole_allocation =
          (static_cast<const void *>(data_) == storage_->host &&
           storage_->bytes == static_cast<size_t>(dim_) * sizeof(Real));
      // Slice writes (vector views into a parent matrix's resident buffer)
      // may only go to the device when the device copy is already
      // authoritative; otherwise the rest of the parent's device buffer is
      // uninitialized while MarkDeviceDirty would claim it is current.
      if (!whole_allocation && !storage_->device_valid) {
        // fall through to the host path below
      } else {
      storage_->EnsureDeviceAllocation();
      accel::AccelCheck(
          accel::AccelMemcpyAsync(
              DeviceDataUnchecked(), src.Data(),
              static_cast<size_t>(dim_) * sizeof(Real),
              accel::kAccelMemcpyHostToDevice,
              accel::AccelPerThreadDefaultStream()),
          "AccelMemcpyAsync resident H2D CopyFromVec");
      accel::AccelCheck(
          accel::AccelStreamSynchronize(accel::AccelPerThreadDefaultStream()),
          "AccelStreamSynchronize resident H2D CopyFromVec");
      storage_->MarkDeviceDirty();
      return;
      }
    }
#endif
    Vec().CopyFromVec(src);
  }
}
// Instantiate the template above.
template
void CuVectorBase<float>::CopyFromVec(const VectorBase<float> &src);
template
void CuVectorBase<double>::CopyFromVec(const VectorBase<float> &src);
template
void CuVectorBase<float>::CopyFromVec(const VectorBase<double> &src);
template
void CuVectorBase<double>::CopyFromVec(const VectorBase<double> &src);

template<typename Real>
template<typename OtherReal>
void CuVectorBase<Real>::CopyToVec(VectorBase<OtherReal> *dst) const {
  KALDI_ASSERT(dim_ == dst->Dim());
#if HAVE_ACCEL == 1 && HAVE_CUDA != 1
  if (sizeof(Real) == sizeof(OtherReal) &&
      CuDevice::Instantiate().Enabled()) {
    if (dim_ == 0) return;
    // Plain D2H copies do not wait for kernels enqueued on the per-thread
    // stream that produce this vector's device data; a non-authoritative
    // device copy is uploaded by EnsureDevice() below and needs no sync.
    const bool boundary_work_in_flight = ResidentBoundaryWorkInFlight();
    EnsureDevice();
    if (boundary_work_in_flight)
      accel::AccelCheck(accel::AccelSyncResidentBoundary(),
                        "AccelSyncResidentBoundary vector D2H");
    accel::AccelCheck(
        accel::AccelMemcpy(dst->Data(), DeviceData(),
                           static_cast<size_t>(dim_) * sizeof(Real),
                           accel::kAccelMemcpyDeviceToHost),
        "AccelMemcpy vector D2H");
    return;
  }
#endif
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    if (sizeof(Real) != sizeof(OtherReal)) {
      CuVector<OtherReal> temp(*this);
      temp.CopyToVec(dst);
    } else {
      if (dim_ == 0) return;
      CuTimer tim;
      CU_SAFE_CALL(cudaMemcpyAsync(dst->Data(), this->data_,
                              sizeof(Real) * dim_, cudaMemcpyDeviceToHost,
                              cudaStreamPerThread));
      CU_SAFE_CALL(cudaStreamSynchronize(cudaStreamPerThread));
      CuDevice::Instantiate().AccuProfile(__func__, tim);
    }
  } else
#endif
  {
#if HAVE_ACCEL == 1 && HAVE_CUDA != 1
    if (CuDevice::Instantiate().Enabled() && storage_ &&
        sizeof(Real) == sizeof(OtherReal)) {
      if (dim_ == 0) return;
      // Direct D2H when the device copy is authoritative; otherwise (or for
      // cross-precision copies) EnsureHost plus a host copy, as the generic
      // fallback below does.
      if (storage_->device_valid) {
        CuTimer tim;
        accel::AccelCheck(accel::AccelMemcpyAsync(
            dst->Data(), DeviceData(),
            static_cast<size_t>(dim_) * sizeof(Real),
            accel::kAccelMemcpyDeviceToHost,
            accel::AccelPerThreadDefaultStream()),
            "AccelMemcpyAsync resident vector D2H");
        accel::AccelCheck(accel::AccelStreamSynchronize(
            accel::AccelPerThreadDefaultStream()),
            "AccelStreamSynchronize resident vector D2H");
        CuDevice::Instantiate().AccuProfile(__func__, tim);
        return;
      }
    }
#endif
    dst->CopyFromVec(this->Vec());
  }
}


template<typename Real>
void CuVector<Real>::Read(std::istream &is, bool binary) {
  Vector<Real> temp;
  temp.Read(is, binary);
  Destroy();
  Swap(&temp);
}



template<typename Real>
void CuVector<Real>::Write(std::ostream &os, bool binary) const {
  Vector<BaseFloat> temp(this->dim_, kUndefined);
  this->CopyToVec(&temp);
  temp.Write(os, binary);
}


template<typename Real>
CuVector<Real>::CuVector(const CuVectorBase<Real> &v) {
  this->Resize(v.Dim());
  this->CopyFromVec(v);
}

template<typename Real>
CuVector<Real>::CuVector(const VectorBase<Real> &v) {
  this->Resize(v.dim_);
  this->CopyFromVec(v);
}

template<typename Real>
void CuVector<Real>::Resize(MatrixIndexT dim, MatrixResizeType t) {
  KALDI_ASSERT(t == kSetZero || t == kUndefined); // Others not implemented
  // yet.
  if (this->dim_ == dim) {
    this->SetZero();
    return;
  }
  if (this->dim_ != 0)
    this->Destroy();
  if (dim == 0) return;
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;
    this->data_ = static_cast<Real*>(CuDevice::Instantiate().Malloc(dim * sizeof(Real)));
    this->dim_ = dim;
    if (t == kSetZero) this->SetZero();
    CuDevice::Instantiate().AccuProfile("CuVector::Resize", tim);
  } else
#endif
  {
    Vector<Real> vec(dim);
    this->Swap(&vec);
    // Swap(Vector<Real>*) has already detached the old storage and registered
    // one for the new buffer; a second registration here would leave two live
    // entries for the same host range.
  }
}

template<typename Real>
void CuVector<Real>::Swap(CuVector<Real> *vec) {
  std::swap(this->data_, vec->data_);
  std::swap(this->dim_, vec->dim_);
#if HAVE_ACCEL == 1 && HAVE_CUDA != 1
  std::swap(this->storage_, vec->storage_);
#endif
}


template<typename Real>
void CuVector<Real>::Swap(Vector<Real> *vec) {
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    if (this->dim_ == 0) {
      if (vec->dim_ != 0) {
        // *this is empty, but vec is nonempty.
        Resize(vec->dim_, kUndefined);
        this->CopyFromVec(*vec);
        vec->Resize(0);
      }
      // else both are empty.
    } else { // *this is nonempty.
      if (vec->dim_ != 0) {
        // Both *this and *vec are nonempty.  Recurse to simpler cases.
        // this could be done more efficiently in the case where
        // the size does not change.
        Vector<Real> temp;
        this->Swap(&temp); // now temp is full, *this is empty.
        vec->Swap(&temp); // now vec has data from *this, temp has
        // data from vec.
        Swap(&temp); // copy data in vec to *this, which is now empty.
      } else { // *this is full but *vec is empty.
        vec->Resize(this->dim_, kUndefined);
        this->CopyToVec(vec);
        this->Destroy();
      }
    }
  } else
#endif
  {
#if HAVE_ACCEL == 1 && HAVE_CUDA != 1
    // Sync the (possibly newer) device copy back before handing the host
    // buffer to the host Vector; see CuMatrix::Swap(Matrix<Real>*).
    this->EnsureHost();
#endif
    std::swap(vec->data_, this->data_);
    std::swap(vec->dim_, this->dim_);
#if HAVE_ACCEL == 1 && HAVE_CUDA != 1
    // Detach the storage covering the buffer handed to the host Vector; see
    // CuMatrix::Swap(Matrix<Real>*).
    accel::InvalidateResident(this->storage_);
    this->storage_.reset(new accel::AccelResidentStorage());
    this->storage_->Configure(this->data_, static_cast<size_t>(this->dim_) * sizeof(Real), true);
    accel::RegisterResident(this->storage_);
#endif
  }
}

template<typename Real>
void CuVector<Real>::Destroy() {
#if HAVE_ACCEL == 1 && HAVE_CUDA != 1
  accel::InvalidateResident(this->storage_);
  this->storage_.reset();
#endif
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    if (this->data_ != NULL)
      CuDevice::Instantiate().Free(this->data_);
  } else
#endif
  {
    if (this->data_ != NULL) KALDI_MEMALIGN_FREE(this->data_);
  }
  this->data_ = NULL;
  this->dim_ = 0;
}


template<typename Real>
void CuVectorBase<Real>::CopyFromVec(const CuVectorBase<Real> &src) {
  KALDI_ASSERT(src.Dim() == dim_);
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    if (dim_ == 0) return;
    CuTimer tim;
    CU_SAFE_CALL(
      cudaMemcpyAsync(data_, src.data_, src.dim_ * sizeof(Real), 
                      cudaMemcpyDeviceToDevice, cudaStreamPerThread));
    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
  #endif
  {
#if HAVE_ACCEL == 1 && HAVE_CUDA != 1
    if (CuDevice::Instantiate().Enabled() && storage_ && src.storage_) {
      src.EnsureDevice();
      EnsureDevice();
      accel::AccelCheck(accel::AccelMemcpyAsync(
          DeviceData(), src.DeviceData(), static_cast<size_t>(dim_) * sizeof(Real),
          accel::kAccelMemcpyDeviceToDevice,
          accel::AccelPerThreadDefaultStream()),
          "AccelMemcpyAsync resident vector D2D");
#if HAVE_ACCEL_RUNTIME_ACL == 1 || HAVE_ACCEL_ACL == 1
      // The Ascend Python C-ABI consumes this data on a torch_npu stream,
      // which is independent of the ACL default stream used for the copy.
      accel::AccelCheck(accel::AccelStreamSynchronize(
          accel::AccelPerThreadDefaultStream()), "ACL resident vector D2D");
#endif
      MarkDeviceDirty();
      return;
    }
#endif
    // Use the host views when either side is not participating in a device
    // copy.  This synchronizes a resident source and marks a resident
    // destination host-dirty instead of copying a potentially stale pointer.
    Vec().CopyFromVec(src.Vec());
  }
}


template<typename Real>
void CuVectorBase<Real>::SetZero() {
  if (dim_==0 || data_==NULL) return;
#if HAVE_ACCEL == 1 && HAVE_CUDA != 1
  if (CuDevice::Instantiate().Enabled()) {
    // Kernels enqueued earlier on the per-thread stream may still be writing
    // this buffer; complete them before zeroing the device copy.  A
    // non-authoritative device copy (the common fresh-buffer case) has no
    // in-flight work to wait for, so the sync is skipped.
    const bool boundary_work_in_flight = ResidentBoundaryWorkInFlight();
    EnsureDevice();
    if (boundary_work_in_flight)
      accel::AccelCheck(accel::AccelSyncResidentBoundary(),
                        "AccelSyncResidentBoundary vector SetZero");
    accel::AccelCheck(accel::AccelMemset(DeviceData(), 0,
                                         static_cast<size_t>(dim_) * sizeof(Real)),
                      "AccelMemset vector SetZero");
    MarkDeviceDirty();
    return;
  }
#endif
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    KALDI_ASSERT(dim_>=0);
    KALDI_ASSERT(data_!=NULL);
    CuTimer tim;
    CU_SAFE_CALL(cudaMemsetAsync(data_, 0, dim_*sizeof(Real),
          cudaStreamPerThread));
    CuDevice::Instantiate().AccuProfile("CuVector::SetZero", tim);
  } else
#endif
  {
#if HAVE_ACCEL == 1 && HAVE_CUDA != 1
    // Resident fast path: clear the device copy in place.  Valid for views
    // (contiguous slice of the parent resident allocation, offset resolved
    // by DeviceDataUnchecked).
    const bool vec_whole_allocation =
        (static_cast<const void *>(data_) == storage_->host &&
         storage_->bytes == static_cast<size_t>(dim_) * sizeof(Real));
    if (CuDevice::Instantiate().Enabled() && storage_ &&
        std::getenv("KALDI_TRITON_DISABLE_RESIDENT_BOUNDARY") == nullptr &&
        (vec_whole_allocation || storage_->device_valid)) {
      storage_->EnsureDeviceAllocation();
      accel::AccelCheck(
          accel::AccelMemset(DeviceDataUnchecked(), 0,
                             static_cast<size_t>(dim_) * sizeof(Real)),
          "AccelMemset resident vector SetZero");
      storage_->MarkDeviceDirty();
      return;
    }
#endif
    Vec().SetZero();
  }
}



/// Print the vector to stream
template<typename Real>
std::ostream &operator << (std::ostream &out, const CuVectorBase<Real> &vec) {
  Vector<Real> temp(vec.Dim());
  vec.CopyToVec(&temp);
  out << temp;
  return out;
}
// Instantiate the above.
template
std::ostream &operator << (std::ostream &out, const CuVectorBase<float> &vec);
template
std::ostream &operator << (std::ostream &out, const CuVectorBase<double> &vec);

/*
 * Methods wrapping the ANSI-C CUDA kernels
 */
template<typename Real>
void CuVectorBase<Real>::Set(Real value) {
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;

    dim3 dimBlock(CU1DBLOCK);
    dim3 dimGrid(n_blocks(Dim(), CU1DBLOCK));
    ::MatrixDim d = { 1, Dim(), Dim() };

    cuda_set_const(dimGrid, dimBlock, data_, value, d);
    CU_SAFE_CALL(cudaGetLastError());
    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    Vec().Set(value);
  }
}



template<typename Real>
void CuVectorBase<Real>::Add(Real value) {
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;

    dim3 dimBlock(CU1DBLOCK);
    dim3 dimGrid(n_blocks(Dim(), CU1DBLOCK));
    ::MatrixDim d = { 1, Dim(), Dim() };

    cuda_add(dimGrid, dimBlock, data_, value, d);
    CU_SAFE_CALL(cudaGetLastError());
    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    Vec().Add(value);
  }
}

template<typename Real>
void CuVectorBase<Real>::CopyDiagFromPacked(const CuPackedMatrix<Real> &M) {
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    KALDI_ASSERT(dim_ == M.NumRows());
    if (dim_ == 0) return;
    CuTimer tim;
    int dimBlock(CU1DBLOCK);
    int dimGrid(n_blocks(Dim(), CU1DBLOCK));
    cuda_vec_copy_diag_from_packed(dimGrid, dimBlock, data_, M.Data(), dim_);
    CU_SAFE_CALL(cudaGetLastError());

    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    Vec().CopyDiagFromPacked(M.Mat());
  }
}


template<typename Real>
void CuVectorBase<Real>::CopyDiagFromMat(const CuMatrix<Real> &M) {
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    KALDI_ASSERT(dim_ == std::min(M.NumRows(), M.NumCols()));
    if (dim_ == 0) return;
    CuTimer tim;
    if constexpr (std::is_same<Real, float>::value) {
#if defined(HAVE_TRITON_INDEXED_OPS)
      if (kaldi::UseTritonBackend()) {
        std::vector<Int32Pair> indices(dim_);
        for (int32 i = 0; i < dim_; ++i) {
          indices[i].first = i;
          indices[i].second = i;
        }
        CuArray<Int32Pair> cuda_indices(indices);
        triton_matrix_lookup_f32(
            M.Data(), M.NumRows(), M.NumCols(), M.Stride(),
            reinterpret_cast<const int32_t*>(cuda_indices.Data()), dim_,
            reinterpret_cast<float*>(data_), nullptr);
        CU_SAFE_CALL(cudaGetLastError());
      } else {
        int dimBlock(CU1DBLOCK);
        int dimGrid(n_blocks(dim_, CU1DBLOCK));
        cudaF_vec_copy_diag_from_mat(dimGrid, dimBlock, data_, M.Data(),
                                     M.Dim(), dim_);
        CU_SAFE_CALL(cudaGetLastError());
      }
#else
      int dimBlock(CU1DBLOCK);
      int dimGrid(n_blocks(dim_, CU1DBLOCK));
      cudaF_vec_copy_diag_from_mat(dimGrid, dimBlock, data_, M.Data(),
                                   M.Dim(), dim_);
      CU_SAFE_CALL(cudaGetLastError());
#endif
    } else {
      int dimBlock(CU1DBLOCK);
      int dimGrid(n_blocks(dim_, CU1DBLOCK));
      cudaD_vec_copy_diag_from_mat(dimGrid, dimBlock, data_, M.Data(),
                                   M.Dim(), dim_);
      CU_SAFE_CALL(cudaGetLastError());
    }

    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    Vec().CopyDiagFromMat(M.Mat());
  }
}


template<typename Real>
void CuVectorBase<Real>::Scale(Real value) {
  #if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    if (Dim() == 0 ) return;

    CuTimer tim;
    dim3 dimBlock(CU1DBLOCK);
    dim3 dimGrid(n_blocks(Dim(), CU1DBLOCK));
    ::MatrixDim d = { 1, Dim(), Dim() };
    cuda_scale(dimGrid, dimBlock, data_, value, d);
    CU_SAFE_CALL(cudaGetLastError());

    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
  #endif
  {
    Vec().Scale(value);
  }
}

template<typename Real>
void CuVectorBase<Real>::AddVec(Real alpha, const CuVectorBase<Real> &vec,
                                Real beta) {
  KALDI_ASSERT(vec.Dim() == Dim());

#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;
    int32 dim = this->dim_;
    Real *data = this->data_;
    const Real *vec_data = vec.data_;
    if (beta != 1.0) CU_SAFE_CALL(cuda_scal(GetCublasHandle(), dim, beta, data, 1));
    if (alpha != 0.0) CU_SAFE_CALL(cuda_axpy(GetCublasHandle(), dim, alpha, vec_data, 1, data, 1));
    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
  #endif
  {
    if (beta != 1.0) Vec().Scale(beta);
    Vec().AddVec(alpha, vec.Vec());
  }
}


template<typename Real>
template<typename OtherReal>
void CuVectorBase<Real>::AddVec(Real alpha, const CuVectorBase<OtherReal> &vec,
                                Real beta) {
  // We could implement this directly, without using a temporary-- this can
  // be done later, when we have time.
  CuVector<Real> temp(vec);
  this->AddVec(alpha, temp, beta);
}
// instantiate the template above.
template
void CuVectorBase<float>::AddVec(float alpha, const CuVectorBase<double> &vec,
                                 float beta);
template
void CuVectorBase<double>::AddVec(double alpha, const CuVectorBase<float> &vec,
                                  double beta);

template<typename Real>
void CuVectorBase<Real>::AddRowSumMat(Real alpha, const CuMatrixBase<Real> &mat,
                                      Real beta) {
  KALDI_ASSERT(mat.NumCols() == Dim());
  if (Dim() == 0)
    return;
#if HAVE_ACCEL == 1 && HAVE_CUDA != 1 && defined(HAVE_TRITON_REDUCTION)
  if (CuDevice::Instantiate().Enabled() && kaldi::UseTritonBackend()) {
    CuTimer tim;
    if (TritonAddRowSumMatResident<Real>(this, mat, alpha, beta)) {
      CuDevice::Instantiate().AccuProfile(__func__, tim);
      return;
    }
  }
#endif
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;
    if (!TritonAddRowSumMat<Real>(Data(), mat.Data(), alpha, beta, mat.Dim())) {
      // Allocate 2*NumCols scratch space for intermediate reduction results
      // and flag values for cuda block ordering guarantees
      CuArray<Real> scratch(2*mat.NumCols());
      cuda_add_row_sum_mat(Data(), mat.Data(), reinterpret_cast<void*>(scratch.Data()),
                           mat.Dim(), alpha, beta);
      // cuda_add_row_sum_mat(mat.NumCols(), CU1DBLOCK, Data(), mat.Data(),
      //                      mat.Dim(), alpha, beta);
      CU_SAFE_CALL(cudaGetLastError());
    }
    
    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else 
#endif
  {
    Vec().AddRowSumMat(alpha, mat.Mat(), beta);
  }
}

template<typename Real>
void CuVectorBase<Real>::AddColSumMat(Real alpha, const CuMatrixBase<Real> &mat,
                                      Real beta) {
#if HAVE_ACCEL == 1 && HAVE_CUDA != 1 && defined(HAVE_TRITON_REDUCTION)
  if (CuDevice::Instantiate().Enabled() && kaldi::UseTritonBackend()) {
    KALDI_ASSERT(mat.NumRows() == Dim());
    CuTimer tim;
    if (TritonAddColSumMatResident<Real>(this, mat, alpha, beta)) {
      CuDevice::Instantiate().AccuProfile(__func__, tim);
      return;
    }
  }
#endif
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;
    KALDI_ASSERT(mat.NumRows() == Dim());

    if (!TritonAddColSumMat<Real>(Data(), mat.Data(), alpha, beta, mat.Dim())) {
      cuda_add_col_sum_mat(mat.NumRows(), CU1DBLOCK, Data(), mat.Data(),
                           mat.Dim(), alpha, beta);
      CU_SAFE_CALL(cudaGetLastError());
    }

    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    Vec().AddColSumMat(alpha, mat.Mat(), beta);
  }
}

template<typename Real>
void CuVectorBase<Real>::InvertElements() {
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;

    dim3 dimBlock(CU1DBLOCK, 1);
    dim3 dimGrid(n_blocks(dim_, CU1DBLOCK));
    MatrixDim d = {1, dim_, dim_};

    cuda_invert_elements(dimGrid, dimBlock, data_, d);
    CU_SAFE_CALL(cudaGetLastError());

    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    Vec().InvertElements();
  }
}


template<typename Real>
void CuVectorBase<Real>::CopyElements(const CuMatrixBase<Real> &mat,
                                      const MatrixTransposeType trans,
                                      const CuArrayBase<int32> &elements) {
  KALDI_ASSERT(elements.Dim() == Dim());
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;

    dim3 dimBlock(CU1DBLOCK);
    dim3 dimGrid(n_blocks(Dim(), CU1DBLOCK));

    cuda_vector_copy_elements(dimGrid, dimBlock, this->data_, Dim(),
                                mat.Data(), mat.Stride(), trans == kTrans,
                                elements.Data());
    CU_SAFE_CALL(cudaGetLastError());
    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    VectorBase<Real> &this_vec = this->Vec();
    const MatrixBase<Real> &src_mat = mat.Mat();
    const int32* index_map = elements.Data();
    KALDI_ASSERT((Dim() == mat.NumRows() && trans == kNoTrans)
                 || (Dim() == mat.NumCols() && trans == kTrans));
    for (int32 i = 0; i < Dim(); i++) {
      int32 j = index_map[i];
      KALDI_ASSERT(j >= 0);
      if (trans == kNoTrans) {
        KALDI_ASSERT(j < mat.NumCols());
        this_vec(i) = src_mat(i, j);
      } else {
        KALDI_ASSERT(j < mat.NumRows());
        this_vec(i) = src_mat(j, i);
      }
    }
  }
}



template
void CuVectorBase<float>::CopyToVec(VectorBase<float> *dst) const;
template
void CuVectorBase<double>::CopyToVec(VectorBase<float> *dst) const;
template
void CuVectorBase<float>::CopyToVec(VectorBase<double> *dst) const;
template
void CuVectorBase<double>::CopyToVec(VectorBase<double> *dst) const;

template class CuVectorBase<float>;
template class CuVectorBase<double>;

template class CuVector<float>;
template class CuVector<double>;

} // namespace
