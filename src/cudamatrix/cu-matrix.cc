// Modified in 2026 by the iFLYTEK Audio Project Team for Kaldi Triton.
// cudamatrix/cu-matrix.cc

// Copyright 2009-2012  Karel Vesely, Lucas Ondel
//                2013  Ehsan Variani
//                2013  Johns Hopkins University (author: Daniel Povey)
//                2013  Hainan Xu
//                2013  Xiaohui Zhang
//           2013-2015  Guoguo Chen
//           2016-2017  Shiyin Kang
//                2017  Hossein Hadian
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
#include <hipblas/hipblas.h>

#include "hipify.h"
#else
#include <cuda_runtime_api.h>
#include <cublas_v2.h>
#endif
#endif

#include <mutex>
#include <type_traits>
#include <cstdlib>
#include <atomic>
#include <iomanip>
#include <sys/stat.h>

#include "base/timer.h"
#include "cudamatrix/cu-common.h"
#include "cudamatrix/cu-vector.h"
#include "cudamatrix/cu-device.h"
#include "cudamatrix/cu-kernels.h"
#include "cudamatrix/cu-array.h"
#include "cudamatrix/cu-math.h"
#include "cudamatrix/cu-sp-matrix.h"
#include "cudamatrix/cu-tp-matrix.h"
#include "cudamatrix/cu-block-matrix.h"
#include "cudamatrix/cu-sparse-matrix.h"
#include "cudamatrix/cublas-wrappers.h"
#if HAVE_ACCEL == 1 && HAVE_CUDA != 1
#  include "accel/accel-common.h"
#  include "accel/accel-memory.h"
#  include "accel/accel-stream.h"
#endif
#if HAVE_CUDA == 1 && defined(HAVE_TRITON_TRACE_DIAG)
#  include "triton/generated/cudamatrix/triton_trace_diag.h"
#endif
#if (HAVE_CUDA == 1 || HAVE_ACCEL == 1) && defined(HAVE_TRITON_IVECTOR)
#  include "triton/generated/cudafeat/triton_ivector.h"
#endif
#if HAVE_ACCEL == 1 && HAVE_CUDA != 1 && defined(HAVE_TRITON_ELEMENTWISE)
#  include "triton/generated/cudamatrix/triton_elementwise.h"
#endif
#if HAVE_ACCEL == 1 && HAVE_CUDA != 1 && defined(HAVE_TRITON_VEC_ROWCOL)
#  include "triton/generated/cudamatrix/triton_vec_rowcol.h"
#endif
#if HAVE_ACCEL == 1 && HAVE_CUDA != 1 && defined(HAVE_TRITON_COPY_OPS)
#  include "triton/generated/cudamatrix/triton_copy_ops.h"
#endif
#if HAVE_ACCEL == 1 && HAVE_CUDA != 1 && defined(HAVE_TRITON_MAT_COPY_EXT)
#  include "triton/generated/cudamatrix/triton_mat_copy_ext.h"
#endif
// The CUDA-compat softmax gate mirrors trace_diag/ivector: T-Head PPU
// configures with --use-cuda=yes against the PPU CUDA-compatible SDK, so
// HAVE_CUDA == 1 there and pure-accel gates would compile the dispatch out.
#if (HAVE_ACCEL == 1 || HAVE_CUDA == 1) && defined(HAVE_TRITON_SOFTMAX)
#  include "triton/generated/cudamatrix/triton_softmax.h"
#endif
// Fused ops: include wherever either definition block may compile (the
// accel-resident block for pure-accel/Hygon builds, the CUDA-compat block
// below for T-Head PPU and vanilla CUDA).
#if (HAVE_ACCEL == 1 || HAVE_CUDA == 1) && defined(HAVE_TRITON_FUSED_OPS)
#  include "triton/generated/cudamatrix/triton_fused_ops.h"
#endif

namespace kaldi {

#if HAVE_ACCEL == 1 && HAVE_CUDA != 1
template<typename Real>
void CuMatrixBase<Real>::EnsureDevice() const {
  if (!storage_ && data_ != NULL && num_rows_ > 0) {
    auto *self = const_cast<CuMatrixBase<Real> *>(this);
    self->storage_.reset(new accel::AccelResidentStorage());
    self->storage_->Configure(data_, static_cast<size_t>(stride_) * num_rows_ * sizeof(Real), true);
    accel::RegisterResident(self->storage_);
  }
  if (storage_) storage_->EnsureDevice();
}

template<typename Real>
void CuMatrixBase<Real>::EnsureHost() const {
  if (storage_) storage_->EnsureHost();
}

template<typename Real>
void CuMatrixBase<Real>::MarkDeviceDirty() const {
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
void CuMatrixBase<Real>::MarkHostDirty() const {
  if (storage_) storage_->MarkHostDirty();
}
template<typename Real>
bool CuMatrixBase<Real>::EnsureDeviceForFullOverwrite() {
  if (!CuDevice::Instantiate().Enabled() || num_rows_ == 0 ||
      num_cols_ == 0 || data_ == NULL) return false;
  // Register a storage for a fresh matrix without uploading anything yet.
  if (!storage_) {
    storage_.reset(new accel::AccelResidentStorage());
    storage_->Configure(data_, static_cast<size_t>(stride_) * num_rows_ * sizeof(Real), true);
    accel::RegisterResident(storage_);
  }
  if (!storage_) return false;
  const size_t region =
      static_cast<size_t>(num_rows_) * stride_ * sizeof(Real);
  if (static_cast<void *>(data_) != storage_->host ||
      storage_->bytes != region) return false;  // not a full owner
  storage_->EnsureDeviceAllocation();
  // Claim the device copy as authoritative (contents undefined until the
  // caller's overwrite lands).  Without this, the caller's subsequent
  // DeviceData() re-enters EnsureDevice() and uploads the stale host copy
  // anyway, defeating the skip: the MUSA trace showed ~935 such uploads
  // (~137 MB per utterance) still firing through CopyRowsFromVec's
  // DeviceData() calls.
  storage_->MarkDeviceDirty();
  return true;
}
template bool CuMatrixBase<float>::EnsureDeviceForFullOverwrite();
template bool CuMatrixBase<double>::EnsureDeviceForFullOverwrite();
template void CuMatrixBase<float>::EnsureDevice() const;
template void CuMatrixBase<double>::EnsureDevice() const;
template void CuMatrixBase<float>::EnsureHost() const;
template void CuMatrixBase<double>::EnsureHost() const;
template void CuMatrixBase<float>::MarkDeviceDirty() const;
template void CuMatrixBase<double>::MarkDeviceDirty() const;
template void CuMatrixBase<float>::MarkHostDirty() const;
template void CuMatrixBase<double>::MarkHostDirty() const;
#endif

#if HAVE_ACCEL == 1 && HAVE_CUDA != 1 && defined(HAVE_TRITON_MAT_COPY_EXT)
template<typename Real>
bool TritonCopyFromMatTransResident(CuMatrixBase<Real> * /*dst*/,
                                    const CuMatrixBase<Real> & /*src*/) {
  return false;
}

template<>
bool TritonCopyFromMatTransResident<float>(CuMatrixBase<float> *dst,
                                           const CuMatrixBase<float> &src) {
  if (!CuDevice::Instantiate().Enabled() || !kaldi::UseTritonBackend() ||
      src.NumRows() != dst->NumCols() || src.NumCols() != dst->NumRows())
    return false;
  if (src.NumRows() == 0 || src.NumCols() == 0) return true;
  src.EnsureDevice();
  dst->EnsureDevice();
  {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    kaldi::LogTritonOpEvidence("mat_copy_ext",
                               "triton_copy_from_mat_trans_f32");
    triton_copy_from_mat_trans_f32(
        dst->DeviceData(), src.DeviceData(), src.NumRows(), src.NumCols(),
        dst->Stride(), src.Stride(),
        reinterpret_cast<void *>(accel::AccelPerThreadDefaultStream()));
  }
  dst->MarkDeviceDirty();
  return true;
}
#endif

#if HAVE_ACCEL == 1 && defined(HAVE_TRITON_FUSED_OPS) && \
    (HAVE_CUDA != 1 || defined(HAVE_ACCEL_HYGON))
// Hygon is compiled through the HIP-compatible CUDA path, while the other
// accelerator backends use the resident accelerator stream directly.
#if HAVE_CUDA == 1
inline CUstream TritonFusedStream() { return CU_STREAM_PER_THREAD; }
#else
inline CUstream TritonFusedStream() {
  return reinterpret_cast<CUstream>(accel::AccelPerThreadDefaultStream());
}
#endif
bool TritonMatmulBiasRelu(const CuMatrixBase<float> &a,
                          const CuMatrixBase<float> &b,
                          const CuVectorBase<float> &bias,
                          CuMatrixBase<float> *c, bool relu) {
  if (!CuDevice::Instantiate().Enabled() || !kaldi::UseTritonBackend()) return false;
  if (std::getenv("KALDI_TRITON_DISABLE_FUSED_GEMM") != nullptr) return false;
  if (a.NumCols() != b.NumCols() || b.NumRows() != bias.Dim() ||
      c->NumRows() != a.NumRows() || c->NumCols() != b.NumRows()) return false;
  // The AOT epilogue kernel is intentionally tuned for the small/medium
  // minibatches used by the streaming TDNN path.  Very large output tiles can
  // exceed the MLU kernel's per-launch resource budget (CNRT reports this
  // only at queue synchronization).  Keep those cases on the resident GEMM
  // plus elementwise/bias path rather than turning an asynchronous launch
  // failure into a decoder abort.
  a.EnsureDevice(); b.EnsureDevice(); bias.EnsureDevice(); c->EnsureDevice();
  {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    kaldi::LogTritonOpEvidence("fused", "triton_matmul_bias_relu_f32");
    triton_matmul_bias_relu_f32(a.DeviceData(), b.DeviceData(), bias.DeviceData(),
                                c->DeviceData(), a.NumRows(), b.NumRows(),
                                a.NumCols(), a.Stride(), b.Stride(), c->Stride(),
                                relu ? 1 : 0,
                                TritonFusedStream());
  }
  c->MarkDeviceDirty();
  return true;
}

bool TritonScaleBias(const CuMatrixBase<float> &x,
                     const CuVectorBase<float> &scale,
                     const CuVectorBase<float> &bias,
                     CuMatrixBase<float> *y) {
  if (!CuDevice::Instantiate().Enabled() || !kaldi::UseTritonBackend()) return false;
  // Keep a runtime escape hatch while diagnosing asynchronous MLU failures.
  // The fused BN path can be disabled without rebuilding the decoder; the
  // caller then uses the resident scale/copy implementation.
  if (std::getenv("KALDI_TRITON_DISABLE_SCALE_BIAS") != nullptr) return false;
  if (x.NumCols() != scale.Dim() || x.NumCols() != bias.Dim() ||
      y->NumRows() != x.NumRows() || y->NumCols() != x.NumCols()) return false;
  x.EnsureDevice(); scale.EnsureDevice(); bias.EnsureDevice(); y->EnsureDevice();
  {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    kaldi::LogTritonOpEvidence("fused", "triton_scale_bias_f32");
    triton_scale_bias_f32(x.DeviceData(), scale.DeviceData(), bias.DeviceData(),
                          y->DeviceData(), x.NumRows(), x.NumCols(), x.Stride(),
                          y->Stride(), 1,
                          TritonFusedStream());
  }
  y->MarkDeviceDirty();
  return true;
}

bool TritonResidualAddRelu(const CuMatrixBase<float> &x,
                           const CuMatrixBase<float> &residual,
                           CuMatrixBase<float> *y) {
  if (!CuDevice::Instantiate().Enabled() || !kaldi::UseTritonBackend()) return false;
  if (!SameDim(x, residual) || !SameDim(x, *y)) return false;
  x.EnsureDevice(); residual.EnsureDevice(); y->EnsureDevice();
  {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    kaldi::LogTritonOpEvidence("fused", "triton_residual_add_relu_f32");
    triton_residual_add_relu_f32(x.DeviceData(), residual.DeviceData(), y->DeviceData(),
                                 x.NumRows(), x.NumCols(), x.Stride(),
                                 residual.Stride(), y->Stride(),
                                 TritonFusedStream());
  }
  y->MarkDeviceDirty();
  return true;
}
#endif

// ---------------------------------------------------------------------------
// Triton trace_mat_mat helpers (float only; general template is a no-op).
// trace_mat_mat (kNoTrans) uses a different result buffer layout from the CUDA
// kernel (CUDA writes partial sums into a multi-element buffer; Triton does a
// full atomic reduction into a single element), so dispatch is done here at
// the higher level rather than in cu-kernels.h.
// ---------------------------------------------------------------------------
namespace {

// Optional command=13 GEMM snapshots for diagnosing whether a divergence is
// in the GEMM inputs/accumulator or is introduced later in nnet3 execution.
// This is intentionally opt-in and never enabled by formal performance runs.
struct GemmDumpState {
  GemmDumpState() : next(0), max(8) {
    const char *dir = std::getenv("KALDI_ASR_GEMM_DUMP_DIR");
    if (dir != NULL && dir[0] != '\0') directory = dir;
    const char *limit = std::getenv("KALDI_ASR_GEMM_DUMP_MAX");
    if (limit != NULL && limit[0] != '\0') {
      char *end = NULL;
      long parsed = std::strtol(limit, &end, 10);
      if (end != limit && parsed > 0) max = static_cast<int>(parsed);
    }
  }
  std::string directory;
  std::atomic<int> next;
  int max;
  std::mutex mutex;
};

GemmDumpState &GetGemmDumpState() {
  static GemmDumpState state;
  return state;
}

template<typename Real>
void WriteGemmRaw(const std::string &path, const Matrix<Real> &m) {
  std::ofstream out(path.c_str(), std::ios::binary | std::ios::trunc);
  if (!out) return;
  for (int32 r = 0; r < m.NumRows(); ++r)
    out.write(reinterpret_cast<const char *>(m.RowData(r)),
              static_cast<std::streamsize>(m.NumCols() * sizeof(Real)));
}

template<typename Real>
int BeginGemmDump(const CuMatrixBase<Real> &A,
                  const CuMatrixBase<Real> &B,
                  const CuMatrixBase<Real> &C, MatrixTransposeType transA,
                  MatrixTransposeType transB, Real alpha, Real beta) {
  GemmDumpState &state = GetGemmDumpState();
  // By default keep the historical command=13 focus.  The optional ALL
  // switch also captures the pre-collapse GEMM (command=-1), which is
  // needed to distinguish a model-collapse GEMM corruption from the first
  // per-utterance affine GEMM.
  const char *dump_all = std::getenv("KALDI_ASR_GEMM_DUMP_ALL");
  if (state.directory.empty() ||
      (TritonNnetCommandContext() != 13 &&
       !(dump_all != NULL && dump_all[0] != '\0')))
    return -1;
  int slot = state.next.fetch_add(1);
  if (slot >= state.max) return -1;
  mkdir(state.directory.c_str(), 0755);
  Matrix<Real> a(A), b(B), c(C);
  std::ostringstream stem;
  stem << state.directory << "/gemm-" << std::setw(4) << std::setfill('0')
       << slot;
  WriteGemmRaw(stem.str() + "-A.f32", a);
  WriteGemmRaw(stem.str() + "-B.f32", b);
  WriteGemmRaw(stem.str() + "-C-before.f32", c);
  std::lock_guard<std::mutex> lock(state.mutex);
  std::ofstream meta((stem.str() + ".tsv").c_str(),
                     std::ios::out | std::ios::trunc);
  meta << A.NumRows() << '\t' << A.NumCols() << '\t' << A.Stride() << '\t'
       << B.NumRows() << '\t' << B.NumCols() << '\t' << B.Stride() << '\t'
       << C.NumRows() << '\t' << C.NumCols() << '\t' << C.Stride() << '\n';
  meta << "instance=" << TritonNnetInstanceContext()
       << "\tcommand=" << TritonNnetCommandContext()
       << "\tcomponent=" << TritonNnetComponentContext()
       << "\tbackend=" << (UseTritonBackend() ? "triton" : "cuda")
       << "\ttransA=" << (transA == kTrans ? "T" : "N")
       << "\ttransB=" << (transB == kTrans ? "T" : "N")
       << "\talpha=" << alpha << "\tbeta=" << beta
       << "\telement_bytes=" << sizeof(Real) << '\n';
  return slot;
}

template<typename Real>
void EndGemmDump(int slot, const CuMatrixBase<Real> &C) {
  if (slot < 0) return;
  GemmDumpState &state = GetGemmDumpState();
#if HAVE_CUDA == 1
  // cuBLAS launches asynchronously.  The diagnostic must sample C only
  // after the GEMM has completed; otherwise an apparent C-after mismatch can
  // actually be an ordering artifact.  Triton paths already synchronize in
  // TritonAddMatMat, but synchronizing here is harmless and makes the dump
  // contract backend-independent.
  CU_SAFE_CALL(cudaStreamSynchronize(cudaStreamPerThread));
#endif
  Matrix<Real> c(C);
  std::ostringstream stem;
  stem << state.directory << "/gemm-" << std::setw(4) << std::setfill('0')
       << slot;
  WriteGemmRaw(stem.str() + "-C-after.f32", c);
}

#if HAVE_CUDA == 1
inline CUstream TritonPerThreadStream() { return CU_STREAM_PER_THREAD; }
#define TRITON_CUDA_SYNC() kaldi::TritonSynchronizeDeviceOperation()
#else
inline void* TritonPerThreadStream() {
#if HAVE_ACCEL == 1
  return reinterpret_cast<void*>(kaldi::accel::AccelPerThreadDefaultStream());
#else
  return nullptr;
#endif
}
#define TRITON_CUDA_SYNC() ((void)0)
#endif


template<typename Real>
bool TritonTraceMat(const Real* /*A*/, const Real* /*B*/,
                   int /*rows*/, int /*cols*/,
                   int /*A_stride*/, int /*B_stride*/,
                   Real* /*result*/) {
  return false;
}

template<typename Real>
bool TritonAddMatMat(const CuMatrixBase<Real> &/*A*/,
                     MatrixTransposeType /*transA*/,
                     const CuMatrixBase<Real> &/*B*/,
                     MatrixTransposeType /*transB*/,
                     Real /*alpha*/, Real /*beta*/,
                     CuMatrixBase<Real>* /*C*/) {
  return false;
}

template<typename Real>
bool TritonSigmoid(CuMatrixBase<Real>* /*dest*/,
                    const CuMatrixBase<Real>& /*src*/) {
  return false;
}

template<typename Real>
bool TritonScale(CuMatrixBase<Real>* /*mat*/, Real /*value*/) { return false; }
template<typename Real>
bool TritonFloor(CuMatrixBase<Real>* /*dest*/, const CuMatrixBase<Real>& /*src*/,
                 Real /*floor_val*/) { return false; }
template<typename Real>
bool TritonAddMat(CuMatrixBase<Real>* /*dest*/, const CuMatrixBase<Real>& /*src*/,
                  Real /*alpha*/, MatrixTransposeType /*trans*/) { return false; }
template<typename Real>
bool TritonMulColsVec(CuMatrixBase<Real>* /*mat*/,
                      const CuVectorBase<Real>& /*vec*/) { return false; }
template<typename Real>
bool TritonMulRowsVec(CuMatrixBase<Real>* /*mat*/,
                      const CuVectorBase<Real>& /*vec*/) { return false; }
template<typename Real>
bool TritonAddVecToRows(CuMatrixBase<Real>* /*mat*/,
                        const CuVectorBase<Real>& /*row*/, Real /*alpha*/,
                        Real /*beta*/) { return false; }
template<typename Real>
bool TritonAddVecToCols(CuMatrixBase<Real>* /*mat*/,
                        const CuVectorBase<Real>& /*col*/, Real /*alpha*/,
                        Real /*beta*/) { return false; }

template<typename Real>
bool TritonLogSoftMaxPerRow(CuMatrixBase<Real>* /*dest*/,
                            const CuMatrixBase<Real>& /*src*/) {
  return false;
}
template<typename Real>
bool TritonCopyRowsFromVec(CuMatrixBase<Real>* /*mat*/,
                           const VectorBase<Real>& /*vec*/) { return false; }
template<typename Real>
bool TritonCopyRowsFromCuVec(CuMatrixBase<Real>* /*mat*/,
                             const CuVectorBase<Real>& /*vec*/) { return false; }
template<typename Real>
bool TritonCopyRows(CuMatrixBase<Real>* /*dst*/, const CuMatrixBase<Real>& /*src*/,
                    const CuArrayBase<MatrixIndexT>& /*indices*/) { return false; }
template<typename Real>
bool TritonCopyCols(CuMatrixBase<Real>* /*dst*/, const CuMatrixBase<Real>& /*src*/,
                    const CuArrayBase<MatrixIndexT>& /*indices*/) { return false; }

template<typename Real>
bool TritonSoftMaxPerRow(CuMatrixBase<Real>* /*dest*/,
                         const CuMatrixBase<Real>& /*src*/) {
  return false;
}

template<typename Real>
bool TritonDiffLogSoftmaxPerRow(CuMatrixBase<Real>* /*in_deriv*/,
                                const CuMatrixBase<Real>& /*out_value*/,
                                const CuMatrixBase<Real>& /*out_deriv*/) {
  return false;
}

#if HAVE_ACCEL == 1 && HAVE_CUDA != 1 && \
    (defined(HAVE_TRITON_SOFTMAX) || defined(HAVE_TRITON_ELEMENTWISE) || \
     defined(HAVE_TRITON_IVECTOR) || defined(HAVE_TRITON_VEC_ROWCOL) || \
     defined(HAVE_TRITON_COPY_OPS))
template<typename Real>
class AccelTempBuffer {
 public:
  explicit AccelTempBuffer(size_t count): data_(NULL), bytes_(count * sizeof(Real)) {
    if (bytes_ != 0) {
      if (accel::ResidentBatch::Current())
        data_ = static_cast<Real*>(accel::ResidentDeviceMalloc(bytes_, &cached_));
      else
        accel::AccelCheck(accel::AccelMalloc(reinterpret_cast<void**>(&data_), bytes_),
                          "AccelMalloc");
    }
  }
  ~AccelTempBuffer() {
    if (data_ != NULL) {
      auto *batch = accel::ResidentBatch::Current();
      if (batch && batch->Retire(data_, bytes_, cached_)) return;
      // Triton consumes temporary index/vector buffers asynchronously.  The
      // buffer must remain alive until the per-thread queue has finished.
      accel::AccelCheck(accel::AccelStreamSynchronize(
                            accel::AccelPerThreadDefaultStream()),
                        "AccelStreamSynchronize temp buffer destruction");
      accel::ResidentDeviceFree(data_, cached_);
    }
  }
  Real* data() { return data_; }
  const Real* data() const { return data_; }
  size_t bytes() const { return bytes_; }

 private:
  Real* data_;
  size_t bytes_;
  bool cached_ = false;
};

template<typename Real>
void AccelCopyMatrix(Real *dst, MatrixIndexT dst_stride,
                     const Real *src, MatrixIndexT src_stride,
                     MatrixIndexT rows, MatrixIndexT cols,
                     accel::AccelMemcpyKind kind, const char *message) {
  const size_t row_bytes = static_cast<size_t>(cols) * sizeof(Real);
  for (MatrixIndexT r = 0; r < rows; ++r) {
    accel::AccelCheck(
        accel::AccelMemcpy(dst + static_cast<size_t>(r) * dst_stride,
                           src + static_cast<size_t>(r) * src_stride,
                           row_bytes, kind),
        message);
  }
}

template<typename Real>
void AccelCopyVector(Real *dst, const Real *src, MatrixIndexT count,
                     accel::AccelMemcpyKind kind, const char *message) {
  if (count == 0) return;
  accel::AccelCheck(accel::AccelMemcpy(dst, src,
                                       static_cast<size_t>(count) * sizeof(Real),
                                       kind), message);
}
#endif

#if HAVE_ACCEL == 1 && HAVE_CUDA != 1 && defined(HAVE_TRITON_ELEMENTWISE)
template<>
bool TritonScale<float>(CuMatrixBase<float>* mat, float value) {
  if (!CuDevice::Instantiate().Enabled() || !kaldi::UseTritonBackend()) return false;
  MatrixDim d = mat->Dim();
  // Launching with a zero grid dimension is a driver error on MUSA/MLU/ACL;
  // empty matrices make the op a no-op.
  if (d.rows == 0 || d.cols == 0) return true;
  mat->EnsureDevice();
  float *device = mat->DeviceData();
  {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    kaldi::LogTritonOpEvidence("elementwise", "triton_scale_f32");
    triton_scale_f32(device, d.rows, d.cols, d.stride, value,
                     TritonPerThreadStream());
  }
  mat->MarkDeviceDirty();
  return true;
}

template<>
bool TritonFloor<float>(CuMatrixBase<float>* dest,
                        const CuMatrixBase<float>& src, float floor_val) {

  if (!CuDevice::Instantiate().Enabled() || !kaldi::UseTritonBackend()) return false;
  MatrixDim sd = src.Dim(), dd = dest->Dim();
  if (sd.rows == 0 || sd.cols == 0) return true;
  src.EnsureDevice();
  dest->EnsureDevice();
  {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    kaldi::LogTritonOpEvidence("elementwise", "triton_floor_f32");
    triton_floor_f32(dest->DeviceData(), src.DeviceData(), sd.rows, sd.cols,
                     dd.stride, sd.stride, floor_val, TritonPerThreadStream());
  }
  dest->MarkDeviceDirty();
  return true;
}

template<>
bool TritonAddMat<float>(CuMatrixBase<float>* dest,
                         const CuMatrixBase<float>& src, float alpha,
                         MatrixTransposeType trans) {

  if (!CuDevice::Instantiate().Enabled() || !kaldi::UseTritonBackend()) return false;
  MatrixDim dd = dest->Dim(), sd = src.Dim();
  if (dd.rows == 0 || dd.cols == 0) return true;
  dest->EnsureDevice();
  src.EnsureDevice();
  {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    kaldi::LogTritonOpEvidence("elementwise", "triton_add_mat_f32");
    triton_add_mat_f32(dest->DeviceData(), src.DeviceData(), dd.rows, dd.cols,
                       dd.stride, sd.stride, alpha, trans == kTrans ? 1 : 0,
                       TritonPerThreadStream());
  }
  dest->MarkDeviceDirty();
  return true;
}
#endif

#if HAVE_ACCEL == 1 && HAVE_CUDA != 1 && defined(HAVE_TRITON_VEC_ROWCOL)
template<>
bool TritonMulColsVec<float>(CuMatrixBase<float>* mat,
                             const CuVectorBase<float>& vec) {

  if (!CuDevice::Instantiate().Enabled() || !kaldi::UseTritonBackend()) return false;
  MatrixDim d = mat->Dim();
  if (d.rows == 0 || d.cols == 0) return true;
  mat->EnsureDevice();
  vec.EnsureDevice();
  {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    kaldi::LogTritonOpEvidence("vec_rowcol", "triton_mul_cols_vec_f32");
    triton_mul_cols_vec_f32(mat->DeviceData(), vec.DeviceData(), d.rows, d.cols, d.stride,
                            TritonPerThreadStream());
  }
  mat->MarkDeviceDirty();
  return true;
}

template<>
bool TritonMulRowsVec<float>(CuMatrixBase<float>* mat,
                             const CuVectorBase<float>& vec) {
  if (!CuDevice::Instantiate().Enabled() || !kaldi::UseTritonBackend()) return false;
  MatrixDim d = mat->Dim();
  if (d.rows == 0 || d.cols == 0) return true;
  mat->EnsureDevice();
  vec.EnsureDevice();
  {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    kaldi::LogTritonOpEvidence("vec_rowcol", "triton_mul_rows_vec_f32");
    triton_mul_rows_vec_f32(mat->DeviceData(), vec.DeviceData(), d.rows, d.cols, d.stride,
                            TritonPerThreadStream());
  }
  mat->MarkDeviceDirty();
  return true;
}

template<>
bool TritonAddVecToRows<float>(CuMatrixBase<float>* mat,
                               const CuVectorBase<float>& row, float alpha,
                               float beta) {

  if (!CuDevice::Instantiate().Enabled() || !kaldi::UseTritonBackend()) return false;
  MatrixDim d = mat->Dim();
  if (d.rows == 0 || d.cols == 0) return true;
  mat->EnsureDevice();
  row.EnsureDevice();
  {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    kaldi::LogTritonOpEvidence("vec_rowcol", "triton_add_vec_to_rows_f32");
    triton_add_vec_to_rows_f32(mat->DeviceData(), row.DeviceData(), alpha, beta, d.rows,
                               d.cols, d.stride, TritonPerThreadStream());
  }
  mat->MarkDeviceDirty();
  return true;
}

template<>
bool TritonAddVecToCols<float>(CuMatrixBase<float>* mat,
                               const CuVectorBase<float>& col, float alpha,
                               float beta) {
  if (!CuDevice::Instantiate().Enabled() || !kaldi::UseTritonBackend()) return false;
  MatrixDim d = mat->Dim();
  if (d.rows == 0 || d.cols == 0) return true;
  mat->EnsureDevice();
  col.EnsureDevice();
  {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    kaldi::LogTritonOpEvidence("vec_rowcol", "triton_add_vec_to_cols_f32");
    triton_add_vec_to_cols_f32(mat->DeviceData(), col.DeviceData(), alpha, beta, d.rows,
                               d.cols, d.stride, TritonPerThreadStream());
  }
  mat->MarkDeviceDirty();
  return true;
}
#endif

#if HAVE_ACCEL == 1 && HAVE_CUDA != 1 && defined(HAVE_TRITON_COPY_OPS)
template<>
bool TritonCopyRowsFromVec<float>(CuMatrixBase<float>* mat,
                                  const VectorBase<float>& vec) {
  MatrixDim d = mat->Dim();
  if (!CuDevice::Instantiate().Enabled() || !kaldi::UseTritonBackend() ||
      (vec.Dim() != d.cols &&
       vec.Dim() != d.rows * d.cols)) return false;
  if (d.rows == 0 || d.cols == 0) return true;
  const bool mat_boundary_work_in_flight = mat->ResidentBoundaryWorkInFlight();
  // The broadcast below overwrites every element of the destination: skip
  // EnsureDevice()'s H2D upload of the (stale/uninitialized) host copy when
  // the destination owns its whole allocation.
  if (!mat->EnsureDeviceForFullOverwrite()) mat->EnsureDevice();

  // The Kaldi API also accepts a flattened rows*cols vector.  The old
  // non-CUDA path sent that case through MatrixBase::CopyRowsFromVec(), which
  // accounted as a CPU operation even though the source and destination are
  // otherwise resident on the accelerator.  A strided row-wise H2D copy keeps
  // the same layout semantics without requiring a second Triton kernel.
  if (vec.Dim() == d.rows * d.cols) {
    // Plain H2D copies must not race kernels enqueued on the per-thread
    // stream that are still writing the destination rows; skip the sync when
    // the destination's device copy was not authoritative.
    if (mat_boundary_work_in_flight)
      accel::AccelCheck(accel::AccelSyncResidentBoundary(),
                        "AccelSyncResidentBoundary copyrows flattened vec");
    AccelCopyMatrix(mat->DeviceData(), d.stride, vec.Data(), d.cols,
                    d.rows, d.cols, accel::kAccelMemcpyHostToDevice,
                    "AccelMemcpy copyrows flattened vec");
    mat->MarkDeviceDirty();
    return true;
  }

  AccelTempBuffer<float> dv(vec.Dim());
  AccelCopyVector(dv.data(), vec.Data(), vec.Dim(), accel::kAccelMemcpyHostToDevice,
                 "AccelMemcpy copyrows vec");
  {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    kaldi::LogTritonOpEvidence("copy_ops", "triton_copy_rows_from_vec_f32");
    triton_copy_rows_from_vec_f32(mat->DeviceData(), dv.data(), d.rows, d.cols,
                                  d.stride, TritonPerThreadStream());
  }
  mat->MarkDeviceDirty();
  return true;
}

template<>
bool TritonCopyRows<float>(CuMatrixBase<float>* dst,
                           const CuMatrixBase<float>& src,
                           const CuArrayBase<MatrixIndexT>& indices) {

  if (!CuDevice::Instantiate().Enabled() || !kaldi::UseTritonBackend()) return false;
  MatrixDim dd = dst->Dim(), sd = src.Dim();
  if (dd.rows == 0 || dd.cols == 0) return true;
  // The gather writes every element of the destination: skip the H2D upload
  // of a stale/uninitialized host copy when the destination owns its whole
  // allocation.
  if (!dst->EnsureDeviceForFullOverwrite()) dst->EnsureDevice();
  src.EnsureDevice();
  auto *batch = accel::ResidentBatch::Current();
  const MatrixIndexT *plan = batch ?
      batch->GatherIndices(indices.Data(), indices.Dim()) : nullptr;
  AccelTempBuffer<MatrixIndexT> ix(plan ? 0 : indices.Dim());
  if (!plan) {
    AccelCopyVector(ix.data(), indices.Data(), indices.Dim(),
                    accel::kAccelMemcpyHostToDevice, "AccelMemcpy copyrows indices");
    plan = ix.data();
  }
  {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    kaldi::LogTritonOpEvidence("copy_ops", "triton_copy_rows_f32");
    triton_copy_rows_f32(dst->DeviceData(), src.DeviceData(), plan, dd.rows, dd.cols,
                         dd.stride, sd.stride, TritonPerThreadStream());
  }
  dst->MarkDeviceDirty();
  return true;
}

template<>
bool TritonCopyCols<float>(CuMatrixBase<float>* dst,
                           const CuMatrixBase<float>& src,
                           const CuArrayBase<MatrixIndexT>& indices) {
  if (!CuDevice::Instantiate().Enabled() || !kaldi::UseTritonBackend()) return false;
  MatrixDim dd = dst->Dim(), sd = src.Dim();
  if (dd.rows == 0 || dd.cols == 0) return true;
  // The column gather writes every element of the destination: skip the H2D
  // upload of a stale/uninitialized host copy when the destination owns its
  // whole allocation.
  if (!dst->EnsureDeviceForFullOverwrite()) dst->EnsureDevice();
  src.EnsureDevice();
  auto *batch = accel::ResidentBatch::Current();
  const MatrixIndexT *plan = batch ?
      batch->GatherIndices(indices.Data(), indices.Dim()) : nullptr;
  AccelTempBuffer<MatrixIndexT> ix(plan ? 0 : indices.Dim());
  if (!plan) {
    AccelCopyVector(ix.data(), indices.Data(), indices.Dim(),
                    accel::kAccelMemcpyHostToDevice, "AccelMemcpy copycols indices");
    plan = ix.data();
  }
  {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    kaldi::LogTritonOpEvidence("copy_ops", "triton_copy_cols_f32");
    triton_copy_cols_f32(dst->DeviceData(), src.DeviceData(), plan, dd.rows, dd.cols,
                         dd.stride, sd.stride, TritonPerThreadStream());
  }
  dst->MarkDeviceDirty();
  return true;
}

template<>
bool TritonCopyRowsFromCuVec<float>(CuMatrixBase<float>* mat,
                                    const CuVectorBase<float>& vec) {
  MatrixDim d = mat->Dim();
  if (!CuDevice::Instantiate().Enabled() || !kaldi::UseTritonBackend() ||
      (vec.Dim() != d.cols &&
       vec.Dim() != d.rows * d.cols)) return false;
  if (d.rows == 0 || d.cols == 0) return true;
  const bool mat_boundary_work_in_flight = mat->ResidentBoundaryWorkInFlight();
  const bool vec_boundary_work_in_flight = vec.ResidentBoundaryWorkInFlight();
  // The broadcast/kernel below overwrites every element of the destination
  // matrix: skip EnsureDevice()'s H2D upload of the (stale/uninitialized)
  // host copy when the destination owns its whole allocation.  This is the
  // per-chunk bias prefill of TdnnComponent/AffineComponent::Propagate on a
  // freshly Resize()d output, previously a full-buffer sync H2D per layer
  // per chunk.
  if (!mat->EnsureDeviceForFullOverwrite()) mat->EnsureDevice();
  vec.EnsureDevice();

  if (vec.Dim() == d.rows * d.cols) {
    // The plain D2D copy must observe kernels enqueued earlier on the
    // per-thread stream that produce the vector's device data or read the
    // matrix rows; skip the sync when neither device copy was authoritative.
    if (mat_boundary_work_in_flight || vec_boundary_work_in_flight)
      accel::AccelCheck(accel::AccelSyncResidentBoundary(),
                        "AccelSyncResidentBoundary copyrows flattened CuVec");
    AccelCopyMatrix(mat->DeviceData(), d.stride, vec.DeviceData(), d.cols,
                    d.rows, d.cols, accel::kAccelMemcpyDeviceToDevice,
                    "AccelMemcpy copyrows flattened CuVec");
    mat->MarkDeviceDirty();
    return true;
  }

  {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    kaldi::LogTritonOpEvidence("copy_ops", "triton_copy_rows_from_vec_f32");
    triton_copy_rows_from_vec_f32(mat->DeviceData(), vec.DeviceData(), d.rows, d.cols,
                                  d.stride, TritonPerThreadStream());
  }
  mat->MarkDeviceDirty();
  return true;
}
#endif

// CUDA-compat: on builds with a CUDA-compatible runtime (T-Head PPU, NVIDIA
// under KALDI_KERNEL_BACKEND=triton) DeviceData()/EnsureDevice() degrade to
// the raw device pointer / no-op and TritonPerThreadStream() returns
// CU_STREAM_PER_THREAD, so the same helper body serves both worlds.
#if (HAVE_ACCEL == 1 || HAVE_CUDA == 1) && defined(HAVE_TRITON_SOFTMAX)
template<>
bool TritonSoftMaxPerRow<float>(CuMatrixBase<float>* dest,
                                const CuMatrixBase<float>& src) {
  if (!kaldi::UseTritonBackend()) return false;
  MatrixDim src_dim = src.Dim();
  MatrixDim dest_dim = dest->Dim();
  if (src_dim.cols < 16) return false;
  if (src_dim.rows == 0) return true;
  src.EnsureDevice();
  dest->EnsureDevice();
  {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    kaldi::LogTritonOpEvidence("softmax", "triton_softmax_f32");
    triton_softmax_f32(dest->DeviceData(), src.DeviceData(),
                       src_dim.rows, src_dim.cols,
                       src_dim.stride, dest_dim.stride,
                       TritonPerThreadStream());
  }
  dest->MarkDeviceDirty();
  return true;
}

template<>
bool TritonLogSoftMaxPerRow<float>(CuMatrixBase<float>* dest,
                                   const CuMatrixBase<float>& src) {

  if (!kaldi::UseTritonBackend()) return false;
  MatrixDim src_dim = src.Dim();
  MatrixDim dest_dim = dest->Dim();
  if (src_dim.rows == 0 || src_dim.cols == 0) return true;
  src.EnsureDevice();
  dest->EnsureDevice();
  {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    kaldi::LogTritonOpEvidence("softmax", "triton_log_softmax_f32");
    triton_log_softmax_f32(dest->DeviceData(), src.DeviceData(),
                           src_dim.rows, src_dim.cols,
                           src_dim.stride, dest_dim.stride,
                           TritonPerThreadStream());
  }
  dest->MarkDeviceDirty();
  return true;
}

template<>
bool TritonDiffLogSoftmaxPerRow<float>(CuMatrixBase<float>* in_deriv,
                                       const CuMatrixBase<float>& out_value,
                                       const CuMatrixBase<float>& out_deriv) {
  if (!kaldi::UseTritonBackend()) return false;
  MatrixDim out_value_dim = out_value.Dim();
  MatrixDim out_deriv_dim = out_deriv.Dim();
  MatrixDim in_deriv_dim = in_deriv->Dim();
  if (out_value_dim.rows == 0 || out_value_dim.cols == 0) return true;
  out_value.EnsureDevice();
  out_deriv.EnsureDevice();
  in_deriv->EnsureDevice();
  {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    kaldi::LogTritonOpEvidence("softmax", "triton_diff_log_softmax_f32");
    triton_diff_log_softmax_f32(in_deriv->DeviceData(), out_value.DeviceData(),
                                out_deriv.DeviceData(), out_value_dim.rows,
                                out_value_dim.cols, out_value_dim.stride,
                                out_deriv_dim.stride, in_deriv_dim.stride,
                                TritonPerThreadStream());
  }
  in_deriv->MarkDeviceDirty();
  return true;
}
#endif  // HAVE_ACCEL || HAVE_CUDA, and HAVE_TRITON_SOFTMAX

#if HAVE_ACCEL == 1 && HAVE_CUDA != 1 && defined(HAVE_TRITON_ELEMENTWISE)
template<>
bool TritonSigmoid<float>(CuMatrixBase<float>* dest,
                           const CuMatrixBase<float>& src) {
  if (!kaldi::UseTritonBackend()) return false;
  MatrixDim src_dim = src.Dim();
  MatrixDim dest_dim = dest->Dim();
  if (src_dim.rows == 0 || src_dim.cols == 0) return true;
  src.EnsureDevice();
  dest->EnsureDevice();
  {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    kaldi::LogTritonOpEvidence("elementwise_unary", "triton_sigmoid_f32");
    triton_sigmoid_f32(dest->DeviceData(), src.DeviceData(),
                       src_dim.rows, src_dim.cols,
                       dest_dim.stride, src_dim.stride,
                       TritonPerThreadStream());
  }
  dest->MarkDeviceDirty();
  return true;
}
#endif  // HAVE_ACCEL && !HAVE_CUDA && HAVE_TRITON_ELEMENTWISE

#if HAVE_ACCEL == 1 && HAVE_CUDA != 1 && defined(HAVE_TRITON_IVECTOR)
template<>
bool TritonAddMatMat<float>(const CuMatrixBase<float>& A,
                            MatrixTransposeType transA,
                            const CuMatrixBase<float>& B,
                            MatrixTransposeType transB,
                            float alpha, float beta,
                            CuMatrixBase<float>* C) {

  if (!kaldi::UseTritonBackend())
    return false;
  // Diagnostic escape hatch for isolating device GEMM failures.  Returning
  // false delegates to Kaldi's reference GEMM path while preserving the
  // resident-storage bookkeeping around the caller.
  if (std::getenv("KALDI_TRITON_DISABLE_GEMM") != nullptr)
    return false;

  const MatrixIndexT M0 = (transA == kTrans ? A.NumCols() : A.NumRows());
  const MatrixIndexT N0 = (transB == kTrans ? B.NumRows() : B.NumCols());
  // An empty output makes the GEMM a no-op; a zero grid launch is a driver
  // error on MUSA/MLU/ACL.
  if (M0 == 0 || N0 == 0) return true;

  // The generated MLU kernels expose the two layouts used by the CUDA
  // implementation: A*B^T (nt_t) and A^T*B (t_nt).  Normalize the other
  // two combinations by materializing B^T on the host.  This keeps every
  // float GEMM combination on the accelerator instead of silently falling
  // back to Matrix::AddMatMat.  The materialization is only a layout change;
  // the actual matrix product still runs in Triton.
  Matrix<float> B_trans;
  MatrixIndexT b_stride = B.Stride();
  bool use_nt_t = false;
  if (transA == kNoTrans && transB == kTrans) {
    use_nt_t = true;
  } else if (transA == kTrans && transB == kNoTrans) {
    use_nt_t = false;
  } else if (transB == kNoTrans) {
    // N,N: A(M,K) * B(K,N) = A(M,K) * (B^T)(N,K).
    B_trans = Matrix<float>(B, kTrans);
    b_stride = B_trans.Stride();
    use_nt_t = true;
  } else {
    // T,T: A(K,M)^T * B(N,K) = A(K,M)^T * (B^T)(K,N).
    B_trans = Matrix<float>(B, kTrans);
    b_stride = B_trans.Stride();
    use_nt_t = false;
  }

  const MatrixIndexT M = (transA == kTrans ? A.NumCols() : A.NumRows());
  const MatrixIndexT N = (transB == kTrans ? B.NumRows() : B.NumCols());
  const MatrixIndexT K = (transA == kTrans ? A.NumRows() : A.NumCols());
  A.EnsureDevice();
  C->EnsureDevice();
  // B_trans is still a host materialization for N,N and T,T.  The common
  // N,T and T,N paths use the resident source directly; transposed fallback
  // is handled below by copying the materialized layout once into a resident
  // temporary CuMatrix.
  CuMatrix<float> b_resident;
  const float *device_b = NULL;
  if (B_trans.NumRows() != 0) {
    b_resident.Resize(B_trans.NumRows(), B_trans.NumCols(), kUndefined,
                      kStrideEqualNumCols);
    b_resident.CopyFromMat(B_trans);
    b_resident.EnsureDevice();
    device_b = b_resident.DeviceData();
    b_stride = b_resident.Stride();
  } else {
    B.EnsureDevice();
    device_b = B.DeviceData();
  }
  C->EnsureDevice();
  if (std::getenv("KALDI_TRITON_GEMM_PTR_TRACE") != nullptr) {
    KALDI_LOG << "GEMM_PTR M=" << M << " N=" << N << " K=" << K
              << " A=" << static_cast<const void*>(A.DeviceData())
              << " B=" << static_cast<const void*>(device_b)
              << " C=" << static_cast<const void*>(C->DeviceData())
              << " lda=" << A.Stride() << " ldb=" << b_stride
              << " ldc=" << C->Stride();
  }
  {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    const char *kernel = use_nt_t ? "triton_matmul_nt_t_f32"
                                  : "triton_matmul_t_nt_f32";
    kaldi::LogTritonOpEvidence("nnet3", kernel);
    kaldi::LogTritonGemmDispatch(
        "nnet3", kernel, use_nt_t ? "N" : "T", use_nt_t ? "T" : "N",
        M, N, K, A.Stride(), b_stride, C->Stride(), alpha, beta);
    if (use_nt_t) {
      triton_matmul_nt_t_f32(A.DeviceData(), device_b, C->DeviceData(),
                             M, N, K, A.Stride(), b_stride, C->Stride(),
                             alpha, beta, TritonPerThreadStream());
    } else {
      triton_matmul_t_nt_f32(A.DeviceData(), device_b, C->DeviceData(),
                             M, N, K, A.Stride(), b_stride, C->Stride(),
                             alpha, beta, TritonPerThreadStream());
    }
  }
  C->MarkDeviceDirty();
  return true;
}
#endif  // HAVE_ACCEL && !HAVE_CUDA && HAVE_TRITON_IVECTOR

#if HAVE_CUDA == 1 && defined(HAVE_TRITON_TRACE_DIAG)
template<>
bool TritonTraceMat<float>(const float* A, const float* B,
                           int rows, int cols,
                           int A_stride, int B_stride,
                           float* result) {
  if (!kaldi::UseTritonBackend()) return false;
  std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
  // result[0] must be zeroed; caller (TraceMatMat) uses kSetZero.
  triton_trace_mat_mat_f32(result, A, B, rows, cols, A_stride, B_stride,
                           TritonPerThreadStream());
  TRITON_CUDA_SYNC();
  return true;
}
#endif  // HAVE_CUDA && HAVE_TRITON_TRACE_DIAG

#if HAVE_CUDA == 1 && defined(HAVE_TRITON_IVECTOR)
template<>
bool TritonAddMatMat<float>(const CuMatrixBase<float> &A,
                            MatrixTransposeType transA,
                            const CuMatrixBase<float> &B,
                            MatrixTransposeType transB,
                            float alpha, float beta,
                            CuMatrixBase<float> *C) {
  if (!kaldi::UseTritonBackend()) return false;

  if (transA == kNoTrans && transB == kTrans) {
    kaldi::LogTritonOpEvidence("nnet3", "triton_matmul_nt_t_f32");
    kaldi::LogTritonGemmDispatch(
        "nnet3", "triton_matmul_nt_t_f32", "N", "T", A.NumRows(),
        B.NumRows(), A.NumCols(), A.Stride(), B.Stride(), C->Stride(), alpha,
        beta);
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    triton_matmul_nt_t_f32(
        A.Data(), B.Data(), C->Data(),
        A.NumRows(), B.NumRows(), A.NumCols(),
        A.Stride(), B.Stride(), C->Stride(),
        alpha, beta, TritonPerThreadStream());
    TRITON_CUDA_SYNC();
    return true;
  }

  if (transA == kTrans && transB == kNoTrans) {
    kaldi::LogTritonOpEvidence("nnet3", "triton_matmul_t_nt_f32");
    kaldi::LogTritonGemmDispatch(
        "nnet3", "triton_matmul_t_nt_f32", "T", "N", A.NumCols(),
        B.NumCols(), A.NumRows(), A.Stride(), B.Stride(), C->Stride(), alpha,
        beta);
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    triton_matmul_t_nt_f32(
        A.Data(), B.Data(), C->Data(),
        A.NumCols(), B.NumCols(), A.NumRows(),
        A.Stride(), B.Stride(), C->Stride(),
        alpha, beta, TritonPerThreadStream());
    TRITON_CUDA_SYNC();
    return true;
  }

  if (transA == kNoTrans && transB == kNoTrans) {
    // Construct B_trans outside the dispatch lock: the CuMatrix ctor routes
    // through CopyFromMat(kTrans) -> cuda_copy_from_mat_trans, which itself
    // acquires TritonDispatchMutex. Holding the lock here would self-deadlock
    // the (non-recursive) mutex.
    CuMatrix<float> B_trans(B, kTrans);
    kaldi::LogTritonOpEvidence("nnet3", "triton_matmul_nt_t_f32");
    kaldi::LogTritonGemmDispatch(
        "nnet3", "triton_matmul_nt_t_f32", "N", "N", A.NumRows(),
        B.NumCols(), A.NumCols(), A.Stride(), B_trans.Stride(), C->Stride(),
        alpha, beta);
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    triton_matmul_nt_t_f32(
        A.Data(), B_trans.Data(), C->Data(),
        A.NumRows(), B.NumCols(), A.NumCols(),
        A.Stride(), B_trans.Stride(), C->Stride(),
        alpha, beta, TritonPerThreadStream());
    TRITON_CUDA_SYNC();
    return true;
  }

  // kTrans, kTrans — same reasoning: build B_trans before taking the lock.
  CuMatrix<float> B_trans(B, kTrans);
  kaldi::LogTritonOpEvidence("nnet3", "triton_matmul_t_nt_f32");
  kaldi::LogTritonGemmDispatch(
      "nnet3", "triton_matmul_t_nt_f32", "T", "T", A.NumCols(),
      B.NumRows(), A.NumRows(), A.Stride(), B_trans.Stride(), C->Stride(),
      alpha, beta);
  std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
  triton_matmul_t_nt_f32(
      A.Data(), B_trans.Data(), C->Data(),
      A.NumCols(), B.NumRows(), A.NumRows(),
      A.Stride(), B_trans.Stride(), C->Stride(),
      alpha, beta, TritonPerThreadStream());
  TRITON_CUDA_SYNC();
  return true;
}
#endif  // HAVE_CUDA && HAVE_TRITON_IVECTOR

template<typename Real>
void DeviceComposeAddMatMat(const CuMatrixBase<Real> &A,
                            MatrixTransposeType transA,
                            const CuMatrixBase<Real> &B,
                            MatrixTransposeType transB,
                            Real alpha, Real beta,
                            CuMatrixBase<Real> *C) {
  const CuMatrixBase<Real> *a_rows = &A;
  const CuMatrixBase<Real> *b_cols = &B;
  CuMatrix<Real> a_rows_storage;
  CuMatrix<Real> b_cols_storage;

  if (transA == kTrans) {
    a_rows_storage.Resize(A.NumCols(), A.NumRows(), kUndefined);
    a_rows_storage.CopyFromMat(A, kTrans);
    a_rows = &a_rows_storage;
  }
  if (transB == kNoTrans) {
    b_cols_storage.Resize(B.NumCols(), B.NumRows(), kUndefined);
    b_cols_storage.CopyFromMat(B, kTrans);
    b_cols = &b_cols_storage;
  }

  KALDI_ASSERT(a_rows->NumCols() == b_cols->NumCols());
  KALDI_ASSERT(a_rows->NumRows() == C->NumRows());
  KALDI_ASSERT(b_cols->NumRows() == C->NumCols());

  for (MatrixIndexT i = 0; i < C->NumRows(); ++i) {
    CuSubVector<Real> c_row = C->Row(i);
    const CuSubVector<Real> a_row = a_rows->Row(i);
    c_row.AddMatVec(alpha, *b_cols, kNoTrans, a_row, beta);
  }
}

}  // namespace

// ---------------------------------------------------------------------------
// Fused Triton ops for CUDA-compatible accelerator builds (T-Head PPU, and
// NVIDIA under KALDI_KERNEL_BACKEND=triton).  These mirror the
// accel-resident variants above but read the device pointers directly and
// use the per-thread default stream, like the trace_diag / ivector
// CUDA-compat dispatch blocks.  Hygon compiles the accel-resident block
// above instead (its gate also matches HAVE_CUDA == 1), so the two blocks
// are kept disjoint by !defined(HAVE_ACCEL_HYGON).
// ---------------------------------------------------------------------------
#if HAVE_CUDA == 1 && defined(HAVE_TRITON_FUSED_OPS) && !defined(HAVE_ACCEL_HYGON)
bool TritonMatmulBiasRelu(const CuMatrixBase<float> &a,
                          const CuMatrixBase<float> &b,
                          const CuVectorBase<float> &bias,
                          CuMatrixBase<float> *c, bool relu) {
  if (!CuDevice::Instantiate().Enabled() || !kaldi::UseTritonBackend()) return false;
  if (std::getenv("KALDI_TRITON_DISABLE_FUSED_GEMM") != nullptr) return false;
  if (a.NumCols() != b.NumCols() || b.NumRows() != bias.Dim() ||
      c->NumRows() != a.NumRows() || c->NumCols() != b.NumRows()) return false;
  {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    kaldi::LogTritonOpEvidence("fused", "triton_matmul_bias_relu_f32");
    triton_matmul_bias_relu_f32(a.Data(), b.Data(), bias.Data(),
                                c->Data(), a.NumRows(), b.NumRows(),
                                a.NumCols(), a.Stride(), b.Stride(), c->Stride(),
                                relu ? 1 : 0, TritonPerThreadStream());
  }
  TRITON_CUDA_SYNC();
  return true;
}

bool TritonScaleBias(const CuMatrixBase<float> &x,
                     const CuVectorBase<float> &scale,
                     const CuVectorBase<float> &bias,
                     CuMatrixBase<float> *y) {
  if (!CuDevice::Instantiate().Enabled() || !kaldi::UseTritonBackend()) return false;
  // Keep a runtime escape hatch while diagnosing asynchronous launch
  // failures; the caller then uses the unfused scale/copy path.
  if (std::getenv("KALDI_TRITON_DISABLE_SCALE_BIAS") != nullptr) return false;
  if (x.NumCols() != scale.Dim() || x.NumCols() != bias.Dim() ||
      y->NumRows() != x.NumRows() || y->NumCols() != x.NumCols()) return false;
  {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    kaldi::LogTritonOpEvidence("fused", "triton_scale_bias_f32");
    triton_scale_bias_f32(x.Data(), scale.Data(), bias.Data(),
                          y->Data(), x.NumRows(), x.NumCols(), x.Stride(),
                          y->Stride(), 1, TritonPerThreadStream());
  }
  TRITON_CUDA_SYNC();
  return true;
}

bool TritonResidualAddRelu(const CuMatrixBase<float> &x,
                           const CuMatrixBase<float> &residual,
                           CuMatrixBase<float> *y) {
  if (!CuDevice::Instantiate().Enabled() || !kaldi::UseTritonBackend()) return false;
  if (!SameDim(x, residual) || !SameDim(x, *y)) return false;
  {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    kaldi::LogTritonOpEvidence("fused", "triton_residual_add_relu_f32");
    triton_residual_add_relu_f32(x.Data(), residual.Data(), y->Data(),
                                 x.NumRows(), x.NumCols(), x.Stride(),
                                 residual.Stride(), y->Stride(),
                                 TritonPerThreadStream());
  }
  TRITON_CUDA_SYNC();
  return true;
}

bool TritonReorderMatmul(const CuMatrixBase<float> &a,
                         const CuArray<int32> &order,
                         const CuMatrixBase<float> &b,
                         CuMatrixBase<float> *c) {
  if (!CuDevice::Instantiate().Enabled() || !kaldi::UseTritonBackend()) return false;
  if (std::getenv("KALDI_TRITON_DISABLE_REORDER_MATMUL") != nullptr) return false;
  // C = gather(A, order) @ B^T: see the header declaration for the exact
  // shape contract.  The kernel reads order entries directly (lorder = 1,
  // matching how callers pack a dense index vector), and -1 yields a zero
  // row, so no bounds precondition beyond the dimension checks is needed.
  if (c->NumRows() != order.Dim() ||
      c->NumCols() != b.NumRows() ||
      a.NumCols() != b.NumCols()) return false;
  {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    kaldi::LogTritonOpEvidence("fused", "triton_reorder_matmul_f32");
    triton_reorder_matmul_f32(a.Data(), order.Data(), b.Data(), c->Data(),
                              c->NumRows(), c->NumCols(), a.NumCols(),
                              a.Stride(), 1, b.Stride(), c->Stride(),
                              TritonPerThreadStream());
  }
  TRITON_CUDA_SYNC();
  return true;
}
#endif  // HAVE_CUDA && HAVE_TRITON_FUSED_OPS

template<typename Real>
void CuMatrix<Real>::Resize(MatrixIndexT rows, MatrixIndexT cols,
                            MatrixResizeType resize_type,
                            MatrixStrideType stride_type) {
  // This code does not currently support the other resize_type options.
  KALDI_ASSERT(resize_type == kSetZero || resize_type == kUndefined);
  if (rows * cols == 0) KALDI_ASSERT(rows == 0 && cols == 0);
  if (this->num_rows_ == rows && this->num_cols_ == cols) {
    if (resize_type == kSetZero) this->SetZero();
    return;
  }
  if (this->num_rows_ != 0)
    this->Destroy();
  if (rows == 0) return;
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;
    MatrixIndexT row_bytes = cols * sizeof(Real);
    size_t pitch;
    if (stride_type == kDefaultStride) {
      this->data_ = static_cast<Real*>(CuDevice::Instantiate().MallocPitch(
          row_bytes, rows, &pitch));
      this->num_rows_ = rows;
      this->num_cols_ = cols;
      this->stride_ = pitch / sizeof(Real);
    } else {  // kStrideEqualNumCols
      size_t bytes = rows * cols * sizeof(Real);
      this->data_ = static_cast<Real*>(CuDevice::Instantiate().Malloc(bytes));
      this->num_rows_ = rows;
      this->num_cols_ = cols;
      this->stride_ = cols;
    }
    if (resize_type == kSetZero) this->SetZero();
    CuDevice::Instantiate().AccuProfile("CuMatrix::Resize", tim);
  } else
#endif
  { // Let the initializer of Matrix<Real> handle the allocation,
    // and then just do Swap which will switch the pointers.
    // This wastes a few instructions but is simple to code.
    Matrix<Real> mat(rows, cols, resize_type, stride_type);
    this->Swap(&mat);
    // Swap(Matrix<Real>*) has already detached the storage covering the old
    // buffer and registered one for the new buffer; creating a second storage
    // here would leave two live entries for the same host range, and views
    // (which resolve storage by pointer range) could bind to the wrong one.
  }
}

template<typename Real>
void CuMatrix<Real>::Destroy() {
#if HAVE_ACCEL == 1 && HAVE_CUDA != 1
  accel::InvalidateResident(this->storage_);
  this->storage_.reset();
#endif
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    if (this->data_ != NULL) {
      CuTimer tim;
      CuDevice::Instantiate().Free(this->data_);
      CuDevice::Instantiate().AccuProfile(__func__, tim);
    }
  } else
#endif
  {
    if (this->data_ != NULL) KALDI_MEMALIGN_FREE(this->data_);
  }
  this->data_ = NULL;
  this->num_rows_ = 0;
  this->num_cols_ = 0;
  this->stride_ = 0;
}

template<typename Real>
void CuMatrix<Real>::Swap(CuMatrix<Real> *mat) {
  std::swap(mat->data_, this->data_);
  std::swap(mat->num_cols_, this->num_cols_);
  std::swap(mat->num_rows_, this->num_rows_);
  std::swap(mat->stride_, this->stride_);
#if HAVE_ACCEL == 1 && HAVE_CUDA != 1
  std::swap(mat->storage_, this->storage_);
#endif
}


template<typename Real>
void CuMatrix<Real>::Swap(Matrix<Real> *mat) {
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    if (this->num_rows_ == 0) {
      if (mat->num_rows_ != 0) {
        // *this is empty, but mat is nonempty.
        this->Resize(mat->num_rows_, mat->num_cols_, kUndefined);
        this->CopyFromMat(*mat);
        mat->Resize(0, 0);
      }
      // else both are empty.
    } else { // *this is nonempty.
      if (mat->num_rows_ != 0) {
        // Both *this and *mat are nonempty.  Recurse to simpler cases.
        // this could be done more efficiently in the case where
        // the size does not change.
        Matrix<Real> temp;
        this->Swap(&temp); // now temp is full, *this is empty.
        mat->Swap(&temp); // now mat has data from *this, temp has
        // data from mat.
        this->Swap(&temp); // copy data in mat to *this, which is now empty.
      } else { // *this is full but *mat is empty.
        mat->Resize(this->num_rows_, this->num_cols_, kUndefined);
        this->CopyToMat(mat);
        this->Destroy();
      }
    }
  } else
#endif
  {
#if HAVE_ACCEL == 1 && HAVE_CUDA != 1
    // The host Matrix receives the buffer that this CuMatrix has been
    // writing through its resident device copy (e.g. after Scale/AddMatMat
    // the device data is newer than the host data).  Sync the device copy
    // back to the host buffer BEFORE the handoff, or every host-side read
    // after the swap sees stale (possibly never-written) memory.
    this->EnsureHost();
#endif
    std::swap(mat->data_, this->data_);
    std::swap(mat->num_cols_, this->num_cols_);
    std::swap(mat->num_rows_, this->num_rows_);
    std::swap(mat->stride_, this->stride_);
#if HAVE_ACCEL == 1 && HAVE_CUDA != 1
    // The old storage described the buffer that now belongs to the host
    // Matrix (and will be freed with it); detach it so views of the old
    // buffer stop resolving to it once the allocator reuses the address.
    accel::InvalidateResident(this->storage_);
    this->storage_.reset(new accel::AccelResidentStorage());
    this->storage_->Configure(this->data_, this->SizeInBytes(), true);
    accel::RegisterResident(this->storage_);
#endif
  }
}

template <typename Real>
void CuMatrixBase<Real>::CopyFromBlock(const CuBlockMatrix<Real> &B,
                                       MatrixTransposeType trans) {
  this->SetZero();
  if (trans == kNoTrans) {
    KALDI_ASSERT(NumRows() == B.NumRows() && NumCols() == B.NumCols());
    int32 row_offset = 0, col_offset = 0;
    for (int32 b = 0; b < B.NumBlocks(); b++) {
      const CuMatrixBase<Real> &block = B.Block(b);
      int32 num_rows = block.NumRows(), num_cols = block.NumCols();
      CuSubMatrix<Real> this_block(*this, row_offset, num_rows,
                                   col_offset, num_cols);
      this_block.CopyFromMat(block);
      row_offset += num_rows;
      col_offset += num_cols;
    }
    KALDI_ASSERT(row_offset == NumRows() && col_offset == NumCols());
  } else {
    KALDI_ASSERT(NumRows() == B.NumCols() && NumCols() == B.NumRows());
    int32 row_offset = 0, col_offset = 0;
    for (int32 b = 0; b < B.NumBlocks(); b++) {
      const CuMatrixBase<Real> &block = B.Block(b);
      int32 num_rows = block.NumCols(), num_cols = block.NumRows();
      CuSubMatrix<Real> this_block(*this, row_offset, num_rows,
                                   col_offset, num_cols);
      this_block.CopyFromMat(block, kTrans);
      row_offset += num_rows;
      col_offset += num_cols;
    }
    KALDI_ASSERT(row_offset == NumRows() && col_offset == NumCols());
  }
}


template <typename Real>
 CuMatrix<Real>::CuMatrix(const CuBlockMatrix<Real> &B,
                          MatrixTransposeType trans): CuMatrixBase<Real>() {
  if (trans == kNoTrans) {
    Resize(B.NumRows(), B.NumCols(), kUndefined);
    this->CopyFromBlock(B);
  } else {
    Resize(B.NumCols(), B.NumRows(), kUndefined);
    this->CopyFromBlock(B, kTrans);
  }
}

template<class Real>
template<class OtherReal>
void CuMatrixBase<Real>::CopyFromMat(const CuMatrixBase<OtherReal> &M,
                                     MatrixTransposeType trans) {
  if (sizeof(Real) == sizeof(OtherReal) &&
      static_cast<const void*>(M.data_) ==
      static_cast<const void*>(this->data_)) {
    if (M.data_ == NULL)
      return;
    // CopyFromMat called on same data.  Nothing to do (except sanity checks)
    KALDI_ASSERT(trans == kNoTrans && M.NumRows() == NumRows() &&
                 M.NumCols() == NumCols() && M.Stride() == Stride());
    return;
  }
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    if (trans == kNoTrans) {
      KALDI_ASSERT(M.NumRows() == num_rows_ && M.NumCols() == num_cols_);
    } else {
      KALDI_ASSERT(M.NumCols() == num_rows_ && M.NumRows() == num_cols_);
    }
    if (M.num_rows_ == 0) return; // Nothing to do.
    CuTimer tim;
    if (sizeof(Real) == sizeof(OtherReal) && trans == kNoTrans ) {
      MatrixIndexT dst_pitch = stride_ * sizeof(Real);
      MatrixIndexT src_pitch = M.Stride() * sizeof(Real);
      MatrixIndexT width = M.NumCols() * sizeof(Real);
      CU_SAFE_CALL(
        cudaMemcpy2DAsync(data_, dst_pitch, M.data_, src_pitch,
                          width, M.num_rows_, cudaMemcpyDeviceToDevice,
                          cudaStreamPerThread));
    } else {
      if (trans == kNoTrans) {
        dim3 dimGrid, dimBlock;
        GetBlockSizesForSimpleMatrixOperation(NumRows(), NumCols(),
                                              &dimGrid, &dimBlock);
        cuda_copy_from_mat(dimGrid, dimBlock, data_, M.data_, Dim(), M.Dim());
      } else {
        // 2D thread block with warps (blockDim.x) along the row-dim of input M.
        // Each (8x32) thread block will transpose (32x32) data
        const int32 warpSize = GPU_WARP_SIZE;
        dim3 dimBlock(warpSize, CU1DBLOCK / warpSize);
        dim3 dimGrid(n_blocks(M.NumCols(), warpSize),
            n_blocks(M.NumRows(), warpSize));
        cuda_copy_from_mat_trans(dimGrid, dimBlock, data_, M.data_, Dim(),
            M.Dim());
      }
      CU_SAFE_CALL(cudaGetLastError());
    }
    CuDevice::Instantiate().AccuProfile("CuMatrixBase::CopyFromMat(from other CuMatrixBase)", tim);
  } else
#endif
  {
#if HAVE_ACCEL == 1 && HAVE_CUDA != 1
    if (CuDevice::Instantiate().Enabled()) {
      if (trans == kNoTrans) {
        KALDI_ASSERT(M.NumRows() == NumRows() && M.NumCols() == NumCols());
      } else {
        KALDI_ASSERT(M.NumCols() == NumRows() && M.NumRows() == NumCols());
      }
      if (NumRows() == 0 || NumCols() == 0) return;

#if defined(HAVE_TRITON_MAT_COPY_EXT)
      if (trans == kTrans && std::is_same<Real, float>::value &&
          !std::is_same<OtherReal, float>::value) {
        // Ascend mat_copy_ext is fp32. Convert the source representation once
        // into an fp32 resident matrix, then perform the transpose on-device.
        M.EnsureHost();
        const OtherReal *source_host = M.Data();
        Matrix<float> converted_host(M.NumRows(), M.NumCols(), kUndefined);
        for (MatrixIndexT r = 0; r < M.NumRows(); ++r)
          for (MatrixIndexT c = 0; c < M.NumCols(); ++c)
            converted_host(r, c) = static_cast<float>(
                source_host[static_cast<size_t>(r) * M.Stride() + c]);
        CuMatrix<float> converted(converted_host);
        if (TritonCopyFromMatTransResident<float>(
                reinterpret_cast<CuMatrixBase<float> *>(this), converted))
          return;
      }
#endif

      // Same-width resident copies stay on the accelerator.  The float32
      // transpose/copy variants use one Triton launch instead of a row loop.
      if (sizeof(Real) == sizeof(OtherReal) &&
          storage_ && M.storage_) {
        M.EnsureDevice();
        EnsureDevice();
#if defined(HAVE_TRITON_MAT_COPY_EXT)
        if constexpr (std::is_same<Real, float>::value &&
                      std::is_same<OtherReal, float>::value) {
          std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
          if (trans == kNoTrans) {
            kaldi::LogTritonOpEvidence("mat_copy_ext",
                                       "triton_copy_from_mat_f32");
            triton_copy_from_mat_f32(
                DeviceData(), M.DeviceData(), NumRows(), NumCols(), Stride(),
                M.Stride(), TritonPerThreadStream());
          } else {
            kaldi::LogTritonOpEvidence("mat_copy_ext",
                                       "triton_copy_from_mat_trans_f32");
            triton_copy_from_mat_trans_f32(
                DeviceData(), M.DeviceData(), M.NumRows(), M.NumCols(),
                Stride(), M.Stride(), TritonPerThreadStream());
          }
          MarkDeviceDirty();
          return;
        }
#endif
        if (trans == kNoTrans) {
          for (MatrixIndexT r = 0; r < NumRows(); ++r) {
            accel::AccelCheck(accel::AccelMemcpyAsync(
                DeviceData() + static_cast<size_t>(r) * Stride(),
                M.DeviceData() + static_cast<size_t>(r) * M.Stride(),
                static_cast<size_t>(NumCols()) * sizeof(Real),
                accel::kAccelMemcpyDeviceToDevice,
                accel::AccelPerThreadDefaultStream()),
                "AccelMemcpyAsync resident D2D");
          }
#if HAVE_ACCEL_RUNTIME_ACL == 1 || HAVE_ACCEL_ACL == 1
          // Ascend's Python C-ABI kernels run on a torch_npu stream, not the
          // ACL default stream used for these copies. Complete the row batch
          // before exposing the destination to that stream.
          accel::AccelCheck(accel::AccelStreamSynchronize(
              accel::AccelPerThreadDefaultStream()),
              "ACL resident matrix D2D");
#endif
          MarkDeviceDirty();
          return;
        }
      }

      // Mixed precision and non-float transpose conversions use host staging
      // only for scalar conversion/indexing; the destination remains resident
      // on the accelerator and is not routed through MatrixBase::CopyFromMat.
      M.EnsureHost();
      const OtherReal *host_src = M.Data();
      // Kernels enqueued earlier on the per-thread stream may still be writing
      // this buffer; complete them before overwriting the device copy.  A
      // non-authoritative device copy has no in-flight work to wait for.
      const bool boundary_work_in_flight = ResidentBoundaryWorkInFlight();
      EnsureDevice();
      if (boundary_work_in_flight)
        accel::AccelCheck(accel::AccelSyncResidentBoundary(),
                          "AccelSyncResidentBoundary converted matrix H2D");
      std::vector<Real> converted(static_cast<size_t>(NumCols()));
      for (MatrixIndexT r = 0; r < NumRows(); ++r) {
        for (MatrixIndexT c = 0; c < NumCols(); ++c) {
          const MatrixIndexT sr = (trans == kTrans ? c : r);
          const MatrixIndexT sc = (trans == kTrans ? r : c);
          converted[static_cast<size_t>(c)] = static_cast<Real>(
              host_src[static_cast<size_t>(sr) * M.Stride() + sc]);
        }
        accel::AccelCheck(accel::AccelMemcpy(
            DeviceData() + static_cast<size_t>(r) * Stride(),
            converted.data(), static_cast<size_t>(NumCols()) * sizeof(Real),
            accel::kAccelMemcpyHostToDevice),
            "AccelMemcpy converted matrix H2D");
      }
      MarkDeviceDirty();
      return;
    }
#endif
    Mat().CopyFromMat(M.Mat(), trans);
  }
}

// Instantiate the template above.
template
void CuMatrixBase<float>::CopyFromMat<float>(const CuMatrixBase<float> &M,
                                             MatrixTransposeType trans);
template
void CuMatrixBase<float>::CopyFromMat<double>(const CuMatrixBase<double> &M,
                                              MatrixTransposeType trans);
template
void CuMatrixBase<double>::CopyFromMat<float>(const CuMatrixBase<float> &M,
                                              MatrixTransposeType trans);
template
void CuMatrixBase<double>::CopyFromMat<double>(const CuMatrixBase<double> &M,
                                               MatrixTransposeType trans);


template<typename Real>
template<typename OtherReal>
void CuMatrixBase<Real>::CopyFromTp(const CuTpMatrix<OtherReal> &M,
                                    MatrixTransposeType trans) {
  KALDI_ASSERT(num_rows_ == M.NumRows() && num_cols_ == num_rows_);
  if (num_rows_ == 0)
    return;
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;
    dim3 dimBlock(CU2DBLOCK, CU2DBLOCK);
    dim3 dimGrid(n_blocks(num_rows_, CU2DBLOCK),
                 n_blocks(num_rows_, CU2DBLOCK));
    if (trans == kNoTrans) {
      cuda_copy_from_tp(dimGrid, dimBlock, data_, M.Data(), Dim());
    } else {
      cuda_copy_from_tp_trans(dimGrid, dimBlock, data_, M.Data(), Dim());
    }
    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    Mat().CopyFromTp(M.Mat(), trans);
  }
}
// instantiate the template above.
template void CuMatrixBase<float>::CopyFromTp(const CuTpMatrix<float> &M,
                                              MatrixTransposeType trans);
template void CuMatrixBase<float>::CopyFromTp(const CuTpMatrix<double> &M,
                                              MatrixTransposeType trans);
template void CuMatrixBase<double>::CopyFromTp(const CuTpMatrix<float> &M,
                                              MatrixTransposeType trans);
template void CuMatrixBase<double>::CopyFromTp(const CuTpMatrix<double> &M,
                                              MatrixTransposeType trans);

template<typename Real>
void CuMatrixBase<Real>::CopyFromMat(const MatrixBase<Real> &src,
                                     MatrixTransposeType trans) {
#if HAVE_ACCEL == 1 && HAVE_CUDA != 1
  // Keep host-input copies on the accelerator.  Falling through to
  // Mat().CopyFromMat() made the non-CUDA backend repeatedly execute the
  // host MatrixBase copy path before the resident buffer was refreshed.
  if (trans == kNoTrans && CuDevice::Instantiate().Enabled() &&
      !(storage_ && num_rows_ > 0 &&
        std::getenv("KALDI_TRITON_DISABLE_RESIDENT_BOUNDARY") == nullptr &&
        src.NumRows() == num_rows_ && src.NumCols() == num_cols_ &&
        src.Stride() == stride_ &&
        static_cast<const void *>(data_) == storage_->host &&
        storage_->bytes ==
            static_cast<size_t>(num_rows_) * stride_ * sizeof(Real))) {
    KALDI_ASSERT(src.NumRows() == num_rows_ && src.NumCols() == num_cols_);
    if (num_rows_ == 0 || num_cols_ == 0) return;
    // Kernels enqueued earlier on the per-thread stream may still be writing
    // this buffer; the stream-ordered 2D copy below is ordered after them.
    // The per-row fallback uses plain (non-stream) AccelMemcpy calls and
    // keeps the explicit sync.
    const bool boundary_work_in_flight = ResidentBoundaryWorkInFlight();
    // Hoisted out of the loop: each DeviceData() re-enters EnsureDevice().
    Real *base = DeviceData();
    const size_t row_bytes = static_cast<size_t>(num_cols_) * sizeof(Real);
    bool copied = accel::AccelMemcpy2DAsync(
        base, stride_ * sizeof(Real), src.Data(), src.Stride() * sizeof(Real),
        row_bytes, num_rows_, accel::kAccelMemcpyHostToDevice,
        accel::AccelPerThreadDefaultStream());
    if (copied) {
      // The source is pageable host memory the caller may free when we
      // return; complete the transfer now, as the CUDA path does.
      accel::AccelCheck(
          accel::AccelStreamSynchronize(accel::AccelPerThreadDefaultStream()),
          "AccelStreamSynchronize matrix H2D");
    } else {
      // ACL/CNRT fallback: plain per-row copies need the boundary sync.
      if (boundary_work_in_flight)
        accel::AccelCheck(accel::AccelSyncResidentBoundary(),
                          "AccelSyncResidentBoundary matrix H2D");
      for (MatrixIndexT r = 0; r < num_rows_; ++r) {
        accel::AccelCheck(
            accel::AccelMemcpy(base + static_cast<size_t>(r) * stride_,
                               src.Data() + static_cast<size_t>(r) * src.Stride(),
                               row_bytes, accel::kAccelMemcpyHostToDevice),
            "AccelMemcpy matrix H2D");
      }
    }
    MarkDeviceDirty();
    return;
  }
#if defined(HAVE_TRITON_MAT_COPY_EXT)
  if (trans == kTrans && std::is_same<Real, float>::value &&
      CuDevice::Instantiate().Enabled()) {
    // Upload the host matrix without transposing, then perform the transpose
    // over resident device storage through the Ascend mat_copy_ext ABI.
    CuMatrix<float> source(src.NumRows(), src.NumCols(), kUndefined);
    source.CopyFromMat(src, kNoTrans);
    KALDI_ASSERT(num_rows_ == src.NumCols() && num_cols_ == src.NumRows());
    if (TritonCopyFromMatTransResident<float>(
            reinterpret_cast<CuMatrixBase<float> *>(this), source))
      return;
  }
#endif
#endif
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    if (trans == kNoTrans) {
      KALDI_ASSERT(src.NumRows() == num_rows_ && src.NumCols() == num_cols_);
      CuTimer tim;

      MatrixIndexT dst_pitch = stride_*sizeof(Real);
      MatrixIndexT src_pitch = src.Stride()*sizeof(Real);
      MatrixIndexT width = src.NumCols()*sizeof(Real);
      CU_SAFE_CALL(cudaMemcpy2DAsync(data_, dst_pitch, src.Data(), src_pitch,
                                width, src.NumRows(), cudaMemcpyHostToDevice,
                                cudaStreamPerThread));
      CU_SAFE_CALL(cudaStreamSynchronize(cudaStreamPerThread));

      CuDevice::Instantiate().AccuProfile("CuMatrixBase::CopyFromMat(from CPU)", tim);
    } else {
      CuMatrix<Real> trans_mat(src); // Do the transpose on the GPU board.
      this->CopyFromMat(trans_mat, kTrans);
    }
  } else
#endif
  {
#if HAVE_ACCEL == 1 && HAVE_CUDA != 1
    // Resident fast path for contiguous same-layout uploads: write the
    // resident device copy directly from the host source and mark it
    // authoritative.  The plain host path copies the source into our host
    // view (a CPU->CPU matrix copy plus per-row vector copies) and then
    // uploads the whole buffer at the next EnsureDevice; those host copies
    // dominated the input-path CPU-op counts in the 2026-11-20 MUSA
    // operator audit.
    if (CuDevice::Instantiate().Enabled() && storage_ &&
        trans == kNoTrans && num_rows_ > 0 &&
        std::getenv("KALDI_TRITON_DISABLE_RESIDENT_BOUNDARY") == nullptr &&
        src.NumRows() == num_rows_ && src.NumCols() == num_cols_ &&
        src.Stride() == stride_ &&
        static_cast<const void *>(data_) == storage_->host &&
        storage_->bytes ==
            static_cast<size_t>(num_rows_) * stride_ * sizeof(Real)) {
      storage_->EnsureDeviceAllocation();
      accel::AccelCheck(
          accel::AccelMemcpyAsync(
              storage_->device, src.Data(), storage_->bytes,
              accel::kAccelMemcpyHostToDevice,
              accel::AccelPerThreadDefaultStream()),
          "AccelMemcpyAsync resident H2D CopyFromMat");
      // The source is pageable host memory the caller may free when we
      // return; complete the transfer now, as the CUDA path does.
      accel::AccelCheck(
          accel::AccelStreamSynchronize(
              accel::AccelPerThreadDefaultStream()),
          "AccelStreamSynchronize resident H2D CopyFromMat");
      storage_->MarkDeviceDirty();
      return;
    }
#endif
    Mat().CopyFromMat(src, trans);
  }
}

template<typename Real>
template<typename OtherReal>
void CuMatrixBase<Real>::CopyFromMat(const MatrixBase<OtherReal> &src,
                                     MatrixTransposeType trans) {
#if HAVE_ACCEL == 1 && HAVE_CUDA != 1 && defined(HAVE_TRITON_MAT_COPY_EXT)
  if (trans == kTrans && std::is_same<Real, float>::value &&
      !std::is_same<OtherReal, float>::value &&
      CuDevice::Instantiate().Enabled()) {
    Matrix<float> converted_host(src.NumRows(), src.NumCols(), kUndefined);
    for (MatrixIndexT r = 0; r < src.NumRows(); ++r)
      for (MatrixIndexT c = 0; c < src.NumCols(); ++c)
        converted_host(r, c) = static_cast<float>(src(r, c));
    CuMatrix<float> source(converted_host);
    KALDI_ASSERT(num_rows_ == src.NumCols() && num_cols_ == src.NumRows());
    if (TritonCopyFromMatTransResident<float>(
            reinterpret_cast<CuMatrixBase<float> *>(this), source))
      return;
  }
#endif
  CuMatrix<OtherReal> temp(src);
  this->CopyFromMat(temp, trans);
}

// instantiate the template above.
template
void CuMatrixBase<float>::CopyFromMat(const MatrixBase<double> &src,
                                      MatrixTransposeType trans);
template
void CuMatrixBase<double>::CopyFromMat(const MatrixBase<float> &src,
                                       MatrixTransposeType trans);


template<typename Real>
void CuMatrixBase<Real>::CopyFromSp(const CuSpMatrix<Real> &M) {
  KALDI_ASSERT(num_rows_ == M.NumRows() && num_cols_ == num_rows_);
  if (num_rows_ == 0)
    return;
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;
    dim3 dimBlock(CU2DBLOCK, CU2DBLOCK);
    dim3 dimGrid(n_blocks(NumRows(), CU2DBLOCK),
                 n_blocks(NumRows(), CU2DBLOCK));
    cuda_copy_from_sp(dimGrid, dimBlock, M.Data(), data_, Dim());
    CuDevice::Instantiate().AccuProfile("CuMatrix::CopyFromSp", tim);
  } else
#endif
  {
    Mat().CopyFromSp(M.Mat());
  }
}

template<typename Real>
CuMatrix<Real>::CuMatrix(const CuMatrix<Real> &other, MatrixTransposeType trans) {
  if (trans == kNoTrans)
    this->Resize(other.NumRows(), other.NumCols(), kUndefined);
  else
    this->Resize(other.NumCols(), other.NumRows(), kUndefined);
  this->CopyFromMat(other, trans);
}

template<typename Real>
CuMatrix<Real>::CuMatrix(const CuMatrixBase<Real> &other, MatrixTransposeType trans) {
  if (trans == kNoTrans)
    this->Resize(other.NumRows(), other.NumCols(), kUndefined);
  else
    this->Resize(other.NumCols(), other.NumRows(), kUndefined);
  this->CopyFromMat(other, trans);
}


template<typename Real>
template<typename OtherReal>
CuMatrix<Real>::CuMatrix(const MatrixBase<OtherReal> &other, MatrixTransposeType trans) {
  if (trans == kNoTrans)
    this->Resize(other.NumRows(), other.NumCols(), kUndefined);
  else
    this->Resize(other.NumCols(), other.NumRows(), kUndefined);
  this->CopyFromMat(other, trans);
}
// Instantiate the template above.
template
CuMatrix<float>::CuMatrix(const MatrixBase<float> &other, MatrixTransposeType trans);
template
CuMatrix<double>::CuMatrix(const MatrixBase<float> &other, MatrixTransposeType trans);
template
CuMatrix<float>::CuMatrix(const MatrixBase<double> &other, MatrixTransposeType trans);
template
CuMatrix<double>::CuMatrix(const MatrixBase<double> &other, MatrixTransposeType trans);


template <typename Real>
void CuMatrixBase<Real>:: CopyRangeFromMatClamped(const CuMatrixBase<Real> & src,
      int32_t start_range, int32_t end_range,
      int32_t clamp_low, int32_t clamp_high) {

  KALDI_ASSERT(NumCols() == this->NumCols());
  KALDI_ASSERT(NumRows() == end_range-start_range);

#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    cuda_mat_copy_range_clamped(start_range, end_range, NumCols(),
      src.Data(), src.Stride(), clamp_low, clamp_high,
      Data(), Stride());
  } else
#endif
  {
#if HAVE_ACCEL == 1 && HAVE_CUDA != 1 && defined(HAVE_TRITON_MAT_COPY_EXT)
    // Single-launch clamped row gather.  The host loop below copies one row
    // at a time through per-row device copies; the batched decoder calls this
    // for every input chunk, so the per-row overhead dominates on MTT.
    if constexpr (std::is_same<Real, float>::value) {
      if (CuDevice::Instantiate().Enabled() && storage_ && src.storage_) {
        src.EnsureDevice();
        EnsureDevice();
        {
          std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
          kaldi::LogTritonOpEvidence("mat_copy_ext",
                                     "triton_mat_copy_range_clamped_f32");
          triton_mat_copy_range_clamped_f32(
              DeviceData(), src.DeviceData(),
              start_range, end_range, NumCols(), Stride(), src.Stride(),
              clamp_low, clamp_high, TritonPerThreadStream());
        }
        MarkDeviceDirty();
        return;
      }
    }
#endif
    for (int32 t = start_range; t < end_range; t++) {
      int32 t_clamped = t;
      if (t_clamped < clamp_low) t_clamped = clamp_low;
      if (t_clamped >= clamp_high) t_clamped = clamp_high;
      CuSubVector<Real> dest_row=this->Row(t - start_range);
      const CuSubVector<Real> src_row=src.Row(t_clamped);
      dest_row.CopyFromVec(src_row);
    }
  }
}

template<typename Real>
template<typename OtherReal>
void CuMatrixBase<Real>::CopyToMat(MatrixBase<OtherReal> *dst,
                                   MatrixTransposeType trans) const {
#if HAVE_ACCEL == 1 && HAVE_CUDA != 1
  if (trans == kNoTrans && sizeof(OtherReal) == sizeof(Real) &&
      CuDevice::Instantiate().Enabled()) {
    KALDI_ASSERT(dst->NumRows() == NumRows() && dst->NumCols() == NumCols());
    if (num_rows_ == 0 || num_cols_ == 0) return;
    // Plain AccelMemcpy does not wait for kernels enqueued on the per-thread
    // stream (e.g. a GEMM writing this matrix); the stream-ordered 2D copy
    // below is ordered after them.  The per-row fallback uses plain copies
    // and keeps the explicit sync.
    const bool boundary_work_in_flight = ResidentBoundaryWorkInFlight();
    // Hoisted out of the loop: each DeviceData() re-enters EnsureDevice().
    const Real *base = DeviceData();
    const size_t row_bytes = static_cast<size_t>(num_cols_) * sizeof(Real);
    bool copied = accel::AccelMemcpy2DAsync(
        dst->Data(), dst->Stride() * sizeof(Real), base,
        stride_ * sizeof(Real), row_bytes, num_rows_,
        accel::kAccelMemcpyDeviceToHost, accel::AccelPerThreadDefaultStream());
    if (copied) {
      // The destination is pageable host memory the caller reads when we
      // return; complete the transfer now, as the CUDA path does.
      accel::AccelCheck(
          accel::AccelStreamSynchronize(accel::AccelPerThreadDefaultStream()),
          "AccelStreamSynchronize matrix D2H");
    } else {
      // ACL/CNRT fallback: plain per-row copies need the boundary sync.
      if (boundary_work_in_flight)
        accel::AccelCheck(accel::AccelSyncResidentBoundary(),
                          "AccelSyncResidentBoundary matrix D2H");
      for (MatrixIndexT r = 0; r < num_rows_; ++r) {
        accel::AccelCheck(
            accel::AccelMemcpy(
                dst->Data() + static_cast<size_t>(r) * dst->Stride(),
                base + static_cast<size_t>(r) * stride_,
                row_bytes, accel::kAccelMemcpyDeviceToHost),
            "AccelMemcpy matrix D2H");
      }
    }
    return;
  }
#if defined(HAVE_TRITON_MAT_COPY_EXT)
  if (trans == kTrans && std::is_same<Real, float>::value &&
      std::is_same<OtherReal, float>::value &&
      CuDevice::Instantiate().Enabled()) {
    CuMatrix<float> transposed(NumCols(), NumRows(), kUndefined);
    if (TritonCopyFromMatTransResident<float>(
            &transposed,
            reinterpret_cast<const CuMatrixBase<float> &>(*this))) {
      transposed.CopyToMat(dst, kNoTrans);
      return;
    }
  }
  if (trans == kTrans && std::is_same<Real, float>::value &&
      !std::is_same<OtherReal, float>::value &&
      CuDevice::Instantiate().Enabled()) {
    CuMatrix<float> transposed(NumCols(), NumRows(), kUndefined);
    if (TritonCopyFromMatTransResident<float>(
            &transposed,
            reinterpret_cast<const CuMatrixBase<float> &>(*this))) {
      transposed.CopyToMat(dst, kNoTrans);
      return;
    }
  }
#endif
  if (CuDevice::Instantiate().Enabled()) {
    KALDI_ASSERT(dst->NumRows() == (trans == kTrans ? NumCols() : NumRows()) &&
                 dst->NumCols() == (trans == kTrans ? NumRows() : NumCols()));
    if (num_rows_ == 0 || num_cols_ == 0) return;
    // Same ordering requirement as the same-width branch above.
    const bool boundary_work_in_flight = ResidentBoundaryWorkInFlight();
    EnsureDevice();
    if (boundary_work_in_flight)
      accel::AccelCheck(accel::AccelSyncResidentBoundary(),
                        "AccelSyncResidentBoundary converted matrix D2H");
    OtherReal *host_dst = dst->Data();
    std::vector<Real> converted(static_cast<size_t>(NumCols()));
    // Hoisted out of the loop: each DeviceData() re-enters EnsureDevice().
    const Real *base = DeviceData();
    for (MatrixIndexT r = 0; r < NumRows(); ++r) {
      accel::AccelCheck(accel::AccelMemcpy(
          converted.data(), base + static_cast<size_t>(r) * Stride(),
          static_cast<size_t>(NumCols()) * sizeof(Real),
          accel::kAccelMemcpyDeviceToHost),
          "AccelMemcpy converted matrix D2H");
      for (MatrixIndexT c = 0; c < NumCols(); ++c) {
        const MatrixIndexT dr = (trans == kTrans ? c : r);
        const MatrixIndexT dc = (trans == kTrans ? r : c);
        host_dst[static_cast<size_t>(dr) * dst->Stride() + dc] =
            static_cast<OtherReal>(converted[static_cast<size_t>(c)]);
      }
    }
    return;
  }
#endif
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    if (trans == kTrans || sizeof(OtherReal) != sizeof(Real)) {
      CuMatrix<OtherReal> this_trans(*this, trans);
      this_trans.CopyToMat(dst, kNoTrans);
    } else {
      KALDI_ASSERT(dst->NumRows() == NumRows() && dst->NumCols() == NumCols());
      if (num_rows_ == 0) return;
      CuTimer tim;

      MatrixIndexT src_pitch = stride_*sizeof(Real);
      MatrixIndexT dst_pitch = dst->Stride()*sizeof(Real);
      MatrixIndexT width = NumCols()*sizeof(Real);
      CU_SAFE_CALL(cudaMemcpy2DAsync(dst->Data(), dst_pitch, this->data_,
                                     src_pitch, width, this->num_rows_,
                                     cudaMemcpyDeviceToHost, cudaStreamPerThread));
      CU_SAFE_CALL(cudaStreamSynchronize(cudaStreamPerThread));
      CuDevice::Instantiate().AccuProfile("CuMatrix::CopyToMatD2H", tim);
    }
  } else
  #endif
  {
#if HAVE_ACCEL == 1 && HAVE_CUDA != 1
    // Resident fast path: when the device copy is authoritative and the
    // destination has the same contiguous layout, download straight into
    // the caller's host matrix.  The host path pulls the device copy into
    // our host view first and then does a CPU matrix copy; that copy (plus
    // its per-row vector sub-copies) dominated the output-path CPU-op
    // counts in the 2026-11-20 MUSA operator audit.  The storage state is
    // unchanged afterwards: the device copy is still the authoritative one.
    if (CuDevice::Instantiate().Enabled() && storage_ &&
        std::getenv("KALDI_TRITON_DISABLE_RESIDENT_BOUNDARY") == nullptr &&
        sizeof(OtherReal) == sizeof(Real) && trans == kNoTrans &&
        num_rows_ > 0 &&
        dst->NumRows() == num_rows_ && dst->NumCols() == num_cols_ &&
        dst->Stride() == stride_ &&
        static_cast<const void *>(data_) == storage_->host &&
        storage_->bytes ==
            static_cast<size_t>(num_rows_) * stride_ * sizeof(Real) &&
        storage_->device_valid && !storage_->host_valid) {
      storage_->SelectDeviceFromEnv();
      // A plain sync memcpy does not wait for kernels still queued on the
      // per-thread stream (see AccelResidentStorage::EnsureHost).
      accel::AccelCheck(
          accel::AccelStreamSynchronize(
              accel::AccelPerThreadDefaultStream()),
          "AccelStreamSynchronize resident D2H CopyToMat");
      accel::AccelCheck(
          accel::AccelMemcpy(dst->Data(), storage_->device, storage_->bytes,
                             accel::kAccelMemcpyDeviceToHost),
          "AccelMemcpy resident D2H CopyToMat");
      return;
    }
#endif
    dst->CopyFromMat(Mat(), trans);
  }
}

// instantiate the template above.
template
void CuMatrixBase<float>::CopyToMat(MatrixBase<float> *dst,
                                    MatrixTransposeType trans) const;
template
void CuMatrixBase<double>::CopyToMat(MatrixBase<float> *dst,
                                     MatrixTransposeType trans) const;
template
void CuMatrixBase<float>::CopyToMat(MatrixBase<double> *dst,
                                    MatrixTransposeType trans) const;
template
void CuMatrixBase<double>::CopyToMat(MatrixBase<double> *dst,
                                     MatrixTransposeType trans) const;





template<typename Real>
void CuMatrix<Real>::Read(std::istream &is, bool binary) {
  Matrix<Real> temp;
  temp.Read(is, binary);
  Destroy();
  Swap(&temp);
}

template<typename Real>
void CuMatrixBase<Real>::Write(std::ostream &os, bool binary) const {
  Matrix<Real> temp(this->num_rows_, this->num_cols_, kUndefined);
  this->CopyToMat(&temp);
  temp.Write(os, binary);
}

template<typename Real>
void CuMatrixBase<Real>::SetZero() {
#if HAVE_ACCEL == 1 && HAVE_CUDA != 1
  if (CuDevice::Instantiate().Enabled()) {
    if (num_rows_ == 0 || num_cols_ == 0) return;
    // Kernels enqueued earlier on the per-thread stream may still be writing
    // this buffer; the stream-ordered memset below is ordered after them, so
    // no separate boundary synchronization is needed on that path.  The
    // per-row fallback uses plain (non-stream) AccelMemset calls and keeps
    // the explicit sync.
    const bool boundary_work_in_flight = ResidentBoundaryWorkInFlight();
    // A full owner about to be cleared never needs its (stale or
    // uninitialized) host copy uploaded first: skip EnsureDevice()'s H2D
    // copy.  The measured MUSA runs showed this upload firing on every
    // Resize(kSetZero) fresh buffer.
    Real *base = NULL;
    if (EnsureDeviceForFullOverwrite()) {
      base = DeviceDataUnchecked();
    } else {
      // Resolve the pointer once because each DeviceData() call re-enters
      // EnsureDevice(), even when all rows share the same allocation.
      base = DeviceData();
    }
    const size_t row_bytes = static_cast<size_t>(num_cols_) * sizeof(Real);
    const size_t region =
        static_cast<size_t>(num_rows_) * stride_ * sizeof(Real);
    // A flat clear covering rows*stride is safe when the region we touch
    // holds only this object's own elements: an unpadded matrix/view
    // (stride_ == num_cols_), or a full owner whose trailing row padding is
    // unused.  Any other region must be bounded by the allocation, which the
    // in_allocation check enforces for views.
    const char *hbase =
        storage_ ? static_cast<const char *>(storage_->host) : NULL;
    const char *hcur = reinterpret_cast<const char *>(data_);
    const bool in_allocation =
        hbase != NULL && hcur >= hbase &&
        hcur + region <= hbase + storage_->bytes;
    const bool flat_safe =
        in_allocation &&
        (stride_ == num_cols_ ||
         (hcur == hbase && storage_->bytes == region));
    bool cleared = false;
    if (flat_safe) {
      accel::AccelCheck(
          accel::AccelMemsetAsync(base, 0, region,
                                  accel::AccelPerThreadDefaultStream()),
          "AccelMemsetAsync matrix SetZero");
      cleared = true;
    } else {
      cleared = accel::AccelMemset2DAsync(base, stride_ * sizeof(Real), 0,
                                          row_bytes, num_rows_,
                                          accel::AccelPerThreadDefaultStream());
    }
    if (!cleared) {
      // ACL/CNRT fallback: plain per-row memsets need the boundary sync.
      if (boundary_work_in_flight)
        accel::AccelCheck(accel::AccelSyncResidentBoundary(),
                          "AccelSyncResidentBoundary matrix SetZero");
      for (MatrixIndexT r = 0; r < num_rows_; ++r) {
        accel::AccelCheck(
            accel::AccelMemset(base + static_cast<size_t>(r) * stride_,
                               0, row_bytes),
            "AccelMemset matrix SetZero");
      }
    }
    MarkDeviceDirty();
    return;
  }
#endif
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;
    CU_SAFE_CALL(cudaMemset2DAsync(data_, stride_ * sizeof(Real), 0,
                              num_cols_ * sizeof(Real), num_rows_ ,
                              cudaStreamPerThread));
    CuDevice::Instantiate().AccuProfile("CuMatrix::SetZero", tim);
  } else
#endif
  {
#if HAVE_ACCEL == 1 && HAVE_CUDA != 1
    // Resident fast path: when this object covers its whole resident
    // allocation contiguously, clear the device copy in place instead of
    // syncing the device copy down, clearing host memory and uploading it
    // again at the next EnsureDevice.  The host path is exactly the
    // MatrixBase::SetZero CPU work the non-CUDA operator audits counted
    // among the hottest host numeric calls (see the 2026-11-20 MUSA
    // operator-count report).
    if (CuDevice::Instantiate().Enabled() && storage_ && num_rows_ > 0 &&
        std::getenv("KALDI_TRITON_DISABLE_RESIDENT_BOUNDARY") == nullptr) {
      // Clear the device copy in place when the device region we would
      // touch covers *only* this object's own elements:
      //  - full owner (data_ == storage_->host and the region equals the
      //    whole allocation): the trailing padding of each row belongs to
      //    this matrix and is unused;
      //  - a view with stride_ == num_cols_: the rows*stride region holds
      //    exactly the view's elements.
      // Any other view (e.g. a ColRange with the parent's padded stride)
      // would zero live sibling columns, so it takes the host path below.
      // The host path is exactly the MatrixBase::SetZero CPU work the
      // non-CUDA operator audits counted among the hottest host numeric
      // calls (see the 2026-11-20 MUSA operator-count report).
      const char *base = static_cast<const char *>(storage_->host);
      const char *cur = reinterpret_cast<const char *>(data_);
      const size_t region =
          static_cast<size_t>(num_rows_) * stride_ * sizeof(Real);
      const bool full_owner =
          (static_cast<const void *>(data_) == storage_->host &&
           storage_->bytes == region);
      // A slice write may only go to the device when the device copy is
      // already authoritative: EnsureDeviceAllocation() does not upload, so
      // writing a slice into a never-uploaded buffer would leave garbage in
      // the rest of the allocation while MarkDeviceDirty claims the device
      // copy is current.  Full owners overwrite the whole allocation and are
      // exempt.
      if (base != NULL && cur >= base && cur + region <= base + storage_->bytes &&
          (full_owner || (stride_ == num_cols_ && storage_->device_valid))) {
        storage_->EnsureDeviceAllocation();
        // musaMemset is per-thread-default-stream ordered (asynchronous with
        // respect to the host), so pending kernels on the same stream see the
        // clear after their own writes.
        accel::AccelCheck(
            accel::AccelMemset(DeviceDataUnchecked(), 0, region),
            "AccelMemset resident SetZero");
        storage_->MarkDeviceDirty();
        return;
      }
    }
#endif
    Mat().SetZero();
  }
}




/*
 * Methods wrapping the ANSI-C CUDA kernels
 */
template<typename Real>
void CuMatrixBase<Real>::Set(Real value) {
  #if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    if (num_rows_ == 0) return;
    CuTimer tim;

    dim3 dimGrid, dimBlock;
    GetBlockSizesForSimpleMatrixOperation(NumRows(), NumCols(),
                                          &dimGrid, &dimBlock);

    cuda_set_const(dimGrid, dimBlock, data_, value, Dim());
    CU_SAFE_CALL(cudaGetLastError());

    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
  #endif
  {
    Mat().Set(value);
  }
}

// set zero the elements above the diagonal.
template<typename Real>
void CuMatrixBase<Real>::SetZeroAboveDiag() {
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    if (num_rows_ == 0) return;
    CuTimer tim;

    dim3 dimGrid, dimBlock;
    GetBlockSizesForSimpleMatrixOperation(NumRows(), NumCols(),
                                          &dimGrid, &dimBlock);

    cuda_set_zero_above_diag(dimGrid, dimBlock, data_, Dim());
    CU_SAFE_CALL(cudaGetLastError());

    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    MatrixBase<Real> &mat = Mat();
    int32 num_rows = mat.NumRows(), num_cols = mat.NumCols();
    for (int32 r = 0; r + 1 < num_rows; r++) {
      SubVector<Real> vec(mat, r),
          vec_part(vec, r + 1, num_cols - (r + 1));
      vec_part.SetZero();
    }
  }
}

template<typename Real>
void CuMatrixBase<Real>::Add(Real value) {
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    if (num_rows_ == 0) return;
    CuTimer tim;

    dim3 dimGrid, dimBlock;
    GetBlockSizesForSimpleMatrixOperation(NumRows(), NumCols(),
                                          &dimGrid, &dimBlock);

    cuda_add(dimGrid, dimBlock, data_, value, Dim());
    CU_SAFE_CALL(cudaGetLastError());

    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
  #endif
  {
    Mat().Add(value);
  }
}

template<typename Real>
void CuMatrixBase<Real>::AddToDiag(Real value) {
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    if (num_rows_ == 0) return;
    CuTimer tim;
    // We'll create a fake matrix with "num_diag" rows, one
    // columnn, and a stride of "this_stride".  The y-value of
    // the grid/blocks corresponds to the row, in this kernel.
    MatrixIndexT num_diag = std::min(num_rows_, num_cols_),
        this_stride = stride_ + 1;
    dim3 dimBlock(1, CU1DBLOCK);
    dim3 dimGrid(1, n_blocks(num_diag, CU1DBLOCK));
    ::MatrixDim d = { num_diag, 1, this_stride };
    cuda_add(dimGrid, dimBlock, data_, value, d);
    CU_SAFE_CALL(cudaGetLastError());

    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
  #endif
  {
    Mat().AddToDiag(value);
  }
}

template<typename Real>
bool CuMatrixBase<Real>::IsUnit(Real tol) const {
  // want to return:
  //FrobeniusNorm(*this - I) <= tol * NumRows(), i.e.:
  //sqrt (trace((*this - I)(*this-I)) <= tol * NumRows()
  //    trace((*this - I)(*this - I)) <= tol * NumRows()
  // trace(*this * *this) + trace(I) - 2 * trace(*this) <= tol * NumRows()
  // trace(*this * *this) + dim - 2*this.Trace() <= tol * NumRows()
  KALDI_ASSERT(this->NumRows() == this->NumCols());
  return (TraceMatMat(*this, *this, kTrans) + this->NumRows() - 2.0 * this->Trace() <=
          tol * this->NumRows());
}



template<typename Real>
void CuMatrixBase<Real>::Scale(Real value) {
#if HAVE_ACCEL == 1 && HAVE_CUDA != 1 && defined(HAVE_TRITON_ELEMENTWISE)
  if (std::is_same<Real, float>::value &&
      TritonScale<float>(reinterpret_cast<CuMatrixBase<float>*>(this),
                         static_cast<float>(value))) return;
#endif
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    if (num_rows_ == 0) return;
    CuTimer tim;

    dim3 dimGrid, dimBlock;
    GetBlockSizesForSimpleMatrixOperation(NumRows(), NumCols(),
                                          &dimGrid, &dimBlock);

    cuda_scale(dimGrid, dimBlock, data_, value, Dim());
    CU_SAFE_CALL(cudaGetLastError());

    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    Mat().Scale(value);
  }
}


template<typename Real>
void CuMatrixBase<Real>::MulElements(const CuMatrixBase<Real>& A) {
  #if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;

    KALDI_ASSERT(num_cols_ == A.NumCols());
    KALDI_ASSERT(num_rows_ == A.NumRows());

    dim3 dimGrid, dimBlock;
    GetBlockSizesForSimpleMatrixOperation(NumRows(), NumCols(),
                                          &dimGrid, &dimBlock);

    cuda_mul_elements(dimGrid, dimBlock, data_, A.data_, Dim(), A.Stride());
    CU_SAFE_CALL(cudaGetLastError());

    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
  #endif
  {
    Mat().MulElements(A.Mat());
  }
}

template<typename Real>
void CuMatrixBase<Real>::DivElements(const CuMatrixBase<Real>& A) {
  #if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;

    KALDI_ASSERT(num_cols_ == A.NumCols());
    KALDI_ASSERT(num_rows_ == A.NumRows());

    dim3 dimGrid, dimBlock;
    GetBlockSizesForSimpleMatrixOperation(NumRows(), NumCols(),
                                          &dimGrid, &dimBlock);

    cuda_div_elements(dimGrid, dimBlock, data_, A.data_, Dim(), A.Stride());
    CU_SAFE_CALL(cudaGetLastError());

    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
  #endif
  {
    Mat().DivElements(A.Mat());
  }
}

template<typename Real>
void CuMatrixBase<Real>::Max(const CuMatrixBase<Real>& A) {
  #if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;

    KALDI_ASSERT(num_cols_ == A.NumCols());
    KALDI_ASSERT(num_rows_ == A.NumRows());

    dim3 dimGrid, dimBlock;
    GetBlockSizesForSimpleMatrixOperation(NumRows(), NumCols(),
                                          &dimGrid, &dimBlock);

    cuda_max(dimGrid, dimBlock, data_, A.data_, Dim(), A.Stride());
    CU_SAFE_CALL(cudaGetLastError());

    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
  #endif
  {
    Mat().Max(A.Mat());
  }
}


template<typename Real>
void CuMatrixBase<Real>::Min(const CuMatrixBase<Real>& A) {
  #if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;

    KALDI_ASSERT(num_cols_ == A.NumCols());
    KALDI_ASSERT(num_rows_ == A.NumRows());

    dim3 dimGrid, dimBlock;
    GetBlockSizesForSimpleMatrixOperation(NumRows(), NumCols(),
                                          &dimGrid, &dimBlock);

    cuda_min(dimGrid, dimBlock, data_, A.data_, Dim(), A.Stride());
    CU_SAFE_CALL(cudaGetLastError());

    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
  #endif
  {
    Mat().Min(A.Mat());
  }
}


template<typename Real>
void CuMatrixBase<Real>::MulColsVec(const CuVectorBase<Real> &scale) {
#if HAVE_ACCEL == 1 && HAVE_CUDA != 1 && defined(HAVE_TRITON_VEC_ROWCOL)
  if (std::is_same<Real, float>::value &&
      TritonMulColsVec<float>(reinterpret_cast<CuMatrixBase<float>*>(this),
                              reinterpret_cast<const CuVectorBase<float>&>(scale))) return;
#endif
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;

    KALDI_ASSERT(scale.Dim() == NumCols());


    dim3 dimGrid, dimBlock;
    GetBlockSizesForSimpleMatrixOperation(NumRows(), NumCols(),
                                          &dimGrid, &dimBlock);

    cuda_mul_cols_vec(dimGrid, dimBlock, data_, scale.data_, Dim());
    CU_SAFE_CALL(cudaGetLastError());


    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    Mat().MulColsVec(scale.Vec());
  }
}



template<typename Real>
void CuMatrixBase<Real>::MulRowsVec(const CuVectorBase<Real> &scale) {
#if HAVE_ACCEL == 1 && HAVE_CUDA != 1 && defined(HAVE_TRITON_VEC_ROWCOL)
  if (std::is_same<Real, float>::value &&
      TritonMulRowsVec<float>(reinterpret_cast<CuMatrixBase<float>*>(this),
                              reinterpret_cast<const CuVectorBase<float>&>(scale))) return;
#endif
  #if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;

    KALDI_ASSERT(scale.Dim() == NumRows());

    dim3 dimGrid, dimBlock;
    GetBlockSizesForSimpleMatrixOperation(NumRows(), NumCols(),
                                          &dimGrid, &dimBlock);

    cuda_mul_rows_vec(dimGrid, dimBlock, data_, scale.data_, Dim());
    CU_SAFE_CALL(cudaGetLastError());


    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
  #endif
  {
    Mat().MulRowsVec(scale.Vec());
  }
}

template<typename Real>
void CuMatrixBase<Real>::MulRowsGroupMat(const CuMatrixBase<Real> &src) {
  KALDI_ASSERT(src.NumCols() > 0);
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;
    if (kaldi::UseTritonBackend()) {
      Matrix<Real> this_cpu(*this), src_cpu(src);
      this_cpu.MulRowsGroupMat(src_cpu);
      this->CopyFromMat(this_cpu);
      CU_SAFE_CALL(cudaStreamSynchronize(cudaStreamPerThread));
      CuDevice::Instantiate().AccuProfile(__func__, tim);
      return;
    }
    int group_size = this->NumCols() / src.NumCols();

    dim3 dimGrid, dimBlock;
    GetBlockSizesForSimpleMatrixOperation(NumRows(), NumCols(),
                                          &dimGrid, &dimBlock);

    cuda_mul_rows_group_mat(dimGrid, dimBlock, this->data_, src.data_,
                            this->Dim(), src.Stride(), group_size);
    CU_SAFE_CALL(cudaGetLastError());

    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    Mat().MulRowsGroupMat(src.Mat());
  }
}


template<typename Real>
void CuMatrixBase<Real>::DiffGroupPnorm(const CuMatrixBase<Real> &in_value,
                                        const CuMatrixBase<Real> &out_value,
                                        const CuMatrixBase<Real> &out_deriv,
                                        Real power) {
  KALDI_ASSERT(out_value.NumCols() > 0);
  KALDI_ASSERT(out_value.NumCols() == out_deriv.NumCols());
  int group_size = this->NumCols() / out_value.NumCols();
  KALDI_ASSERT(this->NumCols() == out_value.NumCols() * group_size);
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;
    const int kWarpSize = GPU_WARP_SIZE;
    dim3 dimBlock(kWarpSize, CU1DBLOCK / kWarpSize);
    dim3 dimGrid(n_blocks(NumCols(), dimBlock.x),
                 n_blocks(NumRows(), dimBlock.y));
    if (dimGrid.x * dimGrid.y > 1024) {
      dimGrid.y = std::max(1024 / dimGrid.x, unsigned(1));
    }
    cuda_diff_group_pnorm(dimGrid, dimBlock, this->data_, in_value.Data(),
                          out_value.Data(), out_deriv.Data(), Dim(),
                          in_value.Stride(), out_value.Stride(),
                          out_deriv.Stride(), group_size, power);
    CU_SAFE_CALL(cudaGetLastError());
    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    Mat().GroupPnormDeriv(in_value.Mat(), out_value.Mat(), power);
    MulRowsGroupMat(out_deriv);
  }
}

template<typename Real>
void CuMatrixBase<Real>::GroupMaxDeriv(const CuMatrixBase<Real> &src1,
                                       const CuMatrixBase<Real> &src2) {
  KALDI_ASSERT(src2.NumCols() > 0);
  int group_size = this->NumCols() / src2.NumCols();
  KALDI_ASSERT(this->NumCols() == src2.NumCols() * group_size);
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;
    dim3 dimBlock(CU2DBLOCK, CU2DBLOCK);
    dim3 dimGrid(n_blocks(NumCols(), CU2DBLOCK),
                 n_blocks(NumRows(), CU2DBLOCK));
    cuda_calc_group_max_deriv(dimGrid, dimBlock, this->data_, src1.Data(),
                              src2.Data(), Dim(), src1.Stride(), src2.Stride(),
                              group_size);
    CU_SAFE_CALL(cudaGetLastError());

    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    Mat().GroupMaxDeriv(src1.Mat(), src2.Mat());
  }
}

template<typename Real>
void CuMatrixBase<Real>::DivRowsVec(const CuVectorBase<Real> &div) {
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;

    KALDI_ASSERT(div.Dim() == NumRows());

    dim3 dimGrid, dimBlock;
    GetBlockSizesForSimpleMatrixOperation(NumRows(), NumCols(),
                                          &dimGrid, &dimBlock);
    // For large matrix we do more work per thread by limiting the
    // the grid size to reduce the block launching overhead.
    if (dimGrid.x * dimGrid.y > 1024) {
      dimGrid.x = 1024 / dimGrid.y;
      if (dimGrid.x == 0) {
        dimGrid.x = 1;
      }
    }
    cuda_div_rows_vec(dimGrid, dimBlock, data_, div.data_, Dim());
    CU_SAFE_CALL(cudaGetLastError());

    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    Vector<Real> temp(div.Vec()); // will copy.
    temp.InvertElements();
    Mat().MulRowsVec(temp);
  }
}


template<typename Real>
void CuMatrixBase<Real>::InvertElements() {
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;

    dim3 dimGrid, dimBlock;
    GetBlockSizesForSimpleMatrixOperation(NumRows(), NumCols(),
                                          &dimGrid, &dimBlock);

    cuda_invert_elements(dimGrid, dimBlock, data_, Dim());
    CU_SAFE_CALL(cudaGetLastError());

    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    Mat().InvertElements();
  }
}


template<typename Real>
void CuMatrixBase<Real>::AddMat(Real alpha, const CuMatrixBase<Real>& A,
                                MatrixTransposeType transA) {
#if HAVE_ACCEL == 1 && HAVE_CUDA != 1 && defined(HAVE_TRITON_ELEMENTWISE)
  if (std::is_same<Real, float>::value &&
      TritonAddMat<float>(reinterpret_cast<CuMatrixBase<float>*>(this),
                          reinterpret_cast<const CuMatrixBase<float>&>(A),
                          static_cast<float>(alpha), transA)) return;
#endif

#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    if (transA == kNoTrans) {
      KALDI_ASSERT(A.NumRows() == num_rows_ && A.NumCols() == num_cols_);
    } else {
      KALDI_ASSERT(A.NumCols() == num_rows_ && A.NumRows() == num_cols_);
    }
    if (num_rows_ == 0) return;
    CuTimer tim;
    // This block dimension seems to work better than the
    // one from GetBlockSizesForSimpleMatrixOperation().
    dim3 dimBlock(CU2DBLOCK, CU2DBLOCK);
    dim3 dimGrid(n_blocks(NumCols(), CU2DBLOCK),
                 n_blocks(NumRows(), CU2DBLOCK));
    cuda_add_mat(dimGrid, dimBlock, alpha, A.data_,
                 data_, Dim(), A.Stride(),
                 (transA == kTrans ? 1 : 0));
    CU_SAFE_CALL(cudaGetLastError());

    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    Mat().AddMat(alpha, A.Mat(), transA);
  }
}

template<typename Real>
void CuMatrixBase<Real>::AddSmat(Real alpha, const CuSparseMatrix<Real> &A,
                                 MatrixTransposeType trans) {
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    if (trans == kNoTrans) {
      KALDI_ASSERT(NumRows() == A.NumRows());
      KALDI_ASSERT(NumCols() == A.NumCols());
    } else {
      KALDI_ASSERT(NumRows() == A.NumCols());
      KALDI_ASSERT(NumCols() == A.NumRows());
    }

    CuTimer tim;

    // We use warpSize threads per row to access only the nonzero elements.
    // Every CU1DBLOCK/warpSize rows share one thread block.
    // 1D grid to cover all rows of A.
    const int warpSize = GPU_WARP_SIZE;
    dim3 dimBlock(warpSize, CU1DBLOCK / warpSize);
    dim3 dimGrid(n_blocks(A.NumRows(), dimBlock.y));

    if (trans == kNoTrans) {
      cuda_add_smat(dimGrid, dimBlock, Data(), Dim(), alpha, A.CsrRowPtr(),
                    A.CsrColIdx(), A.CsrVal());
    } else {
      cuda_add_smat_trans(dimGrid, dimBlock, Data(), Dim(), alpha,
      A.CsrRowPtr(), A.CsrColIdx(), A.CsrVal());
    }

    CU_SAFE_CALL(cudaGetLastError());
    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    Mat().AddSmat(alpha, A.Smat(), trans);
  }
}

template<typename Real>
void CuMatrixBase<Real>::AddSmatMat(Real alpha, const CuSparseMatrix<Real> &A,
                                    MatrixTransposeType transA,
                                    const CuMatrixBase<Real> &B, Real beta) {
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    if (transA == kNoTrans) {
      KALDI_ASSERT(NumRows() == A.NumRows());
      KALDI_ASSERT(NumCols() == B.NumCols());
      KALDI_ASSERT(A.NumCols() == B.NumRows());
    } else {
      KALDI_ASSERT(NumRows() == A.NumCols());
      KALDI_ASSERT(NumCols() == B.NumCols());
      KALDI_ASSERT(A.NumRows() == B.NumRows());
    }

    CuTimer tim;
    CuMatrix<Real> dense_a;
    if (transA == kNoTrans) {
      dense_a.Resize(A.NumRows(), A.NumCols(), kSetZero);
      A.CopyToMat(&dense_a, kNoTrans);
    } else {
      dense_a.Resize(A.NumCols(), A.NumRows(), kSetZero);
      A.CopyToMat(&dense_a, kTrans);
    }
    this->AddMatMat(alpha, dense_a, kNoTrans, B, kNoTrans, beta);

    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    Mat().AddSmatMat(alpha, A.Smat(), transA, B.Mat(), beta);
  }
}

template<typename Real>
void CuMatrixBase<Real>::AddMatSmat(Real alpha, const CuMatrixBase<Real> &A,
                                    const CuSparseMatrix<Real> &B,
                                    MatrixTransposeType transB, Real beta) {
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    if (transB == kNoTrans) {
      KALDI_ASSERT(NumRows() == A.NumRows());
      KALDI_ASSERT(NumCols() == B.NumCols());
      KALDI_ASSERT(A.NumCols() == B.NumRows());
    } else {
      KALDI_ASSERT(NumRows() == A.NumRows());
      KALDI_ASSERT(NumCols() == B.NumRows());
      KALDI_ASSERT(A.NumCols() == B.NumCols());
    }

    CuTimer tim;
    CuMatrix<Real> dense_b;
    if (transB == kNoTrans) {
      dense_b.Resize(B.NumRows(), B.NumCols(), kSetZero);
      B.CopyToMat(&dense_b, kNoTrans);
    } else {
      dense_b.Resize(B.NumCols(), B.NumRows(), kSetZero);
      B.CopyToMat(&dense_b, kTrans);
    }
    this->AddMatMat(alpha, A, kNoTrans, dense_b, kNoTrans, beta);

    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    Mat().AddMatSmat(alpha, A.Mat(), B.Smat(), transB, beta);
  }
}


template<typename Real>
void CuMatrixBase<Real>::AddMatBlocks(Real alpha, const CuMatrixBase<Real> &A,
                                      MatrixTransposeType transA) {
  if (num_rows_ == 0 || num_cols_ == 0) return;

  if (A.NumRows() >= (transA == kNoTrans ? num_rows_ : num_cols_) &&
      A.NumCols() >= (transA == kNoTrans ? num_cols_ : num_rows_)) {
    // This is the "summing", not broadcasting, version of AddMatBlocks.
    // It supports both regular and transposed operation.
    int32 num_row_blocks, num_col_blocks;
    if (transA == kNoTrans) {
      KALDI_ASSERT(A.NumRows() % num_rows_ == 0 && A.NumCols() % num_cols_ == 0);
      num_row_blocks = A.Mat().NumRows() / num_rows_;
      num_col_blocks = A.Mat().NumCols() / num_cols_;
    } else {
      KALDI_ASSERT(A.NumRows() % num_cols_ == 0 && A.NumCols() % num_rows_ == 0);
      num_row_blocks = A.Mat().NumRows() / num_cols_;
      num_col_blocks = A.Mat().NumCols() / num_rows_;
    }
#if HAVE_CUDA == 1
    if (CuDevice::Instantiate().Enabled()) {
      CuTimer tim;
      dim3 dimGrid, dimBlock;
      GetBlockSizesForSimpleMatrixOperation(NumRows(), NumCols(),
                                            &dimGrid, &dimBlock);
      cuda_add_mat_blocks(dimGrid, dimBlock, alpha, A.data_, num_row_blocks,
                          num_col_blocks, data_, Dim(), A.Stride(),
                          (transA == kTrans ? 1 : 0));
      CU_SAFE_CALL(cudaGetLastError());

      CuDevice::Instantiate().AccuProfile(__func__, tim);
    } else
#endif
    {
      int32 nr, nc;
      if (transA == kNoTrans) {
        nr = num_rows_;
        nc = num_cols_;
      } else {
        nr = num_cols_;
        nc = num_rows_;
      }
      for (int32 i = 0; i < num_row_blocks; i++) {
        for (int32 j = 0; j < num_col_blocks; j++) {
          Mat().AddMat(alpha, SubMatrix<Real>(A.Mat(), i * nr, nr, j * nc, nc),
                       transA);
        }
      }
    }
  } else {
    // This is the "broadcasting" version of AddMatBlocks, where
    // *this is larger than src.
    if (transA != kNoTrans)
      KALDI_ERR << "Transposed operation not supported currently.";
    if (!(num_rows_ % A.NumRows() == 0 && num_cols_ % A.NumCols() == 0))
      KALDI_ERR << "Invalid sizes of arguments";
#if HAVE_CUDA == 1
    if (CuDevice::Instantiate().Enabled()) {
      CuTimer tim;
      dim3 dimGrid, dimBlock;
      GetBlockSizesForSimpleMatrixOperation(NumRows(), NumCols(),
                                            &dimGrid, &dimBlock);
      cuda_add_mat_repeated(dimGrid, dimBlock, alpha,
                            A.data_, A.Dim(), data_, Dim());
      CU_SAFE_CALL(cudaGetLastError());
      CuDevice::Instantiate().AccuProfile(__func__, tim);
    } else
#endif
    {
      const MatrixBase<Real> &src_mat = A.Mat(),
          &this_mat = this->Mat();
      for (int32 row_offset = 0; row_offset < NumRows();
           row_offset += src_mat.NumRows()) {
        for (int32 col_offset = 0; col_offset < NumCols();
             col_offset += src_mat.NumCols()) {
          SubMatrix<Real> this_part(this_mat,
                                    row_offset, src_mat.NumRows(),
                                    col_offset, src_mat.NumCols());
          this_part.AddMat(alpha, src_mat);
        }
      }
    }
  }
}

/// dst = a * b / c (by element; when c = 0, dst = a)
/// dst can be an alias of a, b or c safely and get expected result.
template<typename Real>
void CuMatrixBase<Real>::SetMatMatDivMat(const CuMatrixBase<Real> &A,
                    const CuMatrixBase<Real> &B, const CuMatrixBase<Real> &C) {
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;

    KALDI_ASSERT(num_rows_ == A.num_rows_ && num_cols_ == A.num_cols_);
    KALDI_ASSERT(num_rows_ == B.num_rows_ && num_cols_ == B.num_cols_);
    KALDI_ASSERT(num_rows_ == C.num_rows_ && num_cols_ == C.num_cols_);
    if (num_rows_ == 0) return;
    dim3 dimGrid, dimBlock;
    GetBlockSizesForSimpleMatrixOperation(NumRows(), NumCols(),
                                          &dimGrid, &dimBlock);
    cuda_set_mat_mat_div_mat(dimGrid, dimBlock, A.data_, B.data_, C.data_,
                             data_, Dim(), A.Stride(), B.Stride(), C.Stride());
    CU_SAFE_CALL(cudaGetLastError());

    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    Mat().SetMatMatDivMat(A.Mat(), B.Mat(), C.Mat());
  }
}

template<typename Real>
void CuMatrixBase<Real>::AddVecToCols(Real alpha,
                                      const CuVectorBase<Real> &col,
                                      Real beta) {
  if (col.Dim() != NumRows()) {
    KALDI_ERR << "Non matching dimensions: Rows:" << NumRows() << " VectorDim:" << col.Dim();
  }

#if HAVE_ACCEL == 1 && HAVE_CUDA != 1 && defined(HAVE_TRITON_VEC_ROWCOL)
  if (std::is_same<Real, float>::value &&
      TritonAddVecToCols<float>(reinterpret_cast<CuMatrixBase<float>*>(this),
                                reinterpret_cast<const CuVectorBase<float>&>(col),
                                static_cast<float>(alpha), static_cast<float>(beta))) return;
#endif

  #if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;
    dim3 dimGrid, dimBlock;
    GetBlockSizesForSimpleMatrixOperation(NumRows(), NumCols(),
                                          &dimGrid, &dimBlock);
    cuda_add_vec_to_cols(dimGrid, dimBlock, alpha, col.data_, beta,
                         data_, Dim());
    CU_SAFE_CALL(cudaGetLastError());

    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
  #endif
  {
    if (beta != 1.0) Mat().Scale(beta);
    Mat().AddVecToCols(alpha, col.Vec());
  }
}



template<typename Real>
void CuMatrixBase<Real>::AddVecToRows(Real alpha,
                                      const CuVectorBase<Real> &row,
                                      Real beta) {
  if (row.Dim() != NumCols()) {
    KALDI_ERR << "Non matching dimensions: Cols:" << NumCols() << " VectorDim:" << row.Dim();
  }
#if HAVE_ACCEL == 1 && HAVE_CUDA != 1 && defined(HAVE_TRITON_VEC_ROWCOL)
  if (std::is_same<Real, float>::value &&
      TritonAddVecToRows<float>(reinterpret_cast<CuMatrixBase<float>*>(this),
                                reinterpret_cast<const CuVectorBase<float>&>(row),
                                static_cast<float>(alpha), static_cast<float>(beta))) return;
#endif
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;
    dim3 dimGrid, dimBlock;
    GetBlockSizesForSimpleMatrixOperation(NumRows(), NumCols(),
                                          &dimGrid, &dimBlock);
    cuda_add_vec_to_rows(dimGrid, dimBlock, alpha, row.data_, beta, data_, Dim());
    CU_SAFE_CALL(cudaGetLastError());

    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    if (beta != 1.0) Mat().Scale(beta);
    Mat().AddVecToRows(alpha, row.Vec());
  }
}



template<typename Real>
void CuMatrixBase<Real>::AddMatMat(
    Real alpha, const CuMatrixBase<Real> &A, MatrixTransposeType transA,
    const CuMatrixBase<Real> &B, MatrixTransposeType transB, Real beta) {


    // Triton matmul helpers consume row-major buffers; keep the historic
    // dimension mapping used by the original CUDA path.
    MatrixIndexT m = ((transB==kTrans)? B.NumRows() : B.NumCols());
    MatrixIndexT n = ((transA==kTrans)? A.NumCols() : A.NumRows());
    MatrixIndexT k = ((transB==kTrans)? B.NumCols() : B.NumRows());
    MatrixIndexT k1 = ((transA==kTrans)? A.NumRows() : A.NumCols());

    KALDI_ASSERT(m == NumCols());
    KALDI_ASSERT(n == NumRows());
    KALDI_ASSERT(k == k1);

    if (m == 0) return;


#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;
    const int gemm_dump_slot = BeginGemmDump(A, B, *this, transA, transB, alpha, beta);
    if (kaldi::UseTritonBackend()) {
      // Diagnostic escape hatch used by the ASR quality investigation.  The
      // first Triton nnet3 affine tensor diverged at the GEMM boundary; this
      // explicitly records a CUDA GEMM fallback so the run is never mistaken
      // for a Triton-only result.  It is opt-in and disabled by default.
      const bool force_cuda_fallback =
          (std::getenv("KALDI_TRITON_NNET_CUBLAS_FALLBACK") != nullptr);
      if (force_cuda_fallback) {
        std::fprintf(stderr,
                     "KALDI_TRITON_FALLBACK module=nnet3_affine "
                     "backend=cuda reason=quality-diagnostic-gemm\n");
        CUBLAS_SAFE_CALL(cublas_gemm(GetCublasHandle(),
                                     (transB==kTrans? CUBLAS_OP_T:CUBLAS_OP_N),
                                     (transA==kTrans? CUBLAS_OP_T:CUBLAS_OP_N),
                                     m, n, k, alpha, B.data_, B.Stride(),
                                     A.data_, A.Stride(), beta, data_, Stride()));
      } else if (!TritonAddMatMat<Real>(A, transA, B, transB, alpha, beta, this)) {
        // Unsupported types/configurations (notably f64) retain the
        // reference fallback.  All float transpose combinations used by the
        // migrated inference path are handled by TritonAddMatMat above.
        Matrix<Real> c_cpu(*this), a_cpu(A), b_cpu(B);
        c_cpu.AddMatMat(alpha, a_cpu, transA, b_cpu, transB, beta);
        this->CopyFromMat(c_cpu);
      }
    } else {
      std::fprintf(stderr,
                   "KALDI_NNET_DISPATCH backend=cuda kernel=cublas_gemm\n");
      CUBLAS_SAFE_CALL(cublas_gemm(GetCublasHandle(),
                                   (transB==kTrans? CUBLAS_OP_T:CUBLAS_OP_N),
                                   (transA==kTrans? CUBLAS_OP_T:CUBLAS_OP_N),
                                   m, n, k, alpha, B.data_, B.Stride(),
                                   A.data_, A.Stride(), beta, data_, Stride()));
    }

    EndGemmDump(gemm_dump_slot, *this);

    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
#if HAVE_ACCEL == 1 && HAVE_CUDA != 1 && defined(HAVE_TRITON_IVECTOR)
    if (CuDevice::Instantiate().Enabled() &&
        TritonAddMatMat<Real>(A, transA, B, transB, alpha, beta, this)) {
      return;
    }
#endif
    Mat().AddMatMat(alpha, A.Mat(), transA, B.Mat(), transB, beta);
  }
}


template<typename Real>
void CuMatrixBase<Real>::AddVecVec(
    Real alpha, const CuVectorBase<Real> &x, const CuVectorBase<Real> &y) {

    MatrixIndexT m = y.Dim();
    MatrixIndexT n = x.Dim();
    KALDI_ASSERT(m == NumCols());
    KALDI_ASSERT(n == NumRows());

#if HAVE_ACCEL == 1 && HAVE_CUDA != 1 && defined(HAVE_TRITON_VEC_ROWCOL)
  // Keep the outer-product path on the resident device for non-CUDA
  // accelerators.  The old branch called MatrixBase::AddVecVec(), which is
  // correct but accounted as a CPU numerical operation in NPU/MLU/MUSA runs.
  if (CuDevice::Instantiate().Enabled() && kaldi::UseTritonBackend()) {
    CuMatrix<Real> outer(n, m, kUndefined);
    outer.CopyRowsFromVec(y);
    outer.MulRowsVec(x);
    this->AddMat(alpha, outer, kNoTrans);
    return;
  }
#endif

#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;
    CuMatrix<Real> outer(n, m, kUndefined);
    outer.CopyRowsFromVec(y);
    outer.MulRowsVec(x);
    this->AddMat(alpha, outer, kNoTrans);

    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    Mat().AddVecVec(alpha, x.Vec(), y.Vec());
  }
}


template<typename Real>
void CuMatrixBase<Real>::SymAddMat2(
    Real alpha, const CuMatrixBase<Real> &A, MatrixTransposeType transA,
    Real beta) {
  KALDI_ASSERT(num_rows_ == num_cols_ &&
               ((transA == kNoTrans && A.num_rows_ == num_rows_) ||
                (transA == kTrans && A.num_cols_ == num_cols_)));
  if (num_rows_ == 0) return;
  KALDI_ASSERT(A.data_ != data_);

#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;
    if (kaldi::UseTritonBackend()) {
      MatrixTransposeType other_trans =
          (transA == kTrans ? kNoTrans : kTrans);
      this->AddMatMat(alpha, A, transA, A, other_trans, beta);
    } else {
      cublasOperation_t trans = (transA == kTrans ? CUBLAS_OP_N : CUBLAS_OP_T);
      MatrixIndexT A_other_dim = (transA == kNoTrans ? A.num_cols_ : A.num_rows_);
      CUBLAS_SAFE_CALL(cublas_syrk(GetCublasHandle(), CUBLAS_FILL_MODE_UPPER,
                                   trans, num_rows_, A_other_dim,
                                   alpha, A.Data(), A.Stride(),
                                   beta, this->data_, this->stride_));
    }

    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    Mat().SymAddMat2(alpha, A.Mat(), transA, beta);
  }
}


template<typename Real>
void CuMatrixBase<Real>::AddDiagVecMat(
    const Real alpha, const CuVectorBase<Real> &v,
    const CuMatrixBase<Real> &M, MatrixTransposeType transM,
    Real beta) {
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    if (transM == kNoTrans) {
      KALDI_ASSERT(SameDim(*this, M));
    } else {
      KALDI_ASSERT(M.NumRows() == NumCols() && M.NumCols() == NumRows());
    }
    KALDI_ASSERT(v.Dim() == this->NumRows());

    CuTimer tim;
    if (kaldi::UseTritonBackend()) {
      Matrix<Real> this_cpu(*this), m_cpu(M);
      Vector<Real> v_cpu(v);
      this_cpu.AddDiagVecMat(alpha, v_cpu, m_cpu, transM, beta);
      this->CopyFromMat(this_cpu);
      CU_SAFE_CALL(cudaStreamSynchronize(cudaStreamPerThread));
      CuDevice::Instantiate().AccuProfile(__func__, tim);
      return;
    }
    dim3 dimBlock(CU2DBLOCK, CU2DBLOCK);
    dim3 dimGrid(n_blocks(num_cols_, CU2DBLOCK),
                 n_blocks(num_rows_, CU2DBLOCK));
    MatrixIndexT M_row_stride = M.Stride(), M_col_stride = 1;
    if (transM == kTrans)
      std::swap(M_row_stride, M_col_stride);
    cuda_add_diag_vec_mat(dimGrid, dimBlock, alpha, data_, Dim(),
                          v.Data(), M.Data(), M_row_stride, M_col_stride, beta);
    CU_SAFE_CALL(cudaGetLastError());
    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    Mat().AddDiagVecMat(alpha, v.Vec(), M.Mat(), transM, beta);
  }
}


template<typename Real>
void CuMatrixBase<Real>::AddMatDiagVec(
    const Real alpha,
    const CuMatrixBase<Real> &M, MatrixTransposeType transM,
    CuVectorBase<Real> &v,
    Real beta) {
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    if (transM == kNoTrans) {
      KALDI_ASSERT(SameDim(*this, M));
    } else {
      KALDI_ASSERT(M.NumRows() == NumCols() && M.NumCols() == NumRows());
    }
    KALDI_ASSERT(v.Dim() == this->NumCols());

    CuTimer tim;
    dim3 dimGrid, dimBlock;
    GetBlockSizesForSimpleMatrixOperation(NumRows(), NumCols(),
                                          &dimGrid, &dimBlock);
    MatrixIndexT M_row_stride = M.Stride(), M_col_stride = 1;
    if (transM == kTrans) std::swap(M_row_stride, M_col_stride);
    cuda_add_mat_diag_vec(dimGrid, dimBlock, alpha, data_, Dim(),
                          M.Data(), M_row_stride, M_col_stride, v.Data(),  beta);
    CU_SAFE_CALL(cudaGetLastError());
    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    Mat().AddMatDiagVec(alpha, M.Mat(), transM, v.Vec(), beta);
  }
}

template<typename Real>
void CuMatrixBase<Real>::AddMatMatElements(Real alpha,
    const CuMatrixBase<Real> &A, const CuMatrixBase<Real> &B, Real beta) {
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    KALDI_ASSERT(SameDim(*this, A) && SameDim(A, B));
    CuTimer tim;
    dim3 dimGrid, dimBlock;
    GetBlockSizesForSimpleMatrixOperation(NumRows(), NumCols(),
                                          &dimGrid, &dimBlock);
    cuda_add_mat_mat_elements(dimGrid, dimBlock, this->data_, A.Data(),
                              B.Data(), Dim(), A.Stride(), B.Stride(), alpha, beta);
    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    Mat().AddMatMatElements(alpha, A.Mat(), B.Mat(), beta);
  }
}

template<typename Real>
void CuMatrixBase<Real>::ParametricRelu(
     const CuMatrixBase<Real> &src,
     const CuVectorBase<Real> &alpha,
     const CuVectorBase<Real> &beta) {
  KALDI_ASSERT(src.NumRows() == this->NumRows());
  KALDI_ASSERT(src.NumCols() == this->NumCols());
  KALDI_ASSERT(alpha.Dim() == this->NumCols());
  KALDI_ASSERT(beta.Dim() == this->NumCols());
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;

    dim3 dimBlock(CU2DBLOCK, CU2DBLOCK);
    dim3 dimGrid(n_blocks(src.NumCols(), CU2DBLOCK), n_blocks(src.NumRows(), CU2DBLOCK));

    cuda_parametric_relu(dimGrid, dimBlock, this->data_, src.data_, this->Dim(),
                         src.Stride(), alpha.data_, beta.data_);
    CU_SAFE_CALL(cudaGetLastError());

    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    // Do it on CPU,
    for (MatrixIndexT r = 0; r < NumRows(); r++) {
      for (MatrixIndexT c = 0; c < NumCols(); c++) {
        Real src_elem = src.Mat()(r,c);
        this->Mat()(r,c) = src_elem * (src_elem >= 0.0 ? alpha.Vec()(c) : beta.Vec()(c));
      }
    }
  }
}

template<typename Real>
void CuMatrixBase<Real>::DiffParametricRelu(
     const CuMatrixBase<Real> &value,
     const CuMatrixBase<Real> &diff,
     const CuVectorBase<Real> &alpha,
     const CuVectorBase<Real> &beta) {
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;

    dim3 dimBlock(CU2DBLOCK, CU2DBLOCK);
    dim3 dimGrid(n_blocks(num_cols_, CU2DBLOCK), n_blocks(num_rows_, CU2DBLOCK));

    cuda_diff_parametric_relu(dimGrid, dimBlock, data_, diff.data_, value.data_,
                              Dim(), diff.Stride(), value.Stride(),
                              alpha.data_, beta.data_);
    CU_SAFE_CALL(cudaGetLastError());

    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    // Do it on CPU,
    for (MatrixIndexT r = 0; r < NumRows(); r++) {
      for (MatrixIndexT c = 0; c < NumCols(); c++) {
        Real value_elem = value.Mat()(r,c);
        this->Mat()(r,c) = diff.Mat()(r,c) *
          (value_elem >= 0.0 ? alpha.Vec()(c) : beta.Vec()(c));
      }
    }
  }
}

template<typename Real>
void CuMatrixBase<Real>::Sigmoid(const CuMatrixBase<Real> &src) {
  KALDI_ASSERT(SameDim(*this, src));
#if HAVE_ACCEL == 1 && HAVE_CUDA != 1 && defined(HAVE_TRITON_ELEMENTWISE)
  if (CuDevice::Instantiate().Enabled() && TritonSigmoid<Real>(this, src)) {
    return;
  }
#endif
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;
    dim3 dimGrid, dimBlock;
    GetBlockSizesForSimpleMatrixOperation(NumRows(), NumCols(),
                                          &dimGrid, &dimBlock);
    cuda_sigmoid(dimGrid, dimBlock, this->data_, src.data_, this->Dim(),
                 src.Stride());
    CU_SAFE_CALL(cudaGetLastError());

    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
  #endif
  {
    Mat().Sigmoid(src.Mat());
  }
}

template<typename Real>
void CuMatrixBase<Real>::SoftHinge(const CuMatrixBase<Real> &src) {
  KALDI_ASSERT(SameDim(*this, src));
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;
    dim3 dimGrid, dimBlock;
    GetBlockSizesForSimpleMatrixOperation(NumRows(), NumCols(),
                                          &dimGrid, &dimBlock);
    cuda_soft_hinge(dimGrid, dimBlock, this->data_, src.data_, this->Dim(),
                    src.Stride());
    CU_SAFE_CALL(cudaGetLastError());

    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
  #endif
  {
    Mat().SoftHinge(src.Mat());
  }
}

template<typename Real>
void CuMatrixBase<Real>::GroupPnorm(const CuMatrixBase<Real> &src, Real power) {
  int group_size = src.NumCols() / this->NumCols();
  KALDI_ASSERT(src.NumCols() == this->NumCols() * group_size &&
               this->NumRows() == src.NumRows());
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;
    if (kaldi::UseTritonBackend()) {
      Matrix<Real> this_cpu(*this), src_cpu(src);
      this_cpu.GroupPnorm(src_cpu, power);
      this->CopyFromMat(this_cpu);
      CU_SAFE_CALL(cudaStreamSynchronize(cudaStreamPerThread));
      CuDevice::Instantiate().AccuProfile(__func__, tim);
      return;
    }
    // Prefer the Triton dispatch path before the legacy special-cased CUDA
    // kernels so the upper-layer API remains platform-independent at runtime.
    if (std::is_same<Real, float>::value &&
        kaldi::UseTritonBackend() &&
        group_size <= 32 &&
        power != Real(0) && power != Real(1) && power != Real(2) &&
        power != std::numeric_limits<Real>::infinity()) {
      dim3 dimBlock(CU2DBLOCK, CU2DBLOCK);
      dim3 dimGrid(n_blocks(NumCols(), CU2DBLOCK),
                   n_blocks(NumRows(), CU2DBLOCK));
      cuda_group_pnorm(dimGrid, dimBlock, this->data_, src.data_, this->Dim(),
                       src.Stride(), group_size, power);
    } else if (power == Real(0) || power == Real(1) || power == Real(2)
        || power == std::numeric_limits<Real>::infinity()) {
      // One thread block per row.
      // Use 2D block for small group size to simplify the calculation
      // Each group is reduced by threads_per_group threads.
      // threads_per_group should be a power of 2 for fast tree reduction.
      int threads_per_group = CU1DBLOCK;
      while (threads_per_group * 3 / 2 >= group_size) {
        threads_per_group >>= 1;
      }
      if (group_size == 1) {
        threads_per_group = 1;
      }
      dim3 dimBlock(threads_per_group, CU1DBLOCK / threads_per_group);
      dim3 dimGrid(NumRows());
      cuda_group_spec_pnorm(dimGrid, dimBlock, this->data_, src.data_,
                            this->Dim(), src.Stride(), group_size, power);
    } else {
      dim3 dimBlock(CU2DBLOCK, CU2DBLOCK);
      dim3 dimGrid(n_blocks(NumCols(), CU2DBLOCK),
                   n_blocks(NumRows(), CU2DBLOCK));
      cuda_group_pnorm(dimGrid, dimBlock, this->data_, src.data_, this->Dim(),
                       src.Stride(), group_size, power);
    }
    CU_SAFE_CALL(cudaGetLastError());
    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    Mat().GroupPnorm(src.Mat(), power);
  }
}

template<typename Real>
void CuMatrixBase<Real>::GroupMax(const CuMatrixBase<Real> &src) {
  int group_size = src.NumCols() / this->NumCols();
  KALDI_ASSERT(src.NumCols() == this->NumCols() * group_size &&
               this->NumRows() == src.NumRows());
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;
    // One thread block per row.
    // Use 2D block for small group size to simplify the calculation.
    // Each group is reduced by threads_per_group threads.
    // threads_per_group should be a power of 2 for fast tree reduction.
    //        group size: 1 2 3 4 5 6 7 .. 12 13 .. 24 25 .. 48 ...
    // threads_per_group: 1 1 1 2 2 2 4 ..  4  8 ..  8 16 .. 16 ...
    int threads_per_group = CU1DBLOCK;
    while (threads_per_group * 3 / 2 >= group_size) {
      threads_per_group >>= 1;
    }
    if (group_size == 1) {
      threads_per_group = 1;
    }
    dim3 dimBlock(threads_per_group, CU1DBLOCK / threads_per_group);
    dim3 dimGrid(NumRows());
    cuda_group_max(dimGrid, dimBlock, this->data_, src.data_, this->Dim(),
        src.Stride(), group_size);
    CU_SAFE_CALL(cudaGetLastError());
    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    Mat().GroupMax(src.Mat());
  }
}

/*
Think of sv_labels as a Matrix, denoting the "correct" label of each frame to
each phone-state; it's very likely to contain a LOT of zeros

tot_weight = the sum of ALL element in matrix sv_labels
tot_objf = the sum of the product of (each element in matrix sv_labels) and (the
           log of its counterpart in matrix output)

an element in "this" matrix = (the element in matrix sv_labels) divided by (the element in matrix output)
*/
template<typename Real>
void CuMatrix<Real>::CompObjfAndDeriv(const std::vector<MatrixElement<Real> >& sv_labels,
                                      const CuMatrix<Real> &output,
                                      Real *tot_objf, Real* tot_weight) {
  { // check the input.
    typedef typename std::vector<MatrixElement<Real> >::const_iterator Iter;
    MatrixIndexT num_rows = this->num_rows_, num_cols = this->num_cols_;
    for (Iter iter = sv_labels.begin(); iter != sv_labels.end(); ++iter) {
      KALDI_ASSERT(iter->row < num_rows && iter->row >= 0 &&
                   iter->column < num_cols && iter->column >= 0);
    }
  }

#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    if (sv_labels.empty()) {
      KALDI_WARN << "Empty supervision labels";
      *tot_objf = 0.0;
      *tot_weight = 0.0;
      return;
    }
    void *addr = CuDevice::Instantiate().Malloc(sv_labels.size() * sizeof(MatrixElement<Real>));
    CU_SAFE_CALL(cudaMemcpyAsync(addr, sv_labels.data(), sv_labels.size() *
                                 sizeof(MatrixElement<Real>),
                                 cudaMemcpyHostToDevice,
                                 cudaStreamPerThread));
    CuTimer tim;
    CuVector<Real> tmp(2, kUndefined);
    int dimBlock(CU1DBLOCK);
    int dimGrid = 1; // only 1 block here. we have loops in each thread.
    cuda_comp_obj_deriv(dimGrid, dimBlock, (MatrixElement<Real>*)addr,
                        sv_labels.size(), output.Data(), output.Dim(),
                        this->Data(), this->Dim(), tmp.Data());
    if (kaldi::UseTritonBackend()) {
      CU_SAFE_CALL(cudaStreamSynchronize(cudaStreamPerThread));
    }
    Vector<Real> tmp_cpu(tmp);
    *tot_objf = tmp_cpu(0);
    *tot_weight = tmp_cpu(1);
    CuDevice::Instantiate().Free(addr);
    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    *tot_objf = 0.0;
    *tot_weight = 0.0;
    for(int32 i = 0; i<sv_labels.size(); i++) {
      int32 m = sv_labels[i].row, label = sv_labels[i].column;
      Real weight = sv_labels[i].weight;
      //KALDI_ASSERT(label >= 0 && label < nnet_.OutputDim());
      Real this_prob = output(m, label);
      KALDI_ASSERT(this_prob >= 0.99e-20); // we floored to 1.0e-20 in SoftmaxLayer.
      *tot_objf += weight * kaldi::Log(this_prob);
      *tot_weight += weight;
      (*this)(m, label) += weight / this_prob;
    }
  }
}

template<typename Real> // Y->this, X->src
void CuMatrixBase<Real>::SoftMaxPerRow(const CuMatrixBase<Real> &src) {
  KALDI_ASSERT(SameDim(*this, src));
#if (HAVE_ACCEL == 1 || HAVE_CUDA == 1) && defined(HAVE_TRITON_SOFTMAX)
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;
    if (TritonSoftMaxPerRow<Real>(this, src)) {
      CuDevice::Instantiate().AccuProfile(__func__, tim);
      return;
    }
  }
#endif
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;
    size_t dimBlock = CU1DBLOCK;
    size_t dimGrid = src.num_rows_;
    cuda_softmax_reduce(dimGrid, dimBlock, data_, src.data_, Dim(), src.Stride());
    CU_SAFE_CALL(cudaGetLastError());

    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
  #endif
  {
    MatrixBase<Real> &mat(this->Mat());
    mat.CopyFromMat(src.Mat());
    for(MatrixIndexT r = 0; r < mat.NumRows(); r++) {
      mat.Row(r).ApplySoftMax();
    }
  }
}

template<typename Real> // Y->this, X->src
void CuMatrixBase<Real>::LogSoftMaxPerRow(const CuMatrixBase<Real> &src) {
  KALDI_ASSERT(SameDim(*this, src));
#if (HAVE_ACCEL == 1 || HAVE_CUDA == 1) && defined(HAVE_TRITON_SOFTMAX)
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;
    if (TritonLogSoftMaxPerRow<Real>(this, src)) {
      CuDevice::Instantiate().AccuProfile(__func__, tim);
      return;
    }
  }
#endif
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;
    size_t dimBlock = CU1DBLOCK;
    size_t dimGrid = src.num_rows_;
    cuda_log_softmax_reduce(dimGrid, dimBlock,
                            data_, src.data_, Dim(), src.Stride());
    CU_SAFE_CALL(cudaGetLastError());

    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    MatrixBase<Real> &mat(this->Mat());
    mat.CopyFromMat(src.Mat());
    for(MatrixIndexT r = 0; r < mat.NumRows(); r++) {
      mat.Row(r).ApplyLogSoftMax();
    }
  }
}

template<typename Real>
void CuMatrixBase<Real>::DiffSigmoid(const CuMatrixBase<Real> &value,
                                     const CuMatrixBase<Real> &diff) {
  KALDI_ASSERT(SameDim(*this, value) && SameDim(*this, diff));
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;
    dim3 dimGrid, dimBlock;
    GetBlockSizesForSimpleMatrixOperation(NumRows(), NumCols(),
                                          &dimGrid, &dimBlock);
    cuda_diff_sigmoid(dimGrid, dimBlock, data_, diff.data_, value.data_, Dim(), diff.Stride(), value.Stride());
    CU_SAFE_CALL(cudaGetLastError());

    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    Mat().DiffSigmoid(value.Mat(), diff.Mat());
  }
}


template<typename Real>
void CuMatrixBase<Real>::Tanh(const CuMatrixBase<Real> &src) {
  KALDI_ASSERT(SameDim(*this, src));
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;
    dim3 dimGrid, dimBlock;
    GetBlockSizesForSimpleMatrixOperation(NumRows(), NumCols(),
                                          &dimGrid, &dimBlock);

    cuda_tanh(dimGrid, dimBlock, this->data_, src.data_, this->Dim(), src.Stride());
    CU_SAFE_CALL(cudaGetLastError());

    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    Mat().Tanh(src.Mat());
  }
}



template<typename Real>
void CuMatrixBase<Real>::DiffTanh(const CuMatrixBase<Real> &value,
                                  const CuMatrixBase<Real> &diff) {
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;
    dim3 dimGrid, dimBlock;
    GetBlockSizesForSimpleMatrixOperation(NumRows(), NumCols(),
                                          &dimGrid, &dimBlock);
    cuda_diff_tanh(dimGrid, dimBlock, data_, diff.data_, value.data_, Dim(), diff.Stride(), value.Stride());
    CU_SAFE_CALL(cudaGetLastError());

    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    Mat().DiffTanh(value.Mat(), diff.Mat());
  }
}

template<typename Real>
void CuMatrixBase<Real>::FindRowMaxId(CuArray<int32> *id) const {
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;
    id->Resize(num_rows_);
    MatrixDim d = Dim();
    CuVector<Real> row_max;
    Real *row_max_data = NULL;

#if defined(HAVE_TRITON_TRAINING_OPS)
    if (kaldi::UseTritonBackend()) {
      // Triton training_ops exposes optional vec_val output. Keep the high-level
      // C++ path explicit by providing a scratch buffer instead of relying on a
      // null output pointer.
      row_max.Resize(num_rows_);
      row_max_data = row_max.Data();
    }
#endif

    // CUDA thread layout: one thread block per matrix-row.
    dim3 dimBlock(CU1DBLOCK);
    dim3 dimGrid(num_rows_);
    cuda_find_row_max_id(dimGrid, dimBlock, data_, row_max_data, id->Data(), d);
    CU_SAFE_CALL(cudaGetLastError());

    // now we have the indices!
    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    // allocate index buffer
    id->Resize(num_rows_);
    id->Set(-1);
    // find maxima
    MatrixIndexT num_rows = num_rows_, num_cols = num_cols_;
    for (MatrixIndexT r = 0; r < num_rows; r++) {
      Real max = -1e21;
      int32 max_id = -1;
      const Real *row_data = Mat().RowData(r);
      for (MatrixIndexT c = 0; c < num_cols; c++) {
        if (max < row_data[c]) {
          max = row_data[c];
          max_id = c;
        }
      }
      id->Data()[r] = max_id;
    }
  }
}

template<typename Real>
void CuMatrixBase<Real>::DiffSoftmaxPerRow(const CuMatrixBase<Real> &value,
                                           const CuMatrixBase<Real> &diff) {

  KALDI_ASSERT(SameDim(value, diff) && SameDim(value, *this) &&
               this != &value);

#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;

    // CUDA thread layout: one thread block per matrix-row.
    dim3 dimBlock(CU1DBLOCK);
    dim3 dimGrid(num_rows_);
    cuda_diff_softmax(dimGrid, dimBlock, data_, this->Dim(), value.Data(),
        value.Stride(), diff.Data(), diff.Stride());
    CU_SAFE_CALL(cudaGetLastError());

    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    const CuMatrixBase<Real> &P(value), &E(diff);
    CuMatrixBase<Real> &D(*this);

    CuVector<Real> pe_vec(D.NumRows()); // For each row i, the dot product (p_t . e_t).
    pe_vec.AddDiagMatMat(1.0, P, kNoTrans, E, kTrans, 0.0);

    D.CopyFromMat(E);
    D.MulElements(P);
    // At this point, D = P .* E (in matlab notation)
    D.AddDiagVecMat(-1.0, pe_vec, P, kNoTrans, 1.0); // does D -= diag(pe_vec) * P.
  }
}

template<typename Real>
void CuMatrixBase<Real>::DiffLogSoftmaxPerRow(
    const CuMatrixBase<Real> &out_value, const CuMatrixBase<Real> &out_deriv) {

  KALDI_ASSERT(SameDim(out_value, out_deriv) && SameDim(out_value, *this) &&
               this != &out_value);

#if (HAVE_ACCEL == 1 || HAVE_CUDA == 1) && defined(HAVE_TRITON_SOFTMAX)
  if (CuDevice::Instantiate().Enabled()) {
    if (this == &out_deriv) {
      CuMatrix<Real> temp(NumRows(), NumCols(), kUndefined);
      temp.DiffLogSoftmaxPerRow(out_value, out_deriv);
      CopyFromMat(temp);
      return;
    }
    CuTimer tim;
    if (TritonDiffLogSoftmaxPerRow<Real>(this, out_value, out_deriv)) {
      CuDevice::Instantiate().AccuProfile(__func__, tim);
      return;
    }
  }
#endif
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;

    // CUDA thread layout: one thread block per matrix-row.
    dim3 dimBlock(CU1DBLOCK);
    dim3 dimGrid(num_rows_);
    cuda_diff_log_softmax(dimGrid, dimBlock, this->Dim(), out_value.Data(),
                          out_value.Stride(), out_deriv.Data(),
                          out_deriv.Stride(), data_);
    CU_SAFE_CALL(cudaGetLastError());

    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    if (this == &out_deriv) {
      // the code below doesn't work for in-place, so make a copy and recurse.
      CuMatrix<Real> temp(NumRows(), NumCols(), kUndefined);
      temp.DiffLogSoftmaxPerRow(out_value, out_deriv);
      CopyFromMat(temp);
      return;
    }
    /*
     Let the output be y, then
     y_i = x_i - log(sum_i exp(x_i))
     where x_i is the input to the component. The Jacobian matrix of this
     function is
     J = I - 1 exp(y^T)
     where 1 is a vector of ones. Let the derivative vector at the output be e,
     and at the input be d, then we have
     d = e - exp(y) Sum(e)
     d_i = e_i - exp(y_i) Sum(e)
     */
    const CuMatrixBase<Real> &Y(out_value), &E(out_deriv);
    CuMatrixBase<Real> &D(*this);

    D.CopyFromMat(Y);
    D.ApplyExp();                           // exp(y)
    CuVector<Real> E_sum(D.NumRows()); // Initializes to zero
    E_sum.AddColSumMat(1.0, E);             // Sum(e)
    D.MulRowsVec(E_sum);                    // exp(y) Sum(e)
    D.Scale(-1.0);                          // - exp(y) Sum(e)
    D.AddMat(1.0, E, kNoTrans);             // e - exp(y_i) Sum(e)
  }
}

template<typename Real>
void CuMatrixBase<Real>::DiffXent(const CuArrayBase<int32> &tgt,
                                  CuVector<Real> *log_post_tgt) {

  KALDI_ASSERT(tgt.Dim() == num_rows_);
  log_post_tgt->Resize(tgt.Dim());

#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;
    dim3 dimBlock(1, CU2DBLOCK*8);
    dim3 dimGrid(1, n_blocks(tgt.Dim(), CU2DBLOCK*8));
    cuda_diff_xent(dimGrid, dimBlock, tgt.Data(), data_,
                   log_post_tgt->data_, Dim());

    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    MatrixIndexT num_rows = num_rows_;
    for(int32 r = 0; r < num_rows; r++) {
      int32 col_tgt = tgt.Data()[r];
      Real &value = Mat()(r, col_tgt);
      log_post_tgt->Vec()(r) = kaldi::Log(value);
      value -= 1.0;
    }
  }
}


template<typename Real>
void CuMatrixBase<Real>::Cholesky(CuMatrixBase<Real> *inv_cholesky) {
  KALDI_ASSERT(this->NumRows() == this->NumCols());
  const int32 block_size = 64;  // We can tune this.
#if HAVE_CUDA == 1
  bool have_gpu = CuDevice::Instantiate().Enabled();
#else
  bool have_gpu = false;
#endif
  if (this->NumRows() == 0) {
    return;
  }
  if (inv_cholesky == NULL && this->NumRows() >= block_size * 2 && have_gpu) {
    // Even if the user did not request the inverse Cholesky, for large enough
    // matrices (on GPUs) it's going to be more efficient to compute it anyway
    // as the recursion depends on it.
    CuMatrix<Real> inv(this->NumRows(), this->NumCols());
    Cholesky(&inv);
    return;
  }
  if (this->NumRows() <= block_size || inv_cholesky == NULL || !have_gpu) {
    // Don't recurse: compute the Cholesky (and inverse Cholesky, if requested)
    // directly, on the CPu.
    int32 dim = this->NumRows();
    CuSpMatrix<Real> this_sp(dim, kUndefined);
    this_sp.CopyFromMat(*this, kTakeLower);
    SpMatrix<Real> this_sp_cpu(this_sp);
    TpMatrix<Real> C_cpu(dim);
    C_cpu.Cholesky(this_sp_cpu);
    CuTpMatrix<Real> C(C_cpu);
    this->CopyFromTp(C);
    if (inv_cholesky != NULL) {
      C_cpu.Invert();  // Get inverse Cholesky on CPU.
      C.CopyFromTp(C_cpu);
      inv_cholesky->CopyFromTp(C); // Copy inverse Cholesky from CPU.
    }
    return;
  }
  // At this point, if none of the other cases apply, we recurse.

  // The selection of dim1 is a heuristic.  We could also just take half.
  int32 tot_dim = this->NumRows();
  int32 dim1;
  // Break it up into a whole number of blocks, for better memory alignment.
  // The line below, setting dim1 can be decided on a heuristic basis: from
  // the point of view of correctness, it can really be any value
  // 0 < dim1 < tot_dim.
  dim1 = block_size * std::max<int32>(1, tot_dim / (2 * block_size));

  int32 dim2 = tot_dim - dim1;
  CuSubMatrix<Real> this_11(*this, 0, dim1, 0, dim1),
      this_12(*this, 0, dim1, dim1, dim2),
      this_21(*this, dim1, dim2, 0, dim1),
      this_22(*this, dim1, dim2, dim1, dim2);
  CuSubMatrix<Real> inv_11(*inv_cholesky, 0, dim1, 0, dim1),
      inv_12(*inv_cholesky, 0, dim1, dim1, dim2),
      inv_21(*inv_cholesky, dim1, dim2, 0, dim1),
      inv_22(*inv_cholesky, dim1, dim2, dim1, dim2);
  /*
    Here is the math on block-wise Cholesky.  We'll use a Matlab-like notation for blocks of a matrix,
    e.g. [ A B; C D ], and also for transposes, e.g. A' is the transpose of A.
    Let A be the input matrix; we want to compute both its Cholesky L and its inverse Cholesky, which
    we'll call M.
    OK. let  L = [ L11 0; L21 L22 ] be the Cholesky factor of A.
    We have A = L L' = [ L11 0; L21 L22 ] * [ L11' L21'; 0 L22' ].  Multiplying it out,
    if A = [ A11 A12; A21 A22 ]; then
    A11 = L11 L11',  A21 = L21 L11', A22 = L21 L21' + L22 L22', and A12 = A21'.

    We also want an expression for the inverse of L (we call this M).
    If M = [ M11 0; M21 M22 ], then it's not hard to see that
    M11 = inv(L11), M22 = inv(L22).
    We can work out M21 as follows.  We know that [ L11 0; L21 L22 ] [ M11 0; M21 M22 ] = [ I 0; 0 I ].
    Considering the zero on the bottom of the rhs, we have: L21 M11 + L22 M21 = 0, which gives us:
    M21 = - L22^{-1} L21 M11 = - M22 L21 M11.

    Next, we want expressions for L21 and L22.  From the equation A21 = L21 L11', we have:
    L21 = A21 inv(L11') = A21 M11'
    We can compute L22 and M22 recursively by doing Cholesky (and computing the inverse Cholesky)
    on the quantity T = (A22 - L21 L21').   [we give it the name T just for easy reference.]

    Computationally, we do this as follows:
    (1) Recurse to get L11 and M11.
    (2) Compute L21 = A21 M11'
    (3) Compute T = A22 - L21 L21'
    (4) Recurse on T to get L22 and M22.
    (5) Compute M21 = -M22 L21 M11.
    Next, we have to consider the in-place nature of the computation, since L overwrites A
    [M has its own storage, in "inv_cholesky"].
    We address this here:
    (1) is in-place [L11 replaces A11, M11 has its own storage].
    (2) L21 gets written where M21 belongs.
    (3) T replaces A22.
    (4) is in-place [L22 replaces T where A22 was, M22 has its own storage]
    (5):(a)  we first compute the transpose of (L21 M11) is done in the upper part of A/L,
    where A12 or L12 would be.  Define a temporary expression
    U = (L21 M11)' = M11' L21'; this goes where A12 or L12 would be.
    (b) copy L21 to where it should be, in *this.
    (c) Compute M21 = -M22 U', in the correct place for M21.
    (d) zero L12 and M12.  */

  // (1) compute L11 and M11.
  this_11.Cholesky(&inv_11);
  // (2) compute L21 = A21 M11'.  For now it's in the "wrong place", where M21 should be.
  inv_21.AddMatMat(1.0, this_21, kNoTrans, inv_11, kTrans, 0.0);
  // (3) compute T = A22 - L21 L21'.  Note: only the lower triangle of T will be valid, but
  //      that's OK because Cholesky will ignore the upper part.
  this_22.SymAddMat2(-1.0, inv_21, kNoTrans, 1.0);
  // (4) Recurse to compute L22 and M22.
  this_22.Cholesky(&inv_22);
  // (5)(a) compute U = M11' L21'.  We use the storage of this_12 for this.  Note that L21 is
  //        currently where M21 should be.
  this_12.AddMatMat(1.0, inv_11, kTrans, inv_21, kTrans, 0.0);
  // (5)(b) copy L21 to where it should be.
  this_21.CopyFromMat(inv_21);
  // (5)(c) compute M21 = -M22 U'.
  inv_21.AddMatMat(-1.0, inv_22, kNoTrans, this_12, kTrans, 0.0);
  // (5)(d) zero L12 and M12.
  this_12.SetZero();
  inv_12.SetZero();

}



template<typename Real>
void CuMatrixBase<Real>::SymInvertPosDef() {
  KALDI_ASSERT(num_rows_ == num_cols_);
  if (num_rows_ == 0) return;
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;
    CuMatrix<Real> inv_cholesky(num_rows_, num_rows_);
    this->Cholesky(&inv_cholesky);
    // note: SymAddMat2 only updates lower part of *this.
    this->SymAddMat2(1.0, inv_cholesky, kTrans, 0.0);
    this->CopyLowerToUpper();
    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    SpMatrix<Real> temp_sp(this->Mat(), kTakeLower);
    TpMatrix<Real> C(temp_sp.NumRows(), kUndefined);
    C.Cholesky(temp_sp);
    C.Invert();
    temp_sp.AddTp2(1.0, C, kTrans, 0.0);
    this->Mat().CopyFromSp(temp_sp);
    // was previously just: CuSpMatrix::Invert().
  }
}

template<typename Real>
bool CuMatrixBase<Real>::ApproxEqual(const CuMatrixBase<Real> &other,
                                     float tol) const {
  CuMatrix<Real> diff(*this);
  diff.AddMat(-1.0, other);
  return (diff.FrobeniusNorm() <= tol * (*this).FrobeniusNorm());
}

template<typename Real>
Real TraceMatMat(const CuMatrixBase<Real> &A,
                 const CuMatrixBase<Real> &B,
                 MatrixTransposeType trans) {
  if (A.num_rows_ == 0) {
    KALDI_ASSERT(B.num_rows_ == 0);
    return 0.0;
  }
  Real result = 0;
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    if (trans == kNoTrans) {
      KALDI_ASSERT(A.NumRows() == B.NumCols() && A.NumCols() == B.NumRows());
    } else {
      KALDI_ASSERT(A.NumRows() == B.NumRows() && A.NumCols() == B.NumCols());
    }
    CuTimer tim;
    // 2D blocks: each (8x32) block sums up (32x32) elements.
    // 2D grid: try to cover all the matrix A unless it is too big.
    // Kernel will reduce to ~256 elements with good performance,
    // if the matrix is not in a very bad shape.
    // (wider or taller than 32x8192)
    // CPU will then reduce to 1 element.
    const int kWarpSize = GPU_WARP_SIZE;
    dim3 dimBlock(kWarpSize, CU1DBLOCK / kWarpSize);
    dim3 dimGrid(n_blocks(A.NumCols(), kWarpSize),
        n_blocks(A.NumRows(), kWarpSize));
    if (dimGrid.x * dimGrid.y > 256) {
      dimGrid.y = 256 / dimGrid.x;
      if (dimGrid.y == 0) {
        dimGrid.y = 1;
      }
    }
    if (trans == kNoTrans) {
      // Triton path: single-element atomic reduction (float only).
      CuVector<Real> tri_result(1, kSetZero);
      if (TritonTraceMat<Real>(A.Data(), B.Data(),
                               A.NumRows(), A.NumCols(),
                               A.Stride(), B.Stride(),
                               tri_result.Data())) {
        CU_SAFE_CALL(cudaGetLastError());
        CU_SAFE_CALL(cudaStreamSynchronize(cudaStreamPerThread));
        Vector<Real> result_cpu(tri_result);
        result = result_cpu(0);
      } else {
        // Default CUDA multi-element partial reduction.
        CuVector<Real> result_vec(dimGrid.x * dimGrid.y, kUndefined);
        cuda_trace_mat_mat(dimGrid, dimBlock, A.Data(), B.Data(), A.Dim(),
            B.Stride(), result_vec.Data());
        CU_SAFE_CALL(cudaGetLastError());
        Vector<Real> result_cpu(result_vec);
        result = result_cpu.Sum();
      }
    } else {
      CuVector<Real> result_vec(1, kSetZero);
      cuda_trace_mat_mat_trans(A.Data(), B.Data(), A.Dim(),
          B.Stride(), result_vec.Data());
      CU_SAFE_CALL(cudaGetLastError());
      if (kaldi::UseTritonBackend()) {
        CU_SAFE_CALL(cudaStreamSynchronize(cudaStreamPerThread));
      }
      Vector<Real> result_cpu(result_vec);
      result = result_cpu(0);
    }
    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    result = TraceMatMat(A.Mat(), B.Mat(), trans);
  }
  return result;
}

template
float TraceMatMat(const CuMatrixBase<float> &A,
                  const CuMatrixBase<float> &B,
                  MatrixTransposeType trans);
template
double TraceMatMat(const CuMatrixBase<double> &A,
                   const CuMatrixBase<double> &B,
                   MatrixTransposeType trans);

template<typename Real>
void AddMatMatBatched(const Real alpha, std::vector<CuSubMatrix<Real>* > &C,
                      const std::vector<CuSubMatrix<Real>* > &A,
                      MatrixTransposeType transA,
                      const std::vector<CuSubMatrix<Real>* > &B,
                      MatrixTransposeType transB, const Real beta) {
  KALDI_ASSERT(A.size() == B.size() && B.size() == C.size());
  int32 size = A.size();

  if (size == 0) return;

  // all elements must have the same num-rows, num-cols and stride
  for (int32 i = 0; i + 1 < size; i++) {
    KALDI_ASSERT(A[i]->NumRows() == A[i+1]->NumRows());
    KALDI_ASSERT(A[i]->NumCols() == A[i+1]->NumCols());
    KALDI_ASSERT(A[i]->Stride() == A[i+1]->Stride());
    KALDI_ASSERT(B[i]->NumRows() == B[i+1]->NumRows());
    KALDI_ASSERT(B[i]->NumCols() == B[i+1]->NumCols());
    KALDI_ASSERT(B[i]->Stride() == B[i+1]->Stride());
    KALDI_ASSERT(C[i]->NumRows() == C[i+1]->NumRows());
    KALDI_ASSERT(C[i]->NumCols() == C[i+1]->NumCols());
    KALDI_ASSERT(C[i]->Stride() == C[i+1]->Stride());
  }
  // Keep the historic row-major dimension mapping used by AddMatMat().
  MatrixIndexT m = ((transB==kTrans)? B[0]->NumRows() : B[0]->NumCols());
  MatrixIndexT n = ((transA==kTrans)? A[0]->NumCols() : A[0]->NumRows());
  MatrixIndexT k = ((transB==kTrans)? B[0]->NumCols() : B[0]->NumRows());
  MatrixIndexT k1 = ((transA==kTrans)? A[0]->NumRows() : A[0]->NumCols());

  KALDI_ASSERT(m == C[0]->NumCols());
  KALDI_ASSERT(n == C[0]->NumRows());
  KALDI_ASSERT(k == k1);

  if (m == 0) return;

#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;
    for (int32 i = 0; i < size; i++) {
      C[i]->AddMatMat(alpha, *A[i], transA, *B[i], transB, beta);
    }

    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
#if HAVE_ACCEL == 1 && HAVE_CUDA != 1 && defined(HAVE_TRITON_IVECTOR)
    if (kaldi::UseTritonBackend()) {
      for (int32 i = 0; i < size; ++i)
        C[i]->AddMatMat(alpha, *A[i], transA, *B[i], transB, beta);
      return;
    }
#endif
    for (int32 i = 0; i < size; i++) {
      C[i]->Mat().AddMatMat(alpha, A[i]->Mat(), transA, B[i]->Mat(), transB, beta);
    }
  }
}

template
void AddMatMatBatched(const float alpha, std::vector<CuSubMatrix<float>* > &C,
                      const std::vector<CuSubMatrix<float>* > &A,
                      MatrixTransposeType transA,
                      const std::vector<CuSubMatrix<float>* > &B,
                      MatrixTransposeType transB, const float beta);

template
void AddMatMatBatched(const double alpha, std::vector<CuSubMatrix<double>* > &C,
                      const std::vector<CuSubMatrix<double>* > &A,
                      MatrixTransposeType transA,
                      const std::vector<CuSubMatrix<double>* > &B,
                      MatrixTransposeType transB, const double beta);

template<typename Real>
void CuMatrixBase<Real>::CopyRowsFromVec(const CuVectorBase<Real> &v) {
#if HAVE_ACCEL == 1 && HAVE_CUDA != 1 && defined(HAVE_TRITON_COPY_OPS)
  if (std::is_same<Real, float>::value &&
      TritonCopyRowsFromCuVec<float>(reinterpret_cast<CuMatrixBase<float>*>(this),
                                     reinterpret_cast<const CuVectorBase<float>&>(v))) return;
#endif
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;
    if (v.Dim() == num_rows_*num_cols_) {
      if (stride_ == num_cols_) {
        const Real* v_data = v.Data();
        CU_SAFE_CALL(
          cudaMemcpyAsync(data_, v_data, sizeof(Real)*num_rows_*num_cols_,
                          cudaMemcpyDeviceToDevice, cudaStreamPerThread));
      } else {
        CU_SAFE_CALL(
          cudaMemcpy2DAsync(data_, stride_ * sizeof(Real), v.Data(),
                            num_cols_*sizeof(Real), num_cols_*sizeof(Real),
                            num_rows_, cudaMemcpyDeviceToDevice,
                            cudaStreamPerThread));
      }
    } else if (v.Dim() == num_cols_) {
      dim3 dimGrid, dimBlock;
      GetBlockSizesForSimpleMatrixOperation(NumRows(), NumCols(),
                                            &dimGrid, &dimBlock);
      cuda_copy_rows_from_vec(dimGrid, dimBlock, data_, this->Dim(), v.Data());
      CU_SAFE_CALL(cudaGetLastError());
    } else {
      KALDI_ERR << "Wrong sized arguments";
    }
    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    Mat().CopyRowsFromVec(v.Vec());
  }
}

template<typename Real>
void CuMatrixBase<Real>::CopyRowsFromVec(const VectorBase<Real> &v) {
#if HAVE_ACCEL == 1 && HAVE_CUDA != 1 && defined(HAVE_TRITON_COPY_OPS)
  if (std::is_same<Real, float>::value &&
      TritonCopyRowsFromVec<float>(reinterpret_cast<CuMatrixBase<float>*>(this),
                                   reinterpret_cast<const VectorBase<float>&>(v))) return;
#endif
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;
    if (v.Dim() == num_rows_*num_cols_) {
      if (stride_ == num_cols_) {
        const Real* v_data = v.Data();
        CU_SAFE_CALL(cudaMemcpyAsync(data_, v_data,
                                     sizeof(Real)*num_rows_*num_cols_,
                                     cudaMemcpyHostToDevice,
                                     cudaStreamPerThread));
      } else {
        const Real *v_data = v.Data();
        for (MatrixIndexT r = 0; r < num_rows_; r++) {
          Real *row_data = RowData(r);
          CU_SAFE_CALL(cudaMemcpyAsync(row_data, v_data, sizeof(Real)*num_cols_,
                                       cudaMemcpyHostToDevice,
                                       cudaStreamPerThread));
          v_data += num_cols_;
        }
      }
      CU_SAFE_CALL(cudaStreamSynchronize(cudaStreamPerThread));
    } else if (v.Dim() == num_cols_) {
      dim3 dimGrid, dimBlock;
      GetBlockSizesForSimpleMatrixOperation(NumRows(), NumCols(),
                                            &dimGrid, &dimBlock);
      cuda_copy_rows_from_vec(dimGrid, dimBlock, this->data_, this->Dim(), v.Data());
      CU_SAFE_CALL(cudaGetLastError());
    } else {
      KALDI_ERR << "Wrong sized arguments";
    }
    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    Mat().CopyRowsFromVec(v);
  }
}

template<typename Real>
void CuMatrixBase<Real>::CopyColsFromVec(const CuVectorBase<Real> &rv) {
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;
    if (rv.Dim() == num_rows_ * num_cols_) {
      // treat rv as a matrix of the size (num_cols x num_rows_)
      // and use transposed copy to fill *this
      // see CuMatrixBase<Real>::CopyFromMat() for more detail of the impl
      MatrixDim rv_dim = { num_cols_, num_rows_, num_rows_ };
      const int32 warpSize = GPU_WARP_SIZE;
      dim3 dimBlock(warpSize, CU1DBLOCK / warpSize);
      dim3 dimGrid(n_blocks(rv_dim.cols, warpSize),
                   n_blocks(rv_dim.rows, warpSize));
      cuda_copy_from_mat_trans(dimGrid, dimBlock, data_, rv.Data(), Dim(),
                               rv_dim);
      CU_SAFE_CALL(cudaGetLastError());
    } else if (rv.Dim() == num_rows_) {
      // use 2D block (8x32) and large enough grid to cover matrix *this
      // dimBlock.x need to be at least warpSize for coalesced memory access.
      const int32 warpSize = GPU_WARP_SIZE;
      dim3 dimBlock(warpSize, CU1DBLOCK / warpSize);
      dim3 dimGrid(n_blocks(num_cols_, dimBlock.x),
                   n_blocks(num_rows_, dimBlock.y));
      cuda_copy_cols_from_vec(dimGrid, dimBlock, Data(), Dim(), rv.Data());
      CU_SAFE_CALL(cudaGetLastError());
    } else {
      KALDI_ERR<< "Wrong sized arguments";
    }
    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    Mat().CopyColsFromVec(rv.Vec());
  }
}


template<typename Real>
void CuMatrixBase<Real>::CopyColFromVec(const CuVectorBase<Real> &v,
                                        const MatrixIndexT col) {
  KALDI_ASSERT(v.Dim() == num_rows_ &&
               static_cast<UnsignedMatrixIndexT>(col) <
               static_cast<UnsignedMatrixIndexT>(num_cols_));
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;
    CU_SAFE_CALL(cudaMemcpy2DAsync(this->data_ + col, this->stride_ * sizeof(Real),
                                   v.Data(), sizeof(Real), sizeof(Real),
                                   v.Dim(), cudaMemcpyDeviceToDevice,
                                   cudaStreamPerThread));
    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    Mat().CopyColFromVec(v.Vec(), col);
  }
}

template<typename Real>
void CuMatrixBase<Real>::Heaviside(const CuMatrixBase<Real> &src) {
  KALDI_ASSERT(SameDim(*this, src));
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;
    dim3 dimGrid, dimBlock;
    GetBlockSizesForSimpleMatrixOperation(NumRows(), NumCols(),
                                          &dimGrid, &dimBlock);
    cuda_heaviside(dimGrid, dimBlock, this->data_, src.data_, this->Dim(),
                   src.Stride());
    CU_SAFE_CALL(cudaGetLastError());

    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
  #endif
  {
    Mat().Heaviside(src.Mat());
  }
}

template<typename Real>
void CuMatrixBase<Real>::Exp(const CuMatrixBase<Real> &src) {
  KALDI_ASSERT(SameDim(*this, src));
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;
    dim3 dimGrid, dimBlock;
    GetBlockSizesForSimpleMatrixOperation(NumRows(), NumCols(),
                                          &dimGrid, &dimBlock);
    cuda_exp(dimGrid, dimBlock, this->data_, src.data_, this->Dim(),
	     src.Stride());
    CU_SAFE_CALL(cudaGetLastError());

    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
  #endif
  {
    Mat().Exp(src.Mat());
  }
}

template<typename Real>
void CuMatrixBase<Real>::Log(const CuMatrixBase<Real> &src) {
  KALDI_ASSERT(SameDim(*this, src));
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    if (num_rows_ == 0) return;
    CuTimer tim;
    dim3 dimGrid, dimBlock;
    GetBlockSizesForSimpleMatrixOperation(NumRows(), NumCols(),
                                          &dimGrid, &dimBlock);

    cuda_log(dimGrid, dimBlock, this->data_, src.data_, this->Dim(),
	     src.Stride());
    CU_SAFE_CALL(cudaGetLastError());

    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
  #endif
  {
    Mat().Log(src.Mat());
  }
}

template<typename Real>
void CuMatrixBase<Real>::Pow(const CuMatrixBase<Real> &src, Real power) {
  KALDI_ASSERT(SameDim(*this, src));
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;
    dim3 dimGrid, dimBlock;
    GetBlockSizesForSimpleMatrixOperation(NumRows(), NumCols(),
                                          &dimGrid, &dimBlock);
    cuda_pow(dimGrid, dimBlock, this->data_, src.data_, power, this->Dim(),
	     src.Stride());
    CU_SAFE_CALL(cudaGetLastError());

    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
  #endif
  {
    Mat().Pow(src.Mat(), power);
  }
}

template<typename Real>
void CuMatrixBase<Real>::PowAbs(const CuMatrixBase<Real> &src, Real power, bool include_sign) {
  KALDI_ASSERT(SameDim(*this, src));
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;
    dim3 dimGrid, dimBlock;
    GetBlockSizesForSimpleMatrixOperation(NumRows(), NumCols(),
                                          &dimGrid, &dimBlock);
    cuda_pow_abs(dimGrid, dimBlock, this->data_, src.data_, power, include_sign,
		 this->Dim(), src.Stride());
    CU_SAFE_CALL(cudaGetLastError());
    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    Mat().PowAbs(src.Mat(), power, include_sign);
  }
}

template<typename Real>
void CuMatrixBase<Real>::ExpLimited(const CuMatrixBase<Real> &src, Real lower_limit, Real upper_limit) {
  KALDI_ASSERT(SameDim(*this, src));
  KALDI_ASSERT(upper_limit > lower_limit);
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;
    dim3 dimGrid, dimBlock;
    GetBlockSizesForSimpleMatrixOperation(NumRows(), NumCols(),
                                          &dimGrid, &dimBlock);
    cuda_exp_limited(dimGrid, dimBlock, this->data_, src.data_, lower_limit, upper_limit,
		     this->Dim(), src.Stride());
    CU_SAFE_CALL(cudaGetLastError());
    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    Mat().ExpLimited(src.Mat(), lower_limit, upper_limit);
  }
}


template<typename Real>
void CuMatrixBase<Real>::ExpSpecial(const CuMatrixBase<Real> &src) {
  KALDI_ASSERT(SameDim(*this, src));
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;
    dim3 dimGrid, dimBlock;
    GetBlockSizesForSimpleMatrixOperation(NumRows(), NumCols(),
                                          &dimGrid, &dimBlock);
    cuda_exp_special(dimGrid, dimBlock, this->data_, src.data_, Dim(), src.Stride());
    CU_SAFE_CALL(cudaGetLastError());
    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    Mat().ExpSpecial(src.Mat());
  }
}

template<typename Real>
void CuMatrixBase<Real>::Floor(const CuMatrixBase<Real> &src, Real floor_val) {
  KALDI_ASSERT(SameDim(*this, src));
#if HAVE_ACCEL == 1 && HAVE_CUDA != 1 && defined(HAVE_TRITON_ELEMENTWISE)
  if (std::is_same<Real, float>::value &&
      TritonFloor<float>(reinterpret_cast<CuMatrixBase<float>*>(this),
                         reinterpret_cast<const CuMatrixBase<float>&>(src),
                         static_cast<float>(floor_val))) return;
#endif
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;
    dim3 dimGrid, dimBlock;
    GetBlockSizesForSimpleMatrixOperation(NumRows(), NumCols(),
                                          &dimGrid, &dimBlock);
    cuda_floor(dimGrid, dimBlock, data_, src.data_, floor_val, this->Dim(), src.Stride());
    CU_SAFE_CALL(cudaGetLastError());
    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    Mat().Floor(src.Mat(), floor_val);
  }
}

template<typename Real>
void CuMatrixBase<Real>::Ceiling(const CuMatrixBase<Real> &src, Real ceiling_val) {
  KALDI_ASSERT(SameDim(*this, src));
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;
    dim3 dimGrid, dimBlock;
    GetBlockSizesForSimpleMatrixOperation(NumRows(), NumCols(),
                                          &dimGrid, &dimBlock);
    cuda_ceiling(dimGrid, dimBlock, this->data_, src.data_, ceiling_val, this->Dim(), src.Stride());
    CU_SAFE_CALL(cudaGetLastError());
    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    Mat().Ceiling(src.Mat(), ceiling_val);
  }
}


template<typename Real>
void VectorBase<Real>::CopyRowsFromMat(const CuMatrixBase<Real> &mat) {
  KALDI_ASSERT(dim_ == mat.NumCols() * mat.NumRows());
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;
    if (mat.Stride() == mat.NumCols()) {
      CU_SAFE_CALL(cudaMemcpyAsync(data_, mat.Data(), sizeof(Real)*dim_,
                   cudaMemcpyDeviceToHost, cudaStreamPerThread));
    } else {
      // we could definitely do better than the following.
      Real* vec_data = data_;
      for (MatrixIndexT r = 0; r < mat.NumRows(); r++) {
        CU_SAFE_CALL(cudaMemcpyAsync(vec_data, mat.RowData(r),
                     sizeof(Real) * mat.NumCols(), cudaMemcpyDeviceToHost,
                     cudaStreamPerThread));
        vec_data += mat.NumCols();
      }
    }
    CU_SAFE_CALL(cudaStreamSynchronize(cudaStreamPerThread));
    CuDevice::Instantiate().AccuProfile("CuVectorBase::CopyRowsFromMat", tim);
  } else
#endif
  {
    CopyRowsFromMat(mat.Mat());
  }
}

// Instantiate the template above.
template
void VectorBase<float>::CopyRowsFromMat(const CuMatrixBase<float> &mat);
template
void VectorBase<double>::CopyRowsFromMat(const CuMatrixBase<double> &mat);


template<typename Real>
void CuMatrixBase<Real>::CopyCols(const CuMatrixBase<Real> &src,
                                  const CuArrayBase<MatrixIndexT> &indices) {
#if HAVE_ACCEL == 1 && HAVE_CUDA != 1 && defined(HAVE_TRITON_COPY_OPS)
  if (std::is_same<Real, float>::value &&
      TritonCopyCols<float>(reinterpret_cast<CuMatrixBase<float>*>(this),
                            reinterpret_cast<const CuMatrixBase<float>&>(src),
                            indices)) return;
#endif
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    KALDI_ASSERT(indices.Dim() == NumCols());
    KALDI_ASSERT(NumRows() == src.NumRows());
    CuTimer tim;
    dim3 dimGrid, dimBlock;
    GetBlockSizesForSimpleMatrixOperation(NumRows(), NumCols(),
                                          &dimGrid, &dimBlock);
    cuda_copy_cols(dimGrid, dimBlock, data_, src.Data(), indices.Data(), Dim(), src.Stride());
    CU_SAFE_CALL(cudaGetLastError());
    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    Mat().CopyCols(src.Mat(), indices.Data());
  }
}


template<typename Real>
void CuMatrixBase<Real>::CopyRows(const CuMatrixBase<Real> &src,
                                  const CuArrayBase<MatrixIndexT> &indices) {
#if HAVE_ACCEL == 1 && HAVE_CUDA != 1 && defined(HAVE_TRITON_COPY_OPS)
  if (std::is_same<Real, float>::value &&
      TritonCopyRows<float>(reinterpret_cast<CuMatrixBase<float>*>(this),
                            reinterpret_cast<const CuMatrixBase<float>&>(src),
                            indices)) return;
#endif
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    KALDI_ASSERT(static_cast<MatrixIndexT>(indices.Dim()) == NumRows());
    KALDI_ASSERT(NumCols() == src.NumCols());

    CuTimer tim;
    dim3 dimGrid, dimBlock;
    GetBlockSizesForSimpleMatrixOperation(NumRows(), NumCols(),
                                          &dimGrid, &dimBlock);
    cuda_copy_rows(dimGrid, dimBlock, data_, src.Data(), indices.Data(),
                   Dim(), src.Stride());
    CU_SAFE_CALL(cudaGetLastError());
    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    Mat().CopyRows(src.Mat(), indices.Data());
  }
}

template<typename Real>
void CuMatrixBase<Real>::AddCols(const CuMatrixBase<Real> &src,
                                 const CuArrayBase<MatrixIndexT> &indices) {
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    KALDI_ASSERT(indices.Dim() == NumCols());
    KALDI_ASSERT(NumRows() == src.NumRows());
    CuTimer tim;
    dim3 dimGrid, dimBlock;
    GetBlockSizesForSimpleMatrixOperation(NumRows(), NumCols(),
                                          &dimGrid, &dimBlock);
    cuda_add_cols(dimGrid, dimBlock, data_, src.Data(), indices.Data(),
                  Dim(), src.Stride());
    CU_SAFE_CALL(cudaGetLastError());
    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    Mat().AddCols(src.Mat(), indices.Data());
  }
}

template<typename Real>
void CuMatrixBase<Real>::CopyRows(const CuArrayBase<const Real*> &src) {
  if (NumRows() == 0) return;
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    KALDI_ASSERT(static_cast<MatrixIndexT>(src.Dim()) == NumRows());
    CuTimer tim;
    dim3 dimBlock(CU2DBLOCK, CU2DBLOCK);
    dim3 dimGrid(n_blocks(num_cols_, CU2DBLOCK),
                 n_blocks(num_rows_, CU2DBLOCK));
    cuda_copy_rows(dimGrid, dimBlock, data_, src.Data(), Dim());
    CU_SAFE_CALL(cudaGetLastError());
    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    Mat().CopyRows(src.Data());
  }
}


template<typename Real>
void CuMatrixBase<Real>::CopyToRows(const CuArrayBase<Real*> &dst) const {
  if (NumRows() == 0) return;
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    KALDI_ASSERT(static_cast<MatrixIndexT>(dst.Dim()) == NumRows());

    CuTimer tim;
    dim3 dimBlock(CU2DBLOCK, CU2DBLOCK);
    dim3 dimGrid(n_blocks(num_cols_, CU2DBLOCK),
                 n_blocks(num_rows_, CU2DBLOCK));
    cuda_copy_to_rows(dimGrid, dimBlock, dst.Data(), data_, Dim());
    CU_SAFE_CALL(cudaGetLastError());
    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    Mat().CopyToRows(dst.Data());
  }
}


template<typename Real>
void CuMatrixBase<Real>::AddRows(Real alpha,
                                 const CuMatrixBase<Real> &src,
                                 const CuArrayBase<MatrixIndexT> &indexes) {
  if (NumRows() == 0) return;
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    KALDI_ASSERT(static_cast<MatrixIndexT>(indexes.Dim()) == NumRows());
    KALDI_ASSERT(src.NumCols() == NumCols());
    CuTimer tim;
    dim3 dimGrid, dimBlock;
    GetBlockSizesForSimpleMatrixOperation(NumRows(), NumCols(),
                                          &dimGrid, &dimBlock);
    cuda_add_rows(dimGrid, dimBlock, alpha,
                  data_, src.Data(), indexes.Data(), Dim(), src.Stride());
    CU_SAFE_CALL(cudaGetLastError());
    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    Mat().AddRows(alpha, src.Mat(), indexes.Data());
  }
}

template<typename Real>
void CuMatrixBase<Real>::MulRows(const CuMatrixBase<Real> &src,
                                 const CuArrayBase<MatrixIndexT> &indexes) {
  if (NumRows() == 0) return;
  KALDI_ASSERT(static_cast<MatrixIndexT>(indexes.Dim()) == NumRows());
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    KALDI_ASSERT(src.NumCols() == NumCols());
    CuTimer tim;
    dim3 dimGrid, dimBlock;
    GetBlockSizesForSimpleMatrixOperation(NumRows(), NumCols(),
                                          &dimGrid, &dimBlock);
    cuda_mul_rows(dimGrid, dimBlock,
                  data_, src.Data(), indexes.Data(), Dim(), src.Stride());
    CU_SAFE_CALL(cudaGetLastError());
    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    MatrixBase<Real> &this_mat(Mat());
    const MatrixBase<Real> &src_mat(src.Mat());
    int32 num_rows = NumRows();
    const MatrixIndexT *index_ptr = indexes.Data();
    for (int32 r = 0; r < num_rows; r++) {
      int32 src_r = index_ptr[r];
      if (src_r < 0)
        continue;
      SubVector<Real> this_row(this_mat, r),
          src_row(src_mat, src_r);
      this_row.MulElements(src_row);
    }
  }
}



template<typename Real>
void CuMatrixBase<Real>::AddRows(Real alpha, const CuArrayBase<const Real*> &src) {
  if (NumRows() == 0) return;
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    KALDI_ASSERT(static_cast<MatrixIndexT>(src.Dim()) == NumRows());
    CuTimer tim;
    dim3 dimGrid, dimBlock;
    GetBlockSizesForSimpleMatrixOperation(NumRows(), NumCols(),
                                          &dimGrid, &dimBlock);
    cuda_add_rows(dimGrid, dimBlock, alpha, data_, src.Data(), Dim());
    CU_SAFE_CALL(cudaGetLastError());
    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    Mat().AddRows(alpha, src.Data());
  }
}


template<typename Real>
void CuMatrixBase<Real>::AddToRows(Real alpha,
                                   const CuArrayBase<Real*> &dst) const {
  if (NumRows() == 0) return;
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    KALDI_ASSERT(static_cast<MatrixIndexT>(dst.Dim()) == NumRows());
    CuTimer tim;
    dim3 dimGrid, dimBlock;
    GetBlockSizesForSimpleMatrixOperation(NumRows(), NumCols(),
                                          &dimGrid, &dimBlock);
    cuda_add_to_rows(dimGrid, dimBlock, alpha, dst.Data(), data_, Dim());
    CU_SAFE_CALL(cudaGetLastError());
    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    Mat().AddToRows(alpha, dst.Data());
  }
}


template<typename Real>
void CuMatrixBase<Real>::AddToRows(Real alpha,
                                   const CuArrayBase<MatrixIndexT> &indexes,
                                   CuMatrixBase<Real> *dst) const {
  if (NumRows() == 0) return;
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    KALDI_ASSERT(static_cast<MatrixIndexT>(indexes.Dim()) == NumRows());
    KALDI_ASSERT(dst->NumCols() == NumCols());
    CuTimer tim;
    dim3 dimGrid, dimBlock;
    GetBlockSizesForSimpleMatrixOperation(NumRows(), NumCols(),
                                          &dimGrid, &dimBlock);
    cuda_add_to_rows(dimGrid, dimBlock, alpha, dst->Data(), data_, indexes.Data(), Dim(), dst->Stride());
    CU_SAFE_CALL(cudaGetLastError());
    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    Mat().AddToRows(alpha, indexes.Data(), &(dst->Mat()));
  }
}


template<typename Real>
void CuMatrixBase<Real>::SumColumnRanges(const CuMatrixBase<Real> &src,
                                         const CuArrayBase<Int32Pair> &indices) {
  KALDI_ASSERT(static_cast<MatrixIndexT>(indices.Dim()) == NumCols());
  KALDI_ASSERT(NumRows() == src.NumRows());
  if (NumRows() == 0) return;
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;
    dim3 dimGrid, dimBlock;
    GetBlockSizesForSimpleMatrixOperation(NumRows(), NumCols(),
                                          &dimGrid, &dimBlock);
    cuda_sum_column_ranges(dimGrid, dimBlock, data_, Dim(), src.Data(),
                           src.Dim(), indices.Data());
    CU_SAFE_CALL(cudaGetLastError());
    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    // The non-CUDA reference loop accesses the raw buffers directly rather
    // than through Mat().  On resident MLU storage the producer may have
    // written the device copy, so make that result visible before reading it
    // and mark the destination host copy authoritative after the loop.
    this->EnsureHost();
    src.EnsureHost();
    this->MarkHostDirty();
    int32 num_rows = this->num_rows_, num_cols = this->num_cols_,
       this_stride = this->stride_, src_stride = src.stride_;
    Real *data = this->data_;
    const Real *src_data = src.data_;
    const Int32Pair *indices_data = indices.Data();
    for (int32 row = 0; row < num_rows; row++) {
      for (int32 col = 0; col < num_cols; col++) {
        int32 start_col = indices_data[col].first,
                end_col = indices_data[col].second;
        Real sum = 0.0;
        for (int32 src_col = start_col; src_col < end_col; src_col++)
          sum += src_data[row * src_stride + src_col];
        data[row * this_stride + col] = sum;
      }
    }
  }
}


template<typename Real>
void CuMatrixBase<Real>::AddRowRanges(const CuMatrixBase<Real> &src,
                                      const CuArrayBase<Int32Pair> &indexes) {
  KALDI_ASSERT(static_cast<MatrixIndexT>(indexes.Dim()) == NumRows());
  KALDI_ASSERT(src.NumCols() == NumCols());
  if (NumRows() == 0) return;
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;
    dim3 dimGrid, dimBlock;
    GetBlockSizesForSimpleMatrixOperation(NumRows(), NumCols(),
                                          &dimGrid, &dimBlock);
    cuda_add_row_ranges(dimGrid, dimBlock,
                        data_, Dim(), src.Data(), src.Dim(), indexes.Data());
    CU_SAFE_CALL(cudaGetLastError());
    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  { // Implement here for the CPU..
    // This reference implementation reads and writes the raw host buffers.
    // Synchronize resident producers first (SetZero/CopyRows/GEMM may have
    // left the device copy authoritative), then invalidate the destination's
    // device copy after updating its host storage.
    this->EnsureHost();
    src.EnsureHost();
    this->MarkHostDirty();
    int32 num_rows = this->num_rows_, num_cols = this->num_cols_,
          this_stride = this->stride_, src_stride = src.stride_;
    Real *data = this->data_;
    const Real *src_data = src.data_;
    const Int32Pair *indexes_data = indexes.Data();
    for (int32 row = 0; row < num_rows; row++) {
      int32 start_row = indexes_data[row].first,
          end_row = indexes_data[row].second;
      for (int32 col = 0; col < num_cols; col++) {
        Real sum = 0.0;
        for (int32 src_row = start_row; src_row < end_row; src_row++)
          sum += src_data[src_row * src_stride + col];
        data[row * this_stride + col] += sum;
      }
    }
  }
}


template<typename Real>
void CuMatrixBase<Real>::CopyLowerToUpper() {
  KALDI_ASSERT(num_cols_ == num_rows_);
  if (num_rows_ == 0) return;
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;
    dim3 dimBlock(CU2DBLOCK, CU2DBLOCK);
    int32 dim = num_rows_;
    dim3 dimGrid(n_blocks(dim, CU2DBLOCK),
                 n_blocks(dim, CU2DBLOCK));
    cuda_copy_low_upp(dimGrid, dimBlock, data_, Dim());
    CU_SAFE_CALL(cudaGetLastError());
    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    Mat().CopyLowerToUpper();
  }
}

template<typename Real>
void CuMatrixBase<Real>::CopyUpperToLower() {
  KALDI_ASSERT(num_cols_ == num_rows_);
  if (num_rows_ == 0) return;
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;
    int32 dim = this->num_rows_;
    dim3 dimBlock(CU2DBLOCK, CU2DBLOCK);
    dim3 dimGrid(n_blocks(dim, CU2DBLOCK),
                 n_blocks(dim, CU2DBLOCK));
    cuda_copy_upp_low(dimGrid, dimBlock, data_, Dim());
    CU_SAFE_CALL(cudaGetLastError());
    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    Mat().CopyUpperToLower();
  }
}


template<typename Real>
Real CuMatrixBase<Real>::Sum() const {
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    KALDI_ASSERT(num_rows_ > 0 && num_cols_ > 0);
    CuTimer tim;

    CuVector<Real> col_sum(num_rows_, kUndefined);
    cuda_sum_mat_cols(num_rows_, CU1DBLOCK, col_sum.Data(), data_, Dim());
    Real ans = col_sum.Sum();

    CuDevice::Instantiate().AccuProfile(__func__, tim);
    return ans;
  } else
#endif
  {
    return Mat().Sum();
  }
}


template<typename Real>
Real CuMatrixBase<Real>::Max() const {
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    KALDI_ASSERT(num_rows_ > 0 && num_cols_ > 0);
    CuTimer tim;

    CuVector<Real> col_max(num_rows_, kUndefined);
    cuda_max_mat_cols(num_rows_, CU1DBLOCK, col_max.Data(), data_, Dim());
    Real ans = col_max.Max();

    CuDevice::Instantiate().AccuProfile(__func__, tim);
    return ans;
  } else
#endif
  {
    return Mat().Max();
  }
}


template<typename Real>
Real CuMatrixBase<Real>::Min() const {
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    KALDI_ASSERT(num_rows_ > 0 && num_cols_ > 0);
    CuTimer tim;

    CuVector<Real> col_min(num_rows_, kUndefined);
    cuda_min_mat_cols(num_rows_, CU1DBLOCK, col_min.Data(), data_, Dim());
    Real ans = col_min.Min();

    CuDevice::Instantiate().AccuProfile(__func__, tim);
    return ans;
  } else
#endif
  {
    return Mat().Min();
  }
}


template<typename Real>
Real CuMatrixBase<Real>::Trace(bool check_square) const {
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;
    if (check_square) KALDI_ASSERT(this->num_rows_ == this->num_cols_);
    MatrixIndexT dim = std::min(this->num_rows_, this->num_cols_);
    CuVector<Real> tmp(1, kUndefined); // for result.
    int dimBlock(CU1DBLOCK);
    int dimGrid = 1;// only 1 block here. we have loops in each thread  //(n_blocks(dim_, CU1DBLOCK));
    cuda_vec_sum(dimGrid, dimBlock, data_, tmp.Data(), dim, Stride() + 1);
    CU_SAFE_CALL(cudaGetLastError());
    CuDevice::Instantiate().AccuProfile("CuVectorBase::Sum", tim);
    return tmp(0);
  } else
#endif
  {
    return Mat().Trace(check_square);
  }
}

template <typename Real>
void CuMatrixBase<Real>::CopyFromGeneralMat(const GeneralMatrix &src,
                                            MatrixTransposeType trans) {
  switch (src.Type()) {
    case kFullMatrix: {
      const Matrix<BaseFloat> &src_full_mat = src.GetFullMatrix();
      this->CopyFromMat(src_full_mat, trans);
      return;
    }
    case kCompressedMatrix: {
      Matrix<BaseFloat> mat;
      src.GetMatrix(&mat);
      this->CopyFromMat(mat, trans);
      return;
    }
    case kSparseMatrix: {
      const SparseMatrix<BaseFloat> &smat = src.GetSparseMatrix();
#if HAVE_CUDA == 1
      if (CuDevice::Instantiate().Enabled()) {
        // only take this branch if we're actually using CUDA, or it would
        // entail a wasteful copy of the sparse matrix.
        CuSparseMatrix<BaseFloat> cu_smat(smat);
        cu_smat.CopyToMat(this, trans);
        return;
      }
#endif
      smat.CopyToMat(&(Mat()), trans);
      return;
    }
    default:
      KALDI_ERR << "Invalid GeneralMatrix type.";
  }
}



template<typename Real>
void CuMatrixBase<Real>::SetRandn() {
  if (num_rows_ == 0) return;
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    if (kaldi::UseTritonBackend()) {
      Matrix<Real> cpu_rand(num_rows_, num_cols_, kUndefined);
      cpu_rand.SetRandn();
      CopyFromMat(cpu_rand);
      return;
    }
    CuRand<Real> tmp;
    tmp.RandGaussian(this);
  } else
#endif
  {
    Mat().SetRandn();
  }
}

template<typename Real>
void CuMatrixBase<Real>::SetRandUniform() {
  if (num_rows_ == 0) return;
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuRand<Real> tmp;
    tmp.RandUniform(this);
  } else
#endif
  {
    Mat().SetRandUniform();
  }
}

template<typename Real>
void Matrix<Real>::Swap(CuMatrix<Real> *mat) { mat->Swap(this); }
// instantiate the template above.
template void Matrix<float>::Swap(CuMatrix<float> *mat);
template void Matrix<double>::Swap(CuMatrix<double> *mat);

/// Copy constructor from another type.
template<typename Real>
template<typename OtherReal>
CuMatrix<Real>::CuMatrix(const CuMatrixBase<OtherReal> & M,
                         MatrixTransposeType trans) : CuMatrixBase<Real>() {

  if (trans == kNoTrans) {
    Resize(M.NumRows(), M.NumCols());
    this->CopyFromMat(M);
  } else {
    Resize(M.NumCols(), M.NumRows());
    this->CopyFromMat(M, kTrans);
  }
}

// Instantiate this constructor for float->double and double->float.
template
CuMatrix<float>::CuMatrix(const CuMatrixBase<double> & M,
                          MatrixTransposeType trans);
template
CuMatrix<double>::CuMatrix(const CuMatrixBase<float> & M,
                           MatrixTransposeType trans);


template<typename Real>
void CuMatrix<Real>::Transpose() {
  if (this->num_rows_ == 0)
    return;
  // Copy and swap for all cases.
  // No need for a separate kernel of squared matrix in-place transpose.
  // It has the same possible peak performance as copy_transpose,
  // if allocate/deallocate overhead can be ignored.
  CuMatrix<Real> tmp(*this, kTrans);
  this->Swap(&tmp);
}


// Version of AddMatMat where 2nd argument is of type CuBlockMatrix.
// Caution:
template<typename Real>
void CuMatrixBase<Real>::AddMatBlock(
    Real alpha,
    const CuMatrixBase<Real> &A, MatrixTransposeType transA,
    const CuBlockMatrix<Real> &B, MatrixTransposeType transB,
    Real beta) {
  // Check dimensions
  int32 A_num_rows = A.NumRows(), A_num_cols = A.NumCols(),
      A_row_stride = A.Stride(), A_col_stride = 1,
      B_num_rows = B.NumRows(), B_num_cols = B.NumCols();
  if (transA == kTrans) {
    std::swap(A_num_rows, A_num_cols);
    std::swap(A_row_stride, A_col_stride);
  }
  if (transB == kTrans) {
    std::swap(B_num_rows, B_num_cols);
  }
  // At this point the {A,B}_{rows,cols} variables are
  // after any transposition.
  KALDI_ASSERT(NumRows() == A_num_rows && NumCols() == B_num_cols);
  KALDI_ASSERT(A_num_cols == B_num_rows);
  int32 B_num_blocks = B.NumBlocks();

  if (num_rows_ == 0) return;
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;
    if (kaldi::UseTritonBackend()) {
      // The Triton AddMatBlock wrapper does not yet match the dense AddMatMat
      // reference in the official block-matrix system test.  Native CUDA
      // fallback is not valid for backend=triton, so compute this case with
      // the CPU dense reference until the Triton block wrapper is fixed.
      Matrix<Real> this_cpu(*this), a_cpu(A);
      Matrix<Real> b_cpu(B.NumRows(), B.NumCols(), kSetZero);
      MatrixIndexT row_offset = 0, col_offset = 0;
      for (int32 b = 0; b < B_num_blocks; ++b) {
        const CuSubMatrix<Real> block = B.Block(b);
        Matrix<Real> block_cpu(block);
        SubMatrix<Real> dst(b_cpu, row_offset, block.NumRows(),
                            col_offset, block.NumCols());
        dst.CopyFromMat(block_cpu);
        row_offset += block.NumRows();
        col_offset += block.NumCols();
      }
      this_cpu.AddMatMat(alpha, a_cpu, transA, b_cpu, transB, beta);
      this->CopyFromMat(this_cpu);
      CuDevice::Instantiate().AccuProfile(__func__, tim);
      return;
    }
    MatrixDim this_dim = Dim();

    dim3 dimBlock(CU2DBLOCK, CU2DBLOCK);
    // (x,y) indices will be (row of *this, block of B)
    dim3 dimGrid(n_blocks(num_rows_, CU2DBLOCK),
                 n_blocks(B_num_blocks, CU2DBLOCK));

    // caution: the use of x as the row-index is not good, but
    // this code is not much used, so I'm not updating it.a
    cuda_add_mat_blockmat(dimGrid, dimBlock, data_, this_dim, A.Data(),
                          A_num_rows, A_num_cols, A_row_stride, A_col_stride,
                          B.CuData(), B_num_blocks, alpha, beta,
                          (transB == kTrans ? 1 : 0));

    CU_SAFE_CALL(cudaGetLastError());

    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    // "row_offset" and "col_offset" are offsets into B (or into B^T, if
    // transB == kTrans).
    int32 row_offset = 0, col_offset = 0;
    for (int32 b = 0; b < B_num_blocks; b++) {
      const CuSubMatrix<Real> this_block = B.Block(b);
      int32 this_num_rows = this_block.NumRows(),
          this_num_cols = this_block.NumCols();
      if (transB == kTrans) std::swap(this_num_rows, this_num_cols);
      CuSubMatrix<Real> this_part(*this, 0, num_rows_,
                                  col_offset, this_num_cols);
      CuSubMatrix<Real> A_part = (transA == kNoTrans ?
                                  CuSubMatrix<Real>(A, 0, num_rows_,
                                                    row_offset, this_num_rows) :
                                  CuSubMatrix<Real>(A, row_offset, this_num_rows,
                                                    0, num_rows_));
      this_part.AddMatMat(alpha, A_part, transA, this_block, transB, beta);
      row_offset += this_num_rows;
      col_offset += this_num_cols;
    }
    // Note: the values being compared below are all after applying any
    // transposition to B.
    KALDI_ASSERT(row_offset == B_num_rows && col_offset == B_num_cols);
  }
}

template<typename Real>
void CuMatrixBase<Real>::AddElements(Real alpha,
                                     const std::vector<MatrixElement<Real> >& input) {
  // Checks the dimension.
  MatrixIndexT num_rows = this->num_rows_, num_cols = this->num_cols_;
  for (int32 i = 0; i < input.size(); ++i) {
    KALDI_ASSERT(input[i].row < num_rows && input[i].row >= 0 &&
                 input[i].column < num_cols && input[i].column >= 0);
  }
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    void *addr = CuDevice::Instantiate().Malloc(input.size() * sizeof(MatrixElement<Real>));
    CU_SAFE_CALL(cudaMemcpyAsync(addr, input.data(),
                                 input.size() * sizeof(MatrixElement<Real>),
                                 cudaMemcpyHostToDevice, cudaStreamPerThread));

    CuTimer tim;
    int dimBlock(CU1DBLOCK);
    int dimGrid(n_blocks(input.size(), CU1DBLOCK));

    cuda_matrix_add_elements(dimGrid, dimBlock, this->data_, this->Dim(),
                             alpha, (MatrixElement<Real>*)addr, input.size());
    CU_SAFE_CALL(cudaGetLastError());
    CuDevice::Instantiate().Free(addr);
    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    for (int32 i = 0; i < input.size(); i++) {
      (*this)(input[i].row, input[i].column) += alpha * input[i].weight;
    }
  }
}

template<typename Real>
void CuMatrixBase<Real>::AddElements(Real alpha, const CuArrayBase<Int32Pair> &indexes,
                                     const Real *input) {
  if (indexes.Dim() == 0) return;
  KALDI_ASSERT(input != NULL);

#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;
    CuVector<Real> tmp_vec(indexes.Dim(), kUndefined);
    CU_SAFE_CALL(cudaMemcpyAsync(tmp_vec.Data(), input,
                                 indexes.Dim() * sizeof(Real),
                                 cudaMemcpyHostToDevice, cudaStreamPerThread));

    int dimBlock(CU1DBLOCK);
    int dimGrid = n_blocks(indexes.Dim(), CU1DBLOCK);
    cuda_matrix_add_indexed_values(dimGrid, dimBlock, this->Dim(), alpha,
                                   indexes.Data(), tmp_vec.Data(), indexes.Dim(), this->data_);
    CU_SAFE_CALL(cudaGetLastError());
    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    MatrixIndexT num_rows = this->num_rows_, num_cols = this->num_cols_;
    const Int32Pair *index = indexes.Data();
    for (int32 i = 0; i < indexes.Dim(); i++) {
      KALDI_ASSERT(index[i].first < num_rows && index[i].first >= 0 &&
                   index[i].second < num_cols && index[i].second >= 0);
      (*this)(index[i].first, index[i].second) += alpha * input[i];
    }
  }
}

template<typename Real>
void CuMatrixBase<Real>::AddToElements(Real alpha, const CuArrayBase<int32> &elements) {
  KALDI_ASSERT(elements.Dim() == NumRows());
#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;

    dim3 dimBlock(CU1DBLOCK);
    dim3 dimGrid(n_blocks(NumRows(), CU1DBLOCK));

    cuda_matrix_add_to_elements(dimGrid, dimBlock, alpha, data_, Dim(), elements.Data());
    CU_SAFE_CALL(cudaGetLastError());
    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    MatrixBase<Real> &this_mat = this->Mat();
    const int32* row_to_col = elements.Data();
    for (int32 r = 0; r < this_mat.NumRows(); r++) {
      KALDI_ASSERT(row_to_col[r] >= -1);
      if (row_to_col[r] >= 0)
        this_mat(r, row_to_col[r]) += alpha;
    }
  }
}

template<typename Real>
void CuMatrixBase<Real>::Lookup(const std::vector<Int32Pair> &indices,
                                Real *output) const {
  // Checks the dimension.
  MatrixIndexT num_rows = this->num_rows_, num_cols = this->num_cols_;
  for (int32 i = 0; i < indices.size(); ++i) {
    KALDI_ASSERT(indices[i].first < num_rows && indices[i].first >= 0 &&
                 indices[i].second < num_cols && indices[i].second >= 0);
  }
  if (indices.size() == 0) return;
  KALDI_ASSERT(output != NULL);

#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuArray<Int32Pair> cuda_indices(indices);
    Lookup(cuda_indices, output);
  } else
#endif
  {
    for (int32 i = 0; i < indices.size(); i++) {
      output[i] = (*this)(indices[i].first, indices[i].second);
    }
  }
}

template<typename Real>
void CuMatrixBase<Real>::Lookup(const CuArrayBase<Int32Pair> &indices,
                                Real *output) const {
  int32 num_elements = indices.Dim();
  if (num_elements == 0) return;
  KALDI_ASSERT(output != NULL);

#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuArray<Real> cuda_output(num_elements);
    CuTimer tim;
    dim3 dimBlock(CU1DBLOCK, 1);
    dim3 dimGrid(n_blocks(num_elements, CU1DBLOCK), 1);

    cuda_matrix_lookup(dimGrid, dimBlock, this->data_, this->Dim(),
                       indices.Data(), num_elements, cuda_output.Data());
    CU_SAFE_CALL(cudaGetLastError());

    cuda_output.CopyToHost(output);
    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    MatrixIndexT num_rows = this->num_rows_, num_cols = this->num_cols_;
    const Int32Pair *index = indices.Data();
    for (int32 i = 0; i < num_elements; i++) {
      KALDI_ASSERT(index[i].first < num_rows && index[i].first >= 0 &&
                   index[i].second < num_cols && index[i].second >= 0);
      output[i] = (*this)(index[i].first, index[i].second);
    }
  }
}


template<typename Real>
void CuMatrixBase<Real>::EqualElementMask(const CuMatrixBase<Real> &mat, CuMatrix<Real> *mask) const {
  // Check the inputs:
  KALDI_ASSERT(mat.NumRows() == NumRows() && mat.NumCols() == NumCols());
  KALDI_ASSERT(mask != NULL);
  // Resizes the output matrix:
  mask->Resize(NumRows(), NumCols(), kSetZero);

#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;
    dim3 dimGrid, dimBlock;
    GetBlockSizesForSimpleMatrixOperation(NumRows(), NumCols(),
                                          &dimGrid, &dimBlock);
    cuda_equal_element_mask(dimGrid, dimBlock, this->data_, mat.Data(),
                            mask->Data(), this->Dim(), mat.Stride(),
                            mask->Stride());
    CU_SAFE_CALL(cudaGetLastError());

    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    for (int32 r = 0; r < NumRows(); r++) {
      for (int32 c = 0; c < NumCols(); c++) {
        (*mask)(r,c) = ((*this)(r,c) ==  mat(r,c) ? 1.0 : 0.0);
      }
    }
  }
}


/**
 * Print the matrix to stream
 */
template<typename Real>
std::ostream &operator << (std::ostream &out, const CuMatrixBase<Real> &mat) {
  Matrix<Real> temp(mat.NumRows(), mat.NumCols());
  mat.CopyToMat(&temp);
  out << temp;
  return out;
}
// instantiate the template
template
std::ostream &operator << (std::ostream &out, const CuMatrixBase<float> &mat);
template
std::ostream &operator << (std::ostream &out, const CuMatrixBase<double> &mat);


// Instantiate classes CuMatrix and CuMatrixBase for float and double.
template class CuMatrix<float>;
template class CuMatrix<double>;
template class CuMatrixBase<float>;
template class CuMatrixBase<double>;







} // namespace kaldi
