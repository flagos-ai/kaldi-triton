// cudafeatbin/triton-dispatch-probe.cc
//
// A minimal C++ runtime probe for proving Kaldi Dispatch -> Triton AOT ->
// GPU kernel execution with Nsight Systems.

#include <sys/stat.h>
#include <unistd.h>

#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "base/io-funcs.h"
#include "base/kaldi-common.h"
#include "chain/chain-denominator.h"
#include "chain/chain-training.h"
#include "cudadecoder/cuda-decoder.h"
#include "cudamatrix/cu-block-matrix.h"
#include "cudamatrix/cu-common.h"
#include "cudamatrix/cu-compressed-matrix.h"
#include "cudamatrix/cu-device.h"
#include "cudamatrix/cu-kernels.h"
#include "cudamatrix/cu-math.h"
#include "cudamatrix/cu-matrix.h"
#include "cudamatrix/cu-packed-matrix.h"
#include "cudamatrix/cu-sp-matrix.h"
#include "cudamatrix/cu-tp-matrix.h"
#include "cudamatrix/cu-vector.h"
#include "cudafeat/feature-online-batched-cmvn-cuda.h"
#include "cudafeat/feature-online-batched-ivector-cuda-kernels.h"
#include "cudafeat/feature-online-batched-spectral-cuda.h"
#include "cudafeat/feature-online-cmvn-cuda.h"
#include "cudafeat/feature-spectral-cuda.h"
#include "cudafeat/online-ivector-feature-cuda.h"
#include "cudafeat/lane-desc.h"
#include "gmm/diag-gmm.h"
#include "gmm/full-gmm.h"
#include "ivector/ivector-extractor.h"
#include "matrix/matrix-lib.h"
#include "fst/fstlib.h"
#include "online2/online-ivector-feature.h"
#include "triton/generated/chain/triton_chain_hmm.h"
#include "util/common-utils.h"
#include "util/kaldi-io.h"

namespace kaldi {
namespace {

class ScopedNvtxRange {
 public:
  explicit ScopedNvtxRange(const char *name) { nvtxRangePushA(name); }
  ~ScopedNvtxRange() { nvtxRangePop(); }
};

std::string JoinPath(const std::string &a, const std::string &b) {
  if (a.empty() || a == ".") return b;
  if (a.back() == '/') return a + b;
  return a + "/" + b;
}

void EnsureDir(const std::string &dir) {
  if (dir.empty()) return;
  std::string current;
  if (!dir.empty() && dir[0] == '/') current = "/";
  std::stringstream ss(dir);
  std::string part;
  while (std::getline(ss, part, '/')) {
    if (part.empty()) continue;
    current = JoinPath(current, part);
    struct stat st;
    if (stat(current.c_str(), &st) == 0) {
      KALDI_ASSERT(S_ISDIR(st.st_mode));
      continue;
    }
    if (mkdir(current.c_str(), 0755) != 0 && errno != EEXIST) {
      KALDI_ERR << "Failed to create directory: " << current
                << ", errno=" << errno;
    }
  }
}

void WriteTextFile(const std::string &path, const std::string &contents) {
  std::ofstream os(path.c_str());
  if (!os.good()) {
    KALDI_ERR << "Failed to open file for writing: " << path;
  }
  os << contents;
}

void InitRandDiagGmmLocal(int32 dim, int32 num_comp, DiagGmm *gmm) {
  Vector<BaseFloat> weights(num_comp);
  Matrix<BaseFloat> means(num_comp, dim), inv_vars(num_comp, dim);
  for (int32 m = 0; m < num_comp; ++m) {
    weights(m) = Exp(RandGauss());
    for (int32 d = 0; d < dim; ++d) {
      means(m, d) = RandGauss() / (1 + d);
      inv_vars(m, d) = Exp(RandGauss() / (1 + d)) + 1.0e-2;
    }
  }
  weights.Scale(1.0 / weights.Sum());
  gmm->Resize(num_comp, dim);
  gmm->SetWeights(weights);
  gmm->SetInvVarsAndMeans(inv_vars, means);
  gmm->ComputeGconsts();
}

void RandPosdefSpMatrixLocal(int32 dim, SpMatrix<BaseFloat> *matrix) {
  Matrix<BaseFloat> tmp(dim, dim);
  while (true) {
    tmp.SetRandn();
    if (tmp.Cond() < 100) break;
  }
  matrix->AddMat2(1.0, tmp, kNoTrans, 0.0);
  TpMatrix<BaseFloat> chol(dim);
  chol.Cholesky(*matrix);
}

void InitRandFullGmmLocal(int32 dim, int32 num_comp, FullGmm *gmm) {
  Vector<BaseFloat> weights(num_comp);
  Matrix<BaseFloat> means(num_comp, dim);
  std::vector<SpMatrix<BaseFloat> > invcovars(num_comp);
  BaseFloat tot_weight = 0.0;
  for (int32 m = 0; m < num_comp; ++m) {
    invcovars[m].Resize(dim);
    weights(m) = RandUniform() + 1.0e-2;
    tot_weight += weights(m);
    for (int32 d = 0; d < dim; ++d) means(m, d) = RandGauss();
    RandPosdefSpMatrixLocal(dim, &invcovars[m]);
    invcovars[m].InvertDouble();
  }
  weights.Scale(1.0 / tot_weight);
  gmm->Resize(num_comp, dim);
  gmm->SetWeights(weights);
  gmm->SetInvCovarsAndMeans(invcovars, means);
  gmm->ComputeGconsts();
}

void RunMatCopyExtProbe() {
  ScopedNvtxRange range("Module::mat_copy_ext");
  dim3 dummy_grid(1, 1, 1), dummy_block(1, 1, 1);

  {
    ScopedNvtxRange op("Dispatch::cuda_copy_from_mat");
    CuMatrix<float> src(16, 24), dst(16, 24);
    src.SetRandn();
    dst.SetZero();
    cuda_copy_from_mat(dummy_grid, dummy_block, dst.Data(), src.Data(),
                       dst.Dim(), src.Dim());
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::cuda_copy_from_mat_trans");
    CuMatrix<float> src(10, 7), dst(7, 10);
    src.SetRandn();
    dst.SetZero();
    cuda_copy_from_mat_trans(dummy_grid, dummy_block, dst.Data(), src.Data(),
                             dst.Dim(), src.Dim());
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::cuda_add_mat_trans");
    CuMatrix<float> src(11, 9), dst(9, 11);
    src.SetRandn();
    dst.SetRandn();
    cuda_add_mat(dummy_grid, dummy_block, 1.0f, src.Data(), dst.Data(),
                 dst.Dim(), src.Stride(), 1);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::cuda_add_mat_blocks");
    CuMatrix<float> src(12, 20), dst(4, 5);
    src.SetRandn();
    dst.SetZero();
    cuda_add_mat_blocks(dummy_grid, dummy_block, 1.0f, src.Data(), 3, 4,
                        dst.Data(), dst.Dim(), src.Stride(), 0);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::cuda_add_mat_blocks_trans");
    CuMatrix<float> src(15, 12), dst(3, 5);
    src.SetRandn();
    dst.SetZero();
    cuda_add_mat_blocks(dummy_grid, dummy_block, 1.0f, src.Data(), 3, 4,
                        dst.Data(), dst.Dim(), src.Stride(), 1);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::cuda_add_mat_repeated");
    CuMatrix<float> src(2, 3), dst(4, 6);
    src.SetRandn();
    dst.SetZero();
    cuda_add_mat_repeated(dummy_grid, dummy_block, 0.75f, src.Data(), src.Dim(),
                          dst.Data(), dst.Dim());
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::cuda_mat_copy_range_clamped");
    CuMatrix<float> src(10, 8), dst(6, 8);
    src.SetRandn();
    dst.SetZero();
    cuda_mat_copy_range_clamped(-2, 4, 8, src.Data(), src.Stride(), 0, 9,
                                dst.Data(), dst.Stride());
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::cuda_batched_copy_mats");
    CuMatrix<float> src1(4, 8), src2(5, 7);
    CuMatrix<float> dst1(4, 8), dst2(5, 7);
    src1.SetRandn();
    src2.SetRandn();
    dst1.SetZero();
    dst2.SetZero();
    int32 num_rows[2] = {4, 5}, num_cols[2] = {8, 7};
    int32 ldi[2] = {src1.Stride(), src2.Stride()};
    int32 ldo[2] = {dst1.Stride(), dst2.Stride()};
    const float *inputs[2] = {src1.Data(), src2.Data()};
    float *outputs[2] = {dst1.Data(), dst2.Data()};
    cuda_batched_copy_mats(2, num_rows, num_cols, inputs, ldi, outputs, ldo);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::cuda_add_mat_blockmat");
    std::vector<CuMatrix<float> > blocks(1);
    blocks[0].Resize(5, 6);
    blocks[0].SetRandn();
    CuBlockMatrix<float> block_matrix(blocks);
    CuMatrix<float> A(8, 5), C(8, 6);
    A.SetRandn();
    C.SetRandn();
    C.AddMatBlock(1.0f, A, kNoTrans, block_matrix, kNoTrans, 0.5f);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::cuda_add_mat_blockmat_trans");
    std::vector<CuMatrix<float> > blocks(1);
    blocks[0].Resize(4, 5);
    blocks[0].SetRandn();
    CuBlockMatrix<float> block_matrix(blocks);
    CuMatrix<float> A(8, 5), C(8, 4);
    A.SetRandn();
    C.SetRandn();
    C.AddMatBlock(1.0f, A, kNoTrans, block_matrix, kTrans, 0.5f);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::cuda_block_add_mat_mat");
    std::vector<CuMatrix<float> > blocks(2);
    blocks[0].Resize(4, 5);
    blocks[1].Resize(3, 4);
    blocks[0].SetRandn();
    blocks[1].SetRandn();
    CuBlockMatrix<float> block_matrix(blocks);
    CuMatrix<float> C(block_matrix.NumRows(), 6), D(6, block_matrix.NumCols());
    C.SetRandn();
    D.SetRandn();
    block_matrix.AddMatMat(1.3f, C, kNoTrans, D, kNoTrans, 0.7f);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }
}

void RunCuMatrixClosureProbe() {
  ScopedNvtxRange range("Module::cu_matrix_closure");

  {
    ScopedNvtxRange op(
        "Dispatch::cu_matrix_add_mat_mat_f32_nn via CuMatrixBase::AddMatMat");
    CuMatrix<float> A(48, 32), B(24, 32), C(48, 24);
    A.SetRandn();
    B.SetRandn();
    C.SetZero();
    C.AddMatMat(1.25f, A, kNoTrans, B, kTrans, 0.5f);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op(
        "Dispatch::cu_matrix_add_mat_mat_f32_tt via CuMatrixBase::AddMatMat");
    CuMatrix<float> A(32, 48), B(24, 32), C(48, 24);
    A.SetRandn();
    B.SetRandn();
    C.SetZero();
    C.AddMatMat(0.75f, A, kTrans, B, kTrans, 0.25f);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op(
        "Dispatch::cu_matrix_add_mat_mat_f64 via CuMatrixBase::AddMatMat");
    CuMatrix<double> A(36, 20), B(18, 20), C(36, 18);
    A.SetRandn();
    B.SetRandn();
    C.SetZero();
    C.AddMatMat(1.0, A, kNoTrans, B, kTrans, 0.0);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op(
        "Dispatch::cu_matrix_add_mat_mat_batched via AddMatMatBatched");
    const int32 batch_count = 3;
    std::vector<CuMatrix<float>*> a(batch_count), b(batch_count), c(batch_count);
    std::vector<CuSubMatrix<float>*> A, B, C;
    for (int32 i = 0; i < batch_count; ++i) {
      a[i] = new CuMatrix<float>(40, 16);
      b[i] = new CuMatrix<float>(12, 16);
      c[i] = new CuMatrix<float>(40, 12);
      a[i]->SetRandn();
      b[i]->SetRandn();
      c[i]->SetZero();
      A.push_back(new CuSubMatrix<float>(*a[i], 0, a[i]->NumRows(), 0,
                                         a[i]->NumCols()));
      B.push_back(new CuSubMatrix<float>(*b[i], 0, b[i]->NumRows(), 0,
                                         b[i]->NumCols()));
      C.push_back(new CuSubMatrix<float>(*c[i], 0, c[i]->NumRows(), 0,
                                         c[i]->NumCols()));
    }
    AddMatMatBatched(0.5f, C, A, kNoTrans, B, kTrans, 0.0f);
    CU_SAFE_CALL(cudaDeviceSynchronize());
    for (int32 i = 0; i < batch_count; ++i) {
      delete A[i];
      delete B[i];
      delete C[i];
      delete a[i];
      delete b[i];
      delete c[i];
    }
  }

  {
    ScopedNvtxRange op(
        "Dispatch::cu_matrix_add_smat_mat via CuMatrixBase::AddSmatMat");
    SparseMatrix<float> host_smat(28, 18);
    host_smat.SetRandn(0.65f);
    CuSparseMatrix<float> smat(host_smat);
    CuMatrix<float> dense(18, 14), out(28, 14);
    dense.SetRandn();
    out.SetZero();
    out.AddSmatMat(1.0f, smat, kNoTrans, dense, 0.0f);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op(
        "Dispatch::cu_matrix_add_mat_smat via CuMatrixBase::AddMatSmat");
    SparseMatrix<float> host_smat(18, 26);
    host_smat.SetRandn(0.61f);
    CuSparseMatrix<float> smat(host_smat);
    CuMatrix<float> dense(13, 18), out(13, 26);
    dense.SetRandn();
    out.SetZero();
    out.AddMatSmat(1.0f, dense, smat, kNoTrans, 0.0f);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op(
        "Dispatch::cu_matrix_add_vec_vec via CuMatrixBase::AddVecVec");
    CuVector<float> x(19), y(11);
    CuMatrix<float> out(19, 11);
    x.SetRandn();
    y.SetRandn();
    out.SetZero();
    out.AddVecVec(0.3f, x, y);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }
}

void RunCuMatrixMatmulProbe() {
  ScopedNvtxRange range("Module::cu_matrix_matmul");

  {
    ScopedNvtxRange op(
        "Dispatch::cu_matrix_add_mat_mat_f32_nn via CuMatrixBase::AddMatMat");
    CuMatrix<float> A(48, 32), B(24, 32), C(48, 24);
    A.SetRandn();
    B.SetRandn();
    C.SetZero();
    C.AddMatMat(1.25f, A, kNoTrans, B, kTrans, 0.5f);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op(
        "Dispatch::cu_matrix_add_mat_mat_f32_tt via CuMatrixBase::AddMatMat");
    CuMatrix<float> A(32, 48), B(24, 32), C(48, 24);
    A.SetRandn();
    B.SetRandn();
    C.SetZero();
    C.AddMatMat(0.75f, A, kTrans, B, kTrans, 0.25f);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op(
        "Dispatch::cu_matrix_add_mat_mat_f64 via CuMatrixBase::AddMatMat");
    CuMatrix<double> A(36, 20), B(18, 20), C(36, 18);
    A.SetRandn();
    B.SetRandn();
    C.SetZero();
    C.AddMatMat(1.0, A, kNoTrans, B, kTrans, 0.0);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op(
        "Dispatch::cu_matrix_add_mat_mat_batched via AddMatMatBatched");
    const int32 batch_count = 3;
    std::vector<CuMatrix<float>*> a(batch_count), b(batch_count), c(batch_count);
    std::vector<CuSubMatrix<float>*> A, B, C;
    for (int32 i = 0; i < batch_count; ++i) {
      a[i] = new CuMatrix<float>(40, 16);
      b[i] = new CuMatrix<float>(12, 16);
      c[i] = new CuMatrix<float>(40, 12);
      a[i]->SetRandn();
      b[i]->SetRandn();
      c[i]->SetZero();
      A.push_back(new CuSubMatrix<float>(*a[i], 0, a[i]->NumRows(), 0,
                                         a[i]->NumCols()));
      B.push_back(new CuSubMatrix<float>(*b[i], 0, b[i]->NumRows(), 0,
                                         b[i]->NumCols()));
      C.push_back(new CuSubMatrix<float>(*c[i], 0, c[i]->NumRows(), 0,
                                         c[i]->NumCols()));
    }
    AddMatMatBatched(0.5f, C, A, kNoTrans, B, kTrans, 0.0f);
    CU_SAFE_CALL(cudaDeviceSynchronize());
    for (int32 i = 0; i < batch_count; ++i) {
      delete A[i];
      delete B[i];
      delete C[i];
      delete a[i];
      delete b[i];
      delete c[i];
    }
  }
}

void RunCuMatrixSparseDenseProbe() {
  ScopedNvtxRange range("Module::cu_matrix_sparse_dense");

  {
    ScopedNvtxRange op(
        "Dispatch::cu_matrix_add_smat_mat via CuMatrixBase::AddSmatMat");
    SparseMatrix<float> host_smat(28, 18);
    host_smat.SetRandn(0.65f);
    CuSparseMatrix<float> smat(host_smat);
    CuMatrix<float> dense(18, 14), out(28, 14);
    dense.SetRandn();
    out.SetZero();
    out.AddSmatMat(1.0f, smat, kNoTrans, dense, 0.0f);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op(
        "Dispatch::cu_matrix_add_mat_smat via CuMatrixBase::AddMatSmat");
    SparseMatrix<float> host_smat(18, 26);
    host_smat.SetRandn(0.61f);
    CuSparseMatrix<float> smat(host_smat);
    CuMatrix<float> dense(13, 18), out(13, 26);
    dense.SetRandn();
    out.SetZero();
    out.AddMatSmat(1.0f, dense, smat, kNoTrans, 0.0f);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }
}

void RunCuMatrixVecOuterProbe() {
  ScopedNvtxRange range("Module::cu_matrix_vec_outer");

  {
    ScopedNvtxRange op(
        "Dispatch::cu_matrix_add_vec_vec via CuMatrixBase::AddVecVec");
    CuVector<float> x(19), y(11);
    CuMatrix<float> out(19, 11);
    x.SetRandn();
    y.SetRandn();
    out.SetZero();
    out.AddVecVec(0.3f, x, y);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }
}

void RunCompressProbe() {
  ScopedNvtxRange range("Module::compress");

  {
    ScopedNvtxRange op(
        "Dispatch::cuda_mat_compress_sign via CuCompressedMatrix<uint8>(range=0)");
    CuMatrix<float> src(73, 49), dst(73, 49, kUndefined);
    src.SetRandn();
    CuCompressedMatrixBase *cm = NewCuCompressedMatrix(kCompressedMatrixUint8, 0.0f);
    cm->CopyFromMat(src);
    cm->CopyToMat(&dst);
    delete cm;
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op(
        "Dispatch::cuda_mat_compress bounds_check via CuCompressedMatrix<uint8>(truncate=true)");
    CuMatrix<float> src(61, 37), dst(61, 37, kUndefined);
    src.SetRandUniform();
    src.Scale(4.0f);
    src.Add(0.05f);
    CuCompressedMatrixBase *cm = NewCuCompressedMatrix(kCompressedMatrixUint8, 4.0f, true);
    cm->CopyFromMat(src);
    cm->CopyToMat(&dst);
    delete cm;
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op(
        "Dispatch::cuda_mat_compress no_bounds_check via CuCompressedMatrix<int16>(truncate=false)");
    CuMatrix<float> src(57, 35), dst(57, 35, kUndefined);
    src.SetRandUniform();
    src.Scale(2.0f);
    src.Add(-1.0f);
    src.Scale(3.0f);
    CuCompressedMatrixBase *cm = NewCuCompressedMatrix(kCompressedMatrixInt16, 3.0f, false);
    cm->CopyFromMat(src);
    cm->CopyToMat(&dst);
    delete cm;
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }
}

void RunGradOpsProbe() {
  ScopedNvtxRange range("Module::grad_ops");
  dim3 dummy_grid(1, 1, 1), dummy_block(1, 1, 1);

  {
    ScopedNvtxRange op("Dispatch::cuda_diff_group_pnorm");
    CuMatrix<float> in_value(8, 16), out_value(8, 4), out_deriv(8, 4),
        in_deriv(8, 16);
    in_value.SetRandn();
    out_value.GroupPnorm(in_value, 2.0f);
    out_deriv.SetRandn();
    in_deriv.SetZero();
    cuda_diff_group_pnorm(dummy_grid, dummy_block, in_deriv.Data(),
                          in_value.Data(), out_value.Data(), out_deriv.Data(),
                          in_deriv.Dim(), in_value.Stride(), out_value.Stride(),
                          out_deriv.Stride(), 4, 2.0f);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::cuda_diff_normalize_per_row");
    CuMatrix<float> in_value(8, 32), out_deriv(8, 33), in_deriv(8, 32);
    in_value.SetRandn();
    out_deriv.SetRandn();
    in_deriv.SetZero();
    cuda_diff_normalize_per_row(8, 256, in_deriv.Data(), in_deriv.Stride(),
                                in_value.Data(), in_value.Dim(), out_deriv.Data(),
                                out_deriv.Stride(), 1.0f, true);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }
}

void RunLstmProbe() {
  ScopedNvtxRange range("Module::lstm");

  {
    ScopedNvtxRange op("Dispatch::cu::ComputeLstmNonlinearity");
    const int32 num_rows = 8, cell_dim = 16, dropout_dim = 3;
    CuMatrix<float> input(num_rows, 5 * cell_dim + dropout_dim),
        params(3, cell_dim),
        output(num_rows, 2 * cell_dim);
    input.SetRandn();
    params.SetRandn();
    output.SetZero();
    cu::ComputeLstmNonlinearity(input, params, &output);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::cu::BackpropLstmNonlinearity::full");
    const int32 num_rows = 6, cell_dim = 12, dropout_dim = 3;
    CuMatrix<float> input(num_rows, 5 * cell_dim + dropout_dim),
        params(3, cell_dim),
        output_deriv(num_rows, 2 * cell_dim),
        input_deriv(num_rows, 5 * cell_dim + dropout_dim),
        params_deriv(3, cell_dim),
        self_repair_sum(5, cell_dim);
    CuMatrix<double> deriv_sum_in(5, cell_dim),
        value_sum_out(5, cell_dim),
        deriv_sum_out(5, cell_dim);
    CuVector<float> self_repair_config(10);
    input.SetRandn();
    params.SetRandn();
    output_deriv.SetRandn();
    deriv_sum_in.SetRandn();
    self_repair_config.SetRandn();
    input_deriv.SetZero();
    params_deriv.SetZero();
    value_sum_out.SetZero();
    deriv_sum_out.SetZero();
    self_repair_sum.SetZero();
    cu::BackpropLstmNonlinearity(input, params, output_deriv, deriv_sum_in,
                                 self_repair_config, 4.0, &input_deriv,
                                 &params_deriv, &value_sum_out,
                                 &deriv_sum_out, &self_repair_sum);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::cu::BackpropLstmNonlinearity::input_only");
    const int32 num_rows = 5, cell_dim = 10;
    CuMatrix<float> input(num_rows, 5 * cell_dim),
        params(3, cell_dim),
        output_deriv(num_rows, 2 * cell_dim),
        input_deriv(num_rows, 5 * cell_dim);
    CuMatrix<double> deriv_sum_in(5, cell_dim);
    CuVector<float> self_repair_config(10);
    input.SetRandn();
    params.SetRandn();
    output_deriv.SetRandn();
    deriv_sum_in.SetRandn();
    self_repair_config.SetRandn();
    input_deriv.SetZero();
    cu::BackpropLstmNonlinearity(input, params, output_deriv, deriv_sum_in,
                                 self_repair_config, 2.0, &input_deriv,
                                 static_cast<CuMatrixBase<float>*>(NULL),
                                 static_cast<CuMatrixBase<double>*>(NULL),
                                 static_cast<CuMatrixBase<double>*>(NULL),
                                 static_cast<CuMatrixBase<float>*>(NULL));
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }
}

void RunTrainingOpsProbe() {
  ScopedNvtxRange range("Module::training_ops");
  dim3 dummy_grid(1, 1, 1), dummy_block(1, 1, 1);

  {
    ScopedNvtxRange op(
        "Dispatch::triton_set_bias_params_f32 via cuda_set_bias_params");
    CuVector<float> bias(2048), stats(2048);
    CuArray<int32> flag(1);
    bias.SetRandn();
    stats.SetRandUniform();
    stats.Scale(25.0f);
    stats.Add(5.0f);
    flag.SetZero();
    cuda_set_bias_params(1, CU1DBLOCK, bias.Data(), stats.Data(), 0.05f, 2.0f,
                         1000.0f, flag.Data(), bias.Dim());
    CU_SAFE_CALL(cudaGetLastError());
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::triton_regularize_l1_f32 via cu::RegularizeL1");
    CuMatrix<float> weight(96, 64), grad(96, 64);
    weight.SetRandn();
    grad.SetRandn();
    cu::RegularizeL1(&weight, &grad, 0.01f, 0.001f);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op(
        "Dispatch::triton_find_row_max_id_f32 via CuMatrixBase::FindRowMaxId");
    CuMatrix<float> mat(128, 96);
    CuArray<int32> ids;
    mat.SetRandn();
    mat.FindRowMaxId(&ids);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }
}

void RunCmvnProbe() {
  ScopedNvtxRange range("Module::cmvn");

  {
    ScopedNvtxRange op(
        "Dispatch::triton_compute_cmvn_stats_f32 + "
        "triton_apply_cmvn_f32 via CudaOnlineCmvn::ComputeFeatures");
    OnlineCmvnOptions opts;
    opts.cmn_window = 600;
    opts.speaker_frames = 0;
    opts.global_frames = 0;
    opts.normalize_mean = true;
    opts.normalize_variance = true;

    CudaOnlineCmvnState cmvn_state;
    CudaOnlineCmvn cmvn(opts, cmvn_state);

    CuMatrix<float> feats_in(64, 40);
    CuMatrix<float> feats_out(64, 40, kUndefined);
    feats_in.SetRandn();
    cmvn.ComputeFeatures(feats_in, &feats_out);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }
}

void RunBatchedCmvnProbe() {
  ScopedNvtxRange range("Module::batched_cmvn");

  {
    ScopedNvtxRange op(
        "Dispatch::triton_batched_compute_cmvn_stats_f32 + "
        "triton_batched_apply_cmvn_f32 via "
        "CudaOnlineBatchedCmvn::ComputeFeaturesBatched");
    OnlineCmvnOptions opts;
    opts.cmn_window = 600;
    opts.speaker_frames = 0;
    opts.global_frames = 0;
    opts.normalize_mean = true;
    opts.normalize_variance = true;

    CudaOnlineCmvnState cmvn_state;
    const int32 feat_dim = 32;
    const int32 chunk_size = 16;
    const int32 num_lanes = 2;
    const int32 num_channels = 4;
    const int32 stats_coarsening_factor = 1;

    CudaOnlineBatchedCmvn cmvn(opts, cmvn_state, feat_dim, chunk_size,
                               num_channels, stats_coarsening_factor);

    CuMatrix<float> feats_in(num_lanes * chunk_size, feat_dim);
    CuMatrix<float> feats_out(num_lanes * chunk_size, feat_dim, kUndefined);
    feats_in.SetRandn();

    std::vector<LaneDesc> lanes(num_lanes);
    LaneDesc *d_lanes = (LaneDesc *)CuDevice::Instantiate().Malloc(
        sizeof(LaneDesc) * num_lanes);
    for (int32 i = 0; i < num_lanes; ++i) {
      lanes[i].channel = i;
      lanes[i].num_chunk_samples = 0;
      lanes[i].current_sample = 0;
      lanes[i].num_chunk_frames = chunk_size;
      lanes[i].current_frame = 0;
      lanes[i].last = 1;
      lanes[i].first = 1;
    }

    CU_SAFE_CALL(cudaMemcpyAsync(d_lanes, lanes.data(),
                                 sizeof(LaneDesc) * num_lanes,
                                 cudaMemcpyHostToDevice, cudaStreamPerThread));
    CU_SAFE_CALL(cudaStreamSynchronize(cudaStreamPerThread));

    cmvn.ComputeFeaturesBatched(num_lanes, d_lanes, feats_in, &feats_out);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }
}

void RunBatchedSpectralProbe() {
  ScopedNvtxRange range("Module::batched_spectral");

  {
    ScopedNvtxRange op(
        "Dispatch::triton_batched_spectral_compute_features via "
        "CudaOnlineBatchedSpectralFeatures::ComputeFeaturesBatched(MFCC)");

    CudaSpectralFeatureOptions opts;
    opts.feature_type = MFCC;
    opts.mfcc_opts.use_energy = true;
    opts.mfcc_opts.raw_energy = false;
    opts.use_log_fbank = true;
    opts.use_power = true;
    opts.mfcc_opts.cepstral_lifter = 22.0f;
    opts.mfcc_opts.energy_floor = 1.0e-6f;
    opts.mfcc_opts.frame_opts.snip_edges = true;
    opts.mfcc_opts.frame_opts.dither = 0.0f;
    opts.mfcc_opts.frame_opts.remove_dc_offset = true;
    opts.mfcc_opts.frame_opts.preemph_coeff = 0.97f;

    const int32 num_lanes = 2;
    const int32 num_channels = 4;
    const int32 num_chunk_samples = 640;
    const int32 max_chunk_frames =
        NumFrames(num_chunk_samples, opts.mfcc_opts.frame_opts, true);

    CudaOnlineBatchedSpectralFeatures spectral(opts, max_chunk_frames,
                                               num_channels, num_lanes);

    Matrix<float> wave_host(num_lanes, num_chunk_samples);
    for (int32 lane = 0; lane < num_lanes; ++lane) {
      for (int32 i = 0; i < num_chunk_samples; ++i) {
        wave_host(lane, i) = 0.01f * lane + 0.0005f * i;
      }
    }
    CuMatrix<float> wave(num_lanes, num_chunk_samples);
    wave.CopyFromMat(wave_host);

    std::vector<LaneDesc> lanes(num_lanes);
    LaneDesc *d_lanes = (LaneDesc *)CuDevice::Instantiate().Malloc(
        sizeof(LaneDesc) * num_lanes);
    for (int32 lane = 0; lane < num_lanes; ++lane) {
      lanes[lane].channel = lane;
      lanes[lane].num_chunk_samples = num_chunk_samples;
      lanes[lane].current_sample = 0;
      lanes[lane].num_chunk_frames = max_chunk_frames;
      lanes[lane].current_frame = 0;
      lanes[lane].last = 1;
      lanes[lane].first = 1;
    }

    CU_SAFE_CALL(cudaMemcpyAsync(d_lanes, lanes.data(),
                                 sizeof(LaneDesc) * num_lanes,
                                 cudaMemcpyHostToDevice, cudaStreamPerThread));
    CU_SAFE_CALL(cudaStreamSynchronize(cudaStreamPerThread));

    CuMatrix<float> features(num_lanes * max_chunk_frames, spectral.Dim(),
                             kUndefined);
    features.SetZero();
    spectral.ComputeFeaturesBatched(d_lanes, num_lanes, wave, 16000.0f, 1.0f,
                                    &features);
    CU_SAFE_CALL(cudaDeviceSynchronize());
    CuDevice::Instantiate().Free(d_lanes);
  }
}

void RunBatchedIvectorProbe() {
  ScopedNvtxRange range("Module::batched_ivector");

  const int32 num_lanes = 2;
  const int32 num_channels = 4;
  const int32 chunk_size = 8;
  const int32 feat_dim = 6;
  const int32 left = 1;
  const int32 right = 1;
  const int32 stash_size = left + right;
  const int32 splice_dim = (left + right + 1) * feat_dim;
  const int32 num_gauss = 8;
  const int32 ivector_dim = 8;

  std::vector<LaneDesc> lanes(num_lanes);
  for (int32 i = 0; i < num_lanes; ++i) {
    lanes[i].channel = i;
    lanes[i].num_chunk_samples = 0;
    lanes[i].current_sample = 0;
    lanes[i].num_chunk_frames = chunk_size;
    lanes[i].current_frame = (i == 0 ? 0 : 4);
    lanes[i].last = (i == 0 ? 0 : 1);
    lanes[i].first = (i == 0 ? 1 : 0);
  }
  LaneDesc *d_lanes = reinterpret_cast<LaneDesc *>(
      CuDevice::Instantiate().Malloc(sizeof(LaneDesc) * num_lanes));
  CU_SAFE_CALL(cudaMemcpyAsync(d_lanes, lanes.data(),
                               sizeof(LaneDesc) * num_lanes,
                               cudaMemcpyHostToDevice, cudaStreamPerThread));
  CU_SAFE_CALL(cudaStreamSynchronize(cudaStreamPerThread));

  {
    ScopedNvtxRange op("Dispatch::triton_batched_square_matrix_f32 via square_batched_matrix");
    CuMatrix<float> feats(num_lanes * chunk_size, feat_dim), feats_sq(num_lanes * chunk_size, feat_dim);
    feats.SetRandn();
    feats_sq.SetZero();
    square_batched_matrix(chunk_size, feat_dim, feats.Data(), feats.Stride(),
                          chunk_size * feats.Stride(), feats_sq.Data(),
                          feats_sq.Stride(), chunk_size * feats_sq.Stride(),
                          d_lanes, num_lanes);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::triton_batched_zero_invalid_posteriors_f32 via zero_invalid_posteriors");
    CuMatrix<float> post(num_lanes * chunk_size, num_gauss);
    post.SetRandn();
    zero_invalid_posteriors(chunk_size, num_gauss, post.Data(), post.Stride(),
                            chunk_size * post.Stride(), right, d_lanes, num_lanes);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::triton_batched_splice_features_f32 via splice_features_batched");
    CuMatrix<float> feats(num_lanes * chunk_size, feat_dim);
    CuMatrix<float> stash(num_channels * stash_size, feat_dim);
    CuMatrix<float> spliced(num_lanes * chunk_size, splice_dim);
    feats.SetRandn();
    stash.SetRandn();
    spliced.SetZero();
    splice_features_batched(chunk_size, feat_dim, left, right, feats.Data(),
                            feats.Stride(), chunk_size * feats.Stride(),
                            stash.Data(), stash.Stride(),
                            stash_size * stash.Stride(), spliced.Data(),
                            spliced.Stride(), chunk_size * spliced.Stride(),
                            d_lanes, num_lanes);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::triton_batched_stash_feats_f32 via stash_feats");
    const int32 small_chunk = 2;  // trigger shift+copy path
    std::vector<LaneDesc> lanes_small = lanes;
    for (int32 i = 0; i < num_lanes; ++i) lanes_small[i].num_chunk_frames = small_chunk;
    CU_SAFE_CALL(cudaMemcpyAsync(d_lanes, lanes_small.data(),
                                 sizeof(LaneDesc) * num_lanes,
                                 cudaMemcpyHostToDevice, cudaStreamPerThread));
    CU_SAFE_CALL(cudaStreamSynchronize(cudaStreamPerThread));

    CuMatrix<float> feats(num_lanes * small_chunk, feat_dim);
    CuMatrix<float> stash(num_channels * stash_size, feat_dim);
    feats.SetRandn();
    stash.SetRandn();
    stash_feats(small_chunk, feats.Data(), feat_dim, feats.Stride(),
                small_chunk * feats.Stride(), stash.Data(), stash_size,
                stash.Stride(), stash_size * stash.Stride(), d_lanes, num_lanes);
    CU_SAFE_CALL(cudaDeviceSynchronize());

    CU_SAFE_CALL(cudaMemcpyAsync(d_lanes, lanes.data(),
                                 sizeof(LaneDesc) * num_lanes,
                                 cudaMemcpyHostToDevice, cudaStreamPerThread));
    CU_SAFE_CALL(cudaStreamSynchronize(cudaStreamPerThread));
  }

  {
    ScopedNvtxRange op("Dispatch::triton_batched_update_linear_quadratic_f32 via batched_update_linear_and_quadratic_terms");
    CuMatrix<float> quad(num_lanes * ivector_dim, ivector_dim);
    CuMatrix<float> linear(num_lanes, ivector_dim);
    quad.SetZero();
    linear.SetZero();
    batched_update_linear_and_quadratic_terms(
        ivector_dim, 1.0f, 1.0f, 10, quad.Data(), quad.Stride(),
        ivector_dim * quad.Stride(), linear.Data(), linear.Stride(),
        d_lanes, num_lanes);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::triton_batched_compute_linear_term_f32 via batched_compute_linear_term");
    CuMatrix<float> sigma(num_gauss * feat_dim, ivector_dim);
    CuMatrix<float> X(num_lanes * num_gauss, feat_dim);
    CuMatrix<float> linear(num_lanes, ivector_dim);
    sigma.SetRandn();
    X.SetRandn();
    linear.SetZero();
    batched_compute_linear_term(num_gauss, feat_dim, ivector_dim,
                                sigma.Data(), sigma.Stride(), X.Data(),
                                X.Stride(), num_gauss * X.Stride(),
                                linear.Data(), linear.Stride(),
                                d_lanes, num_lanes);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::triton_batched_convert_sp_to_dense_f32 via batched_convert_sp_to_dense");
    const int32 n = 8;
    const int32 sp_size = n * (n + 1) / 2;
    CuMatrix<float> A_sp(num_lanes, sp_size);
    CuMatrix<float> A(num_lanes * n, n);
    A_sp.SetRandn();
    A.SetZero();
    batched_convert_sp_to_dense(n, A_sp.Data(), A_sp.Stride(), A.Data(),
                                A.Stride(), n * A.Stride(), d_lanes, num_lanes);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::triton_batched_sum_posteriors_f32 via batched_sum_posteriors");
    CuMatrix<float> post(num_lanes * chunk_size, num_gauss);
    CuMatrix<float> gamma(num_lanes, num_gauss);
    post.SetRandUniform();
    gamma.SetZero();
    batched_sum_posteriors(chunk_size, num_gauss, post.Data(), post.Stride(),
                           chunk_size * post.Stride(), gamma.Data(),
                           gamma.Stride(), 1.0f, d_lanes, num_lanes);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::triton_batched_initialize_channels_f32 via initialize_channels");
    CuMatrix<float> gamma(num_channels, num_gauss);
    CuMatrix<float> X(num_channels * num_gauss, feat_dim);
    gamma.SetRandn();
    X.SetRandn();
    initialize_channels(num_gauss, feat_dim, gamma.Data(), gamma.Stride(),
                        X.Data(), X.Stride(), num_gauss * X.Stride(),
                        d_lanes, num_lanes);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::triton_batched_apply_and_update_stash_f32 via apply_and_update_stash");
    CuMatrix<float> gamma(num_channels, num_gauss);
    CuMatrix<float> gamma_stash(num_channels, num_gauss);
    CuMatrix<float> X(num_channels * num_gauss, feat_dim);
    CuMatrix<float> X_stash(num_channels * num_gauss, feat_dim);
    gamma.SetRandn();
    gamma_stash.SetRandn();
    X.SetRandn();
    X_stash.SetRandn();
    apply_and_update_stash(num_gauss, feat_dim, gamma.Data(), gamma_stash.Data(),
                           gamma.Stride(), X.Data(), X.Stride(),
                           num_gauss * X.Stride(), X_stash.Data(), X_stash.Stride(),
                           num_gauss * X_stash.Stride(), d_lanes, num_lanes);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  CuDevice::Instantiate().Free(d_lanes);
}

fst::StdVectorFst CreateToyChainFst() {
  fst::StdVectorFst fst;
  fst.AddState();
  fst.AddState();
  fst.SetStart(0);
  fst.SetFinal(0, fst::StdArc::Weight::One());
  fst.SetFinal(1, fst::StdArc::Weight::One());
  fst.AddArc(0, fst::StdArc(1, 1, 0.0f, 0));
  fst.AddArc(0, fst::StdArc(2, 2, 0.0f, 1));
  fst.AddArc(1, fst::StdArc(1, 1, 0.0f, 1));
  fst.AddArc(1, fst::StdArc(2, 2, 0.0f, 0));
  return fst;
}

void RunChainHmmProbe() {
  ScopedNvtxRange range("Module::chain_hmm");

  {
    ScopedNvtxRange op(
        "Dispatch::triton_chain_hmm_forward_f32 + "
        "triton_chain_hmm_backward_f32 via chain::DenominatorComputation");
    fst::StdVectorFst den_fst = CreateToyChainFst();
    chain::DenominatorGraph den_graph(den_fst, 2);
    chain::ChainTrainingOptions opts;
    opts.leaky_hmm_coefficient = 0.1f;

    const int32 num_sequences = 6;
    const int32 frames_per_sequence = 5;
    CuMatrix<BaseFloat> nnet_output(frames_per_sequence * num_sequences, 2);
    CuMatrix<BaseFloat> nnet_output_deriv(frames_per_sequence * num_sequences,
                                         2);
    nnet_output.SetRandn();
    nnet_output_deriv.SetZero();

    chain::DenominatorComputation den(opts, den_graph, num_sequences,
                                      nnet_output);
    BaseFloat log_like = den.Forward();
    bool ok = den.Backward(-1.0f, &nnet_output_deriv);
    if (!ok) {
      KALDI_WARN << "Toy chain_hmm probe triggered denominator debug checks; "
                 << "keeping the trace because Triton kernels were already "
                 << "launched from DenominatorComputation.";
    }
    static_cast<void>(log_like);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op(
        "Dispatch::triton_penalize_out_of_range_f32 via "
        "chain::PenalizeOutOfRange-compatible probe");
    CuMatrix<float> in_value(64, 48), out_deriv(64, 48);
    in_value.SetRandn();
    in_value.Scale(40.0f);
    out_deriv.SetRandn();
    triton_penalize_out_of_range_f32(
        in_value.Data(), in_value.NumRows(), in_value.NumCols(),
        in_value.Stride(), 30.0f, 0.01f, out_deriv.Data(),
        out_deriv.Stride(), nullptr);
    CU_SAFE_CALL(cudaGetLastError());
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }
}

void RunTraceAndDiagProbe() {
  ScopedNvtxRange range("Module::trace_and_diag");

  {
    ScopedNvtxRange op(
        "Dispatch::triton_trace_mat_mat_trans_f32 via TraceMatMat(kTrans)");
    CuMatrix<float> A(96, 80), B(96, 80);
    A.SetRandn();
    B.SetRandn();
    BaseFloat value = TraceMatMat(A, B, kTrans);
    static_cast<void>(value);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op(
        "Dispatch::triton_trace_mat_mat_f32 via TraceMatMat(kNoTrans)");
    CuMatrix<float> A(48, 64), B(64, 48);
    A.SetRandn();
    B.SetRandn();
    BaseFloat value = TraceMatMat(A, B, kNoTrans);
    static_cast<void>(value);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op(
        "Dispatch::triton_add_diag_mat_mat_MNT_f32 via CuVectorBase::AddDiagMatMat");
    CuMatrix<float> M(72, 40), N(72, 40);
    CuVector<float> v(72);
    M.SetRandn();
    N.SetRandn();
    v.SetRandn();
    v.AddDiagMatMat(0.75f, M, kNoTrans, N, kTrans, 0.25f);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op(
        "Dispatch::triton_add_diag_mat_mat_MTN_f32 via CuVectorBase::AddDiagMatMat");
    CuMatrix<float> M(56, 88), N(56, 88);
    CuVector<float> v(88);
    M.SetRandn();
    N.SetRandn();
    v.SetRandn();
    v.AddDiagMatMat(-0.5f, M, kTrans, N, kNoTrans, 0.5f);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op(
        "Dispatch::triton_add_diag_mat_mat_MN_f32 via CuVectorBase::AddDiagMatMat");
    CuMatrix<float> M(48, 32), N(32, 48);
    CuVector<float> v(48);
    M.SetRandn();
    N.SetRandn();
    v.SetRandn();
    v.AddDiagMatMat(1.25f, M, kNoTrans, N, kNoTrans, -0.75f);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::triton_set_diag_f32 via cuda_set_diag");
    CuMatrix<float> mat(63, 47);
    mat.SetRandn();
    int dimBlock = CU2DBLOCK;
    int dimGrid = n_blocks(mat.NumRows(), CU2DBLOCK);
    cuda_set_diag(dimGrid, dimBlock, mat.Data(), 1.5f, mat.Dim());
    CU_SAFE_CALL(cudaGetLastError());
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op(
        "Dispatch::triton_set_diag_packed_f32 via CuPackedMatrix::SetDiag");
    CuPackedMatrix<float> packed(80);
    packed.SetRandn();
    packed.SetDiag(0.375f);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op(
        "Dispatch::triton_add_diag_packed_f32 via CuPackedMatrix::AddToDiag");
    CuPackedMatrix<float> packed(72);
    packed.SetRandn();
    packed.AddToDiag(-0.25f);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op(
        "Dispatch::triton_scale_diag_packed_f32 via CuPackedMatrix::ScaleDiag");
    CuPackedMatrix<float> packed(68);
    packed.SetRandn();
    packed.ScaleDiag(1.75f);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op(
        "Dispatch::triton_vec_copy_diag_from_packed_f32 via CuVectorBase::CopyDiagFromPacked");
    CuPackedMatrix<float> packed(84);
    CuVector<float> diag(84);
    packed.SetRandn();
    diag.SetZero();
    diag.CopyDiagFromPacked(packed);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }
}

void RunElementwiseUnaryProbe() {
  ScopedNvtxRange range("Module::elementwise_unary");

  {
    ScopedNvtxRange op("Dispatch::triton_sigmoid_f32");
    CuMatrix<float> src(64, 48), dst(64, 48);
    src.SetRandn();
    dst.Sigmoid(src);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::triton_tanh_f32");
    CuMatrix<float> src(63, 31), dst(63, 31);
    src.SetRandn();
    dst.Tanh(src);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::triton_exp_f32");
    CuMatrix<float> src(65, 33), dst(65, 33);
    src.SetRandn();
    src.Scale(0.25f);
    dst.Exp(src);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::triton_log_f32");
    CuMatrix<float> src(49, 29), dst(49, 29);
    src.SetRandUniform();
    src.Add(0.1f);
    dst.Log(src);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::triton_pow_f32");
    CuMatrix<float> src(47, 35), dst(47, 35);
    src.SetRandUniform();
    src.Add(0.1f);
    dst.Pow(src, 1.5f);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::triton_pow_abs_f32");
    CuMatrix<float> src(46, 27), dst(46, 27);
    src.SetRandn();
    dst.PowAbs(src, 2.0f, true);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::triton_ceiling_f32");
    CuMatrix<float> src(45, 25), dst(45, 25);
    src.SetRandn();
    dst.Ceiling(src, 0.75f);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::triton_floor_f32");
    CuMatrix<float> src(44, 23), dst(44, 23);
    src.SetRandn();
    dst.Floor(src, -0.5f);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::triton_exp_limited_f32");
    CuMatrix<float> src(43, 21), dst(43, 21);
    src.SetRandn();
    src.Scale(8.0f);
    dst.ExpLimited(src, -5.0f, 5.0f);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::triton_exp_special_f32");
    CuMatrix<float> src(42, 19), dst(42, 19);
    src.SetRandn();
    dst.ExpSpecial(src);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::triton_heaviside_f32");
    CuMatrix<float> src(41, 17), dst(41, 17);
    src.SetRandn();
    dst.Heaviside(src);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::triton_soft_hinge_f32");
    CuMatrix<float> src(40, 15), dst(40, 15);
    src.SetRandn();
    dst.SoftHinge(src);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::triton_invert_elements_f32");
    CuMatrix<float> mat(39, 13);
    mat.SetRandUniform();
    mat.Add(0.25f);
    mat.InvertElements();
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::triton_vec_apply_exp_f32");
    CuVector<float> vec(4096);
    vec.SetRandn();
    vec.ApplyExp();
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::triton_vec_apply_log_f32");
    CuVector<float> vec(3072);
    vec.SetRandUniform();
    vec.Add(0.5f);
    vec.ApplyLog();
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }
}

void RunElementwiseBinaryProbe() {
  ScopedNvtxRange range("Module::elementwise_binary");

  {
    ScopedNvtxRange op("Dispatch::triton_add_scalar_f32");
    CuMatrix<float> mat(67, 29);
    mat.SetRandn();
    mat.Add(0.375f);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::triton_scale_f32");
    CuMatrix<float> mat(61, 33);
    mat.SetRandn();
    mat.Scale(-0.75f);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::triton_set_const_f32");
    CuMatrix<float> mat(57, 21);
    mat.SetRandn();
    mat.Set(1.25f);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::triton_mul_elements_f32");
    CuMatrix<float> lhs(55, 37), rhs(55, 37);
    lhs.SetRandn();
    rhs.SetRandn();
    lhs.MulElements(rhs);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::triton_div_elements_f32");
    CuMatrix<float> lhs(53, 35), rhs(53, 35);
    lhs.SetRandn();
    rhs.SetRandUniform();
    rhs.Add(0.5f);
    lhs.DivElements(rhs);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::triton_max_elements_f32");
    CuMatrix<float> lhs(51, 27), rhs(51, 27);
    lhs.SetRandn();
    rhs.SetRandn();
    lhs.Max(rhs);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::triton_min_elements_f32");
    CuMatrix<float> lhs(49, 31), rhs(49, 31);
    lhs.SetRandn();
    rhs.SetRandn();
    lhs.Min(rhs);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::triton_add_mat_f32");
    CuMatrix<float> dst(47, 43), src(47, 43);
    dst.SetRandn();
    src.SetRandn();
    dst.AddMat(1.5f, src, kNoTrans);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::triton_add_mat_f32_trans");
    CuMatrix<float> dst(39, 45), src(45, 39);
    dst.SetRandn();
    src.SetRandn();
    dst.AddMat(-0.75f, src, kTrans);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::triton_ensure_nonzero_f32");
    CuMatrix<float> src(59, 41), dst(59, 41);
    src.SetRandn();
    cu::EnsureNonzero(src, 1.0e-4f, &dst);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }
}

void RunVecRowcolProbe() {
  ScopedNvtxRange range("Module::vec_rowcol");

  {
    ScopedNvtxRange op("Dispatch::triton_mul_cols_vec_f32 via CuMatrixBase::MulColsVec");
    CuMatrix<float> mat(63, 65);
    CuVector<float> scale(65);
    mat.SetRandn();
    scale.SetRandn();
    mat.MulColsVec(scale);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::triton_mul_rows_vec_f32 via CuMatrixBase::MulRowsVec");
    CuMatrix<float> mat(97, 33);
    CuVector<float> scale(97);
    mat.SetRandn();
    scale.SetRandn();
    mat.MulRowsVec(scale);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::triton_div_rows_vec_f32 via CuMatrixBase::DivRowsVec");
    CuMatrix<float> mat(113, 17);
    CuVector<float> div(113);
    mat.SetRandn();
    div.SetRandn();
    div.ApplyFloor(0.25f);
    mat.DivRowsVec(div);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::triton_add_vec_to_cols_f32 via CuMatrixBase::AddVecToCols");
    CuMatrix<float> mat(73, 41);
    CuVector<float> col(73);
    mat.SetRandn();
    col.SetRandn();
    mat.AddVecToCols(1.75f, col, 0.25f);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::triton_add_vec_to_rows_f32 via CuMatrixBase::AddVecToRows");
    CuMatrix<float> mat(57, 91);
    CuVector<float> row(91);
    mat.SetRandn();
    row.SetRandn();
    mat.AddVecToRows(-0.5f, row, 0.0f);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::triton_add_mat_diag_vec_f32 via CuMatrixBase::AddMatDiagVec");
    CuMatrix<float> mat(48, 80), src(48, 80);
    CuVector<float> diag(80);
    mat.SetRandn();
    src.SetRandn();
    diag.SetRandn();
    mat.AddMatDiagVec(1.25f, src, kNoTrans, diag, 0.5f);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::triton_mul_rows_group_mat_f32 via CuMatrixBase::MulRowsGroupMat");
    CuMatrix<float> y(64, 96), x(64, 24);
    y.SetRandn();
    x.SetRandn();
    y.MulRowsGroupMat(x);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::triton_vec_mul_elements_f32 via CuVectorBase::MulElements");
    CuVector<float> v(4097), a(4097);
    v.SetRandn();
    a.SetRandn();
    v.MulElements(a);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::triton_add_vec_vec_f32 via CuVectorBase::AddVecVec");
    CuVector<float> v(3073), x(3073), y(3073);
    v.SetRandn();
    x.SetRandn();
    y.SetRandn();
    v.AddVecVec(0.43243f, x, y, 1.4321f);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::triton_replace_value_f32 via CuVectorBase::ReplaceValue");
    CuVector<float> v(2051);
    v.Set(0.0f);
    v.ReplaceValue(0.0f, 3.0f);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }
}

void RunVecSeqOpsProbe() {
  ScopedNvtxRange range("Module::vec_seq_ops");
  dim3 dummy_grid(1, 1, 1), dummy_block(1, 1, 1);

  {
    ScopedNvtxRange op("Dispatch::triton_vec_set_one_f32 via cuda_one");
    CuVector<float> data(4097);
    data.SetRandn();
    cuda_one(1, 256, data.Data(), data.Dim());
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::triton_sequence_f32 via cuda_sequence");
    CuVector<float> data(4097);
    data.SetZero();
    cuda_sequence(dummy_grid, dummy_block, data.Data(), data.Dim(), 0.25f);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::triton_splice_f32 via cuda_splice");
    CuMatrix<float> src(40, 12), dst(40, 36);
    src.SetRandn();
    dst.SetZero();
    std::vector<int32_cuda> off_cpu(dst.NumCols() / src.NumCols(), 0);
    for (size_t i = 0; i < off_cpu.size(); ++i) {
      off_cpu[i] = static_cast<int32_cuda>(i % 3) - 1;
    }
    CuArray<int32_cuda> off_cuda(off_cpu);
    cuda_splice(dummy_grid, dummy_block, dst.Data(), src.Data(), off_cuda.Data(),
                dst.Dim(), src.Dim());
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::triton_randomize_f32 via cuda_randomize");
    CuMatrix<float> src(48, 24), dst(48, 24);
    src.SetRandn();
    dst.SetZero();
    std::vector<int32_cuda> reorder_cpu(dst.NumRows());
    for (int32 i = 0; i < dst.NumRows(); ++i) reorder_cpu[i] = (i * 7) % dst.NumRows();
    CuArray<int32_cuda> reorder_cuda(reorder_cpu);
    cuda_randomize(dummy_grid, dummy_block, dst.Data(), src.Data(),
                   reorder_cuda.Data(), dst.Dim(), src.Dim());
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::triton_vec_apply_ceiling_f32 via cuda_vec_apply_ceiling");
    CuVector<float> v(4097), count(4097);
    v.SetRandn();
    count.SetZero();
    cuda_vec_apply_ceiling(1, 256, v.Data(), 0.35f, count.Data(), v.Dim());
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::triton_vec_apply_floor_f32 via cuda_vec_apply_floor");
    CuVector<float> v(4097), count(4097);
    v.SetRandn();
    count.SetZero();
    cuda_vec_apply_floor(1, 256, v.Data(), -0.5f, count.Data(), v.Dim());
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::triton_add_row_ranges_f32 via cuda_add_row_ranges");
    CuMatrix<float> src(32, 20), dst(16, 20);
    src.SetRandn();
    dst.SetZero();
    std::vector<Int32Pair> pairs(dst.NumRows());
    for (int32 r = 0; r < dst.NumRows(); ++r) {
      pairs[r].first = r % 4;
      pairs[r].second = pairs[r].first + 8;
    }
    CuArray<Int32Pair> pairs_cuda(pairs);
    cuda_add_row_ranges(dummy_grid, dummy_block, dst.Data(), dst.Dim(),
                        src.Data(), src.Dim(), pairs_cuda.Data());
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::triton_add_to_rows_f32 via cuda_add_to_rows");
    CuMatrix<float> src(24, 32), dst(24, 32);
    src.SetRandn();
    dst.SetRandn();
    std::vector<int32_cuda> reorder_cpu(src.NumRows());
    for (int32 r = 0; r < src.NumRows(); ++r) reorder_cpu[r] = (r * 5) % src.NumRows();
    CuArray<int32_cuda> reorder_cuda(reorder_cpu);
    cuda_add_to_rows(dummy_grid, dummy_block, 0.75f, dst.Data(), src.Data(),
                     reorder_cuda.Data(), src.Dim(), dst.Stride());
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::triton_sum_column_ranges_f32 via cuda_sum_column_ranges");
    CuMatrix<float> src(21, 30), dst(21, 10);
    src.SetRandn();
    dst.SetZero();
    std::vector<Int32Pair> pairs(dst.NumCols());
    for (int32 c = 0; c < dst.NumCols(); ++c) {
      pairs[c].first = c * 2;
      pairs[c].second = pairs[c].first + 2;
    }
    CuArray<Int32Pair> pairs_cuda(pairs);
    cuda_sum_column_ranges(dummy_grid, dummy_block, dst.Data(), dst.Dim(),
                           src.Data(), src.Dim(), pairs_cuda.Data());
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::triton_apply_mask_f32 (direct Triton C-ABI)");
    CuMatrix<float> mat(27, 29);
    mat.SetRandn();
    std::vector<char> mask_host(mat.NumRows() * mat.NumCols(), 1);
    for (int32 i = 0; i < mat.NumRows(); ++i) {
      for (int32 j = 0; j < mat.NumCols(); ++j) {
        if (((i + j) % 5) == 0) mask_host[i * mat.NumCols() + j] = 0;
      }
    }
    char* mask_dev = nullptr;
    KALDI_ASSERT(cudaMalloc(reinterpret_cast<void**>(&mask_dev), mask_host.size()) == cudaSuccess);
    KALDI_ASSERT(cudaMemcpy(mask_dev, mask_host.data(), mask_host.size(),
                            cudaMemcpyHostToDevice) == cudaSuccess);
    MatrixDim mask_dim;
    mask_dim.rows = mat.NumRows();
    mask_dim.cols = mat.NumCols();
    mask_dim.stride = mat.NumCols();
    triton_apply_mask_f32(mat.Data(),
                          reinterpret_cast<const int8_t*>(mask_dev),
                          mat.NumRows(), mat.NumCols(),
                          mat.Stride(), mask_dim.stride, nullptr);
    KALDI_ASSERT(cudaFree(mask_dev) == cudaSuccess);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::triton_equal_element_mask_f32 via cuda_equal_element_mask");
    CuMatrix<float> mat1(31, 17), mat2(31, 17), mask(31, 17);
    mat1.SetRandn();
    mat2.CopyFromMat(mat1);
    mask.SetZero();
    cuda_equal_element_mask(dummy_grid, dummy_block, mat1.Data(), mat2.Data(),
                            mask.Data(), mat1.Dim(), mat2.Stride(), mask.Stride());
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::triton_mul_rows_f32 via cuda_mul_rows");
    CuMatrix<float> src(23, 19), dst(23, 19);
    src.SetRandn();
    dst.SetRandn();
    std::vector<int32_cuda> reorder_cpu(dst.NumRows());
    for (int32 r = 0; r < dst.NumRows(); ++r) reorder_cpu[r] = (r * 3) % dst.NumRows();
    CuArray<int32_cuda> reorder_cuda(reorder_cpu);
    cuda_mul_rows(dummy_grid, dummy_block, dst.Data(), src.Data(),
                  reorder_cuda.Data(), dst.Dim(), src.Stride());
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::triton_set_mat_mat_div_mat_f32 via cuda_set_mat_mat_div_mat");
    CuMatrix<float> A(25, 21), B(25, 21), C(25, 21), dst(25, 21);
    A.SetRandn();
    B.SetRandn();
    C.SetRandUniform();
    dst.SetZero();
    cuda_set_mat_mat_div_mat(dummy_grid, dummy_block, A.Data(), B.Data(), C.Data(),
                             dst.Data(), dst.Dim(), A.Stride(), B.Stride(), C.Stride());
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }
}

void RunAddDiagVecMatProbe() {
  ScopedNvtxRange range("Module::add_diag_vec_mat");

  {
    ScopedNvtxRange op(
        "Dispatch::triton_add_diag_vec_mat_f32 via CuMatrixBase::AddDiagVecMat");
    CuMatrix<float> dst(72, 48), src(72, 48);
    CuVector<float> diag(72);
    dst.SetRandn();
    src.SetRandn();
    diag.SetRandn();
    dst.AddDiagVecMat(0.75f, diag, src, kNoTrans, 0.25f);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op(
        "Dispatch::triton_add_diag_vec_mat_f32_trans via CuMatrixBase::AddDiagVecMat");
    CuMatrix<float> dst(45, 63), src(63, 45);
    CuVector<float> diag(45);
    dst.SetRandn();
    src.SetRandn();
    diag.SetRandn();
    dst.AddDiagVecMat(-1.25f, diag, src, kTrans, 0.5f);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }
}

void RunReductionProbe() {
  ScopedNvtxRange range("Module::reduction");

  {
    ScopedNvtxRange op(
        "Dispatch::triton_sum_mat_cols_f32 via CuMatrixBase::Sum");
    CuMatrix<float> mat(79, 53);
    mat.SetRandn();
    BaseFloat value = mat.Sum();
    static_cast<void>(value);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op(
        "Dispatch::triton_max_mat_cols_f32 via CuMatrixBase::Max");
    CuMatrix<float> mat(61, 47);
    mat.SetRandn();
    BaseFloat value = mat.Max();
    static_cast<void>(value);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op(
        "Dispatch::triton_min_mat_cols_f32 via CuMatrixBase::Min");
    CuMatrix<float> mat(67, 41);
    mat.SetRandn();
    BaseFloat value = mat.Min();
    static_cast<void>(value);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op(
        "Dispatch::triton_add_row_sum_mat_f32 via CuVectorBase::AddRowSumMat");
    CuMatrix<float> mat(73, 59);
    CuVector<float> result(59);
    mat.SetRandn();
    result.SetRandn();
    result.AddRowSumMat(0.75f, mat, 0.25f);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op(
        "Dispatch::triton_add_col_sum_mat_f32 via CuVectorBase::AddColSumMat");
    CuMatrix<float> mat(57, 71);
    CuVector<float> result(57);
    mat.SetRandn();
    result.SetRandn();
    result.AddColSumMat(-1.25f, mat, 0.5f);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::triton_vec_sum_f32 via CuVectorBase::Sum");
    CuVector<float> vec(4097);
    vec.SetRandn();
    BaseFloat value = vec.Sum();
    static_cast<void>(value);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::triton_vec_min_f32 via CuVectorBase::Min");
    CuVector<float> vec(4097);
    vec.SetRandn();
    BaseFloat value = vec.Min();
    static_cast<void>(value);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::triton_vec_max_f32 via CuVectorBase::Max");
    CuVector<float> vec(4097);
    vec.SetRandn();
    BaseFloat value = vec.Max();
    static_cast<void>(value);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }
}

void RunReductionExtProbe() {
  ScopedNvtxRange range("Module::reduction_ext");
  dim3 dummy_grid(1, 1, 1), dummy_block(1, 1, 1);

  {
    ScopedNvtxRange op("Dispatch::cuda_frobenius_norm_sq_f32");
    CuMatrix<float> mat(73, 59);
    CuVector<float> out(1);
    mat.SetRandn();
    out.SetZero();
    cuda_frobenius_norm_sq_f32(out.Data(), mat.Data(), mat.NumRows(),
                               mat.NumCols(), mat.Stride());
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::cuda_transform_reduce_mat_cols_f32");
    CuMatrix<float> mat(67, 41);
    CuVector<float> out(mat.NumRows());
    mat.SetRandn();
    out.SetZero();
    cuda_transform_reduce_mat_cols_f32(out.Data(), mat.Data(), mat.NumRows(),
                                       mat.NumCols(), mat.Stride(), 2.0f, 2);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::cuda_transform_reduce_mat_rows_f32");
    CuMatrix<float> mat(61, 47);
    CuVector<float> out(mat.NumCols());
    mat.SetRandn();
    out.SetZero();
    cuda_transform_reduce_mat_rows_f32(out.Data(), mat.Data(), mat.NumRows(),
                                       mat.NumCols(), mat.Stride(), 2.0f, 2);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::cuda_vec_transform_reduce_f32");
    CuVector<float> vec(4097);
    CuVector<float> out(1);
    vec.SetRandn();
    out.SetZero();
    cuda_vec_transform_reduce_f32(out.Data(), vec.Data(), vec.Dim(), 2.0f, 2);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::cuda_group_spec_pnorm");
    const int32 rows = 19;
    const int32 y_cols = 11;
    const int32 group_size = 4;
    const int32 src_cols = y_cols * group_size;
    CuMatrix<float> x(rows, src_cols);
    CuMatrix<float> y(rows, y_cols);
    x.SetRandn();
    y.SetZero();
    MatrixDim d;
    d.rows = y.NumRows();
    d.cols = y.NumCols();
    d.stride = y.Stride();
    cuda_group_spec_pnorm(dummy_grid, dummy_block, y.Data(), x.Data(), d,
                          x.Stride(), group_size, 2.0f);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }
}

void RunSoftmaxNormProbe() {
  ScopedNvtxRange range("Module::softmax_norm");

  {
    ScopedNvtxRange op(
        "Dispatch::triton_softmax_f32 via CuMatrixBase::ApplySoftMaxPerRow");
    CuMatrix<float> src(48, 96), dst(48, 96);
    src.SetRandn();
    dst.CopyFromMat(src);
    dst.ApplySoftMaxPerRow();
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op(
        "Dispatch::triton_softmax_f32 via CuVectorBase::ApplySoftMax");
    CuVector<float> vec(4096);
    vec.SetRandn();
    vec.ApplySoftMax();
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op(
        "Dispatch::triton_log_softmax_f32 via CuMatrixBase::ApplyLogSoftMaxPerRow");
    CuMatrix<float> src(41, 73), dst(41, 73);
    src.SetRandn();
    dst.CopyFromMat(src);
    dst.ApplyLogSoftMaxPerRow();
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op(
        "Dispatch::triton_log_softmax_f32 via CuVectorBase::ApplyLogSoftMax");
    CuVector<float> vec(3073);
    vec.SetRandn();
    vec.ApplyLogSoftMax();
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op(
        "Dispatch::triton_diff_softmax_f32 via CuMatrixBase::DiffSoftmaxPerRow");
    CuMatrix<float> value(37, 89), diff(37, 89), out(37, 89);
    value.SetRandn();
    value.ApplySoftMaxPerRow();
    diff.SetRandn();
    out.SetZero();
    out.DiffSoftmaxPerRow(value, diff);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op(
        "Dispatch::triton_diff_log_softmax_f32 via CuMatrixBase::DiffLogSoftmaxPerRow");
    CuMatrix<float> out_value(33, 65), out_deriv(33, 65), in_deriv(33, 65);
    out_value.SetRandn();
    out_value.ApplyLogSoftMaxPerRow();
    out_deriv.SetRandn();
    in_deriv.SetZero();
    in_deriv.DiffLogSoftmaxPerRow(out_value, out_deriv);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op(
        "Dispatch::triton_normalize_per_row_f32 via cu::NormalizePerRow");
    CuMatrix<float> in(29, 80), out(29, 80);
    in.SetRandn();
    cu::NormalizePerRow(in, 1.0f, false, &out);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op(
        "Dispatch::triton_normalize_per_row_f32_log via cu::NormalizePerRow");
    CuMatrix<float> in(27, 63), out(27, 64);
    in.SetRandn();
    cu::NormalizePerRow(in, 0.3456f, true, &out);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }
}

void RunSpectralProbe() {
  ScopedNvtxRange range("Module::spectral");

  CudaSpectralFeatureOptions opts;
  opts.feature_type = MFCC;
  opts.mfcc_opts.use_energy = true;
  opts.mfcc_opts.raw_energy = false;
  opts.mfcc_opts.cepstral_lifter = 22.0f;
  opts.mfcc_opts.energy_floor = 1.0e-6f;
  opts.mfcc_opts.frame_opts.snip_edges = true;
  opts.mfcc_opts.frame_opts.dither = 0.1f;
  opts.mfcc_opts.frame_opts.remove_dc_offset = true;
  opts.mfcc_opts.frame_opts.preemph_coeff = 0.97f;

  CudaSpectralFeatures spectral(opts);
  CuVector<float> wave(16000);
  wave.SetRandn();
  CuMatrix<float> features;

  {
    ScopedNvtxRange op("Dispatch::triton_spectral_compute_features via CudaSpectralFeatures::ComputeFeatures(MFCC)");
    spectral.ComputeFeatures(wave, 16000.0f, 1.0f, &features);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }
}

void RunActivationDiffProbe() {
  ScopedNvtxRange range("Module::activation_diff");

  {
    ScopedNvtxRange op(
        "Dispatch::triton_diff_sigmoid_f32 via CuMatrixBase::DiffSigmoid");
    CuMatrix<float> value(45, 67), diff(45, 67), out(45, 67);
    value.SetRandn();
    value.Sigmoid(value);
    diff.SetRandn();
    out.SetZero();
    out.DiffSigmoid(value, diff);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op(
        "Dispatch::triton_diff_tanh_f32 via CuMatrixBase::DiffTanh");
    CuMatrix<float> value(37, 71), diff(37, 71), out(37, 71);
    value.SetRandn();
    value.Tanh(value);
    diff.SetRandn();
    out.SetZero();
    out.DiffTanh(value, diff);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op(
        "Dispatch::triton_parametric_relu_f32 via CuMatrixBase::ParametricRelu");
    CuMatrix<float> src(33, 48), out(33, 48);
    CuVector<float> alpha(48), beta(48);
    src.SetRandn();
    alpha.SetRandUniform();
    alpha.Add(0.5f);
    beta.SetRandUniform();
    beta.Scale(0.1f);
    out.ParametricRelu(src, alpha, beta);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op(
        "Dispatch::triton_diff_parametric_relu_f32 via CuMatrixBase::DiffParametricRelu");
    CuMatrix<float> value(29, 40), diff(29, 40), out(29, 40);
    CuVector<float> alpha(40), beta(40);
    value.SetRandn();
    alpha.SetRandUniform();
    alpha.Add(0.5f);
    beta.SetRandUniform();
    beta.Scale(0.1f);
    value.ParametricRelu(value, alpha, beta);
    diff.SetRandn();
    out.SetZero();
    out.DiffParametricRelu(value, diff, alpha, beta);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op(
        "Dispatch::triton_group_pnorm_f32 via CuMatrixBase::GroupPnorm");
    CuMatrix<float> src(31, 64), out(31, 16);
    src.SetRandn();
    out.GroupPnorm(src, 2.0f);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op(
        "Dispatch::triton_group_max_f32 via CuMatrixBase::GroupMax");
    CuMatrix<float> src(27, 60), out(27, 15);
    src.SetRandn();
    out.GroupMax(src);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op(
        "Dispatch::triton_calc_group_max_deriv_f32 via CuMatrixBase::GroupMaxDeriv");
    CuMatrix<float> input(25, 72), maxv(25, 18), deriv(25, 72);
    input.SetRandn();
    maxv.GroupMax(input);
    deriv.SetZero();
    deriv.GroupMaxDeriv(input, maxv);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op(
        "Dispatch::triton_diff_xent_f32 via CuMatrixBase::DiffXent");
    CuMatrix<float> net_out(41, 23);
    CuArray<int32> tgt(41);
    CuVector<float> log_post(41);
    std::vector<int32> host_tgt(41);
    net_out.SetRandn();
    net_out.ApplySoftMaxPerRow();
    for (int32 i = 0; i < 41; ++i) host_tgt[i] = i % 23;
    tgt.CopyFromVec(host_tgt);
    log_post.SetZero();
    net_out.DiffXent(tgt, &log_post);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }
}

void RunCopyOpsProbe() {
  ScopedNvtxRange range("Module::copy_ops");

  {
    ScopedNvtxRange op(
        "Dispatch::triton_copy_low_upp_f32 via CuMatrixBase::CopyLowerToUpper");
    CuMatrix<float> mat(64, 64);
    mat.SetRandn();
    mat.CopyLowerToUpper();
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op(
        "Dispatch::triton_copy_upp_low_f32 via CuMatrixBase::CopyUpperToLower");
    CuMatrix<float> mat(63, 63);
    mat.SetRandn();
    mat.CopyUpperToLower();
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op(
        "Dispatch::triton_copy_from_sp_f32 via CuMatrixBase::CopyFromSp");
    CuMatrix<float> src(48, 48), dst(48, 48);
    src.SetRandn();
    src.CopyLowerToUpper();
    CuSpMatrix<float> packed(src, kTakeLower);
    dst.SetZero();
    dst.CopyFromSp(packed);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op(
        "Dispatch::triton_copy_rows_from_vec_f32 via CuMatrixBase::CopyRowsFromVec");
    CuMatrix<float> mat(45, 73);
    CuVector<float> vec(73);
    vec.SetRandn();
    mat.SetZero();
    mat.CopyRowsFromVec(vec);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op(
        "Dispatch::triton_set_zero_above_diag_f32 via CuMatrixBase::SetZeroAboveDiag");
    CuMatrix<float> mat(61, 59);
    mat.SetRandn();
    mat.SetZeroAboveDiag();
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op(
        "Dispatch::triton_take_lower_f32 via CuSpMatrix::CopyFromMat(kTakeLower)");
    CuMatrix<float> src(52, 52);
    src.SetRandn();
    CuSpMatrix<float> packed(src, kTakeLower);
    static_cast<void>(packed);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op(
        "Dispatch::triton_take_upper_f32 via CuSpMatrix::CopyFromMat(kTakeUpper)");
    CuMatrix<float> src(56, 56);
    src.SetRandn();
    CuSpMatrix<float> packed(src, kTakeUpper);
    static_cast<void>(packed);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op(
        "Dispatch::triton_take_mean_f32 via CuSpMatrix::CopyFromMat(kTakeMean)");
    CuMatrix<float> src(60, 60);
    src.SetRandn();
    CuSpMatrix<float> packed(src, kTakeMean);
    static_cast<void>(packed);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op(
        "Dispatch::triton_copy_from_tp_f32 via CuMatrixBase::CopyFromTp(kNoTrans)");
    CuMatrix<float> src(44, 44), dst(44, 44);
    src.SetRandn();
    src.SetZeroAboveDiag();
    CuTpMatrix<float> packed(src);
    dst.SetZero();
    dst.CopyFromTp(packed, kNoTrans);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op(
        "Dispatch::triton_copy_from_tp_trans_f32 via CuMatrixBase::CopyFromTp(kTrans)");
    CuMatrix<float> src(40, 40), dst(40, 40);
    src.SetRandn();
    src.SetZeroAboveDiag();
    CuTpMatrix<float> packed(src);
    dst.SetZero();
    dst.CopyFromTp(packed, kTrans);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op(
        "Dispatch::triton_copy_col_from_mat_fd_f32 via cuda_copy_col_from_mat_fd");
    CuMatrix<float> mat(57, 21);
    CuVector<float> vec(57);
    mat.SetRandn();
    vec.SetZero();
    int dim_block = CU1DBLOCK;
    int dim_grid = n_blocks(vec.Dim(), CU1DBLOCK);
    cuda_copy_col_from_mat_fd(dim_grid, dim_block, vec.Data(), 7, mat.Data(),
                              mat.Dim(), vec.Dim());
    CU_SAFE_CALL(cudaGetLastError());
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op(
        "Dispatch::triton_copy_col_from_mat_df_f64 via CuVectorBase<double>::CopyColFromMat(CuMatrixBase<float>)");
    CuMatrix<float> mat(53, 19);
    CuVector<double> vec(53);
    mat.SetRandn();
    vec.SetZero();
    vec.CopyColFromMat(mat, 5);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op(
        "Dispatch::triton_copy_cols_f32 via CuMatrixBase::CopyCols");
    CuMatrix<float> src(33, 17), dst(33, 13);
    std::vector<int32> reorder_host = {0, 3, -1, 5, 7, 9, -1, 11, 13, 15, 16,
                                       -1, 1};
    CuArray<int32> reorder(reorder_host);
    src.SetRandn();
    dst.SetZero();
    dst.CopyCols(src, reorder);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op(
        "Dispatch::triton_add_cols_f32 via CuMatrixBase::AddCols");
    CuMatrix<float> src(35, 18), dst(35, 12);
    std::vector<int32> reorder_host = {1, -1, 3, 5, 7, 9, -1, 11, 13, 15, 17,
                                       0};
    CuArray<int32> reorder(reorder_host);
    src.SetRandn();
    dst.SetRandn();
    dst.AddCols(src, reorder);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op(
        "Dispatch::triton_copy_rows_f32 via CuMatrixBase::CopyRows");
    CuMatrix<float> src(22, 29), dst(15, 29);
    std::vector<int32> reorder_host = {0, 2, -1, 4, 6, 8, 10, -1, 12, 14, 16,
                                       18, 20, -1, 21};
    CuArray<int32> reorder(reorder_host);
    src.SetRandn();
    dst.SetZero();
    dst.CopyRows(src, reorder);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op(
        "Dispatch::triton_add_rows_f32 via CuMatrixBase::AddRows");
    CuMatrix<float> src(24, 27), dst(16, 27);
    std::vector<int32> reorder_host = {1, -1, 3, 5, 7, 9, 11, -1,
                                       13, 15, 17, 19, 21, -1, 22, 23};
    CuArray<int32> reorder(reorder_host);
    src.SetRandn();
    dst.SetRandn();
    dst.AddRows(0.75f, src, reorder);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }
}

void RunSparseOpsProbe() {
  ScopedNvtxRange range("Module::sparse_ops");

  SparseMatrix<float> host_smat(36, 24);
  host_smat.SetRandn(0.72f);
  CuSparseMatrix<float> smat(host_smat);

  {
    ScopedNvtxRange op(
        "Dispatch::triton_copy_from_smat_f32 via CuSparseMatrix::CopyToMat(kNoTrans)");
    CuMatrix<float> dst(smat.NumRows(), smat.NumCols());
    dst.SetZero();
    smat.CopyToMat(&dst, kNoTrans);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op(
        "Dispatch::triton_copy_from_smat_trans_f32 via CuSparseMatrix::CopyToMat(kTrans)");
    CuMatrix<float> dst(smat.NumCols(), smat.NumRows());
    dst.SetZero();
    smat.CopyToMat(&dst, kTrans);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op(
        "Dispatch::triton_add_smat_f32 via CuMatrixBase::AddSmat(kNoTrans)");
    CuMatrix<float> dst(smat.NumRows(), smat.NumCols());
    dst.SetRandn();
    dst.AddSmat(0.75f, smat, kNoTrans);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op(
        "Dispatch::triton_add_smat_trans_f32 via CuMatrixBase::AddSmat(kTrans)");
    CuMatrix<float> dst(smat.NumCols(), smat.NumRows());
    dst.SetRandn();
    dst.AddSmat(-0.5f, smat, kTrans);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op(
        "Dispatch::triton_trace_mat_smat_f32 via TraceMatSmat(kNoTrans)");
    CuMatrix<float> mat(smat.NumCols(), smat.NumRows());
    mat.SetRandn();
    BaseFloat trace = TraceMatSmat(mat, smat, kNoTrans);
    static_cast<void>(trace);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op(
        "Dispatch::triton_trace_mat_smat_trans_f32 via TraceMatSmat(kTrans)");
    CuMatrix<float> mat(smat.NumRows(), smat.NumCols());
    mat.SetRandn();
    BaseFloat trace = TraceMatSmat(mat, smat, kTrans);
    static_cast<void>(trace);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op(
        "Dispatch::triton_select_rows_f32 via CuSparseMatrix::SelectRows");
    std::vector<int32> row_indexes = {0, 2, 5, 7, 11, 13, 17, 23, 29, 35};
    CuArray<int32> row_indexes_cuda(row_indexes);
    CuSparseMatrix<float> selected;
    selected.SelectRows(row_indexes_cuda, smat);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }
}

void RunIndexedOpsProbe() {
  ScopedNvtxRange range("Module::indexed_ops");
  dim3 dummy_grid(1, 1, 1), dummy_block(1, 1, 1);

  {
    ScopedNvtxRange op("Dispatch::triton_matrix_lookup_f32 via CuMatrixBase::Lookup");
    CuMatrix<float> mat(24, 16);
    mat.SetRandn();
    std::vector<Int32Pair> indices(12);
    for (int32 i = 0; i < 12; ++i) {
      indices[i].first = i % mat.NumRows();
      indices[i].second = (i * 3) % mat.NumCols();
    }
    std::vector<float> out(indices.size(), 0.0f);
    mat.Lookup(indices, out.data());
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op(
        "Dispatch::triton_comp_obj_deriv_f32 via CuMatrix::CompObjfAndDeriv");
    CuMatrix<float> output(20, 32), deriv(20, 32);
    output.SetRandUniform();
    output.Add(0.1f);
    deriv.SetZero();
    std::vector<MatrixElement<float> > labels(64);
    for (int32 i = 0; i < 64; ++i) {
      labels[i].row = i % output.NumRows();
      labels[i].column = (i * 5) % output.NumCols();
      labels[i].weight = 0.1f + 0.01f * (i % 11);
    }
    float tot_objf = 0.0f, tot_weight = 0.0f;
    deriv.CompObjfAndDeriv(labels, output, &tot_objf, &tot_weight);
    static_cast<void>(tot_objf);
    static_cast<void>(tot_weight);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op(
        "Dispatch::triton_matrix_add_elements_f32 via CuMatrixBase::AddElements(vector)");
    CuMatrix<float> mat(18, 28);
    mat.SetRandn();
    std::vector<MatrixElement<float> > elems(40);
    for (int32 i = 0; i < 40; ++i) {
      elems[i].row = (i * 7) % mat.NumRows();
      elems[i].column = (i * 11) % mat.NumCols();
      elems[i].weight = -0.4f + 0.02f * i;
    }
    mat.AddElements(0.75f, elems);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op(
        "Dispatch::triton_matrix_add_indexed_values_f32 via CuMatrixBase::AddElements(CuArray)");
    CuMatrix<float> mat(16, 22);
    mat.SetRandn();
    std::vector<Int32Pair> host_indices(24);
    Vector<float> host_values(24);
    for (int32 i = 0; i < 24; ++i) {
      host_indices[i].first = (i * 3) % mat.NumRows();
      host_indices[i].second = (i * 5) % mat.NumCols();
      host_values(i) = 0.2f + 0.03f * i;
    }
    CuArray<Int32Pair> indices(host_indices);
    mat.AddElements(-0.5f, indices, host_values.Data());
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op(
        "Dispatch::triton_matrix_add_to_elements_f32 via CuMatrixBase::AddToElements");
    CuMatrix<float> mat(32, 18);
    mat.SetRandn();
    std::vector<int32> host_map(mat.NumRows(), -1);
    for (int32 r = 0; r < mat.NumRows(); ++r) {
      if (r % 5 != 0) host_map[r] = (r * 7) % mat.NumCols();
    }
    CuArray<int32> map_cuda(host_map);
    mat.AddToElements(0.25f, map_cuda);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op(
        "Dispatch::triton_vector_copy_elements_f32 via CuVectorBase::CopyElements");
    CuMatrix<float> src(48, 24);
    src.SetRandn();
    std::vector<int32> cols(src.NumRows(), 0);
    for (int32 i = 0; i < src.NumRows(); ++i) cols[i] = (i * 3) % src.NumCols();
    CuArray<int32> cols_cuda(cols);
    CuVector<float> dst(src.NumRows());
    dst.SetZero();
    dst.CopyElements(src, kNoTrans, cols_cuda);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }

  {
    ScopedNvtxRange op("Dispatch::triton_sy_add_tr2_f32 via cuda_sy_add_tr2");
    CuMatrix<float> t(20, 20), s(20, 20);
    t.SetRandn();
    t.SetZeroAboveDiag();
    s.SetRandn();
    dim3 dim_block(CU1DBLOCK, 1, 1);
    dim3 dim_grid(n_blocks(t.NumRows() * t.NumRows(), CU1DBLOCK), 1, 1);
    cuda_sy_add_tr2(dim_grid, dim_block, 0.75f, 0.25f, t.Data(), t.Dim(),
                    s.Data(), s.Dim());
    CU_SAFE_CALL(cudaGetLastError());
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }
}

void WriteIvectorAssets(const std::string &artifact_dir,
                       OnlineIvectorExtractionConfig *config,
                       int32 base_feat_dim) {
  const int32 num_gauss = 4;
  const int32 ivector_dim = base_feat_dim + 3;
  const int32 left_context = 1;
  const int32 right_context = 1;
  const int32 splice_size = left_context + 1 + right_context;

  std::string diag_ubm_path = JoinPath(artifact_dir, "probe_final.dubm");
  std::string extractor_path = JoinPath(artifact_dir, "probe_final.ie");
  std::string lda_path = JoinPath(artifact_dir, "probe_final.mat");
  std::string cmvn_path = JoinPath(artifact_dir, "probe_global_cmvn.mat");
  std::string splice_conf_path = JoinPath(artifact_dir, "probe_splice.conf");
  std::string cmvn_conf_path = JoinPath(artifact_dir, "probe_online_cmvn.conf");

  DiagGmm diag_ubm;
  InitRandDiagGmmLocal(base_feat_dim, num_gauss, &diag_ubm);
  WriteKaldiObject(diag_ubm, diag_ubm_path, true);

  FullGmm full_gmm;
  InitRandFullGmmLocal(base_feat_dim, num_gauss, &full_gmm);
  IvectorExtractorOptions ivector_opts;
  ivector_opts.ivector_dim = ivector_dim;
  ivector_opts.use_weights = false;
  IvectorExtractor extractor(ivector_opts, full_gmm);
  WriteKaldiObject(extractor, extractor_path, true);

  Matrix<BaseFloat> lda(base_feat_dim, base_feat_dim * splice_size + 1);
  lda.SetRandn();
  WriteKaldiObject(lda, lda_path, true);

  Matrix<double> global_cmvn_stats(2, base_feat_dim + 1);
  global_cmvn_stats.SetZero();
  for (int32 c = 0; c < base_feat_dim; ++c) {
    global_cmvn_stats(0, c) = 0.1 * (c + 1);
    global_cmvn_stats(1, c) = 5.0 + c;
  }
  global_cmvn_stats(0, base_feat_dim) = 100.0;
  global_cmvn_stats(1, base_feat_dim) = 100.0;
  WriteKaldiObject(global_cmvn_stats, cmvn_path, true);

  WriteTextFile(splice_conf_path,
                "--left-context=1\n"
                "--right-context=1\n");
  WriteTextFile(cmvn_conf_path,
                "--cmn-window=300\n"
                "--norm-means=true\n"
                "--norm-vars=false\n");

  config->lda_mat_rxfilename = lda_path;
  config->global_cmvn_stats_rxfilename = cmvn_path;
  config->splice_config_rxfilename = splice_conf_path;
  config->cmvn_config_rxfilename = cmvn_conf_path;
  config->diag_ubm_rxfilename = diag_ubm_path;
  config->ivector_extractor_rxfilename = extractor_path;
  config->online_cmvn_iextractor = false;
  config->ivector_period = 1;
  config->num_gselect = std::min<int32>(5, num_gauss);
  config->min_post = 0.025;
  config->posterior_scale = 0.1;
  config->max_count = 100.0;
  config->use_most_recent_ivector = true;
  config->greedy_ivector_extractor = true;
}

void RunIvectorProbe(const std::string &artifact_dir) {
  ScopedNvtxRange range("Module::ivector");
  const int32 base_feat_dim = 5;
  OnlineIvectorExtractionConfig config;
  WriteIvectorAssets(artifact_dir, &config, base_feat_dim);

  IvectorExtractorFastCuda extractor(config);
  CuMatrix<float> feats(20, base_feat_dim);
  CuVector<float> ivector;
  feats.SetRandn();

  {
    ScopedNvtxRange op("Dispatch::IvectorExtractorFastCuda::GetIvector");
    extractor.GetIvector(feats, &ivector);
    CU_SAFE_CALL(cudaDeviceSynchronize());
  }
}

void RunCudaDecoderProbe() {
  ScopedNvtxRange range("Module::cuda_decoder");
  using cuda_decoder::CudaDecoder;
  using cuda_decoder::CudaDecoderConfig;
  using cuda_decoder::CudaFst;

  fst::StdVectorFst graph;
  graph.AddState();  // 0
  graph.AddState();  // 1
  graph.AddState();  // 2
  graph.AddState();  // 3
  graph.AddState();  // 4
  graph.AddState();  // 5
  graph.AddState();  // 6
  graph.SetStart(0);
  graph.AddArc(0, fst::StdArc(0, 0, 0.0f, 1));
  graph.AddArc(0, fst::StdArc(0, 0, 0.0f, 2));
  graph.AddArc(1, fst::StdArc(1, 101, 0.1f, 3));
  graph.AddArc(2, fst::StdArc(1, 101, 0.2f, 3));
  graph.AddArc(3, fst::StdArc(0, 0, 0.0f, 4));
  graph.AddArc(4, fst::StdArc(0, 0, 0.0f, 5));
  graph.AddArc(5, fst::StdArc(2, 102, 0.1f, 6));
  graph.SetFinal(6, 0.0f);

  CudaFst cuda_fst(graph);
  CudaDecoderConfig config;
  config.default_beam = 20.0f;
  config.lattice_beam = 10.0f;
  config.max_active = 256;
  config.main_q_capacity = 2048;
  config.aux_q_capacity = 4096;
  config.ComputeConfig();
  CudaDecoder decoder(cuda_fst, config, 1, 1);

  std::vector<int32> channels(1, 0);
  decoder.InitDecoding(channels);

  CuMatrix<BaseFloat> likes(2, 3);
  likes.Set(-10.0f);
  likes(0, 1) = 0.0f;
  likes(1, 2) = 0.0f;
  std::vector<std::pair<int32, const BaseFloat *> > lanes(1);
  for (int32 frame = 0; frame < likes.NumRows(); ++frame) {
    lanes[0] = {0, likes.Data() + frame * likes.Stride()};
    ScopedNvtxRange op("Dispatch::CudaDecoder::AdvanceDecoding");
    decoder.AdvanceDecoding(lanes);
  }

  KALDI_ASSERT(decoder.NumFramesDecoded(0) == 2);

  Lattice best_path;
  {
    ScopedNvtxRange op("Dispatch::CudaDecoder::GetBestPath");
    std::vector<Lattice *> out(1, &best_path);
    decoder.GetBestPath(channels, out, true);
  }

  std::vector<int32> words;
  for (int32 s = best_path.Start(); s != fst::kNoStateId;) {
    if (best_path.Final(s) != LatticeWeight::Zero()) break;
    KALDI_ASSERT(best_path.NumArcs(s) == 1);
    fst::ArcIterator<Lattice> aiter(best_path, s);
    const LatticeArc arc = aiter.Value();
    words.push_back(arc.olabel);
    s = arc.nextstate;
  }
  std::vector<int32> expected_words{101, 102};
  KALDI_ASSERT(words == expected_words);

  Lattice raw_lat;
  {
    ScopedNvtxRange op("Dispatch::CudaDecoder::GetRawLattice");
    std::vector<Lattice *> out(1, &raw_lat);
    decoder.GetRawLattice(channels, out, true);
  }
  KALDI_ASSERT(raw_lat.Start() != fst::kNoStateId);
}

}  // namespace
}  // namespace kaldi

int main(int argc, char *argv[]) {
  using namespace kaldi;
  try {
    const char *usage =
        "Probe real Kaldi C++ Triton dispatch paths for Nsight Systems.\n"
        "Usage: triton-dispatch-probe [options]\n";

    ParseOptions po(usage);
    std::string module = "all";
    std::string artifact_dir = ".";
    po.Register("module", &module, "Module to run: elementwise_unary|elementwise_binary|vec_rowcol|vec_seq_ops|add_diag_vec_mat|reduction|reduction_ext|softmax_norm|activation_diff|trace_and_diag|copy_ops|sparse_ops|indexed_ops|mat_copy_ext|cu_matrix_closure|cu_matrix_matmul|cu_matrix_sparse_dense|cu_matrix_vec_outer|compress|grad_ops|lstm|training_ops|chain_hmm|cmvn|batched_cmvn|spectral|batched_spectral|ivector|batched_ivector|cuda_decoder|all");
    po.Register("artifact-dir", &artifact_dir, "Directory for generated probe assets");
    po.Read(argc, argv);

    EnsureDir(artifact_dir);

    g_cuda_allocator.SetOptions(g_allocator_options);
    CuDevice::Instantiate().SelectGpuId("yes");
    CuDevice::Instantiate().AllowMultithreading();

    KALDI_LOG << "KALDI_KERNEL_BACKEND="
              << (std::getenv("KALDI_KERNEL_BACKEND") ?
                  std::getenv("KALDI_KERNEL_BACKEND") : "<unset>");

    if (module == "elementwise_unary" || module == "all") {
      RunElementwiseUnaryProbe();
    }
    if (module == "elementwise_binary" || module == "all") {
      RunElementwiseBinaryProbe();
    }
    if (module == "vec_rowcol" || module == "all") RunVecRowcolProbe();
    if (module == "vec_seq_ops" || module == "all") RunVecSeqOpsProbe();
    if (module == "add_diag_vec_mat" || module == "all") RunAddDiagVecMatProbe();
    if (module == "reduction" || module == "all") RunReductionProbe();
    if (module == "reduction_ext" || module == "all") RunReductionExtProbe();
    if (module == "softmax_norm" || module == "all") RunSoftmaxNormProbe();
    if (module == "spectral" || module == "all") RunSpectralProbe();
    if (module == "activation_diff" || module == "all") RunActivationDiffProbe();
    if (module == "trace_and_diag" || module == "all") RunTraceAndDiagProbe();
    if (module == "copy_ops" || module == "all") RunCopyOpsProbe();
    if (module == "sparse_ops" || module == "all") RunSparseOpsProbe();
    if (module == "indexed_ops" || module == "all") RunIndexedOpsProbe();
    if (module == "mat_copy_ext" || module == "all") RunMatCopyExtProbe();
    if (module == "cu_matrix_closure" || module == "all") RunCuMatrixClosureProbe();
    if (module == "cu_matrix_matmul" || module == "all") RunCuMatrixMatmulProbe();
    if (module == "cu_matrix_sparse_dense" || module == "all") RunCuMatrixSparseDenseProbe();
    if (module == "cu_matrix_vec_outer" || module == "all") RunCuMatrixVecOuterProbe();
    if (module == "compress" || module == "all") RunCompressProbe();
    if (module == "grad_ops" || module == "all") RunGradOpsProbe();
    if (module == "lstm" || module == "all") RunLstmProbe();
    if (module == "training_ops" || module == "all") RunTrainingOpsProbe();
    if (module == "chain_hmm" || module == "all") RunChainHmmProbe();
    if (module == "cmvn" || module == "all") RunCmvnProbe();
    if (module == "batched_cmvn" || module == "all") RunBatchedCmvnProbe();
    if (module == "batched_spectral" || module == "all")
      RunBatchedSpectralProbe();
    if (module == "ivector" || module == "all") RunIvectorProbe(artifact_dir);
    if (module == "batched_ivector" || module == "all")
      RunBatchedIvectorProbe();
    if (module == "cuda_decoder" || module == "all") RunCudaDecoderProbe();

    KALDI_LOG << "Probe finished successfully for module=" << module;
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    return -1;
  }
}
