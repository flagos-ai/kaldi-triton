// cudafeatbin/ivector-solve-benchmark.cc

#include <iomanip>
#include <string>
#include <vector>

#include "base/kaldi-common.h"
#include "base/timer.h"
#include "cudafeat/feature-online-batched-ivector-cuda-kernels.h"
#include "cudafeat/online-ivector-feature-cuda-kernels.h"
#include "cudamatrix/cu-matrix-lib.h"
#include "util/common-utils.h"

namespace kaldi {
namespace {

SpMatrix<float> MakeRandomSpd(int32 dim) {
  Matrix<float> src(dim, dim);
  src.SetRandn();
  SpMatrix<float> spd(dim);
  spd.AddMat2(1.0f, src, kNoTrans, 0.0f);
  spd.AddToDiag(dim);
  return spd;
}

void SolvePackedCpu(const CuSpMatrix<float> &quadratic, CuVector<float> *linear) {
  SpMatrix<float> quadratic_cpu(quadratic);
  TpMatrix<float> chol(quadratic_cpu.NumRows());
  chol.Cholesky(quadratic_cpu);
  Vector<float> linear_cpu(*linear);
  linear_cpu.Solve(chol, kNoTrans);
  linear->CopyFromVec(linear_cpu);
}

void SolveDenseCpu(const CuMatrix<float> &quadratic_flat, int32 lane,
                   int32 dim, CuVectorBase<float> *linear) {
  CuSubMatrix<float> lane_quad(quadratic_flat.Data() + lane * quadratic_flat.Stride(),
                               dim, dim, dim);
  Matrix<float> quad_dense(dim, dim, kUndefined);
  lane_quad.CopyToMat(&quad_dense);
  SpMatrix<float> quad_sp(dim);
  quad_sp.CopyFromMat(quad_dense);
  TpMatrix<float> chol(dim);
  chol.Cholesky(quad_sp);
  Vector<float> linear_cpu(*linear);
  linear_cpu.Solve(chol, kNoTrans);
  linear->CopyFromVec(linear_cpu);
}

double BenchmarkSingle(int32 dim, int32 warmup, int32 iters,
                       double *cpu_ms, double *gpu_ms, float *max_abs_err) {
  SpMatrix<float> quadratic_cpu = MakeRandomSpd(dim);
  CuSpMatrix<float> quadratic(quadratic_cpu);

  Vector<float> rhs_host(dim);
  rhs_host.SetRandn();
  CuVector<float> rhs_init(rhs_host);
  CuVector<float> rhs_cpu(rhs_host);
  CuVector<float> rhs_gpu(rhs_host);

  for (int32 i = 0; i < warmup; ++i) {
    rhs_gpu.CopyFromVec(rhs_init);
    solve_spd_packed(dim, quadratic.Data(), rhs_gpu.Data());
  }
  CU_SAFE_CALL(cudaDeviceSynchronize());
  {
    Timer t;
    for (int32 i = 0; i < iters; ++i) {
      rhs_cpu.CopyFromVec(rhs_init);
      SolvePackedCpu(quadratic, &rhs_cpu);
    }
    CU_SAFE_CALL(cudaDeviceSynchronize());
    *cpu_ms = 1000.0 * t.Elapsed() / iters;
  }
  {
    Timer t;
    for (int32 i = 0; i < iters; ++i) {
      rhs_gpu.CopyFromVec(rhs_init);
      solve_spd_packed(dim, quadratic.Data(), rhs_gpu.Data());
    }
    CU_SAFE_CALL(cudaDeviceSynchronize());
    *gpu_ms = 1000.0 * t.Elapsed() / iters;
  }

  rhs_cpu.CopyFromVec(rhs_init);
  rhs_gpu.CopyFromVec(rhs_init);
  SolvePackedCpu(quadratic, &rhs_cpu);
  solve_spd_packed(dim, quadratic.Data(), rhs_gpu.Data());
  CU_SAFE_CALL(cudaDeviceSynchronize());

  Vector<float> cpu_host(rhs_cpu), gpu_host(rhs_gpu);
  *max_abs_err = 0.0f;
  for (int32 i = 0; i < dim; ++i) {
    *max_abs_err = std::max(*max_abs_err, std::fabs(cpu_host(i) - gpu_host(i)));
  }
  return *cpu_ms / *gpu_ms;
}

double BenchmarkBatched(int32 dim, int32 num_lanes, int32 warmup, int32 iters,
                        double *cpu_ms, double *gpu_ms, float *max_abs_err) {
  CuMatrix<float> quadratic(num_lanes, dim * dim, kUndefined);
  Vector<float> rhs_host(num_lanes * dim);
  rhs_host.SetRandn();

  Matrix<float> quad_host(num_lanes, dim * dim, kUndefined);
  for (int32 lane = 0; lane < num_lanes; ++lane) {
    SpMatrix<float> spd = MakeRandomSpd(dim);
    Matrix<float> dense(dim, dim, kUndefined);
    dense.CopyFromSp(spd);
    for (int32 row = 0; row < dim; ++row) {
      for (int32 col = 0; col < dim; ++col) {
        quad_host(lane, row * dim + col) = dense(row, col);
      }
    }
  }
  quadratic.CopyFromMat(quad_host);

  CuVector<float> rhs_init(rhs_host);
  CuVector<float> rhs_cpu(rhs_host);
  CuVector<float> rhs_gpu(rhs_host);

  for (int32 i = 0; i < warmup; ++i) {
    rhs_gpu.CopyFromVec(rhs_init);
    batched_solve_spd_dense(dim, quadratic.Data(), dim, quadratic.Stride(),
                            rhs_gpu.Data(), dim, num_lanes);
  }
  CU_SAFE_CALL(cudaDeviceSynchronize());

  {
    Timer t;
    for (int32 i = 0; i < iters; ++i) {
      rhs_cpu.CopyFromVec(rhs_init);
      for (int32 lane = 0; lane < num_lanes; ++lane) {
        CuSubVector<float> lane_rhs(rhs_cpu, lane * dim, dim);
        SolveDenseCpu(quadratic, lane, dim, &lane_rhs);
      }
    }
    CU_SAFE_CALL(cudaDeviceSynchronize());
    *cpu_ms = 1000.0 * t.Elapsed() / iters;
  }

  {
    Timer t;
    for (int32 i = 0; i < iters; ++i) {
      rhs_gpu.CopyFromVec(rhs_init);
      batched_solve_spd_dense(dim, quadratic.Data(), dim, quadratic.Stride(),
                              rhs_gpu.Data(), dim, num_lanes);
    }
    CU_SAFE_CALL(cudaDeviceSynchronize());
    *gpu_ms = 1000.0 * t.Elapsed() / iters;
  }

  rhs_cpu.CopyFromVec(rhs_init);
  rhs_gpu.CopyFromVec(rhs_init);
  for (int32 lane = 0; lane < num_lanes; ++lane) {
    CuSubVector<float> lane_rhs(rhs_cpu, lane * dim, dim);
    SolveDenseCpu(quadratic, lane, dim, &lane_rhs);
  }
  batched_solve_spd_dense(dim, quadratic.Data(), dim, quadratic.Stride(),
                          rhs_gpu.Data(), dim, num_lanes);
  CU_SAFE_CALL(cudaDeviceSynchronize());

  Vector<float> cpu_host(rhs_cpu), gpu_host(rhs_gpu);
  *max_abs_err = 0.0f;
  for (int32 i = 0; i < num_lanes * dim; ++i) {
    *max_abs_err = std::max(*max_abs_err, std::fabs(cpu_host(i) - gpu_host(i)));
  }
  return *cpu_ms / *gpu_ms;
}

}  // namespace
}  // namespace kaldi

int main(int argc, char *argv[]) {
  using namespace kaldi;

#if HAVE_CUDA != 1
  KALDI_ERR << "ivector-solve-benchmark requires CUDA build.";
#endif

  int32 dim = 100;
  int32 num_lanes = 64;
  int32 warmup = 20;
  int32 iters = 200;

  ParseOptions po(
      "Benchmark the remaining ivector SPD solve paths on CPU vs GPU.\n"
      "Usage: ivector-solve-benchmark [options]\n");
  po.Register("dim", &dim, "SPD system dimension.");
  po.Register("num-lanes", &num_lanes, "Number of batched ivector lanes.");
  po.Register("warmup", &warmup, "Warmup iterations.");
  po.Register("iters", &iters, "Benchmark iterations.");
  po.Read(argc, argv);

  CuDevice &device = CuDevice::Instantiate();
  device.SelectGpuId("yes");
  device.AllowMultithreading();

  double single_cpu_ms = 0.0, single_gpu_ms = 0.0;
  double batched_cpu_ms = 0.0, batched_gpu_ms = 0.0;
  float single_err = 0.0f, batched_err = 0.0f;

  double single_speedup = BenchmarkSingle(dim, warmup, iters,
                                          &single_cpu_ms, &single_gpu_ms,
                                          &single_err);
  double batched_speedup = BenchmarkBatched(dim, num_lanes, warmup, iters,
                                            &batched_cpu_ms, &batched_gpu_ms,
                                            &batched_err);

  std::cout << std::fixed << std::setprecision(4);
  std::cout << "ivector single solve:  cpu_ms=" << single_cpu_ms
            << " gpu_ms=" << single_gpu_ms
            << " speedup=" << single_speedup
            << " max_abs_err=" << single_err << "\n";
  std::cout << "ivector batched solve: cpu_ms=" << batched_cpu_ms
            << " gpu_ms=" << batched_gpu_ms
            << " speedup=" << batched_speedup
            << " max_abs_err=" << batched_err << "\n";
  std::cout << "cu-sparse-matrix transpose: no GPU candidate accepted in this run; "
               "see migration plan whitelist section.\n";

  return 0;
}
