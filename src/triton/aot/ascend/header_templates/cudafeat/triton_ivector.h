// AUTO-GENERATED -- DO NOT EDIT
// C/C++ callable interface for Triton i-vector feature kernels.
//
// square_matrix      compiled with BLOCK_M=32, BLOCK_N=32.
//                    Grid: ((num_rows+31)/32, (num_cols+31)/32).
// splice_features    compiled with BLOCK=128.
//                    Grid: (num_frames,).
// batched_gemv       compiled with BLOCK_COL=64, BLOCK_ROW=32.
//                    Grid: ((cols+63)/64,).
//                    Output C MUST be pre-zeroed (single writer per column
//                    tile accumulates across all batches).
// get_matrix_sum_db  compiled with BLOCK_ROW=4, BLOCK_COL=32.
//                    Grid: ((num_rows+3)/4, (num_cols+31)/32).
//                    Accumulates into retval[b]; zeroes retval[1-b].
// update_lq_terms    compiled with BLOCK=1024. Grid: (1,).
//                    Single-program kernel (matches original <<<1, 1024>>>).
// matmul_nt_t        two variants. Generic: BLOCK_M=32, BLOCK_N=32, BLOCK_K=32,
//                    grid ((M+31)/32, (N+31)/32). Shape-specialized: the tile
//                    geometry registered for the backend in
//                    kernels/cudafeat/ivector.py MATMUL_NT_T_TUNED_CONFIGS
//                    (Ascend 910B: 128x128x32, GROUP_M=8, 1-D grid of
//                    ceil(M/128)*ceil(N/128)). Selected inside the ABI on an
//                    exact (N, K) match with M >= BLOCK_M, else generic.
//                    Same numerics either way (identical ieee reduction).
// matmul_t_nt        compiled with BLOCK_M=32, BLOCK_N=32, BLOCK_K=32.
//                    Grid: ((M+31)/32, (N+31)/32).
// matvec_t           compiled with BLOCK_COL=64, BLOCK_ROW=32.
//                    Grid: ((cols+63)/64,).
#pragma once

#if defined(HAVE_CUDA) && HAVE_CUDA == 1 && !defined(__IS_HIP_COMPILE__)
#  include <cuda.h>
#else
#  ifndef CUstream
typedef void* CUstream;
#  endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

void triton_square_matrix_f32_init(void);
void triton_square_matrix_f32(const float* feats, float* feats_sq,
                               int num_rows, int num_cols,
                               int ldf, int lds,
                               CUstream stream);

void triton_splice_features_f32_init(void);
void triton_splice_features_f32(const float* feats, float* sfeats,
                                  int num_frames, int feat_dim,
                                  int left, int size,
                                  int ldf, int lds,
                                  CUstream stream);

void triton_batched_gemv_reduce_f32_init(void);
void triton_batched_gemv_reduce_f32(const float* A, const float* X, float* C,
                                     int rows, int cols,
                                     int lda, int ldx,
                                     int batch_size,
                                     CUstream stream);

void triton_get_matrix_sum_double_buffer_f32_init(void);
void triton_get_matrix_sum_double_buffer_f32(float* A, float* retval,
                                              int b,
                                              int num_rows, int num_cols,
                                              int lda, float scale,
                                              CUstream stream);

void triton_update_linear_and_quadratic_terms_f32_init(void);
void triton_update_linear_and_quadratic_terms_f32(int n,
                                                   float old_num_frames,
                                                   float prior_offset,
                                                   float* cur_tot_weight,
                                                   int max_count,
                                                   float* quadratic,
                                                   float* linear,
                                                   CUstream stream);

void triton_matmul_nt_t_f32_init(void);
void triton_matmul_nt_t_f32(const float* A, const float* B, float* C,
                             int M, int N, int K,
                             int lda, int ldb, int ldc,
                             float alpha, float beta,
                             CUstream stream);

void triton_matmul_t_nt_f32_init(void);
void triton_matmul_t_nt_f32(const float* A, const float* B, float* C,
                             int M, int N, int K,
                             int lda, int ldb, int ldc,
                             float alpha, float beta,
                             CUstream stream);

void triton_matvec_t_f32_init(void);
void triton_matvec_t_f32(const float* A, const float* x, float* y,
                          int rows, int cols,
                          int lda,
                          float alpha, float beta,
                          CUstream stream);

#ifdef __cplusplus
}  // extern "C"
#endif

