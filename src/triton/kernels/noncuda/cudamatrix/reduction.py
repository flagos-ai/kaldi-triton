"""Non-CUDA replacement sources for cudamatrix reduction kernels.

The first Ascend pass reuses the shared Triton implementation through explicit
imports while separating the AOT source selection path from CUDA-native
`cu-kernels.cu`.
"""

from kernels.cudamatrix.reduction import (
    add_col_sum_mat_kernel_f32,
    add_col_sum_mat_npu,
    add_row_sum_mat_kernel_f32,
    add_row_sum_mat_npu,
    max_mat_cols_kernel_f32,
    max_mat_cols_npu,
    min_mat_cols_kernel_f32,
    min_mat_cols_npu,
    sum_mat_cols_kernel_f32,
    sum_mat_cols_npu,
    vec_max_kernel_f32,
    vec_max_npu,
    vec_min_kernel_f32,
    vec_min_npu,
    vec_sum_kernel_f32,
    vec_sum_npu,
)
