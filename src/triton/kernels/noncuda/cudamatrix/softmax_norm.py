"""Non-CUDA replacement sources for cudamatrix softmax/normalization kernels."""

from kernels.cudamatrix.softmax_norm import (
    diff_log_softmax_kernel_f32,
    diff_log_softmax_npu,
    diff_softmax_kernel_f32,
    diff_softmax_npu,
    log_softmax_kernel_f32,
    log_softmax_npu,
    normalize_per_row_kernel_f32,
    normalize_per_row_npu,
    softmax_kernel_f32,
    softmax_npu,
)
