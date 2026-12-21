# NVIDIA CUDA 与 Triton 算子映射

[六平台构建](../../docs/multi-platform.md) · [功能验证](../../docs/testing-guide.md) · [NVIDIA AOT](aot/nvidia/)

## 1. 如何查表

通过 CUDA 函数名定位 JIT 实现和 AOT 入口。下表记录源码接入关系。设备验证结果见[功能测试汇总](../../README.md#功能测试结果)。

## 2. 共享算子清单

### 2.1 基础模块

清单有 180 行，`mul_rows_group_mat_kernel_f32` 被两个模块复用，按符号去重得到 179 个。为兼容清单解析工具，小节标题保留逻辑路径 `src/kernels/`，各节的源码链接指向实际的 `src/triton/kernels/` 目录。四个融合算子在 2.2.4 节单列。

#### 2.1.1 cudamatrix 模块

##### `src/kernels/cudamatrix/elementwise_unary.py`

[共享源码](kernels/cudamatrix/elementwise_unary.py)

| Triton JIT | CUDA | AOT C ABI | JIT | AOT | Dispatch |
|---|---|---|:---:|:---:|:---:|
| `sigmoid_kernel_f32` | `cuda_sigmoid` | `triton_sigmoid_f32` | ✅ | ✅ | ✅ |
| `tanh_kernel_f32` | `cuda_tanh` | `triton_tanh_f32` | ✅ | ✅ | ✅ |
| `exp_kernel_f32` | `cuda_exp` | `triton_exp_f32` | ✅ | ✅ | ✅ |
| `log_kernel_f32` | `cuda_log` | `triton_log_f32` | ✅ | ✅ | ✅ |
| `pow_kernel_f32` | `cuda_pow` | `triton_pow_f32` | ✅ | ✅ | ✅ |
| `pow_abs_kernel_f32` | `cuda_pow_abs` | `triton_pow_abs_f32` | ✅ | ✅ | ✅ |
| `ceiling_kernel_f32` | `cuda_ceiling` | `triton_ceiling_f32` | ✅ | ✅ | ✅ |
| `floor_kernel_f32` | `cuda_floor` | `triton_floor_f32` | ✅ | ✅ | ✅ |
| `exp_limited_kernel_f32` | `cuda_exp_limited` | `triton_exp_limited_f32` | ✅ | ✅ | ✅ |
| `exp_special_kernel_f32` | `cuda_exp_special` | `triton_exp_special_f32` | ✅ | ✅ | ✅ |
| `heaviside_kernel_f32` | `cuda_heaviside` | `triton_heaviside_f32` | ✅ | ✅ | ✅ |
| `soft_hinge_kernel_f32` | `cuda_soft_hinge` | `triton_soft_hinge_f32` | ✅ | ✅ | ✅ |
| `invert_elements_kernel_f32` | `cuda_invert_elements` | `triton_invert_elements_f32` | ✅ | ✅ | ✅ |
| `vec_apply_exp_kernel_f32` | `cuda_vec_apply_exp` | `triton_vec_apply_exp_f32` | ✅ | ✅ | ✅ |
| `vec_apply_log_kernel_f32` | `cuda_vec_apply_log` | `triton_vec_apply_log_f32` | ✅ | ✅ | ✅ |

##### `src/kernels/cudamatrix/elementwise_binary.py`

[共享源码](kernels/cudamatrix/elementwise_binary.py)

| Triton JIT | CUDA | AOT C ABI | JIT | AOT | Dispatch |
|---|---|---|:---:|:---:|:---:|
| `add_scalar_kernel_f32` | `cuda_add_scalar` | `triton_add_scalar_f32` | ✅ | ✅ | ✅ |
| `scale_kernel_f32` | `cuda_scale` | `triton_scale_f32` | ✅ | ✅ | ✅ |
| `set_const_kernel_f32` | `cuda_set_const` | `triton_set_const_f32` | ✅ | ✅ | ✅ |
| `mul_elements_kernel_f32` | `cuda_mul_elements` | `triton_mul_elements_f32` | ✅ | ✅ | ✅ |
| `div_elements_kernel_f32` | `cuda_div_elements` | `triton_div_elements_f32` | ✅ | ✅ | ✅ |
| `max_elements_kernel_f32` | `cuda_max` | `triton_max_elements_f32` | ✅ | ✅ | ✅ |
| `min_elements_kernel_f32` | `cuda_min` | `triton_min_elements_f32` | ✅ | ✅ | ✅ |
| `add_mat_kernel_f32` | `cuda_add_mat` | `triton_add_mat_f32` | ✅ | ✅ | ✅ |
| `ensure_nonzero_kernel_f32` | `cuda_ensure_nonzero` | `triton_ensure_nonzero_f32` | ✅ | ✅ | ✅ |

##### `src/kernels/cudamatrix/vec_rowcol.py`

[共享源码](kernels/cudamatrix/vec_rowcol.py)

| Triton JIT | CUDA | AOT C ABI | JIT | AOT | Dispatch |
|---|---|---|:---:|:---:|:---:|
| `mul_cols_vec_kernel_f32` | `cuda_mul_cols_vec` | `triton_mul_cols_vec_f32` | ✅ | ✅ | ✅ |
| `mul_rows_vec_kernel_f32` | `cuda_mul_rows_vec` | `triton_mul_rows_vec_f32` | ✅ | ✅ | ✅ |
| `div_rows_vec_kernel_f32` | `cuda_div_rows_vec` | `triton_div_rows_vec_f32` | ✅ | ✅ | ✅ |
| `add_vec_to_cols_kernel_f32` | `cuda_add_vec_to_cols` | `triton_add_vec_to_cols_f32` | ✅ | ✅ | ✅ |
| `add_vec_to_rows_kernel_f32` | `cuda_add_vec_to_rows` | `triton_add_vec_to_rows_f32` | ✅ | ✅ | ✅ |
| `add_mat_diag_vec_kernel_f32` | `cuda_add_mat_diag_vec` | `triton_add_mat_diag_vec_f32` | ✅ | ✅ | ✅ |
| `mul_rows_group_mat_kernel_f32` | `cuda_mul_rows_group_mat` | `triton_mul_rows_group_mat_f32` | ✅ | ✅ | ✅ |
| `vec_mul_elements_kernel_f32` | `cuda_vec_mul_elements` | `triton_vec_mul_elements_f32` | ✅ | ✅ | ✅ |
| `add_vec_vec_kernel_f32` | `cuda_vec_axpby_elements` | `triton_add_vec_vec_f32` | ✅ | ✅ | ✅ |
| `replace_value_kernel_f32` | `cuda_replace_value` | `triton_replace_value_f32` | ✅ | ✅ | ✅ |

##### `src/kernels/cudamatrix/add_diag_vec_mat.py`

[共享源码](kernels/cudamatrix/add_diag_vec_mat.py)

| Triton JIT | CUDA | AOT C ABI | JIT | AOT | Dispatch |
|---|---|---|:---:|:---:|:---:|
| `add_diag_vec_mat_kernel_f32` | `cuda_add_diag_vec_mat` | `triton_add_diag_vec_mat_f32` | ✅ | ✅ | ✅ |

##### `src/kernels/cudamatrix/reduction.py`

[共享源码](kernels/cudamatrix/reduction.py)

| Triton JIT | CUDA | AOT C ABI | JIT | AOT | Dispatch |
|---|---|---|:---:|:---:|:---:|
| `sum_mat_cols_kernel_f32` | `cuda_sum_mat_cols` | `triton_sum_mat_cols_f32` | ✅ | ✅ | ✅ |
| `max_mat_cols_kernel_f32` | `cuda_max_mat_cols` | `triton_max_mat_cols_f32` | ✅ | ✅ | ✅ |
| `min_mat_cols_kernel_f32` | `cuda_min_mat_cols` | `triton_min_mat_cols_f32` | ✅ | ✅ | ✅ |
| `add_row_sum_mat_kernel_f32` | `cuda_add_row_sum_mat` | `triton_add_row_sum_mat_f32` | ✅ | ✅ | ✅ |
| `add_col_sum_mat_kernel_f32` | `cuda_add_col_sum_mat` | `triton_add_col_sum_mat_f32` | ✅ | ✅ | ✅ |
| `vec_sum_kernel_f32` | `cuda_vec_sum` | `triton_vec_sum_f32` | ✅ | ✅ | ✅ |
| `vec_min_kernel_f32` | `cuda_vec_min` | `triton_vec_min_f32` | ✅ | ✅ | ✅ |
| `vec_max_kernel_f32` | `cuda_vec_max` | `triton_vec_max_f32` | ✅ | ✅ | ✅ |

##### `src/kernels/cudamatrix/softmax_norm.py`

[共享源码](kernels/cudamatrix/softmax_norm.py)

| Triton JIT | CUDA | AOT C ABI | JIT | AOT | Dispatch |
|---|---|---|:---:|:---:|:---:|
| `softmax_kernel_f32` | `cuda_softmax` | `triton_softmax_f32` | ✅ | ✅ | ✅ |
| `log_softmax_kernel_f32` | `cuda_log_softmax` | `triton_log_softmax_f32` | ✅ | ✅ | ✅ |
| `diff_softmax_kernel_f32` | `cuda_diff_softmax` | `triton_diff_softmax_f32` | ✅ | ✅ | ✅ |
| `diff_log_softmax_kernel_f32` | `cuda_diff_log_softmax` | `triton_diff_log_softmax_f32` | ✅ | ✅ | ✅ |
| `normalize_per_row_kernel_f32` | `cuda_normalize_per_row` | `triton_normalize_per_row_f32` | ✅ | ✅ | ✅ |

##### `src/kernels/cudamatrix/activation_diff.py`

[共享源码](kernels/cudamatrix/activation_diff.py)

| Triton JIT | CUDA | AOT C ABI | JIT | AOT | Dispatch |
|---|---|---|:---:|:---:|:---:|
| `diff_sigmoid_kernel_f32` | `cuda_diff_sigmoid` | `triton_diff_sigmoid_f32` | ✅ | ✅ | ✅ |
| `diff_tanh_kernel_f32` | `cuda_diff_tanh` | `triton_diff_tanh_f32` | ✅ | ✅ | ✅ |
| `parametric_relu_kernel_f32` | `cuda_parametric_relu` | `triton_parametric_relu_f32` | ✅ | ✅ | ✅ |
| `diff_parametric_relu_kernel_f32` | `cuda_diff_parametric_relu` | `triton_diff_parametric_relu_f32` | ✅ | ✅ | ✅ |
| `group_pnorm_kernel_f32` | `cuda_group_pnorm` | `triton_group_pnorm_f32` | ✅ | ✅ | ✅ |
| `group_max_kernel_f32` | `cuda_group_max` | `triton_group_max_f32` | ✅ | ✅ | ✅ |
| `calc_group_max_deriv_kernel_f32` | `cuda_calc_group_max_deriv` | `triton_calc_group_max_deriv_f32` | ✅ | ✅ | ✅ |
| `mul_rows_group_mat_kernel_f32` | `cuda_mul_rows_group_mat` | `triton_mul_rows_group_mat_f32` | ✅ | ✅ | ✅ |
| `diff_xent_kernel_f32` | `cuda_diff_xent` | `triton_diff_xent_f32` | ✅ | ✅ | ✅ |

##### `src/kernels/cudamatrix/trace_and_diag.py`

[共享源码](kernels/cudamatrix/trace_and_diag.py)

| Triton JIT | CUDA | AOT C ABI | JIT | AOT | Dispatch |
|---|---|---|:---:|:---:|:---:|
| `trace_mat_mat_trans_kernel_f32` | `cuda_trace_mat_mat_trans` | `triton_trace_mat_mat_trans_f32` | ✅ | ✅ | ✅ |
| `trace_mat_mat_kernel_f32` | `cuda_trace_mat_mat` | `triton_trace_mat_mat_f32` | ✅ | ✅ | ✅ |
| `add_diag_mat_mat_MNT_kernel_f32` | `cuda_add_diag_mat_mat` (MNT) | `triton_add_diag_mat_mat_MNT_f32` | ✅ | ✅ | ✅ |
| `add_diag_mat_mat_MTN_kernel_f32` | `cuda_add_diag_mat_mat` (MTN) | `triton_add_diag_mat_mat_MTN_f32` | ✅ | ✅ | ✅ |
| `add_diag_mat_mat_MN_kernel_f32` | `cuda_add_diag_mat_mat` (MN) | `triton_add_diag_mat_mat_MN_f32` | ✅ | ✅ | ✅ |
| `set_diag_kernel_f32` | `cuda_set_diag` | `triton_set_diag_f32` | ✅ | ✅ | ✅ |
| `set_diag_packed_kernel_f32` | `cuda_set_diag_packed` | `triton_set_diag_packed_f32` | ✅ | ✅ | ✅ |
| `add_diag_packed_kernel_f32` | `cuda_add_diag_packed` | `triton_add_diag_packed_f32` | ✅ | ✅ | ✅ |
| `scale_diag_packed_kernel_f32` | `cuda_scale_diag_packed` | `triton_scale_diag_packed_f32` | ✅ | ✅ | ✅ |
| `vec_copy_diag_from_packed_kernel_f32` | `cuda_vec_copy_diag_from_packed` | `triton_vec_copy_diag_from_packed_f32` | ✅ | ✅ | ✅ |

##### `src/kernels/cudamatrix/copy_ops.py`

[共享源码](kernels/cudamatrix/copy_ops.py)

| Triton JIT | CUDA | AOT C ABI | JIT | AOT | Dispatch |
|---|---|---|:---:|:---:|:---:|
| `copy_low_upp_kernel_f32` | `cuda_copy_low_upp` | `triton_copy_low_upp_f32` | ✅ | ✅ | ✅ |
| `copy_upp_low_kernel_f32` | `cuda_copy_upp_low` | `triton_copy_upp_low_f32` | ✅ | ✅ | ✅ |
| `copy_from_sp_kernel_f32` | `cuda_copy_from_sp` | `triton_copy_from_sp_f32` | ✅ | ✅ | ✅ |
| `copy_rows_from_vec_kernel_f32` | `cuda_copy_rows_from_vec` | `triton_copy_rows_from_vec_f32` | ✅ | ✅ | ✅ |
| `set_zero_above_diag_kernel_f32` | `cuda_set_zero_above_diag` | `triton_set_zero_above_diag_f32` | ✅ | ✅ | ✅ |
| `take_lower_kernel_f32` | `cuda_take_lower` | `triton_take_lower_f32` | ✅ | ✅ | ✅ |
| `take_upper_kernel_f32` | `cuda_take_upper` | `triton_take_upper_f32` | ✅ | ✅ | ✅ |
| `take_mean_kernel_f32` | `cuda_take_mean` | `triton_take_mean_f32` | ✅ | ✅ | ✅ |
| `copy_from_tp_kernel_f32` | `cuda_copy_from_tp` | `triton_copy_from_tp_f32` | ✅ | ✅ | ✅ |
| `copy_from_tp_trans_kernel_f32` | `cuda_copy_from_tp_trans` | `triton_copy_from_tp_trans_f32` | ✅ | ✅ | ✅ |
| `copy_col_from_mat_fd_kernel_f32` | `cuda_copy_col_from_mat` (fd) | `triton_copy_col_from_mat_fd_f32` | ✅ | ✅ | ✅ |
| `copy_col_from_mat_df_f64_kernel` | `cuda_copy_col_from_mat` (df) | `triton_copy_col_from_mat_df_f64` | ✅ | ✅ | ✅ |
| `copy_cols_kernel_f32` | `cuda_copy_cols` | `triton_copy_cols_f32` | ✅ | ✅ | ✅ |
| `add_cols_kernel_f32` | `cuda_add_cols` | `triton_add_cols_f32` | ✅ | ✅ | ✅ |
| `copy_rows_kernel_f32` | `cuda_copy_rows` | `triton_copy_rows_f32` | ✅ | ✅ | ✅ |
| `add_rows_kernel_f32` | `cuda_add_rows` | `triton_add_rows_f32` | ✅ | ✅ | ✅ |

##### `src/kernels/cudamatrix/training_ops.py`

[共享源码](kernels/cudamatrix/training_ops.py)

| Triton JIT | CUDA | AOT C ABI | JIT | AOT | Dispatch |
|---|---|---|:---:|:---:|:---:|
| `set_bias_params_kernel_f32` | `cuda_set_bias_params` | `triton_set_bias_params_f32` | ✅ | ✅ | ✅ |
| `regularize_l1_kernel_f32` | `cuda_regularize_l1` | `triton_regularize_l1_f32` | ✅ | ✅ | ✅ |
| `find_row_max_id_kernel_f32` | `cuda_find_row_max_id` | `triton_find_row_max_id_f32` | ✅ | ✅ | ✅ |

#### 2.1.2 chain 模块

##### `src/kernels/chain/chain_hmm.py`

[共享源码](kernels/chain/chain_hmm.py)

| Triton JIT | CUDA | AOT C ABI | JIT | AOT | Dispatch |
|---|---|---|:---:|:---:|:---:|
| `chain_hmm_forward_kernel` | `cuda_chain_hmm_forward` | `triton_chain_hmm_forward_f32` | ✅ | ✅ | ✅ |
| `chain_hmm_backward_kernel` | `cuda_chain_hmm_backward` | `triton_chain_hmm_backward_f32` | ✅ | ✅ | ✅ |
| `penalize_out_of_range_kernel` | `cuda_penalize_out_of_range` | `triton_penalize_out_of_range_f32` | ✅ | ✅ | ✅ |

#### 2.1.3 cudafeat 模块

##### `src/kernels/cudafeat/spectral.py`

[共享源码](kernels/cudafeat/spectral.py)

| Triton JIT | CUDA | AOT C ABI | JIT | AOT | Dispatch |
|---|---|---|:---:|:---:|:---:|
| `apply_lifter_and_floor_energy_kernel` | `apply_lifter_and_floor_energy_kernel` | `triton_apply_lifter_and_floor_energy_f32` | ✅ | ✅ | ✅ |
| `power_spectrum_kernel` | `power_spectrum_kernel` | `triton_power_spectrum_f32` | ✅ | ✅ | ✅ |
| `mel_banks_compute_kernel` | `mel_banks_compute_kernel` | `triton_mel_banks_compute_f32` | ✅ | ✅ | ✅ |
| `process_window_kernel` | `process_window_kernel` | `triton_process_window_f32` | ✅ | ✅ | ✅ |
| `extract_window_kernel` | `extract_window_kernel` | `triton_extract_window_f32` | ✅ | ✅ | ✅ |
| `dot_log_kernel` | `dot_log_kernel` | `triton_dot_log_f32` | ✅ | ✅ | ✅ |

##### `src/kernels/cudafeat/cmvn.py`

[共享源码](kernels/cudafeat/cmvn.py)

| Triton JIT | CUDA | AOT C ABI | JIT | AOT | Dispatch |
|---|---|---|:---:|:---:|:---:|
| `compute_cmvn_stats_kernel` | `compute_cmvn_stats_kernel` | `triton_compute_cmvn_stats_f32` | ✅ | ✅ | ✅ |
| `apply_cmvn_kernel` | `apply_cmvn_kernel` | `triton_apply_cmvn_f32` | ✅ | ✅ | ✅ |
| `apply_cmvn_batched_kernel` | `apply_cmvn_batched_kernel` | `triton_apply_cmvn_batched_f32` | ✅ | ✅ | ✅ |

##### `src/kernels/cudafeat/ivector.py`

[共享源码](kernels/cudafeat/ivector.py)

| Triton JIT | CUDA | AOT C ABI | JIT | AOT | Dispatch |
|---|---|---|:---:|:---:|:---:|
| `square_matrix_kernel` | `square_matrix_kernel` | `triton_square_matrix_f32` | ✅ | ✅ | ✅ |
| `batched_gemv_reduce_kernel` | `batched_gemv_reduce_kernel` | `triton_batched_gemv_reduce_f32` | ✅ | ✅ | ✅ |
| `splice_features_kernel` | `splice_features_kernel` | `triton_splice_features_f32` | ✅ | ✅ | ✅ |
| `get_matrix_sum_double_buffer_kernel` | `get_matrix_sum_double_buffer` | `triton_get_matrix_sum_double_buffer_f32` | ✅ | ✅ | ✅ |
| `update_linear_and_quadratic_terms_kernel` | `update_linear_and_quadratic_terms` | `triton_update_linear_and_quadratic_terms_f32` | ✅ | ✅ | ✅ |

### 2.2 扩展模块

#### 2.2.1 cudamatrix 模块补充

##### `src/kernels/cudamatrix/sparse_ops.py`

[共享源码](kernels/cudamatrix/sparse_ops.py)

| Triton JIT | CUDA | AOT C ABI | JIT | AOT | Dispatch |
|---|---|---|:---:|:---:|:---:|
| `copy_from_smat_kernel_f32` | `cuda_copy_from_smat` | `triton_copy_from_smat_f32` | ✅ | ✅ | ✅ |
| `copy_from_smat_trans_kernel_f32` | `cuda_copy_from_smat_trans` | `triton_copy_from_smat_trans_f32` | ✅ | ✅ | ✅ |
| `add_smat_kernel_f32` | `cuda_add_smat` | `triton_add_smat_f32` | ✅ | ✅ | ✅ |
| `add_smat_trans_kernel_f32` | `cuda_add_smat_trans` | `triton_add_smat_trans_f32` | ✅ | ✅ | ✅ |
| `trace_mat_smat_kernel_f32` | `cuda_trace_mat_smat` | `triton_trace_mat_smat_f32` | ✅ | ✅ | ✅ |
| `trace_mat_smat_trans_kernel_f32` | `cuda_trace_mat_smat_trans` | `triton_trace_mat_smat_trans_f32` | ✅ | ✅ | ✅ |
| `select_rows_kernel_f32` | `cuda_select_rows` | `triton_select_rows_f32` | ✅ | ✅ | ✅ |

##### `src/kernels/cudamatrix/mat_copy_ext.py`

[共享源码](kernels/cudamatrix/mat_copy_ext.py)

| Triton JIT | CUDA | AOT C ABI | JIT | AOT | Dispatch |
|---|---|---|:---:|:---:|:---:|
| `copy_from_mat_kernel_f32` | `cuda_copy_from_mat` | `triton_copy_from_mat_f32` | ✅ | ✅ | ✅ |
| `copy_from_mat_trans_kernel_f32` | `cuda_copy_from_mat_trans` | `triton_copy_from_mat_trans_f32` | ✅ | ✅ | ✅ |
| `add_mat_trans_kernel_f32` | `cuda_add_mat_trans` | `triton_add_mat_trans_f32` | ✅ | ✅ | ✅ |
| `add_mat_blocks_kernel_f32` | `cuda_add_mat_blocks` | `triton_add_mat_blocks_f32` | ✅ | ✅ | ✅ |
| `add_mat_blocks_trans_kernel_f32` | `cuda_add_mat_blocks_trans` | `triton_add_mat_blocks_trans_f32` | ✅ | ✅ | ✅ |
| `add_mat_repeated_kernel_f32` | `cuda_add_mat_repeated` | `triton_add_mat_repeated_f32` | ✅ | ✅ | ✅ |
| `add_mat_blockmat_kernel_f32` | `cuda_add_mat_blockmat` | `triton_add_mat_blockmat_f32` | ✅ | ✅ | ✅ |
| `add_mat_blockmat_trans_kernel_f32` | `cuda_add_mat_blockmat_trans` | `triton_add_mat_blockmat_trans_f32` | ✅ | ✅ | ✅ |
| `block_add_mat_mat_kernel_f32` | `cuda_block_add_mat_mat` | `triton_block_add_mat_mat_f32` | ✅ | ✅ | ✅ |
| `batch_copy_mats_kernel_f32` | `cuda_batch_copy_mats` | `triton_batch_copy_mats_f32` | ✅ | ✅ | ✅ |
| `mat_copy_range_clamped_kernel_f32` | `cuda_mat_copy_range_clamped` | `triton_mat_copy_range_clamped_f32` | ✅ | ✅ | ✅ |

##### `src/kernels/cudamatrix/vec_seq_ops.py`

[共享源码](kernels/cudamatrix/vec_seq_ops.py)

| Triton JIT | CUDA | AOT C ABI | JIT | AOT | Dispatch |
|---|---|---|:---:|:---:|:---:|
| `vec_set_one_kernel_f32` | `cuda_vec_set_one` | `triton_vec_set_one_f32` | ✅ | ✅ | ✅ |
| `sequence_kernel_f32` | `cuda_sequence` | `triton_sequence_f32` | ✅ | ✅ | ✅ |
| `splice_kernel_f32` | `cuda_splice` | `triton_splice_f32` | ✅ | ✅ | ✅ |
| `randomize_kernel_f32` | `cuda_randomize` | `triton_randomize_f32` | ✅ | ✅ | ✅ |
| `vec_apply_ceiling_kernel_f32` | `cuda_vec_apply_ceiling` | `triton_vec_apply_ceiling_f32` | ✅ | ✅ | ✅ |
| `vec_apply_floor_kernel_f32` | `cuda_vec_apply_floor` | `triton_vec_apply_floor_f32` | ✅ | ✅ | ✅ |
| `add_row_ranges_kernel_f32` | `cuda_add_row_ranges` | `triton_add_row_ranges_f32` | ✅ | ✅ | ✅ |
| `add_to_rows_kernel_f32` | `cuda_add_to_rows` | `triton_add_to_rows_f32` | ✅ | ✅ | ✅ |
| `copy_to_rows_kernel_f32` | `cuda_copy_to_rows` | `triton_copy_to_rows_f32` | ✅ | ✅ | ✅ |
| `sum_column_ranges_kernel_f32` | `cuda_sum_column_ranges` | `triton_sum_column_ranges_f32` | ✅ | ✅ | ✅ |
| `apply_mask_kernel_f32` | `cuda_apply_mask` | `triton_apply_mask_f32` | ✅ | ✅ | ✅ |
| `equal_element_mask_kernel_f32` | `cuda_equal_element_mask` | `triton_equal_element_mask_f32` | ✅ | ✅ | ✅ |
| `mul_rows_kernel_f32` | `cuda_mul_rows` | `triton_mul_rows_f32` | ✅ | ✅ | ✅ |
| `set_mat_mat_div_mat_kernel_f32` | `cuda_set_mat_mat_div_mat` | `triton_set_mat_mat_div_mat_f32` | ✅ | ✅ | ✅ |

##### `src/kernels/cudamatrix/grad_ops.py`

[共享源码](kernels/cudamatrix/grad_ops.py)

| Triton JIT | CUDA | AOT C ABI | JIT | AOT | Dispatch |
|---|---|---|:---:|:---:|:---:|
| `diff_normalize_per_row_kernel_f32` | `cuda_diff_normalize_per_row` | `triton_diff_normalize_per_row_f32` | ✅ | ✅ | ✅ |
| `diff_group_pnorm_kernel_f32` | `cuda_diff_group_pnorm` | `triton_diff_group_pnorm_f32` | ✅ | ✅ | ✅ |

##### `src/kernels/cudamatrix/lstm.py`

[共享源码](kernels/cudamatrix/lstm.py)

| Triton JIT | CUDA | AOT C ABI | JIT | AOT | Dispatch |
|---|---|---|:---:|:---:|:---:|
| `lstm_nonlinearity_kernel_f32` | `cuda_lstm_nonlinearity` (`float`) | `triton_lstm_nonlinearity_f32` | ✅ | ✅ | ✅ |
| `lstm_nonlinearity_kernel_f64` | `cuda_lstm_nonlinearity` (`double`) | `triton_lstm_nonlinearity_f64` | ✅ | ✅ | ✅ |
| `diff_lstm_nonlinearity_kernel_f32` | `cuda_diff_lstm_nonlinearity` (`float`) | `triton_diff_lstm_nonlinearity_f32` | ✅ | ✅ | ✅ |
| `diff_lstm_nonlinearity_kernel_f64` | `cuda_diff_lstm_nonlinearity` (`double`) | `triton_diff_lstm_nonlinearity_f64` | ✅ | ✅ | ✅ |

##### `src/kernels/cudamatrix/compress.py`

[共享源码](kernels/cudamatrix/compress.py)

| Triton JIT | CUDA | AOT C ABI | JIT | AOT | Dispatch |
|---|---|---|:---:|:---:|:---:|
| `compress_uint8_sign_kernel` | `cuda_mat_compress_sign` | `triton_compress_uint8_sign` | ✅ | ✅ | ✅ |
| `compress_bounds_check_kernel` | `cuda_mat_compress` (bounds) | `triton_compress_bounds_check_{int8,uint8,int16,uint16}` | ✅ | ✅ | ✅ |
| `compress_no_bounds_check_kernel` | `cuda_mat_compress` (no bounds) | `triton_compress_no_bounds_check_{int8,uint8,int16,uint16}` | ✅ | ✅ | ✅ |
| `uncompress_kernel` | `cuda_mat_uncompress` | `triton_uncompress_{int8,uint8,int16,uint16}` | ✅ | ✅ | ✅ |

##### `src/kernels/cudamatrix/indexed_ops.py`

[共享源码](kernels/cudamatrix/indexed_ops.py)

| Triton JIT | CUDA | AOT C ABI | JIT | AOT | Dispatch |
|---|---|---|:---:|:---:|:---:|
| `matrix_lookup_kernel_f32` | `cuda_matrix_lookup` | `triton_matrix_lookup_f32` | ✅ | ✅ | ✅ |
| `comp_obj_deriv_kernel_f32` | `cuda_comp_obj_deriv` | `triton_comp_obj_deriv_f32` | ✅ | ✅ | ✅ |
| `matrix_add_elements_kernel_f32` | `cuda_matrix_add_elements` | `triton_matrix_add_elements_f32` | ✅ | ✅ | ✅ |
| `matrix_add_indexed_values_kernel_f32` | `cuda_matrix_add_indexed_values` | `triton_matrix_add_indexed_values_f32` | ✅ | ✅ | ✅ |
| `matrix_add_to_elements_kernel_f32` | `cuda_matrix_add_to_elements` | `triton_matrix_add_to_elements_f32` | ✅ | ✅ | ✅ |
| `vector_copy_elements_kernel_f32` | `cuda_vector_copy_elements` | `triton_vector_copy_elements_f32` | ✅ | ✅ | ✅ |
| `sy_add_tr2_kernel_f32` | `cuda_sy_add_tr2` | `triton_sy_add_tr2_f32` | ✅ | ✅ | ✅ |

##### `src/kernels/cudamatrix/reduction_ext.py`

[共享源码](kernels/cudamatrix/reduction_ext.py)

| Triton JIT | CUDA | AOT C ABI | JIT | AOT | Dispatch |
|---|---|---|:---:|:---:|:---:|
| `frobenius_norm_kernel_f32` | `cuda_vec_dot` (FrobeniusNorm) | `triton_frobenius_norm_f32` | ✅ | ✅ | ✅ |
| `transform_reduce_mat_cols_kernel_f32` | `cuda_transform_reduce_mat_cols` | `triton_transform_reduce_mat_cols_f32` | ✅ | ✅ | ✅ |
| `transform_reduce_mat_rows_kernel_f32` | `cuda_transform_reduce_mat_rows` | `triton_transform_reduce_mat_rows_f32` | ✅ | ✅ | ✅ |
| `group_transform_reduce_kernel_f32` | `cuda_group_transform_reduce` | `triton_group_transform_reduce_f32` | ✅ | ✅ | ✅ |
| `vec_transform_reduce_kernel_f32` | `cuda_vec_transform_reduce` | `triton_vec_transform_reduce_f32` | ✅ | ✅ | ✅ |

#### 2.2.2 cudafeat 在线批量流式系列

##### `src/kernels/cudafeat/batched_cmvn.py`

[共享源码](kernels/cudafeat/batched_cmvn.py)

| Triton JIT | CUDA | AOT C ABI | JIT | AOT | Dispatch |
|---|---|---|:---:|:---:|:---:|
| `batched_compute_cmvn_stats_kernel_f32` | `compute_cmvn_stats`（batched） | `triton_batched_compute_cmvn_stats_f32` | ✅ | ✅ | ✅ |
| `batched_apply_cmvn_kernel_f32` | `apply_cmvn`（batched） | `triton_batched_apply_cmvn_f32` | ✅ | ✅ | ✅ |

##### `src/kernels/cudafeat/batched_spectral.py`

[共享源码](kernels/cudafeat/batched_spectral.py)

| Triton JIT | CUDA | AOT C ABI | JIT | AOT | Dispatch |
|---|---|---|:---:|:---:|:---:|
| `batched_mel_banks_compute_kernel_f32` | `cuda_mel_banks_compute` | `triton_batched_mel_banks_compute_f32` | ✅ | ✅ | ✅ |
| `batched_apply_lifter_and_floor_energy_kernel_f32` | `cuda_apply_lifter_and_floor_energy` | `triton_batched_apply_lifter_and_floor_energy_f32` | ✅ | ✅ | ✅ |
| `batched_process_window_kernel_f32` | `cuda_process_window` | `triton_batched_process_window_f32` | ✅ | ✅ | ✅ |
| `batched_extract_window_kernel_f32` | `cuda_extract_window` | `triton_batched_extract_window_f32` | ✅ | ✅ | ✅ |
| `batched_dot_log_kernel_f32` | `cuda_dot_log` | `triton_batched_dot_log_f32` | ✅ | ✅ | ✅ |
| `batched_update_stash_kernel_f32` | `cuda_update_stash` | `triton_batched_update_stash_f32` | ✅ | ✅ | ✅ |
| `batched_power_spectrum_kernel_f32` | `cuda_power_spectrum` | `triton_batched_power_spectrum_f32` | ✅ | ✅ | ✅ |

##### `src/kernels/cudafeat/batched_ivector.py`

[共享源码](kernels/cudafeat/batched_ivector.py)

| Triton JIT | CUDA | AOT C ABI | JIT | AOT | Dispatch |
|---|---|---|:---:|:---:|:---:|
| `batched_square_matrix_kernel_f32` | `square_batched_matrix` | `triton_batched_square_matrix_f32` | ✅ | ✅ | ✅ |
| `batched_zero_invalid_posteriors_kernel_f32` | `zero_invalid_posteriors` | `triton_batched_zero_invalid_posteriors_f32` | ✅ | ✅ | ✅ |
| `batched_splice_features_kernel_f32` | `splice_features_batched` | `triton_batched_splice_features_f32` | ✅ | ✅ | ✅ |
| `batched_shift_feats_kernel_f32` | `shift_feats`（stash_feats 内调用） | `triton_batched_shift_feats_f32` | ✅ | ✅ | ✅ |
| `batched_stash_feats_kernel_f32` | `stash_feats` | `triton_batched_stash_feats_f32` | ✅ | ✅ | ✅ |
| `batched_update_linear_quadratic_kernel_f32` | `batched_update_linear_and_quadratic_terms` | `triton_batched_update_linear_quadratic_f32` | ✅ | ✅ | ✅ |
| `batched_compute_linear_term_kernel_f32` | `batched_compute_linear_term` | `triton_batched_compute_linear_term_f32` | ✅ | ✅ | ✅ |
| `batched_convert_sp_to_dense_kernel_f32` | `batched_convert_sp_to_dense` | `triton_batched_convert_sp_to_dense_f32` | ✅ | ✅ | ✅ |
| `batched_sum_posteriors_kernel_f32` | `batched_sum_posteriors` | `triton_batched_sum_posteriors_f32` | ✅ | ✅ | ✅ |
| `batched_initialize_channels_kernel_f32` | `initialize_channels` | `triton_batched_initialize_channels_f32` | ✅ | ✅ | ✅ |
| `batched_apply_and_update_stash_kernel_f32` | `apply_and_update_stash` | `triton_batched_apply_and_update_stash_f32` | ✅ | ✅ | ✅ |

#### 2.2.3 cudadecoder 系列

##### `src/kernels/cudadecoder/batched_nnet3.py`

[共享源码](kernels/cudadecoder/batched_nnet3.py)

| Triton JIT | CUDA | AOT C ABI | JIT | AOT | Dispatch |
|---|---|---|:---:|:---:|:---:|
| `build_batch_with_context_kernel_f32` | `BuildBatchWithContextKernel` | `triton_build_batch_with_context_f32` | ✅ | ✅ | ✅ |
| `build_batch_with_context_context_flush_kernel_f32` | `BuildBatchWithContextKernelContextFlush` | `triton_build_batch_with_context_context_flush_f32` | ✅ | ✅ | ✅ |
| `save_context_from_batch_kernel_f32` | `SaveContextFromBatchKernel` | `triton_save_context_from_batch_f32` | ✅ | ✅ | ✅ |

#### 2.2.4 融合算子

[`fused_ops`](kernels/cudamatrix/fused_ops.py) 提供 `matmul_bias_relu`、`scale_bias`、`residual_add_relu` 和 `reorder_matmul`。加上上述 179 项，NVIDIA 移植清单共 183 项。[`compile_fused_ops.py`](aot/nvidia/compile_fused_ops.py) 复用 CUDA 兼容实现，生成 `triton_fused_ops.so`。在构建 Kaldi 前检查库是否存在。

## 3. 验证建议

NVIDIA 支持用 `cuda` 和 `triton` 分别构建。使用相同的数据、形状和步长对比结果。若切换设备架构后出现非法内存访问，核对 AOT 目标架构、共享内存需求与启动参数。在 H20 上尤其要检查频谱、CMVN、批量特征和解码模块。
