"""npu_rt ABI specs for the batch Ascend 3-layer conversion (all modules).

One build_<module>_specs() per bridge module, replicating the 4-layer C-ABI
bridge's exported triton_* functions as pure CANN-rt launches.  Sources of
truth:
  - kernels/{cudamatrix,cudafeat,chain}/<module>.py  (JIT kernels + launchers)
  - aot/ascend/<module>_cabi.cc                      (the C ABI: names + params)
  - aot/ascend/header_templates/...                  (the ABI kaldi compiles against)

Conventions / hard-won rules (see the pilot REPORT.md):
  - SIG_* indices are positions in the kernel's FULL parameter list;
    constexpr params are excluded from the dict (emit_args_struct skips them).
  - Warmup int scalars must never be 1 (triton equal_to_1 specialization
    would drop the arg from the npubin runtime signature); the generator's
    extract_variant guard catches any regression.
  - Warmup tensor dtypes must match the pointer type the kernel is compiled
    for (compress DTYPE 0/1/2/3 -> int8/uint8/int16/int16 buffers).
  - ABI `params` (types + order) must match the header templates exactly;
    `assignments` map kernel arg indices to the ABI parameter names.
  - Kernels whose bridge path is host-side CPU code (chain_hmm
    forward/backward, copy_col_from_mat_df_f64) are emitted via AbiSpec
    host_fn: pure rtMemcpy + CPU loops, no Python.
"""

import re  # noqa: E402
from pathlib import Path  # noqa: E402

from kernels.cudadecoder.cuda_decoder import (  # noqa: E402
    clear_hashmap_kernel,
    compute_costs_histogram_kernel,
    compute_lane_offsets_kernel,
    concatenate_lanes_data_kernel,
    emitting_preprocess_step1_kernel,
    emitting_preprocess_step2_kernel,
    emitting_preprocess_step3_kernel,
    emitting_preprocess_step4_kernel,
    expand_arcs_kernel,
    fill_hashmap_with_main_q_kernel,
    get_best_cost_step1_kernel,
    get_best_cost_step2_kernel,
    get_best_cost_step3_kernel,
    init_decoding_on_device_kernel,
    init_hashmap_kernel,
    initialize_initial_lane_kernel,
    load_channels_state_in_lanes_kernel,
    nonemitting_preprocess_and_contract_kernel,
    post_contract_and_preprocess_kernel,
    post_expand_kernel,
    reset_for_frame_and_estimate_cutoff_kernel,
    save_channels_state_from_lanes_kernel,
    update_beam_using_histogram_kernel,
)

import torch  # noqa: F401

from kernels.cudamatrix.softmax_norm import (  # noqa: E402
    softmax_kernel_f32,
    log_softmax_kernel_f32,
    diff_softmax_kernel_f32,
    diff_log_softmax_kernel_f32,
    normalize_per_row_kernel_f32,
)
from kernels.cudamatrix.reduction import (  # noqa: E402
    sum_mat_cols_kernel_f32,
    max_mat_cols_kernel_f32,
    min_mat_cols_kernel_f32,
    vec_min_kernel_f32,
    vec_max_kernel_f32,
)
from kernels.cudamatrix.compress import (  # noqa: E402
    compress_uint8_sign_kernel,
    compress_bounds_check_kernel,
    compress_no_bounds_check_kernel,
    uncompress_kernel,
)
from kernels.cudafeat.cmvn import (  # noqa: E402
    compute_cmvn_stats_kernel,
    apply_cmvn_kernel,
)
from kernels.cudafeat.spectral import (  # noqa: E402
    apply_lifter_and_floor_energy_kernel,
    mel_banks_compute_kernel,
    dot_log_kernel,
)
from kernels.cudamatrix.lstm import (  # noqa: E402
    lstm_nonlinearity_kernel_f32,
    diff_lstm_nonlinearity_kernel_f32_stats_f32,
)
from kernels.cudamatrix.sparse_ops import (  # noqa: E402
    copy_from_smat_kernel_f32,
    copy_from_smat_trans_kernel_f32,
    add_smat_kernel_f32,
    add_smat_trans_kernel_f32,
    trace_mat_smat_kernel_f32,
    trace_mat_smat_trans_kernel_f32,
    select_rows_kernel_f32,
)
from kernels.cudamatrix.vec_seq_ops import (  # noqa: E402
    vec_set_one_kernel_f32,
    sequence_kernel_f32,
    splice_kernel_f32,
    randomize_kernel_f32,
    vec_apply_ceiling_kernel_f32,
    vec_apply_floor_kernel_f32,
    add_row_ranges_kernel_f32,
    add_to_rows_kernel_f32,
    copy_to_rows_kernel_f32,
    sum_column_ranges_kernel_f32,
    apply_mask_kernel_f32,
    equal_element_mask_kernel_f32,
    mul_rows_kernel_f32,
    set_mat_mat_div_mat_kernel_f32,
)
from kernels.cudamatrix.copy_ops import (  # noqa: E402
    copy_low_upp_kernel_f32,
    copy_upp_low_kernel_f32,
    copy_from_sp_kernel_f32,
    copy_rows_from_vec_kernel_f32,
    set_zero_above_diag_kernel_f32,
    take_lower_kernel_f32,
    take_upper_kernel_f32,
    take_mean_kernel_f32,
    copy_from_tp_kernel_f32,
    copy_from_tp_trans_kernel_f32,
    copy_col_from_mat_fd_kernel,
    copy_col_from_mat_df_kernel,
    copy_cols_kernel_f32,
    add_cols_kernel_f32,
    copy_rows_kernel_f32,
    add_rows_kernel_f32,
)
from kernels.cudamatrix.mat_copy_ext import (  # noqa: E402
    copy_from_mat_kernel_f32,
    copy_from_mat_trans_kernel_f32,
    add_mat_trans_kernel_f32,
    add_mat_blocks_kernel_f32,
    add_mat_blocks_trans_kernel_f32,
    add_mat_repeated_kernel_f32,
    mat_copy_range_clamped_kernel_f32,
    add_mat_blockmat_kernel_f32,
    add_mat_blockmat_trans_kernel_f32,
    block_add_mat_mat_kernel_f32,
)
from kernels.cudamatrix.vec_rowcol import (  # noqa: E402
    mul_cols_vec_kernel_f32,
    mul_rows_vec_kernel_f32,
    div_rows_vec_kernel_f32,
    add_vec_to_cols_kernel_f32,
    add_vec_to_rows_kernel_f32,
    add_mat_diag_vec_kernel_f32,
    mul_rows_group_mat_kernel_f32,
    vec_mul_elements_kernel_f32,
    add_vec_vec_kernel_f32,
    replace_value_kernel_f32,
)
from kernels.cudafeat.ivector import (  # noqa: E402
    square_matrix_kernel,
    splice_features_kernel,
    batched_gemv_reduce_kernel,
    get_matrix_sum_double_buffer_kernel,
    update_linear_and_quadratic_terms_kernel,
    matmul_nt_t_kernel,
    matmul_nt_t_grouped_kernel,
    matmul_t_nt_kernel,
    matvec_t_kernel,
    MATMUL_NT_T_TUNED_CONFIGS,
)
from kernels.chain.chain_hmm import penalize_out_of_range_kernel  # noqa: E402

from kernels.cudamatrix.trace_and_diag import (  # noqa: E402
    trace_mat_mat_trans_kernel_f32,
    trace_mat_mat_kernel_f32,
    add_diag_mat_mat_MNT_kernel_f32,
    add_diag_mat_mat_MTN_kernel_f32,
    add_diag_mat_mat_MN_kernel_f32,
    set_diag_kernel_f32,
    set_diag_packed_kernel_f32,
    add_diag_packed_kernel_f32,
    scale_diag_packed_kernel_f32,
    vec_copy_diag_from_packed_kernel_f32,
)
from kernels.cudamatrix.indexed_ops import (  # noqa: E402
    matrix_lookup_kernel_f32,
    comp_obj_deriv_kernel_f32,
    matrix_add_elements_kernel_f32,
    matrix_add_indexed_values_kernel_f32,
    matrix_add_to_elements_kernel_f32,
    vector_copy_elements_kernel_f32,
    sy_add_tr2_kernel_f32,
)
from kernels.cudamatrix.reduction_ext import (  # noqa: E402
    frobenius_norm_kernel_f32,
    transform_reduce_mat_cols_kernel_f32,
    transform_reduce_mat_rows_kernel_f32,
    group_transform_reduce_kernel_f32,
    vec_transform_reduce_kernel_f32,
)

from kernels.cudamatrix.activation_diff import (  # noqa: E402
    diff_sigmoid_kernel_f32,
    diff_tanh_kernel_f32,
    parametric_relu_kernel_f32,
    diff_parametric_relu_kernel_f32,
    group_pnorm_kernel_f32,
    group_max_kernel_f32,
    calc_group_max_deriv_kernel_f32,
    diff_xent_kernel_f32,
)
from kernels.cudafeat.batched_spectral import (  # noqa: E402
    batched_power_spectrum_kernel_f32,
    batched_update_stash_kernel_f32,
    batched_dot_log_kernel_f32,
    batched_apply_lifter_and_floor_energy_kernel_f32,
    batched_mel_banks_compute_kernel_f32,
    batched_process_window_kernel_f32,
    batched_extract_window_kernel_f32,
)
from kernels.cudafeat.batched_ivector import (  # noqa: E402
    batched_square_matrix_kernel_f32,
    batched_zero_invalid_posteriors_kernel_f32,
    batched_splice_features_kernel_f32,
    batched_shift_feats_kernel_f32,
    batched_stash_feats_kernel_f32,
    batched_update_linear_quadratic_kernel_f32,
    batched_compute_linear_term_kernel_f32,
    batched_convert_sp_to_dense_kernel_f32,
    batched_sum_posteriors_kernel_f32,
    batched_initialize_channels_kernel_f32,
    batched_apply_and_update_stash_kernel_f32,
)
from kernels.cudadecoder.batched_nnet3 import (  # noqa: E402
    build_batch_with_context_kernel_f32,
    build_batch_with_context_context_flush_kernel_f32,
    save_context_from_batch_kernel_f32,
)

from compile_npu_rt import (  # noqa: E402
    AbiSpec, VariantSpec, _ptr_field, _scalar_field,
)

STREAM = ("CUstream", "stream")
GRID_ROWS = ("const int gridX = rows;\n  const int gridY = 1;\n"
             "  const int gridZ = 1;")
GRID_16x16 = ("const int gridX = (rows + 15) / 16;\n"
              "  const int gridY = (cols + 15) / 16;\n"
              "  const int gridZ = 1;")
# grid for kernels whose ABI params are dst_rows/dst_cols (copy_ops gather)
GRID_DST_16x16 = ("const int gridX = (dst_rows + 15) / 16;\n"
                  "  const int gridY = (dst_cols + 15) / 16;\n"
                  "  const int gridZ = 1;")
GRID_SQ16 = ("const int gridX = (rows + 15) / 16;\n"
             "  const int gridY = (rows + 15) / 16;\n"
             "  const int gridZ = 1;")


def _fields_of(signature, constants=None):
    fields = []
    for idx, ty in sorted(signature.items()):
        if constants and idx in constants:
            continue
        if ty.startswith("*"):
            fields.append((_ptr_field(ty), f"arg{idx}"))
        else:
            fields.append((_scalar_field(ty), f"arg{idx}"))
    return fields


# ---------------------------------------------------------------------------
# softmax_norm (5 ABI functions)
# ---------------------------------------------------------------------------

SIG_SOFTMAX = {0: "*fp32", 1: "*fp32", 2: "i32", 3: "i32", 4: "i32", 5: "i32"}
SIG_DIFF_SOFTMAX = {0: "*fp32", 1: "*fp32", 2: "*fp32", 3: "i32", 4: "i32",
                    5: "i32", 6: "i32", 7: "i32"}
SIG_NORMALIZE = {0: "*fp32", 1: "*fp32", 2: "i32", 3: "i32", 4: "i32",
                 5: "i32", 6: "fp32", 7: "i32"}


def _warm_softmax(jit_fn, constants):
    rows, cols = 64, 128
    inp = torch.randn(rows, cols, device="npu")
    out = torch.empty_like(inp)
    jit_fn[(rows,)](out, inp, rows, cols, cols, cols, **constants)


def _warm_diff_softmax(jit_fn, constants):
    rows, cols = 64, 128
    value = torch.randn(rows, cols, device="npu")
    diff = torch.randn(rows, cols, device="npu")
    out = torch.empty_like(value)
    jit_fn[(rows,)](out, value, diff, rows, cols, cols, cols, cols, **constants)


def _warm_diff_log_softmax(jit_fn, constants):
    rows, cols = 64, 128
    out_value = torch.randn(rows, cols, device="npu")
    out_deriv = torch.randn(rows, cols, device="npu")
    in_deriv = torch.empty_like(out_value)
    jit_fn[(rows,)](in_deriv, out_value, out_deriv, rows, cols, cols, cols,
                    cols, **constants)


def _warm_normalize(jit_fn, constants):
    rows, cols = 64, 128
    inp = torch.randn(rows, cols, device="npu")
    out = torch.empty((rows, cols + 1), device="npu")
    jit_fn[(rows,)](out, inp, rows, cols, cols, cols + 1, 1.0, 0, **constants)


def build_softmax_specs():
    variants = []
    abi_specs = []

    def simple(jit_fn, entry, signature, warmup, abi_name, params, assignments):
        constants = {"BLOCK_N": 256}
        variants.append(VariantSpec(jit_fn, entry, "bn256", constants,
                                    signature, warmup))
        abi_specs.append(AbiSpec(
            abi_name, params, "softmax_norm", GRID_ROWS, assignments,
            _fields_of(signature), variant_index=len(variants) - 1,
            guard="rows <= 0 || cols <= 0"))

    simple(softmax_kernel_f32, "softmax_kernel_f32", SIG_SOFTMAX,
           _warm_softmax, "softmax_f32",
           [("float*", "out"), ("const float*", "inp"), ("int", "rows"),
            ("int", "cols"), ("int", "in_stride"), ("int", "out_stride"),
            STREAM],
           [("arg0", "out"), ("arg1", "const_cast<float*>(inp)"),
            ("arg2", "rows"), ("arg3", "cols"),
            ("arg4", "in_stride"), ("arg5", "out_stride")])
    simple(log_softmax_kernel_f32, "log_softmax_kernel_f32", SIG_SOFTMAX,
           _warm_softmax, "log_softmax_f32",
           [("float*", "out"), ("const float*", "inp"), ("int", "rows"),
            ("int", "cols"), ("int", "in_stride"), ("int", "out_stride"),
            STREAM],
           [("arg0", "out"), ("arg1", "const_cast<float*>(inp)"),
            ("arg2", "rows"), ("arg3", "cols"),
            ("arg4", "in_stride"), ("arg5", "out_stride")])
    simple(diff_softmax_kernel_f32, "diff_softmax_kernel_f32",
           SIG_DIFF_SOFTMAX, _warm_diff_softmax, "diff_softmax_f32",
           [("float*", "out"), ("const float*", "value"),
            ("const float*", "diff"), ("int", "rows"), ("int", "cols"),
            ("int", "val_stride"), ("int", "diff_stride"),
            ("int", "out_stride"), STREAM],
           [("arg0", "out"), ("arg1", "const_cast<float*>(value)"),
            ("arg2", "const_cast<float*>(diff)"), ("arg3", "rows"),
            ("arg4", "cols"), ("arg5", "val_stride"), ("arg6", "diff_stride"),
            ("arg7", "out_stride")])
    simple(diff_log_softmax_kernel_f32, "diff_log_softmax_kernel_f32",
           SIG_DIFF_SOFTMAX, _warm_diff_log_softmax, "diff_log_softmax_f32",
           [("float*", "in_deriv"), ("const float*", "out_value"),
            ("const float*", "out_deriv"), ("int", "rows"), ("int", "cols"),
            ("int", "outval_stride"), ("int", "outderiv_stride"),
            ("int", "inderiv_stride"), STREAM],
           [("arg0", "in_deriv"), ("arg1", "const_cast<float*>(out_value)"),
            ("arg2", "const_cast<float*>(out_deriv)"), ("arg3", "rows"),
            ("arg4", "cols"), ("arg5", "outval_stride"),
            ("arg6", "outderiv_stride"), ("arg7", "inderiv_stride")])
    simple(normalize_per_row_kernel_f32, "normalize_per_row_kernel_f32",
           SIG_NORMALIZE, _warm_normalize, "normalize_per_row_f32",
           [("float*", "out"), ("const float*", "inp"), ("int", "rows"),
            ("int", "cols"), ("int", "in_stride"), ("int", "out_stride"),
            ("float", "target_rms"), ("int", "add_log_stddev"), STREAM],
           [("arg0", "out"), ("arg1", "const_cast<float*>(inp)"),
            ("arg2", "rows"), ("arg3", "cols"), ("arg4", "in_stride"),
            ("arg5", "out_stride"), ("arg6", "target_rms"),
            ("arg7", "add_log_stddev")])
    return variants, abi_specs


# ---------------------------------------------------------------------------
# reduction (8 ABI functions)
#
# Bridge contract (reduction_cabi.cc):
#   - sum/max/min_mat_cols + vec_min/vec_max: Triton kernels
#     (grid (rows,), BLOCK_COLS=32 / grid ceil(dim/32), BLOCK=32)
#   - add_row_sum_mat / add_col_sum_mat / vec_sum: HOST CPU implementations
#     (D2H, double-precision accumulation, H2D).  vec_sum ACCUMULATES into
#     result[0] (result[0] += sum).  Replicated below as host_fn.
# ---------------------------------------------------------------------------

SIG_MATCOLS = {0: "*fp32", 1: "*fp32", 2: "i32", 3: "i32", 4: "i32"}
SIG_VECRED = {0: "*fp32", 1: "*fp32", 2: "i32"}


def _warm_mat_cols(jit_fn, constants):
    rows, cols = 64, 128
    mat = torch.randn(rows, cols, device="npu")
    result = torch.zeros(rows, device="npu")
    jit_fn[(rows,)](result, mat, rows, cols, cols, **constants)


def _warm_vec_red(jit_fn, constants):
    n = 1024
    vec = torch.randn(n, device="npu")
    result = torch.zeros(1, device="npu")
    block = constants["BLOCK"]
    jit_fn[((n + block - 1) // block,)](result, vec, n, **constants)


def _red_host_prologue(abi_name):
    return f"""  if (rows <= 0 || cols <= 0) return;
  std::fprintf(stderr, "KALDI_TRITON_OP_EVIDENCE module=reduction "
                       "kernel=triton_{abi_name} backend=ascend runtime=acl "
                       "host_impl\\n");
  {{
    // bind the device (rtMemcpy below needs a current device context)
    kaldi_npu_rt::ModuleRuntime& rt = kaldi_npu_rt::module_runtime();
    std::lock_guard<std::recursive_mutex> rt_lock(rt.mutex());
    (void)rt.prepare(kKernelInfos, kNumKernelInfos);
  }}
  auto d2h = [](void* dst, const void* src, size_t bytes) {{
    if (bytes == 0) return;
    if (rtMemcpy(dst, bytes, src, bytes, RT_MEMCPY_DEVICE_TO_HOST)
        != RT_ERROR_NONE) {{
      std::memcpy(dst, src, bytes);
    }}
  }};
  auto h2d = [](void* dst, const void* src, size_t bytes) {{
    if (bytes == 0) return;
    if (rtMemcpy(dst, bytes, src, bytes, RT_MEMCPY_HOST_TO_DEVICE)
        != RT_ERROR_NONE) {{
      std::memcpy(dst, src, bytes);
    }}
  }};
"""


# NOTE: host bodies use malloc/free (not std::vector) — implicit template
# instantiations referenced from exported functions leak weak symbols
# (_ZNSt12_Vector_base...) into the .so's dynamic symbol table, which the
# interposition gate rejects.

_ADD_ROW_SUM_BODY = _red_host_prologue("add_row_sum_mat_f32") + """  const size_t mat_elems = static_cast<size_t>(rows) * mat_stride;
  float* mat_h = static_cast<float*>(std::malloc(mat_elems * sizeof(float)));
  float* result_h = static_cast<float*>(std::malloc(cols * sizeof(float)));
  if (mat_h != nullptr) d2h(mat_h, mat, mat_elems * sizeof(float));
  if (result_h != nullptr) d2h(result_h, result, cols * sizeof(float));
  for (int c = 0; c < cols; ++c) {
    double sum = 0.0;
    if (mat_h != nullptr) {
      for (int r = 0; r < rows; ++r) {
        sum += mat_h[static_cast<size_t>(r) * mat_stride + c];
      }
    }
    if (result_h != nullptr) {
      result_h[c] = static_cast<float>(alpha * sum + beta * result_h[c]);
    }
  }
  if (result_h != nullptr) h2d(result, result_h, cols * sizeof(float));
  std::free(mat_h);
  std::free(result_h);
"""

_ADD_COL_SUM_BODY = _red_host_prologue("add_col_sum_mat_f32") + """  const size_t mat_elems = static_cast<size_t>(rows) * mat_stride;
  float* mat_h = static_cast<float*>(std::malloc(mat_elems * sizeof(float)));
  float* result_h = static_cast<float*>(std::malloc(rows * sizeof(float)));
  if (mat_h != nullptr) d2h(mat_h, mat, mat_elems * sizeof(float));
  if (result_h != nullptr) d2h(result_h, result, rows * sizeof(float));
  for (int r = 0; r < rows; ++r) {
    double sum = 0.0;
    if (mat_h != nullptr) {
      for (int c = 0; c < cols; ++c) {
        sum += mat_h[static_cast<size_t>(r) * mat_stride + c];
      }
    }
    if (result_h != nullptr) {
      result_h[r] = static_cast<float>(alpha * sum + beta * result_h[r]);
    }
  }
  if (result_h != nullptr) h2d(result, result_h, rows * sizeof(float));
  std::free(mat_h);
  std::free(result_h);
"""

_VEC_SUM_BODY = """  if (dim <= 0) return;
  std::fprintf(stderr, "KALDI_TRITON_OP_EVIDENCE module=reduction "
                       "kernel=triton_vec_sum_f32 backend=ascend runtime=acl "
                       "host_impl\\n");
  {
    kaldi_npu_rt::ModuleRuntime& rt = kaldi_npu_rt::module_runtime();
    std::lock_guard<std::recursive_mutex> rt_lock(rt.mutex());
    (void)rt.prepare(kKernelInfos, kNumKernelInfos);
  }
  auto d2h = [](void* dst, const void* src, size_t bytes) {
    if (bytes == 0) return;
    if (rtMemcpy(dst, bytes, src, bytes, RT_MEMCPY_DEVICE_TO_HOST)
        != RT_ERROR_NONE) {
      std::memcpy(dst, src, bytes);
    }
  };
  auto h2d = [](void* dst, const void* src, size_t bytes) {
    if (bytes == 0) return;
    if (rtMemcpy(dst, bytes, src, bytes, RT_MEMCPY_HOST_TO_DEVICE)
        != RT_ERROR_NONE) {
      std::memcpy(dst, src, bytes);
    }
  };
  float* vec_h = static_cast<float*>(std::malloc(dim * sizeof(float)));
  float* result_h = static_cast<float*>(std::malloc(sizeof(float)));
  if (vec_h != nullptr) d2h(vec_h, vec, dim * sizeof(float));
  if (result_h != nullptr) d2h(result_h, result, sizeof(float));
  double sum = (result_h != nullptr) ? result_h[0] : 0.0;
  if (vec_h != nullptr) {
    for (int i = 0; i < dim; ++i) sum += vec_h[i];
  }
  if (result_h != nullptr) {
    result_h[0] = static_cast<float>(sum);
    h2d(result, result_h, sizeof(float));
  }
  std::free(vec_h);
  std::free(result_h);
"""


def build_reduction_specs():
    variants = []
    abi_specs = []

    def simple(jit_fn, entry, stub, constants, signature, warmup, abi_name,
               params, grid, assignments, guard):
        variants.append(VariantSpec(jit_fn, entry, stub, constants, signature,
                                    warmup))
        abi_specs.append(AbiSpec(
            abi_name, params, "reduction", grid, assignments,
            _fields_of(signature), variant_index=len(variants) - 1, guard=guard))

    params_cols = [("float*", "result"), ("const float*", "mat"),
                   ("int", "rows"), ("int", "cols"), ("int", "mat_stride"),
                   STREAM]
    assign_cols = [("arg0", "result"), ("arg1", "const_cast<float*>(mat)"),
                   ("arg2", "rows"), ("arg3", "cols"), ("arg4", "mat_stride")]

    simple(sum_mat_cols_kernel_f32, "sum_mat_cols_kernel_f32", "bc32",
           {"BLOCK_COLS": 32}, SIG_MATCOLS, _warm_mat_cols,
           "sum_mat_cols_f32", params_cols, GRID_ROWS, assign_cols,
           "rows <= 0 || cols <= 0")
    simple(max_mat_cols_kernel_f32, "max_mat_cols_kernel_f32", "bc32",
           {"BLOCK_COLS": 32}, SIG_MATCOLS, _warm_mat_cols,
           "max_mat_cols_f32", params_cols, GRID_ROWS, assign_cols,
           "rows <= 0 || cols <= 0")
    simple(min_mat_cols_kernel_f32, "min_mat_cols_kernel_f32", "bc32",
           {"BLOCK_COLS": 32}, SIG_MATCOLS, _warm_mat_cols,
           "min_mat_cols_f32", params_cols, GRID_ROWS, assign_cols,
           "rows <= 0 || cols <= 0")

    # host paths (bridge implements these on CPU with double accumulation)
    params_sum = [("float*", "result"), ("const float*", "mat"),
                  ("float", "alpha"), ("float", "beta"), ("int", "rows"),
                  ("int", "cols"), ("int", "mat_stride"), STREAM]
    abi_specs.append(AbiSpec(
        "add_row_sum_mat_f32", params_sum, "reduction", "", [], [],
        host_fn=lambda spec, variants, sni, hf: _ADD_ROW_SUM_BODY))
    abi_specs.append(AbiSpec(
        "add_col_sum_mat_f32", params_sum, "reduction", "", [], [],
        host_fn=lambda spec, variants, sni, hf: _ADD_COL_SUM_BODY))
    abi_specs.append(AbiSpec(
        "vec_sum_f32",
        [("float*", "result"), ("const float*", "vec"), ("int", "dim"),
         STREAM],
        "reduction", "", [], [],
        host_fn=lambda spec, variants, sni, hf: _VEC_SUM_BODY))

    grid_vec = ("const int gridX = (dim + 31) / 32;\n"
                "  const int gridY = 1;\n  const int gridZ = 1;")
    for jit_fn, entry, abi_name in (
            (vec_min_kernel_f32, "vec_min_kernel_f32", "vec_min_f32"),
            (vec_max_kernel_f32, "vec_max_kernel_f32", "vec_max_f32")):
        simple(jit_fn, entry, "b32", {"BLOCK": 32}, SIG_VECRED, _warm_vec_red,
               abi_name,
               [("float*", "result"), ("const float*", "vec"), ("int", "dim"),
                STREAM],
               grid_vec,
               [("arg0", "result"), ("arg1", "const_cast<float*>(vec)"),
                ("arg2", "dim")],
               "dim <= 0")
    return variants, abi_specs


# ---------------------------------------------------------------------------
# compress (13 ABI functions; header naming has NO _f32 suffix)
# ---------------------------------------------------------------------------

SIG_COMPRESS_SIGN = {0: "*fp32", 1: "i32", 2: "i32", 3: "i32", 4: "*u8",
                     5: "i32"}
SIG_COMPRESS_SCALE = {0: "*fp32", 1: "i32", 2: "i32", 3: "i32", 4: "*i8",
                      5: "i32", 6: "fp32"}
SIG_UNCOMPRESS = {0: "*fp32", 1: "i32", 2: "i32", 3: "i32", 4: "*i8",
                  5: "i32", 6: "fp32"}

# DTYPE -> (warmup tensor dtype, ABI ctype, ptr sig type)
# NOTE: the npubin's pointer type comes from the warmup tensor dtype and must
# match the value the kernel stores/loads: DTYPE 1 stores uint8 (so the warmup
# tensor must be uint8); DTYPE 3 stores int16 (uint16 bit patterns) so the
# warmup tensor is int16 and the ABI pointer is bit-cast to int16_t*.
_DTYPE_INFO = {
    0: ("int8", "int8_t", "*i8"),
    1: ("uint8", "uint8_t", "*u8"),
    2: ("int16", "int16_t", "*i16"),
    3: ("int16", "uint16_t", "*i16"),
}

GRID_COMPRESS = ("const int gridX = (rows + 7) / 8;\n"
                 "  const int gridY = (cols + 31) / 32;\n"
                 "  const int gridZ = 1;")


def _make_warm_compress(dtype_code):
    torch_dtype = _DTYPE_INFO[dtype_code][0]

    def warm(jit_fn, constants):
        rows, cols = 64, 128
        src = torch.randn(rows, cols, device="npu")
        dest = torch.zeros(rows, cols, device="npu",
                           dtype=getattr(torch, torch_dtype))
        jit_fn[(8, 4)](src, rows, cols, cols, dest, cols, 0.5, **constants)
    return warm


def _make_warm_uncompress(dtype_code):
    torch_dtype = _DTYPE_INFO[dtype_code][0]

    def warm(jit_fn, constants):
        rows, cols = 64, 128
        src = torch.zeros(rows, cols, device="npu",
                          dtype=getattr(torch, torch_dtype))
        dest = torch.zeros(rows, cols, device="npu")
        jit_fn[(8, 4)](dest, rows, cols, cols, src, cols, 2.0, **constants)
    return warm


def _warm_compress_sign(jit_fn, constants):
    rows, cols = 64, 128
    src = torch.randn(rows, cols, device="npu")
    dest = torch.zeros(rows, cols, device="npu", dtype=torch.uint8)
    jit_fn[(8, 4)](src, rows, cols, cols, dest, cols, **constants)


def _dest_cast(dtype_code):
    if dtype_code == 3:
        return "reinterpret_cast<int16_t*>(dest)"
    return "dest"


def _src_cast(dtype_code):
    if dtype_code == 0:
        return "const_cast<int8_t*>(src)"
    if dtype_code == 1:
        return "const_cast<uint8_t*>(src)"
    if dtype_code == 2:
        return "const_cast<int16_t*>(src)"
    return "reinterpret_cast<int16_t*>(const_cast<uint16_t*>(src))"


def build_compress_specs():
    variants = []
    abi_specs = []

    def add(jit_fn, entry, stub, constants, signature, warmup, abi_name,
            params, assignments):
        variants.append(VariantSpec(jit_fn, entry, stub, constants, signature,
                                    warmup))
        abi_specs.append(AbiSpec(
            abi_name, params, "compress", GRID_COMPRESS, assignments,
            _fields_of(signature), variant_index=len(variants) - 1,
            guard="rows <= 0 || cols <= 0"))

    add(compress_uint8_sign_kernel, "compress_uint8_sign_kernel",
        "br8_rc32", {"BLOCK_R": 8, "BLOCK_C": 32}, SIG_COMPRESS_SIGN,
        _warm_compress_sign, "compress_uint8_sign",
        [("const float*", "src"), ("int", "rows"), ("int", "cols"),
         ("int", "src_stride"), ("uint8_t*", "dest"), ("int", "dest_stride"),
         STREAM],
        [("arg0", "const_cast<float*>(src)"), ("arg1", "rows"),
         ("arg2", "cols"), ("arg3", "src_stride"), ("arg4", "dest"),
         ("arg5", "dest_stride")])

    for dtype, sign in ((0, "int8"), (1, "uint8"), (2, "int16"),
                        (3, "uint16")):
        _, ctype, ptr_sig = _DTYPE_INFO[dtype]
        sig = dict(SIG_COMPRESS_SCALE)
        sig[4] = ptr_sig
        params = [("const float*", "src"), ("int", "rows"), ("int", "cols"),
                  ("int", "src_stride"), (f"{ctype}*", "dest"),
                  ("int", "dest_stride"), ("float", "inv_scale"), STREAM]
        assign = [("arg0", "const_cast<float*>(src)"), ("arg1", "rows"),
                  ("arg2", "cols"), ("arg3", "src_stride"),
                  ("arg4", _dest_cast(dtype)), ("arg5", "dest_stride"),
                  ("arg6", "inv_scale")]
        for kernel, entry, kind in (
                (compress_bounds_check_kernel, "compress_bounds_check_kernel",
                 "bounds_check"),
                (compress_no_bounds_check_kernel,
                 "compress_no_bounds_check_kernel", "no_bounds_check")):
            add(kernel, entry, f"t{dtype}_br8_rc32",
                {"DTYPE": dtype, "BLOCK_R": 8, "BLOCK_C": 32}, sig,
                _make_warm_compress(dtype), f"compress_{kind}_{sign}", params,
                assign)

    for dtype, sign in ((0, "int8"), (1, "uint8"), (2, "int16"),
                        (3, "uint16")):
        _, ctype, ptr_sig = _DTYPE_INFO[dtype]
        sig = dict(SIG_UNCOMPRESS)
        sig[4] = ptr_sig
        params = [("float*", "dest"), ("int", "rows"), ("int", "cols"),
                  ("int", "dest_stride"), (f"const {ctype}*", "src"),
                  ("int", "src_stride"), ("float", "scale"), STREAM]
        assign = [("arg0", "dest"), ("arg1", "rows"), ("arg2", "cols"),
                  ("arg3", "dest_stride"), ("arg4", _src_cast(dtype)),
                  ("arg5", "src_stride"), ("arg6", "scale")]
        add(uncompress_kernel, "uncompress_kernel", f"t{dtype}_br8_rc32",
            {"DTYPE": dtype, "BLOCK_R": 8, "BLOCK_C": 32}, sig,
            _make_warm_uncompress(dtype), f"uncompress_{sign}", params, assign)
    return variants, abi_specs


# ---------------------------------------------------------------------------
# copy_ops (19 ABI functions)
# ---------------------------------------------------------------------------

SIG_2PTR3I = {0: "*fp32", 1: "*fp32", 2: "i32", 3: "i32", 4: "i32"}
SIG_TRI = {0: "*fp32", 1: "i32", 2: "i32"}
SIG_4I = {0: "*fp32", 1: "i32", 2: "i32", 3: "i32"}
SIG_COPYCOL = {0: "*fp32", 1: "*fp32", 2: "i32", 3: "i32", 4: "i32"}
SIG_GATHER = {0: "*fp32", 1: "*fp32", 2: "*i32", 3: "i32", 4: "i32",
              5: "i32", 6: "i32"}
SIG_GATHER_A = {0: "*fp32", 1: "*fp32", 2: "*i32", 3: "fp32", 4: "i32",
                5: "i32", 6: "i32", 7: "i32"}


def _warm_tri(jit_fn, constants):
    rows = 64
    a = torch.randn(rows, rows, device="npu")
    blk = constants["BLOCK"]
    grid = ((rows + blk - 1) // blk,) * 2
    jit_fn[grid](a, rows, rows, **constants)


def _warm_tri_unaligned(jit_fn, constants):
    rows = 33
    a = torch.randn(rows, rows, device="npu")
    blk = constants["BLOCK"]
    grid = ((rows + blk - 1) // blk,) * 2
    jit_fn[grid](a, rows, rows, **constants)


def _warm_copy_sp(jit_fn, constants):
    rows, cols = 64, 32
    packed = rows * (rows + 1) // 2
    x = torch.randn(packed, device="npu")
    y = torch.zeros(rows, cols, device="npu")
    jit_fn[(4, 2)](x, y, rows, cols, cols, **constants)


def _warm_copy_rows_from_vec(jit_fn, constants):
    rows, cols = 64, 128
    mat = torch.zeros(rows, cols, device="npu")
    v = torch.randn(cols, device="npu")
    jit_fn[(4, 8)](mat, v, rows, cols, cols, **constants)


def _warm_set_zero(jit_fn, constants):
    rows, cols = 64, 128
    mat = torch.randn(rows, cols, device="npu")
    jit_fn[(4, 8)](mat, rows, cols, cols, **constants)


def _warm_set_zero_unaligned(jit_fn, constants):
    rows, cols = 33, 71
    mat = torch.randn(rows, cols, device="npu")
    jit_fn[(33, 71)](mat, rows, cols, cols, **constants)


def _warm_take(jit_fn, constants):
    rows = 64
    x = torch.randn(rows, rows, device="npu")
    packed = rows * (rows + 1) // 2
    y = torch.zeros(packed, device="npu")
    jit_fn[(4, 4)](x, y, rows, rows, **constants)


def _warm_from_tp(jit_fn, constants):
    rows, cols = 64, 32
    packed = rows * (rows + 1) // 2
    a = torch.zeros(rows, cols, device="npu")
    b = torch.randn(packed, device="npu")
    jit_fn[(4, 2)](a, b, rows, cols, cols, **constants)


def _warm_copy_col(jit_fn, constants):
    dim, col, stride = 256, 3, 8
    v = torch.zeros(dim, device="npu")
    mat = torch.randn(dim, stride, device="npu")
    blk = constants["BLOCK"]
    jit_fn[((dim + blk - 1) // blk,)](v, mat, col, stride, dim, **constants)


def _make_warm_gather(order_len):
    # reorder indexes columns for copy_cols/add_cols (len = dst_cols) and
    # rows for copy_rows/add_rows (len = dst_rows): warmups must size the
    # order tensor accordingly (kernel reads reorder[i] for i < that bound).
    def warm(jit_fn, constants):
        rows, cols = 64, 128
        dst = torch.zeros(rows, cols, device="npu")
        src = torch.randn(rows, cols, device="npu")
        order = torch.arange(order_len, device="npu", dtype=torch.int32)
        jit_fn[(4, 8)](dst, src, order, rows, cols, cols, cols, **constants)
    return warm


def _warm_gather_alpha(jit_fn, constants):
    rows, cols = 64, 128
    dst = torch.randn(rows, cols, device="npu")
    src = torch.randn(rows, cols, device="npu")
    order = torch.arange(rows, device="npu", dtype=torch.int32)
    jit_fn[(4, 8)](dst, src, order, 0.5, rows, cols, cols, cols, **constants)


# triton-ascend fp64 stores are unreliable: the 4-layer bridge routes
# copy_col_from_mat_df_f64 through a torch strided fp32->fp64 copy.  The
# 3-layer .so replicates it on the host: launch the fd (fp32) kernel into a
# device scratch, D2H, widen to double, H2D.  float->double is lossless, so
# numerics are identical.
# NOTE: raw malloc (not std::vector) to keep weak template symbols out of
# the .so dynamic symbol table.
def _df_f64_host_fn(spec, variants, struct_names_by_index, has_ffts):
    fd_idx = None
    for i, v in enumerate(variants):
        if v.entry_name == "copy_col_from_mat_fd_kernel":
            fd_idx = i
            break
    assert fd_idx is not None, "fd kernel variant missing"
    v = variants[fd_idx]
    struct = struct_names_by_index[fd_idx]
    kidx = v.stub_name
    simt = bool(v.metadata.get("force_simt_only", False))
    struct_pre = ""
    if has_ffts:
        struct_pre += ("    npu_rt_args.ffts_addr =\n"
                       "        reinterpret_cast<void*>(st->ffts_ok ? "
                       "st->ffts_addr : 0);\n")
    if not simt:
        struct_pre += ("    npu_rt_args.syncBlockLock = lock_ptr;\n"
                       "    npu_rt_args.workspace_addr = workspace_ptr;\n")
    return f"""  if (dim <= 0) return;
  rtStream_t launch_stream = kaldi_npu_rt::resolve_launch_stream(stream);
  std::fprintf(stderr, "KALDI_TRITON_OP_EVIDENCE module=copy_ops "
                       "kernel=triton_copy_col_from_mat_df_f64 backend=ascend "
                       "runtime=acl host_impl\\n");
  kaldi_npu_rt::ModuleRuntime& rt = kaldi_npu_rt::module_runtime();
  std::lock_guard<std::recursive_mutex> rt_lock(rt.mutex());
  kaldi_npu_rt::DeviceState* st = rt.prepare(kKernelInfos, kNumKernelInfos);
  const int kIdx = KIDX_{kidx};
  const kaldi_npu_rt::KernelInfo& info = kKernelInfos[kIdx];
  if (!st->regs[kIdx].ok) kaldi_npu_rt::launch_failure("copy_col_from_mat_df_f64", "kernel registration failed");
  const int gridX = (dim + 127) / 128;
  const auto launch_plan = kaldi_npu_rt::make_launch_plan(
      gridX, 1, 1, info.block_mapping, info.physical_blocks, "copy_col_from_mat_df_f64");
  const uint32_t blockNum = launch_plan.physical_blocks;
  if (blockNum == 0) return;
  void* workspace_ptr = nullptr;
  if (info.workspace_per_block > 0) {{
    workspace_ptr = rt.ensure_workspace(st, kaldi_npu_rt::checked_workspace_bytes(
        info.workspace_per_block, launch_plan.logical_blocks, "copy_col_from_mat_df_f64"));
    if (workspace_ptr == nullptr) kaldi_npu_rt::launch_failure("copy_col_from_mat_df_f64", "workspace allocation failed");
  }}
  void* lock_ptr = nullptr;
  if (info.lock_num > 0) {{
    lock_ptr = rt.ensure_locks(st, info.lock_num, info.lock_init);
    if (lock_ptr == nullptr) return;
  }}
  void* scratch = nullptr;
  if (rtMalloc(&scratch, static_cast<size_t>(dim) * sizeof(float),
               RT_MEMORY_HBM, 0) != RT_ERROR_NONE) {{
    return;
  }}
  {{
    {struct} npu_rt_args;
    std::memset(&npu_rt_args, 0, sizeof(npu_rt_args));
{struct_pre}    npu_rt_args.arg0 = reinterpret_cast<float*>(scratch);
    npu_rt_args.arg1 = const_cast<float*>(mat);
    npu_rt_args.arg2 = col;
    npu_rt_args.arg3 = mat_stride;
    npu_rt_args.arg4 = dim;
    npu_rt_args.gridX = gridX;
    npu_rt_args.gridY = 1;
    npu_rt_args.gridZ = 1;
    rtError_t err = rtKernelLaunch(&st->regs[kIdx].stub, blockNum,
                                    &npu_rt_args, sizeof(npu_rt_args),
                                    nullptr, launch_stream);
    if (err != RT_ERROR_NONE) {{
      std::fprintf(stderr,
                   "[npu_rt] copy_col_from_mat_df_f64 rtKernelLaunch: 0x%x\\n",
                   static_cast<unsigned>(err));
      rtFree(scratch);
      kaldi_npu_rt::launch_failure("copy_col_from_mat_df_f64", "rtKernelLaunch", static_cast<unsigned>(err));
    }}
    kaldi_npu_rt::sync_launch_stream(launch_stream);
  }}
  float* host_f32 = static_cast<float*>(
      std::malloc(static_cast<size_t>(dim) * sizeof(float)));
  double* host_f64 = static_cast<double*>(
      std::malloc(static_cast<size_t>(dim) * sizeof(double)));
  if (host_f32 == nullptr || host_f64 == nullptr) {{
    std::free(host_f32);
    std::free(host_f64);
    rtFree(scratch);
    return;
  }}
  if (rtMemcpy(host_f32, static_cast<size_t>(dim) * sizeof(float), scratch,
               static_cast<size_t>(dim) * sizeof(float), RT_MEMCPY_DEVICE_TO_HOST)
      != RT_ERROR_NONE) {{
    std::free(host_f32);
    std::free(host_f64);
    rtFree(scratch);
    return;
  }}
  for (int i = 0; i < dim; ++i) {{
    host_f64[i] = static_cast<double>(host_f32[i]);
  }}
  rtMemcpy(v, static_cast<size_t>(dim) * sizeof(double), host_f64,
           static_cast<size_t>(dim) * sizeof(double), RT_MEMCPY_HOST_TO_DEVICE);
  std::free(host_f32);
  std::free(host_f64);
  rtFree(scratch);
"""


def build_copy_ops_specs():
    variants = []
    abi_specs = []

    def add(jit_fn, entry, stub, constants, signature, warmup, abi_name,
            params, grid, assignments, guard):
        variants.append(VariantSpec(jit_fn, entry, stub, constants, signature,
                                    warmup))
        abi_specs.append(AbiSpec(
            abi_name, params, "copy_ops", grid, assignments,
            _fields_of(signature), variant_index=len(variants) - 1, guard=guard))

    # copy_low_upp / copy_upp_low: BLOCK=16 when rows%16==0, else scalar
    # BLOCK=1 (Ascend masked 2-D edge-tile workaround, see the launcher).
    for jit_fn, entry, abi_name in (
            (copy_low_upp_kernel_f32, "copy_low_upp_kernel_f32",
             "copy_low_upp_f32"),
            (copy_upp_low_kernel_f32, "copy_upp_low_kernel_f32",
             "copy_upp_low_f32")):
        base = len(variants)
        variants.append(VariantSpec(jit_fn, entry, "b16", {"BLOCK": 16},
                                    SIG_TRI, _warm_tri))
        variants.append(VariantSpec(jit_fn, entry, "b1", {"BLOCK": 1},
                                    SIG_TRI, _warm_tri_unaligned))
        abi_specs.append(AbiSpec(
            abi_name,
            [("float*", "A"), ("int", "rows"), ("int", "stride"), STREAM],
            "copy_ops",
            "const int blk = (rows % 16 == 0) ? 16 : 1;\n"
            "  const int gridX = (rows + blk - 1) / blk;\n"
            "  const int gridY = gridX;\n"
            "  const int gridZ = 1;",
            [("arg0", "A"), ("arg1", "rows"), ("arg2", "stride")],
            _fields_of(SIG_TRI),
            variant_index=base,
            variant_select=f"const int kIdx = {base} + (blk == 16 ? 0 : 1);",
            guard="rows <= 0"))

    add(copy_from_sp_kernel_f32, "copy_from_sp_kernel_f32", "bm16_bn16",
        {"BLOCK_M": 16, "BLOCK_N": 16}, SIG_2PTR3I, _warm_copy_sp,
        "copy_from_sp_f32",
        [("const float*", "x"), ("float*", "y"), ("int", "rows"),
         ("int", "cols"), ("int", "stride"), STREAM],
        GRID_16x16,
        [("arg0", "const_cast<float*>(x)"), ("arg1", "y"), ("arg2", "rows"),
         ("arg3", "cols"), ("arg4", "stride")],
        "rows <= 0 || cols <= 0")

    add(copy_rows_from_vec_kernel_f32, "copy_rows_from_vec_kernel_f32",
        "bm16_bn16", {"BLOCK_M": 16, "BLOCK_N": 16}, SIG_2PTR3I,
        _warm_copy_rows_from_vec, "copy_rows_from_vec_f32",
        [("float*", "mat"), ("const float*", "v"), ("int", "rows"),
         ("int", "cols"), ("int", "stride"), STREAM],
        GRID_16x16,
        [("arg0", "mat"), ("arg1", "const_cast<float*>(v)"), ("arg2", "rows"),
         ("arg3", "cols"), ("arg4", "stride")],
        "rows <= 0 || cols <= 0")

    # set_zero_above_diag: 16x16 tiles, degraded to 1x1 on unaligned dims
    base = len(variants)
    variants.append(VariantSpec(set_zero_above_diag_kernel_f32,
                                "set_zero_above_diag_kernel_f32", "bm16_bn16",
                                {"BLOCK_M": 16, "BLOCK_N": 16}, SIG_4I,
                                _warm_set_zero))
    variants.append(VariantSpec(set_zero_above_diag_kernel_f32,
                                "set_zero_above_diag_kernel_f32", "bm1_bn1",
                                {"BLOCK_M": 1, "BLOCK_N": 1}, SIG_4I,
                                _warm_set_zero_unaligned))
    abi_specs.append(AbiSpec(
        "set_zero_above_diag_f32",
        [("float*", "mat"), ("int", "rows"), ("int", "cols"),
         ("int", "stride"), STREAM],
        "copy_ops",
        "const int aligned = (rows % 16 == 0 && cols % 16 == 0);\n"
        "  const int bm = aligned ? 16 : 1;\n"
        "  const int bn = aligned ? 16 : 1;\n"
        "  const int gridX = (rows + bm - 1) / bm;\n"
        "  const int gridY = (cols + bn - 1) / bn;\n"
        "  const int gridZ = 1;",
        [("arg0", "mat"), ("arg1", "rows"), ("arg2", "cols"),
         ("arg3", "stride")],
        _fields_of(SIG_4I),
        variant_index=base,
        variant_select=f"const int kIdx = {base} + (aligned ? 0 : 1);",
        guard="rows <= 0 || cols <= 0"))

    for jit_fn, entry, abi_name in (
            (take_lower_kernel_f32, "take_lower_kernel_f32", "take_lower_f32"),
            (take_upper_kernel_f32, "take_upper_kernel_f32", "take_upper_f32"),
            (take_mean_kernel_f32, "take_mean_kernel_f32", "take_mean_f32")):
        add(jit_fn, entry, "b16", {"BLOCK": 16},
            {0: "*fp32", 1: "*fp32", 2: "i32", 3: "i32"}, _warm_take,
            abi_name,
            [("const float*", "x"), ("float*", "y"), ("int", "rows"),
             ("int", "stride"), STREAM],
            GRID_SQ16,
            [("arg0", "const_cast<float*>(x)"), ("arg1", "y"),
             ("arg2", "rows"), ("arg3", "stride")],
            "rows <= 0")

    add(copy_from_tp_kernel_f32, "copy_from_tp_kernel_f32", "bm16_bn16",
        {"BLOCK_M": 16, "BLOCK_N": 16}, SIG_2PTR3I, _warm_from_tp,
        "copy_from_tp_f32",
        [("float*", "A"), ("const float*", "B"), ("int", "rows"),
         ("int", "cols"), ("int", "stride"), STREAM],
        GRID_16x16,
        [("arg0", "A"), ("arg1", "const_cast<float*>(B)"), ("arg2", "rows"),
         ("arg3", "cols"), ("arg4", "stride")],
        "rows <= 0 || cols <= 0")
    add(copy_from_tp_trans_kernel_f32, "copy_from_tp_trans_kernel_f32",
        "bm16_bn16", {"BLOCK_M": 16, "BLOCK_N": 16}, SIG_2PTR3I,
        _warm_from_tp, "copy_from_tp_trans_f32",
        [("float*", "A"), ("const float*", "B"), ("int", "rows"),
         ("int", "cols"), ("int", "stride"), STREAM],
        GRID_16x16,
        [("arg0", "A"), ("arg1", "const_cast<float*>(B)"), ("arg2", "rows"),
         ("arg3", "cols"), ("arg4", "stride")],
        "rows <= 0 || cols <= 0")

    for jit_fn, entry, abi_name in (
            (copy_col_from_mat_fd_kernel, "copy_col_from_mat_fd_kernel",
             "copy_col_from_mat_fd_f32"),
            (copy_col_from_mat_df_kernel, "copy_col_from_mat_df_kernel",
             "copy_col_from_mat_df_f32")):
        add(jit_fn, entry, "b128", {"BLOCK": 128}, SIG_COPYCOL,
            _warm_copy_col, abi_name,
            [("float*", "v"), ("const float*", "mat"), ("int", "col"),
             ("int", "mat_stride"), ("int", "dim"), STREAM],
            "const int gridX = (dim + 127) / 128;\n"
            "  const int gridY = 1;\n  const int gridZ = 1;",
            [("arg0", "v"), ("arg1", "const_cast<float*>(mat)"),
             ("arg2", "col"), ("arg3", "mat_stride"), ("arg4", "dim")],
            "dim <= 0")

    # df_f64: host path via the fd kernel + host double widening
    abi_specs.append(AbiSpec(
        "copy_col_from_mat_df_f64",
        [("double*", "v"), ("const float*", "mat"), ("int", "col"),
         ("int", "mat_stride"), ("int", "dim"), STREAM],
        "copy_ops", "", [], [], host_fn=_df_f64_host_fn))

    params_gather = [("float*", "dst"), ("const float*", "src"),
                     ("const int32_t*", "reorder"), ("int", "dst_rows"),
                     ("int", "dst_cols"), ("int", "dst_stride"),
                     ("int", "src_stride"), STREAM]
    assign_gather = [("arg0", "dst"), ("arg1", "const_cast<float*>(src)"),
                     ("arg2", "const_cast<int32_t*>(reorder)"),
                     ("arg3", "dst_rows"), ("arg4", "dst_cols"),
                     ("arg5", "dst_stride"), ("arg6", "src_stride")]
    add(copy_cols_kernel_f32, "copy_cols_kernel_f32", "bm16_bn16",
        {"BLOCK_M": 16, "BLOCK_N": 16}, SIG_GATHER, _make_warm_gather(128),
        "copy_cols_f32", params_gather, GRID_DST_16x16, assign_gather,
        "dst_rows <= 0 || dst_cols <= 0")
    add(add_cols_kernel_f32, "add_cols_kernel_f32", "bm16_bn16",
        {"BLOCK_M": 16, "BLOCK_N": 16}, SIG_GATHER, _make_warm_gather(128),
        "add_cols_f32", params_gather, GRID_DST_16x16, assign_gather,
        "dst_rows <= 0 || dst_cols <= 0")
    add(copy_rows_kernel_f32, "copy_rows_kernel_f32", "bm16_bn16",
        {"BLOCK_M": 16, "BLOCK_N": 16}, SIG_GATHER, _make_warm_gather(64),
        "copy_rows_f32", params_gather, GRID_DST_16x16, assign_gather,
        "dst_rows <= 0 || dst_cols <= 0")
    add(add_rows_kernel_f32, "add_rows_kernel_f32", "bm16_bn16",
        {"BLOCK_M": 16, "BLOCK_N": 16}, SIG_GATHER_A, _warm_gather_alpha,
        "add_rows_f32",
        [("float*", "dst"), ("const float*", "src"),
         ("const int32_t*", "reorder"), ("float", "alpha"),
         ("int", "dst_rows"), ("int", "dst_cols"), ("int", "dst_stride"),
         ("int", "src_stride"), STREAM],
        GRID_DST_16x16,
        [("arg0", "dst"), ("arg1", "const_cast<float*>(src)"),
         ("arg2", "const_cast<int32_t*>(reorder)"), ("arg3", "alpha"),
         ("arg4", "dst_rows"), ("arg5", "dst_cols"), ("arg6", "dst_stride"),
         ("arg7", "src_stride")],
        "dst_rows <= 0 || dst_cols <= 0")
    from kernels.cudamatrix.copy_cols_optimized import copy_cols_dense_kernel_f32
    dense_indices = []
    for bs in (256, 512, 1024, 2048, 4096, 8192, 16384):
        for bd in (1024, 4096):
            if bs == 16384 and bd == 4096:
                continue
            def warm(fn, constants):
                ss = constants["BS"]
                src = torch.randn(32 * ss, device="npu")
                dst = torch.empty(32 * 64, device="npu")
                ix = torch.arange(64, dtype=torch.int32, device="npu") % ss
                fn[(32, 1)](dst, src, ix, 32, 64, 64, ss, **constants)
                torch.npu.synchronize()
            vi = len(variants)
            dense_indices.append((bs, bd, vi))
            variants.append(VariantSpec(copy_cols_dense_kernel_f32,
                "copy_cols_dense_kernel_f32", f"s{bs}_n{bd}",
                {"BS": bs, "BD": bd}, SIG_GATHER, warm))
    spec = next(x for x in abi_specs if x.abi_name == "copy_cols_f32")
    old_index = spec.variant_index
    spec.variant_select = f"int kIdx = {old_index};\n"
    for bs, bd, vi in reversed(dense_indices):
        spec.variant_select += (f"  if (static_cast<int64_t>(dst_rows) * dst_cols >= 8192 && src_stride > 0 && src_stride <= {bs} && "
            f"(dst_cols <= 1024 || src_stride > 8192 ? 1024 : 4096) == {bd} && "
            f"(dst_cols - 1) / {bd} + 1 <= 65535) kIdx = {vi};\n")
    spec.grid_code = ("const bool dense = static_cast<int64_t>(dst_rows) * dst_cols >= 8192 && src_stride > 0 && src_stride <= 16384 && "
        "(dst_cols - 1) / (dst_cols <= 1024 || src_stride > 8192 ? 1024 : 4096) + 1 <= 65535;\n"
        "  const int ct = (dst_cols - 1) / (dst_cols <= 1024 || src_stride > 8192 ? 1024 : 4096) + 1;\n"
        "  const int gridX = dense ? std::min(std::min(dst_rows, 32), 65535 / ct) : (dst_rows + 15) / 16;\n"
        "  const int gridY = dense ? ct : (dst_cols + 15) / 16;\n"
        "  const int gridZ = 1;")
    return variants, abi_specs


# ---------------------------------------------------------------------------
# mat_copy_ext (10 ABI functions)
# ---------------------------------------------------------------------------

SIG_MCE_6 = {0: "*fp32", 1: "*fp32", 2: "i32", 3: "i32", 4: "i32", 5: "i32"}
SIG_MCE_6A = {0: "*fp32", 1: "*fp32", 2: "i32", 3: "i32", 4: "i32", 5: "i32",
              6: "fp32"}
SIG_MCE_BLOCKS = {0: "*fp32", 1: "*fp32", 2: "i32", 3: "i32", 4: "i32",
                  5: "i32", 6: "i32", 7: "i32", 8: "fp32"}
SIG_MCE_CLAMP = {0: "*fp32", 1: "*fp32", 2: "i32", 3: "i32", 4: "i32",
                 5: "i32", 6: "i32", 7: "i32", 8: "i32"}
SIG_MCE_GEMM = {0: "*fp32", 1: "*fp32", 2: "*fp32", 3: "i32", 4: "i32",
                5: "i32", 6: "i32", 7: "i32", 8: "i32", 9: "i32", 10: "i32",
                11: "fp32", 12: "fp32"}
SIG_MCE_BMM = {0: "*fp32", 1: "*fp32", 2: "*fp32", 3: "i32", 4: "i32",
               5: "i32", 6: "i32", 7: "i32", 8: "i32", 9: "i32", 10: "i32",
               11: "fp32", 12: "fp32"}


def _warm_mce6(jit_fn, constants):
    rows, cols = 64, 128
    dst = torch.zeros(rows, cols, device="npu")
    src = torch.randn(rows, cols, device="npu")
    jit_fn[(4, 8)](dst, src, rows, cols, cols, cols, **constants)


def _warm_mce_trans(jit_fn, constants):
    rows, cols = 64, 128
    dst = torch.zeros(cols, rows, device="npu")
    src = torch.randn(rows, cols, device="npu")
    # copy_from_mat_trans has 6 runtime args; add_mat_trans has 7 (alpha).
    try:
        jit_fn[(8, 4)](dst, src, rows, cols, cols, cols, 1.0, **constants)
    except TypeError:
        jit_fn[(8, 4)](dst, src, rows, cols, cols, cols, **constants)


def _warm_mce_blocks(jit_fn, constants):
    rows, cols = 64, 128
    dst = torch.zeros(rows, cols, device="npu")
    src = torch.randn(rows * 2, cols * 3, device="npu")
    jit_fn[(4, 8)](dst, src, rows, cols, cols, cols, 2, 3, 1.0, **constants)


def _warm_mce_rep(jit_fn, constants):
    dst = torch.zeros(128, 128, device="npu")
    src = torch.randn(64, 32, device="npu")
    jit_fn[(8, 8)](dst, src, 128, 128, 128, 64, 32, 32, 1.0, **constants)


def _warm_mce_clamp(jit_fn, constants):
    dst = torch.zeros(32, 64, device="npu")
    src = torch.randn(65, 64, device="npu")
    jit_fn[(2, 4)](dst, src, 16, 48, 64, 64, 0, 63, 63, **constants)


# gemm-style warmups: col strides must be != 1 (equal_to_1 specialization
# would bake the constant); buffers are over-allocated so the strided
# accesses stay in bounds.
def _warm_mce_gemm(jit_fn, constants):
    c = torch.zeros(64, 128, device="npu")
    a = torch.randn(128, 128, device="npu")
    b = torch.randn(32, 128, device="npu")
    jit_fn[(4, 8)](c, a, b, 64, 128, 128, 32, 2, 32, 128, 128, 1.0, 1.0,
                   **constants)


def _warm_mce_gemm_trans(jit_fn, constants):
    c = torch.zeros(64, 128, device="npu")
    a = torch.randn(128, 128, device="npu")
    b = torch.randn(128, 64, device="npu")
    jit_fn[(4, 8)](c, a, b, 64, 128, 128, 32, 2, 128, 32, 32, 1.0, 1.0,
                   **constants)


def _warm_mce_bmm(jit_fn, constants):
    b = torch.zeros(64, 128, device="npu")
    c = torch.randn(96, 96, device="npu")
    d = torch.randn(96, 96, device="npu")
    jit_fn[(4, 8)](b, c, d, 64, 128, 128, 32, 2, 32, 2, 32, 1.0, 1.0,
                   **constants)


def build_mat_copy_ext_specs():
    variants = []
    abi_specs = []

    def add(jit_fn, entry, stub, constants, signature, warmup, abi_name,
            params, grid, assignments, guard):
        variants.append(VariantSpec(jit_fn, entry, stub, constants, signature,
                                    warmup))
        abi_specs.append(AbiSpec(
            abi_name, params, "mat_copy_ext", grid, assignments,
            _fields_of(signature), variant_index=len(variants) - 1, guard=guard))

    G16 = ("const int gridX = (rows + 15) / 16;\n"
           "  const int gridY = (cols + 15) / 16;\n"
           "  const int gridZ = 1;")

    add(copy_from_mat_kernel_f32, "copy_from_mat_kernel_f32", "bm16_bn16",
        {"BLOCK_M": 16, "BLOCK_N": 16}, SIG_MCE_6, _warm_mce6,
        "copy_from_mat_f32",
        [("float*", "dst"), ("const float*", "src"), ("int", "rows"),
         ("int", "cols"), ("int", "dst_stride"), ("int", "src_stride"),
         STREAM],
        G16,
        [("arg0", "dst"), ("arg1", "const_cast<float*>(src)"),
         ("arg2", "rows"), ("arg3", "cols"), ("arg4", "dst_stride"),
         ("arg5", "src_stride")],
        "rows <= 0 || cols <= 0")

    add(copy_from_mat_trans_kernel_f32, "copy_from_mat_trans_kernel_f32",
        "bm16_bn16", {"BLOCK_M": 16, "BLOCK_N": 16}, SIG_MCE_6,
        _warm_mce_trans, "copy_from_mat_trans_f32",
        [("float*", "dst"), ("const float*", "src"), ("int", "src_rows"),
         ("int", "src_cols"), ("int", "dst_stride"), ("int", "src_stride"),
         STREAM],
        "const int gridX = (src_cols + 15) / 16;\n"
        "  const int gridY = (src_rows + 15) / 16;\n"
        "  const int gridZ = 1;",
        [("arg0", "dst"), ("arg1", "const_cast<float*>(src)"),
         ("arg2", "src_rows"), ("arg3", "src_cols"), ("arg4", "dst_stride"),
         ("arg5", "src_stride")],
        "src_rows <= 0 || src_cols <= 0")

    add(add_mat_trans_kernel_f32, "add_mat_trans_kernel_f32", "bm16_bn16",
        {"BLOCK_M": 16, "BLOCK_N": 16}, SIG_MCE_6A, _warm_mce_trans,
        "add_mat_trans_f32",
        [("float*", "dst"), ("const float*", "src"), ("int", "rows"),
         ("int", "cols"), ("int", "dst_stride"), ("int", "src_stride"),
         ("float", "alpha"), STREAM],
        G16,
        [("arg0", "dst"), ("arg1", "const_cast<float*>(src)"),
         ("arg2", "rows"), ("arg3", "cols"), ("arg4", "dst_stride"),
         ("arg5", "src_stride"), ("arg6", "alpha")],
        "rows <= 0 || cols <= 0")

    blocks_params = [("float*", "dst"), ("const float*", "src"),
                     ("int", "rows"), ("int", "cols"), ("int", "dst_stride"),
                     ("int", "src_stride"), ("int", "num_row_blocks"),
                     ("int", "num_col_blocks"), ("float", "alpha"), STREAM]
    blocks_assign = [("arg0", "dst"), ("arg1", "const_cast<float*>(src)"),
                     ("arg2", "rows"), ("arg3", "cols"),
                     ("arg4", "dst_stride"), ("arg5", "src_stride"),
                     ("arg6", "num_row_blocks"), ("arg7", "num_col_blocks"),
                     ("arg8", "alpha")]
    add(add_mat_blocks_kernel_f32, "add_mat_blocks_kernel_f32", "bm16_bn16",
        {"BLOCK_M": 16, "BLOCK_N": 16}, SIG_MCE_BLOCKS, _warm_mce_blocks,
        "add_mat_blocks_f32", blocks_params, G16, blocks_assign,
        "rows <= 0 || cols <= 0")
    add(add_mat_blocks_trans_kernel_f32, "add_mat_blocks_trans_kernel_f32",
        "bm16_bn16", {"BLOCK_M": 16, "BLOCK_N": 16}, SIG_MCE_BLOCKS,
        _warm_mce_blocks, "add_mat_blocks_trans_f32", blocks_params, G16,
        blocks_assign, "rows <= 0 || cols <= 0")

    add(add_mat_repeated_kernel_f32, "add_mat_repeated_kernel_f32",
        "bm16_bn16", {"BLOCK_M": 16, "BLOCK_N": 16}, SIG_MCE_BLOCKS,
        _warm_mce_rep, "add_mat_repeated_f32",
        [("float*", "dst"), ("const float*", "src"), ("int", "dst_rows"),
         ("int", "dst_cols"), ("int", "dst_stride"), ("int", "src_rows"),
         ("int", "src_cols"), ("int", "src_stride"), ("float", "alpha"),
         STREAM],
        "const int gridX = (dst_rows + 15) / 16;\n"
        "  const int gridY = (dst_cols + 15) / 16;\n"
        "  const int gridZ = 1;",
        [("arg0", "dst"), ("arg1", "const_cast<float*>(src)"),
         ("arg2", "dst_rows"), ("arg3", "dst_cols"), ("arg4", "dst_stride"),
         ("arg5", "src_rows"), ("arg6", "src_cols"), ("arg7", "src_stride"),
         ("arg8", "alpha")],
        "dst_rows <= 0 || dst_cols <= 0")

    add(mat_copy_range_clamped_kernel_f32, "mat_copy_range_clamped_kernel_f32",
        "bm16_bn16", {"BLOCK_M": 16, "BLOCK_N": 16}, SIG_MCE_CLAMP,
        _warm_mce_clamp, "mat_copy_range_clamped_f32",
        [("float*", "dst"), ("const float*", "src"), ("int", "row_start"),
         ("int", "row_end"), ("int", "num_cols"), ("int", "dst_stride"),
         ("int", "src_stride"), ("int", "clamp_low"), ("int", "clamp_high"),
         STREAM],
        "const int nrows = row_end - row_start;\n"
        "  const int gridX = (nrows + 15) / 16;\n"
        "  const int gridY = (num_cols + 15) / 16;\n"
        "  const int gridZ = 1;",
        [("arg0", "dst"), ("arg1", "const_cast<float*>(src)"),
         ("arg2", "row_start"), ("arg3", "row_end"), ("arg4", "num_cols"),
         ("arg5", "dst_stride"), ("arg6", "src_stride"),
         ("arg7", "clamp_low"), ("arg8", "clamp_high")],
        "row_start >= row_end || num_cols <= 0")

    gemm_params = [("float*", "C"), ("const float*", "A"),
                   ("const float*", "B"), ("int", "C_rows"), ("int", "C_cols"),
                   ("int", "C_stride"), ("int", "A_row_stride"),
                   ("int", "A_col_stride"), ("int", "B_rows"), ("int", "B_cols"),
                   ("int", "B_stride"), ("float", "alpha"), ("float", "beta"),
                   STREAM]
    gemm_assign = [("arg0", "C"), ("arg1", "const_cast<float*>(A)"),
                   ("arg2", "const_cast<float*>(B)"), ("arg3", "C_rows"),
                   ("arg4", "C_cols"), ("arg5", "C_stride"),
                   ("arg6", "A_row_stride"), ("arg7", "A_col_stride"),
                   ("arg8", "B_rows"), ("arg9", "B_cols"),
                   ("arg10", "B_stride"), ("arg11", "alpha"),
                   ("arg12", "beta")]
    GEMM16 = ("const int gridX = (C_rows + 15) / 16;\n"
              "  const int gridY = (C_cols + 15) / 16;\n"
              "  const int gridZ = 1;")
    add(add_mat_blockmat_kernel_f32, "add_mat_blockmat_kernel_f32",
        "bm16_bk16_bn16", {"BLOCK_M": 16, "BLOCK_K": 16, "BLOCK_N": 16},
        SIG_MCE_GEMM, _warm_mce_gemm, "add_mat_blockmat_f32", gemm_params,
        GEMM16, gemm_assign, "C_rows <= 0 || C_cols <= 0")
    add(add_mat_blockmat_trans_kernel_f32, "add_mat_blockmat_trans_kernel_f32",
        "bm16_bk16_bn16", {"BLOCK_M": 16, "BLOCK_K": 16, "BLOCK_N": 16},
        SIG_MCE_GEMM, _warm_mce_gemm_trans, "add_mat_blockmat_trans_f32",
        gemm_params, GEMM16, gemm_assign, "C_rows <= 0 || C_cols <= 0")

    add(block_add_mat_mat_kernel_f32, "block_add_mat_mat_kernel_f32",
        "bm16_bk16_bn16", {"BLOCK_M": 16, "BLOCK_K": 16, "BLOCK_N": 16},
        SIG_MCE_BMM, _warm_mce_bmm, "block_add_mat_mat_f32",
        [("float*", "B"), ("const float*", "C"), ("const float*", "D"),
         ("int", "B_rows"), ("int", "B_cols"), ("int", "B_stride"),
         ("int", "C_row_stride"), ("int", "C_col_stride"),
         ("int", "D_row_stride"), ("int", "D_col_stride"), ("int", "K"),
         ("float", "alpha"), ("float", "beta"), STREAM],
        "const int gridX = (B_rows + 15) / 16;\n"
        "  const int gridY = (B_cols + 15) / 16;\n"
        "  const int gridZ = 1;",
        [("arg0", "B"), ("arg1", "const_cast<float*>(C)"),
         ("arg2", "const_cast<float*>(D)"), ("arg3", "B_rows"),
         ("arg4", "B_cols"), ("arg5", "B_stride"), ("arg6", "C_row_stride"),
         ("arg7", "C_col_stride"), ("arg8", "D_row_stride"),
         ("arg9", "D_col_stride"), ("arg10", "K"), ("arg11", "alpha"),
         ("arg12", "beta")],
        "B_rows <= 0 || B_cols <= 0")
    return variants, abi_specs


# ---------------------------------------------------------------------------
# vec_rowcol (10 ABI functions)
# ---------------------------------------------------------------------------

SIG_VRC_5 = {0: "*fp32", 1: "*fp32", 2: "i32", 3: "i32", 4: "i32"}
SIG_VRC_7 = {0: "*fp32", 1: "*fp32", 2: "i32", 3: "i32", 4: "i32", 5: "fp32",
             6: "fp32"}
SIG_VRC_9 = {0: "*fp32", 1: "*fp32", 2: "*fp32", 3: "i32", 4: "i32", 5: "i32",
             6: "i32", 7: "fp32", 8: "fp32"}
SIG_VRC_8 = {0: "*fp32", 1: "*fp32", 2: "i32", 3: "i32", 4: "i32", 5: "i32",
             6: "i32"}
SIG_VRC_VEC3 = {0: "*fp32", 1: "*fp32", 2: "i32"}
SIG_VRC_VEC5 = {0: "*fp32", 1: "*fp32", 2: "*fp32", 3: "i32", 4: "fp32",
                5: "fp32"}
SIG_VRC_REPLACE = {0: "*fp32", 1: "i32", 2: "fp32", 3: "fp32"}


def _warm_vrc_2d(jit_fn, constants):
    rows, cols = 64, 128
    mat = torch.randn(rows, cols, device="npu")
    v = torch.randn(cols, device="npu")
    jit_fn[(4, 8)](mat, v, rows, cols, cols, **constants)


def _warm_vrc_ab(jit_fn, constants):
    rows, cols = 64, 128
    mat = torch.randn(rows, cols, device="npu")
    v = torch.randn(cols, device="npu")
    jit_fn[(4, 8)](mat, v, rows, cols, cols, 1.0, 1.0, **constants)


def _warm_vrc_diag(jit_fn, constants):
    rows, cols = 64, 128
    mat = torch.randn(rows, cols, device="npu")
    mat2 = torch.randn(rows, cols, device="npu")
    v = torch.randn(cols, device="npu")
    jit_fn[(4, 8)](mat, mat2, v, rows, cols, cols, cols, 1.0, 1.0,
                   **constants)


def _warm_vrc_group(jit_fn, constants):
    rows, cols, gs = 64, 128, 8
    y = torch.zeros(rows, cols, device="npu")
    x = torch.randn(rows, cols, device="npu")
    block = constants["BLOCK_M"] * constants["BLOCK_N"]
    jit_fn[((rows * cols + block - 1) // block,)](
        y, x, rows, cols, cols, cols, gs, **constants)


def _warm_vrc_vec(jit_fn, constants):
    n = 1024
    v = torch.randn(n, device="npu")
    a = torch.randn(n, device="npu")
    blk = constants["BLOCK"]
    jit_fn[((n + blk - 1) // blk,)](v, a, n, **constants)


def _warm_vrc_abc(jit_fn, constants):
    n = 1024
    v = torch.zeros(n, device="npu")
    x = torch.randn(n, device="npu")
    y = torch.randn(n, device="npu")
    blk = constants["BLOCK"]
    jit_fn[((n + blk - 1) // blk,)](v, x, y, n, 1.0, 1.0, **constants)


def _warm_vrc_replace(jit_fn, constants):
    n = 1024
    v = torch.randn(n, device="npu")
    blk = constants["BLOCK"]
    jit_fn[((n + blk - 1) // blk,)](v, n, 0.5, 2.0, **constants)


def build_vec_rowcol_specs():
    variants = []
    abi_specs = []

    def add(jit_fn, entry, stub, constants, signature, warmup, abi_name,
            params, grid, assignments, guard):
        variants.append(VariantSpec(jit_fn, entry, stub, constants, signature,
                                    warmup))
        abi_specs.append(AbiSpec(
            abi_name, params, "vec_rowcol", grid, assignments,
            _fields_of(signature), variant_index=len(variants) - 1, guard=guard))

    def two_ptr(name, jit_fn, entry):
        add(jit_fn, entry, "bm16_bn16", {"BLOCK_M": 16, "BLOCK_N": 16},
            SIG_VRC_5, _warm_vrc_2d, name,
            [("float*", "mat"), ("const float*", "scale"), ("int", "rows"),
             ("int", "cols"), ("int", "stride"), STREAM],
            GRID_16x16,
            [("arg0", "mat"), ("arg1", "const_cast<float*>(scale)"),
             ("arg2", "rows"), ("arg3", "cols"), ("arg4", "stride")],
            "rows <= 0 || cols <= 0")

    two_ptr("mul_cols_vec_f32", mul_cols_vec_kernel_f32,
            "mul_cols_vec_kernel_f32")
    two_ptr("mul_rows_vec_f32", mul_rows_vec_kernel_f32,
            "mul_rows_vec_kernel_f32")
    two_ptr("div_rows_vec_f32", div_rows_vec_kernel_f32,
            "div_rows_vec_kernel_f32")

    # header order: (mat, vec, alpha, beta, rows, cols, stride)
    for name, jit_fn, entry, vec_name in (
            ("add_vec_to_cols_f32", add_vec_to_cols_kernel_f32,
             "add_vec_to_cols_kernel_f32", "col_vec"),
            ("add_vec_to_rows_f32", add_vec_to_rows_kernel_f32,
             "add_vec_to_rows_kernel_f32", "row_vec")):
        add(jit_fn, entry, "bm16_bn16", {"BLOCK_M": 16, "BLOCK_N": 16},
            SIG_VRC_7, _warm_vrc_ab, name,
            [("float*", "mat"), (f"const float*", vec_name),
             ("float", "alpha"), ("float", "beta"), ("int", "rows"),
             ("int", "cols"), ("int", "stride"), STREAM],
            GRID_16x16,
            [("arg0", "mat"), ("arg1", f"const_cast<float*>({vec_name})"),
             ("arg2", "rows"), ("arg3", "cols"), ("arg4", "stride"),
             ("arg5", "alpha"), ("arg6", "beta")],
            "rows <= 0 || cols <= 0")

    add(add_mat_diag_vec_kernel_f32, "add_mat_diag_vec_kernel_f32",
        "bm16_bn16", {"BLOCK_M": 16, "BLOCK_N": 16}, SIG_VRC_9,
        _warm_vrc_diag, "add_mat_diag_vec_f32",
        [("float*", "mat"), ("const float*", "mat2"), ("const float*", "vec"),
         ("int", "rows"), ("int", "cols"), ("int", "mat_stride"),
         ("int", "mat2_stride"), ("float", "alpha"), ("float", "beta"),
         STREAM],
        GRID_16x16,
        [("arg0", "mat"), ("arg1", "const_cast<float*>(mat2)"),
         ("arg2", "const_cast<float*>(vec)"), ("arg3", "rows"),
         ("arg4", "cols"), ("arg5", "mat_stride"), ("arg6", "mat2_stride"),
         ("arg7", "alpha"), ("arg8", "beta")],
        "rows <= 0 || cols <= 0")

    add(mul_rows_group_mat_kernel_f32, "mul_rows_group_mat_kernel_f32",
        "bm16_bn16", {"BLOCK_M": 16, "BLOCK_N": 16}, SIG_VRC_8,
        _warm_vrc_group, "mul_rows_group_mat_f32",
        [("float*", "y"), ("const float*", "x"), ("int", "rows"),
         ("int", "cols"), ("int", "y_stride"), ("int", "x_stride"),
         ("int", "group_size"), STREAM],
        "const int block = 16 * 16;\n"
        "  const int gridX = (rows * cols + block - 1) / block;\n"
        "  const int gridY = 1;\n  const int gridZ = 1;",
        [("arg0", "y"), ("arg1", "const_cast<float*>(x)"), ("arg2", "rows"),
         ("arg3", "cols"), ("arg4", "y_stride"), ("arg5", "x_stride"),
         ("arg6", "group_size")],
        "rows <= 0 || cols <= 0")

    add(vec_mul_elements_kernel_f32, "vec_mul_elements_kernel_f32", "b256",
        {"BLOCK": 256}, SIG_VRC_VEC3, _warm_vrc_vec,
        "vec_mul_elements_f32",
        [("float*", "v"), ("const float*", "a"), ("int", "n"), STREAM],
        "const int gridX = (n + 255) / 256;\n"
        "  const int gridY = 1;\n  const int gridZ = 1;",
        [("arg0", "v"), ("arg1", "const_cast<float*>(a)"), ("arg2", "n")],
        "n <= 0")

    add(add_vec_vec_kernel_f32, "add_vec_vec_kernel_f32", "b256",
        {"BLOCK": 256}, SIG_VRC_VEC5, _warm_vrc_abc, "add_vec_vec_f32",
        [("float*", "v"), ("const float*", "x"), ("const float*", "y"),
         ("int", "n"), ("float", "alpha"), ("float", "beta"), STREAM],
        "const int gridX = (n + 255) / 256;\n"
        "  const int gridY = 1;\n  const int gridZ = 1;",
        [("arg0", "v"), ("arg1", "const_cast<float*>(x)"),
         ("arg2", "const_cast<float*>(y)"), ("arg3", "n"),
         ("arg4", "alpha"), ("arg5", "beta")],
        "n <= 0")

    add(replace_value_kernel_f32, "replace_value_kernel_f32", "b256",
        {"BLOCK": 256}, SIG_VRC_REPLACE, _warm_vrc_replace,
        "replace_value_f32",
        [("float*", "v"), ("int", "n"), ("float", "orig"),
         ("float", "changed"), STREAM],
        "const int gridX = (n + 255) / 256;\n"
        "  const int gridY = 1;\n  const int gridZ = 1;",
        [("arg0", "v"), ("arg1", "n"), ("arg2", "orig"),
         ("arg3", "changed")],
        "n <= 0")
    return variants, abi_specs


# ---------------------------------------------------------------------------
# cudafeat / ivector (8 ABI functions)
# ---------------------------------------------------------------------------

SIG_IV_SQ = {0: "*fp32", 1: "*fp32", 2: "i32", 3: "i32", 4: "i32", 5: "i32"}
SIG_IV_SPLICE = {0: "*fp32", 1: "*fp32", 2: "i32", 3: "i32", 4: "i32",
                 5: "i32", 6: "i32", 7: "i32"}
SIG_IV_GEMV = {0: "*fp32", 1: "*fp32", 2: "*fp32", 3: "i32", 4: "i32",
               5: "i32", 6: "i32", 7: "i32"}
SIG_IV_DBSUM = {0: "*fp32", 1: "*fp32", 2: "i32", 3: "i32", 4: "i32",
                5: "i32", 6: "fp32"}
SIG_IV_UPD = {0: "i32", 1: "fp32", 2: "fp32", 3: "*fp32", 4: "i32",
              5: "*fp32", 6: "*fp32"}
SIG_IV_MM = {0: "*fp32", 1: "*fp32", 2: "*fp32", 3: "i32", 4: "i32",
             5: "i32", 6: "i32", 7: "i32", 8: "i32", 9: "fp32", 10: "fp32"}
SIG_IV_MATVEC = {0: "*fp32", 1: "*fp32", 2: "*fp32", 3: "i32", 4: "i32",
                 5: "i32", 6: "fp32", 7: "fp32"}


def _warm_iv_square(jit_fn, constants):
    rows, cols = 64, 64
    feats = torch.randn(rows, cols, device="npu")
    out = torch.empty(rows, cols, device="npu")
    jit_fn[(2, 2)](feats, out, rows, cols, cols, cols, **constants)


def _warm_iv_splice(jit_fn, constants):
    frames, dim, left, size = 64, 128, 2, 3
    feats = torch.randn(frames, dim, device="npu")
    sfeats = torch.empty(frames, dim * size, device="npu")
    jit_fn[(frames,)](feats, sfeats, frames, dim, left, size, dim, dim * size,
                      **constants)


def _make_warm_iv_gemv(rows, cols):
    def warm(jit_fn, constants):
        batch = 2
        a = torch.randn(batch * rows, cols, device="npu")
        x = torch.randn(batch, rows, device="npu")
        c = torch.zeros(1, cols, device="npu")
        bc, br = constants["BLOCK_COL"], constants["BLOCK_ROW"]
        jit_fn[((cols + bc - 1) // bc,)](a, x, c, rows, cols, cols, rows,
                                         batch, BLOCK_COL=bc, BLOCK_ROW=br)
    return warm


def _warm_iv_dbsum(jit_fn, constants):
    rows, cols = 64, 128
    a = torch.randn(rows, cols, device="npu")
    retval = torch.zeros(2, device="npu")
    jit_fn[(16, 4)](a, retval, 0, rows, cols, cols, 1.0, **constants)


def _warm_iv_update(jit_fn, constants):
    n = 64
    qn = n * (n + 1) // 2
    cur = torch.tensor([10.0], device="npu")
    quadratic = torch.zeros(qn, device="npu")
    linear = torch.zeros(n, device="npu")
    jit_fn[(1,)](n, 10.0, 0.5, cur, 100, quadratic, linear, **constants)


def _warm_iv_nt_t(jit_fn, constants):
    M, N, K = 32, 64, 64
    a = torch.randn(M, K, device="npu")
    b = torch.randn(N, K, device="npu")
    c = torch.randn(M, N, device="npu")
    bm, bn = constants["BLOCK_M"], constants["BLOCK_N"]
    jit_fn[((M + bm - 1) // bm, (N + bn - 1) // bn)](
        a, b, c, M, N, K, K, K, N, 1.0, 1.0, **constants)


def _warm_iv_nt_t_grouped(jit_fn, constants):
    # The grouped kernel is a 1-D grid of ceil(M/BLOCK_M)*ceil(N/BLOCK_N)
    # programs; M/N/K must be > 0 and M >= BLOCK_M here so the warmup launch
    # takes the same tile path the specialized ABI branch uses at runtime.
    M, N, K = 256, 128, 96
    a = torch.randn(M, K, device="npu")
    b = torch.randn(N, K, device="npu")
    c = torch.randn(M, N, device="npu")
    bm, bn = constants["BLOCK_M"], constants["BLOCK_N"]
    jit_fn[((M + bm - 1) // bm * ((N + bn - 1) // bn),)](
        a, b, c, M, N, K, K, K, N, 1.0, 1.0, **constants)


def _warm_iv_t_nt(jit_fn, constants):
    M, N, K = 32, 64, 64
    a = torch.randn(K, M, device="npu")
    b = torch.randn(K, N, device="npu")
    c = torch.randn(M, N, device="npu")
    bm, bn = constants["BLOCK_M"], constants["BLOCK_N"]
    jit_fn[((M + bm - 1) // bm, (N + bn - 1) // bn)](
        a, b, c, M, N, K, K, K, N, 1.0, 1.0, **constants)


def _warm_iv_matvec(jit_fn, constants):
    rows, cols = 64, 128
    a = torch.randn(rows, cols, device="npu")
    x = torch.randn(rows, device="npu")
    y = torch.zeros(cols, device="npu")
    bc = constants["BLOCK_COL"]
    jit_fn[((cols + bc - 1) // bc,)](a, x, y, rows, cols, cols, 1.0, 1.0,
                                      **constants)


def build_ivector_specs():
    variants = []
    abi_specs = []

    def add(jit_fn, entry, stub, constants, signature, warmup, abi_name,
            params, grid, assignments, guard):
        variants.append(VariantSpec(jit_fn, entry, stub, constants, signature,
                                    warmup))
        abi_specs.append(AbiSpec(
            abi_name, params, "ivector", grid, assignments,
            _fields_of(signature), variant_index=len(variants) - 1, guard=guard))

    add(square_matrix_kernel, "square_matrix_kernel", "bm32_bn32",
        {"BLOCK_M": 32, "BLOCK_N": 32}, SIG_IV_SQ, _warm_iv_square,
        "square_matrix_f32",
        [("const float*", "feats"), ("float*", "feats_sq"),
         ("int", "num_rows"), ("int", "num_cols"), ("int", "ldf"),
         ("int", "lds"), STREAM],
        "const int gridX = (num_rows + 31) / 32;\n"
        "  const int gridY = (num_cols + 31) / 32;\n"
        "  const int gridZ = 1;",
        [("arg0", "const_cast<float*>(feats)"), ("arg1", "feats_sq"),
         ("arg2", "num_rows"), ("arg3", "num_cols"), ("arg4", "ldf"),
         ("arg5", "lds")],
        "num_rows <= 0 || num_cols <= 0")

    add(splice_features_kernel, "splice_features_kernel", "b128",
        {"BLOCK": 128}, SIG_IV_SPLICE, _warm_iv_splice,
        "splice_features_f32",
        [("const float*", "feats"), ("float*", "sfeats"),
         ("int", "num_frames"), ("int", "feat_dim"), ("int", "left"),
         ("int", "size"), ("int", "ldf"), ("int", "lds"), STREAM],
        "const int gridX = num_frames;\n"
        "  const int gridY = 1;\n  const int gridZ = 1;",
        [("arg0", "const_cast<float*>(feats)"), ("arg1", "sfeats"),
         ("arg2", "num_frames"), ("arg3", "feat_dim"), ("arg4", "left"),
         ("arg5", "size"), ("arg6", "ldf"), ("arg7", "lds")],
        "num_frames <= 0 || feat_dim <= 0")

    # batched_gemv_reduce: the launcher picks BLOCK_COL 32/64 by cols and
    # BLOCK_ROW 8/32 by rows -> four variants selected at runtime.
    base = len(variants)
    for bc, br in ((32, 8), (32, 32), (64, 8), (64, 32)):
        variants.append(VariantSpec(
            batched_gemv_reduce_kernel, "batched_gemv_reduce_kernel",
            f"bc{bc}_br{br}", {"BLOCK_COL": bc, "BLOCK_ROW": br},
            SIG_IV_GEMV, _make_warm_iv_gemv(16, 64)))
    abi_specs.append(AbiSpec(
        "batched_gemv_reduce_f32",
        [("const float*", "A"), ("const float*", "X"), ("float*", "C"),
         ("int", "rows"), ("int", "cols"), ("int", "lda"), ("int", "ldx"),
         ("int", "batch_size"), STREAM],
        "ivector",
        "const int bc = (cols <= 32) ? 32 : 64;\n"
        "  const int br = (rows <= 8) ? 8 : 32;\n"
        "  const int gridX = (cols + bc - 1) / bc;\n"
        "  const int gridY = 1;\n  const int gridZ = 1;",
        [("arg0", "const_cast<float*>(A)"), ("arg1", "const_cast<float*>(X)"),
         ("arg2", "C"), ("arg3", "rows"), ("arg4", "cols"), ("arg5", "lda"),
         ("arg6", "ldx"), ("arg7", "batch_size")],
        _fields_of(SIG_IV_GEMV),
        variant_index=base,
        variant_select=(f"const int kIdx = {base} + "
                        "((bc == 64) ? 2 : 0) + ((br == 32) ? 1 : 0);"),
        guard="rows <= 0 || cols <= 0"))

    add(get_matrix_sum_double_buffer_kernel,
        "get_matrix_sum_double_buffer_kernel", "br4_bc32",
        {"BLOCK_ROW": 4, "BLOCK_COL": 32}, SIG_IV_DBSUM, _warm_iv_dbsum,
        "get_matrix_sum_double_buffer_f32",
        [("float*", "A"), ("float*", "retval"), ("int", "b"),
         ("int", "num_rows"), ("int", "num_cols"), ("int", "lda"),
         ("float", "scale"), STREAM],
        "const int gridX = (num_rows + 3) / 4;\n"
        "  const int gridY = (num_cols + 31) / 32;\n"
        "  const int gridZ = 1;",
        [("arg0", "A"), ("arg1", "retval"), ("arg2", "b"),
         ("arg3", "num_rows"), ("arg4", "num_cols"), ("arg5", "lda"),
         ("arg6", "scale")],
        "num_rows <= 0 || num_cols <= 0")

    add(update_linear_and_quadratic_terms_kernel,
        "update_linear_and_quadratic_terms_kernel", "b256", {"BLOCK": 256},
        SIG_IV_UPD, _warm_iv_update, "update_linear_and_quadratic_terms_f32",
        [("int", "n"), ("float", "old_num_frames"), ("float", "prior_offset"),
         ("float*", "cur_tot_weight"), ("int", "max_count"),
         ("float*", "quadratic"), ("float*", "linear"), STREAM],
        "const int gridX = 1;\n  const int gridY = 1;\n  const int gridZ = 1;",
        [("arg0", "n"), ("arg1", "old_num_frames"), ("arg2", "prior_offset"),
         ("arg3", "cur_tot_weight"), ("arg4", "max_count"),
         ("arg5", "quadratic"), ("arg6", "linear")],
        "n <= 0")

    mm_params = [("const float*", "A"), ("const float*", "B"), ("float*", "C"),
                 ("int", "M"), ("int", "N"), ("int", "K"), ("int", "lda"),
                 ("int", "ldb"), ("int", "ldc"), ("float", "alpha"),
                 ("float", "beta"), STREAM]
    mm_assign = [("arg0", "const_cast<float*>(A)"),
                 ("arg1", "const_cast<float*>(B)"), ("arg2", "C"),
                 ("arg3", "M"), ("arg4", "N"), ("arg5", "K"), ("arg6", "lda"),
                 ("arg7", "ldb"), ("arg8", "ldc"), ("arg9", "alpha"),
                 ("arg10", "beta")]
    G32 = ("const int gridX = (M + 31) / 32;\n"
           "  const int gridY = (N + 31) / 32;\n"
           "  const int gridZ = 1;")
    # ---- matmul_nt_t: generic 32^3 + per-shape-class grouped variants ----
    # The AISHELL batched-decode GEMMs have four fixed weight shapes with
    # per-backend tilings (kernels/cudafeat/ivector.py
    # MATMUL_NT_T_TUNED_CONFIGS).  Ascend compiles the generic 32x32x32 2D-grid
    # variant plus one grouped variant per distinct tile geometry and picks at
    # launch: exact (N, K) match with M >= BLOCK_M -> grouped, else generic.
    # That is the same rule as the JIT wrapper (matmul_nt_t_select_config), so
    # AOT and JIT agree shape for shape.  Both variants are block-mapped (see
    # npu_rt_launch_policy.INDEPENDENT_GEMMS): one ABI entry emits a single
    # args struct, and the mapping appends the same three logical-grid
    # trailing arguments to every variant of it.
    mm_base = len(variants)
    variants.append(VariantSpec(
        matmul_nt_t_kernel, "matmul_nt_t_kernel", "bm32_bn32_bk32",
        {"BLOCK_M": 32, "BLOCK_N": 32, "BLOCK_K": 32}, SIG_IV_MM,
        _warm_iv_nt_t))
    mm_geoms = {}    # (BLOCK_M, BLOCK_N, BLOCK_K, GROUP_M) -> variant index
    mm_hits = {}     # same geometry key -> [(n_key, k_key), ...]
    for (n_key, k_key), cfg in sorted(
            MATMUL_NT_T_TUNED_CONFIGS.get("npu", {}).items()):
        geom = (cfg["BLOCK_M"], cfg["BLOCK_N"], cfg["BLOCK_K"], cfg["GROUP_M"])
        if geom not in mm_geoms:
            mm_geoms[geom] = len(variants)
            variants.append(VariantSpec(
                matmul_nt_t_grouped_kernel, "matmul_nt_t_grouped_kernel",
                "bm{}_bn{}_bk{}_g{}".format(*geom),
                {"BLOCK_M": geom[0], "BLOCK_N": geom[1], "BLOCK_K": geom[2],
                 "GROUP_M": geom[3]}, SIG_IV_MM, _warm_iv_nt_t_grouped))
        mm_hits.setdefault(geom, []).append((n_key, k_key))

    if not mm_hits:
        # No NPU-tuned entries: plain single-variant ABI (generic only).
        abi_specs.append(AbiSpec(
            "matmul_nt_t_f32", mm_params, "ivector", G32, mm_assign,
            _fields_of(SIG_IV_MM), variant_index=mm_base,
            guard="M <= 0 || N <= 0 || K <= 0"))
    else:
        # One predicate per geometry: a hit switches both the variant index
        # and the launch grid to that geometry's 1-D tile grid.  The test is
        # two integer compares (plus M >= BLOCK_M) evaluated in the generated
        # C++, so the generic path costs the same as before.
        def _hit(pos, geom, keys):
            bm, bn = geom[0], geom[1]
            cond = " || ".join(f"(N == {n} && K == {k})" for (n, k) in keys)
            return (f"const bool mm_s{pos} = ({cond}) && M >= {bm};\n"
                    f"  const int mm_gx{pos} = ((M + {bm - 1}) / {bm}) * "
                    f"((N + {bn - 1}) / {bn});\n"
                    f"  const int mm_gy{pos} = 1;\n"
                    f"  ")

        geoms = list(mm_hits.items())
        hit_stmts = "  ".join(
            _hit(pos, geom, keys) for pos, (geom, keys) in enumerate(geoms))
        # Nested ternary chain keeps grid and variant index consistent if a
        # backend ever registers more than one geometry (Hygon-style split).
        grid_x, grid_y, idx = "(M + 31) / 32", "(N + 31) / 32", str(mm_base)
        for pos in reversed(range(len(geoms))):
            grid_x = f"(mm_s{pos} ? mm_gx{pos} : {grid_x})"
            grid_y = f"(mm_s{pos} ? mm_gy{pos} : {grid_y})"
            idx = f"(mm_s{pos} ? {mm_geoms[geoms[pos][0]]} : {idx})"
        abi_specs.append(AbiSpec(
            "matmul_nt_t_f32", mm_params, "ivector",
            f"{hit_stmts}const int gridX = {grid_x};\n"
            f"  const int gridY = {grid_y};\n"
            f"  const int gridZ = 1;",
            mm_assign, _fields_of(SIG_IV_MM), variant_index=mm_base,
            variant_select=f"const int kIdx = {idx};",
            guard="M <= 0 || N <= 0 || K <= 0"))
    add(matmul_t_nt_kernel, "matmul_t_nt_kernel", "bm32_bn32_bk32",
        {"BLOCK_M": 32, "BLOCK_N": 32, "BLOCK_K": 32}, SIG_IV_MM,
        _warm_iv_t_nt, "matmul_t_nt_f32", mm_params, G32, mm_assign,
        "M <= 0 || N <= 0 || K <= 0")

    add(matvec_t_kernel, "matvec_t_kernel", "bc64_br32",
        {"BLOCK_COL": 64, "BLOCK_ROW": 32}, SIG_IV_MATVEC, _warm_iv_matvec,
        "matvec_t_f32",
        [("const float*", "A"), ("const float*", "x"), ("float*", "y"),
         ("int", "rows"), ("int", "cols"), ("int", "lda"),
         ("float", "alpha"), ("float", "beta"), STREAM],
        "const int gridX = (cols + 63) / 64;\n"
        "  const int gridY = 1;\n  const int gridZ = 1;",
        [("arg0", "const_cast<float*>(A)"), ("arg1", "const_cast<float*>(x)"),
         ("arg2", "y"), ("arg3", "rows"), ("arg4", "cols"), ("arg5", "lda"),
         ("arg6", "alpha"), ("arg7", "beta")],
        "rows <= 0 || cols <= 0")
    return variants, abi_specs


# ---------------------------------------------------------------------------
# chain / chain_hmm (3 ABI functions)
# ---------------------------------------------------------------------------

SIG_PENALIZE = {0: "*fp32", 1: "i32", 2: "i32", 3: "i32", 4: "fp32",
                5: "fp32", 6: "*fp32", 7: "i32"}


def _warm_penalize(jit_fn, constants):
    rows, cols = 64, 128
    inp = torch.randn(rows, cols, device="npu")
    out = torch.zeros(rows, cols, device="npu")
    jit_fn[(4, 8)](inp, rows, cols, cols, 1.0, 0.1, out, cols, **constants)


# The 4-layer bridge implements chain_hmm forward/backward as host CPU code
# (D2H, double-precision loops, H2D) — no Triton kernel.  The 3-layer .so
# replicates triton_chain_hmm_cabi.cc verbatim with rtMemcpy (with a plain
# memcpy fallback so host-pointer callers keep working, mirroring the
# bridge's is_device_ptr tolerance).
def _chain_host_prologue(abi_name):
    return f"""  if (num_hmm_states <= 0 || num_sequences <= 0) return;
  std::fprintf(stderr, "KALDI_TRITON_OP_EVIDENCE module=chain_hmm "
                       "kernel=triton_{abi_name} backend=ascend runtime=acl "
                       "host_impl\\n");
  {{
    // bind the device (rtMemcpy below needs a current device context)
    kaldi_npu_rt::ModuleRuntime& rt = kaldi_npu_rt::module_runtime();
    std::lock_guard<std::recursive_mutex> rt_lock(rt.mutex());
    (void)rt.prepare(kKernelInfos, kNumKernelInfos);
  }}
  auto d2h = [](void* dst, const void* src, size_t bytes) {{
    if (rtMemcpy(dst, bytes, src, bytes, RT_MEMCPY_DEVICE_TO_HOST)
        != RT_ERROR_NONE) {{
      std::memcpy(dst, src, bytes);
    }}
  }};
  auto h2d = [](void* dst, const void* src, size_t bytes) {{
    if (rtMemcpy(dst, bytes, src, bytes, RT_MEMCPY_HOST_TO_DEVICE)
        != RT_ERROR_NONE) {{
      std::memcpy(dst, src, bytes);
    }}
  }};
"""


_CHAIN_FWD_BODY = _chain_host_prologue("chain_hmm_forward_f32") + """  int* bt_first_h = static_cast<int*>(std::malloc(num_hmm_states * sizeof(int)));
  int* bt_second_h = static_cast<int*>(std::malloc(num_hmm_states * sizeof(int)));
  if (bt_first_h == nullptr || bt_second_h == nullptr) {
    std::free(bt_first_h);
    std::free(bt_second_h);
    return;
  }
  d2h(bt_first_h, bt_first, num_hmm_states * sizeof(int));
  d2h(bt_second_h, bt_second, num_hmm_states * sizeof(int));
  int64_t num_transitions = 0;
  for (int h = 0; h < num_hmm_states; ++h) {
    num_transitions = std::max<int64_t>(num_transitions, bt_second_h[h]);
  }
  int* trans_hmm_state_h = static_cast<int*>(std::malloc(
      num_transitions > 0 ? static_cast<size_t>(num_transitions) * sizeof(int)
                          : sizeof(int)));
  int* trans_pdf_id_h = static_cast<int*>(std::malloc(
      num_transitions > 0 ? static_cast<size_t>(num_transitions) * sizeof(int)
                          : sizeof(int)));
  float* trans_prob_h = static_cast<float*>(std::malloc(
      num_transitions > 0 ? static_cast<size_t>(num_transitions) * sizeof(float)
                          : sizeof(float)));
  if (num_transitions > 0) {
    if (trans_hmm_state_h != nullptr)
      d2h(trans_hmm_state_h, trans_hmm_state, num_transitions * sizeof(int));
    if (trans_pdf_id_h != nullptr)
      d2h(trans_pdf_id_h, trans_pdf_id, num_transitions * sizeof(int));
    if (trans_prob_h != nullptr)
      d2h(trans_prob_h, trans_prob, num_transitions * sizeof(float));
  }
  int64_t num_pdfs = 1;
  for (int64_t t = 0; t < num_transitions; ++t) {
    num_pdfs = std::max<int64_t>(
        num_pdfs, static_cast<int64_t>(trans_pdf_id_h[t]) + 1);
  }
  const size_t probs_elems = static_cast<size_t>(num_pdfs) * prob_stride;
  const size_t prev_elems =
      static_cast<size_t>(num_hmm_states + 1) * num_sequences;
  const size_t this_elems =
      static_cast<size_t>(num_hmm_states) * num_sequences;
  float* probs_h = static_cast<float*>(std::malloc(probs_elems * sizeof(float)));
  float* prev_alpha_h = static_cast<float*>(std::malloc(prev_elems * sizeof(float)));
  float* this_alpha_h = static_cast<float*>(std::calloc(this_elems, sizeof(float)));
  if (probs_h == nullptr || prev_alpha_h == nullptr ||
      this_alpha_h == nullptr) {
    std::free(bt_first_h); std::free(bt_second_h);
    std::free(trans_hmm_state_h); std::free(trans_pdf_id_h);
    std::free(trans_prob_h);
    std::free(probs_h); std::free(prev_alpha_h); std::free(this_alpha_h);
    return;
  }
  d2h(probs_h, probs, probs_elems * sizeof(float));
  d2h(prev_alpha_h, prev_alpha, prev_elems * sizeof(float));

  for (int h = 0; h < num_hmm_states; ++h) {
    int start = std::max(0, std::min(bt_first_h[h],
                                     static_cast<int>(num_transitions)));
    int end = std::max(start, std::min(bt_second_h[h],
                                       static_cast<int>(num_transitions)));
    for (int s = 0; s < num_sequences; ++s) {
      double total = 0.0;
      for (int t = start; t < end; ++t) {
        int prev_h = trans_hmm_state_h[t];
        int pdf_id = trans_pdf_id_h[t];
        total += static_cast<double>(
                     prev_alpha_h[prev_h * num_sequences + s]) *
                 trans_prob_h[t] * probs_h[pdf_id * prob_stride + s];
      }
      this_alpha_h[h * num_sequences + s] = static_cast<float>(
          total / prev_alpha_h[num_hmm_states * num_sequences + s]);
    }
  }
  h2d(this_alpha, this_alpha_h, this_elems * sizeof(float));
  std::free(bt_first_h); std::free(bt_second_h);
  std::free(trans_hmm_state_h); std::free(trans_pdf_id_h);
  std::free(trans_prob_h);
  std::free(probs_h); std::free(prev_alpha_h); std::free(this_alpha_h);
"""

_CHAIN_BWD_BODY = _chain_host_prologue("chain_hmm_backward_f32") + """  int* ft_first_h = static_cast<int*>(std::malloc(num_hmm_states * sizeof(int)));
  int* ft_second_h = static_cast<int*>(std::malloc(num_hmm_states * sizeof(int)));
  if (ft_first_h == nullptr || ft_second_h == nullptr) {
    std::free(ft_first_h);
    std::free(ft_second_h);
    return;
  }
  d2h(ft_first_h, ft_first, num_hmm_states * sizeof(int));
  d2h(ft_second_h, ft_second, num_hmm_states * sizeof(int));
  int64_t num_transitions = 0;
  for (int h = 0; h < num_hmm_states; ++h) {
    num_transitions = std::max<int64_t>(num_transitions, ft_second_h[h]);
  }
  int* trans_hmm_state_h = static_cast<int*>(std::malloc(
      num_transitions > 0 ? static_cast<size_t>(num_transitions) * sizeof(int)
                          : sizeof(int)));
  int* trans_pdf_id_h = static_cast<int*>(std::malloc(
      num_transitions > 0 ? static_cast<size_t>(num_transitions) * sizeof(int)
                          : sizeof(int)));
  float* trans_prob_h = static_cast<float*>(std::malloc(
      num_transitions > 0 ? static_cast<size_t>(num_transitions) * sizeof(float)
                          : sizeof(float)));
  if (num_transitions > 0) {
    if (trans_hmm_state_h != nullptr)
      d2h(trans_hmm_state_h, trans_hmm_state, num_transitions * sizeof(int));
    if (trans_pdf_id_h != nullptr)
      d2h(trans_pdf_id_h, trans_pdf_id, num_transitions * sizeof(int));
    if (trans_prob_h != nullptr)
      d2h(trans_prob_h, trans_prob, num_transitions * sizeof(float));
  }
  int64_t num_pdfs = 1;
  for (int64_t t = 0; t < num_transitions; ++t) {
    num_pdfs = std::max<int64_t>(
        num_pdfs, static_cast<int64_t>(trans_pdf_id_h[t]) + 1);
  }
  const size_t probs_elems = static_cast<size_t>(num_pdfs) * prob_stride;
  const size_t this_elems =
      static_cast<size_t>(num_hmm_states + 1) * num_sequences;
  const size_t beta_elems =
      static_cast<size_t>(num_hmm_states) * num_sequences;
  const size_t deriv_elems =
      static_cast<size_t>(num_pdfs) * log_prob_deriv_stride;
  float* probs_h = static_cast<float*>(std::malloc(probs_elems * sizeof(float)));
  float* this_alpha_h = static_cast<float*>(std::malloc(this_elems * sizeof(float)));
  float* next_beta_h = static_cast<float*>(std::malloc(beta_elems * sizeof(float)));
  float* this_beta_h = static_cast<float*>(std::calloc(beta_elems, sizeof(float)));
  float* log_prob_deriv_h = static_cast<float*>(
      std::malloc(deriv_elems * sizeof(float)));
  if (probs_h == nullptr || this_alpha_h == nullptr ||
      next_beta_h == nullptr || this_beta_h == nullptr ||
      log_prob_deriv_h == nullptr) {
    std::free(ft_first_h); std::free(ft_second_h);
    std::free(trans_hmm_state_h); std::free(trans_pdf_id_h);
    std::free(trans_prob_h);
    std::free(probs_h); std::free(this_alpha_h); std::free(next_beta_h);
    std::free(this_beta_h); std::free(log_prob_deriv_h);
    return;
  }
  d2h(probs_h, probs, probs_elems * sizeof(float));
  d2h(this_alpha_h, this_alpha, this_elems * sizeof(float));
  d2h(next_beta_h, next_beta, beta_elems * sizeof(float));
  d2h(log_prob_deriv_h, log_prob_deriv, deriv_elems * sizeof(float));

  for (int h = 0; h < num_hmm_states; ++h) {
    int start = std::max(0, std::min(ft_first_h[h],
                                     static_cast<int>(num_transitions)));
    int end = std::max(start, std::min(ft_second_h[h],
                                       static_cast<int>(num_transitions)));
    for (int s = 0; s < num_sequences; ++s) {
      double total = 0.0;
      float this_alpha_prob = this_alpha_h[h * num_sequences + s];
      float inv_arbitrary_scale =
          this_alpha_h[num_hmm_states * num_sequences + s];
      double occupation_factor = this_alpha_prob / inv_arbitrary_scale;
      for (int t = start; t < end; ++t) {
        int next_h = trans_hmm_state_h[t];
        int pdf_id = trans_pdf_id_h[t];
        double variable_factor = static_cast<double>(trans_prob_h[t]) *
                                 next_beta_h[next_h * num_sequences + s] *
                                 probs_h[pdf_id * prob_stride + s];
        total += variable_factor;
        log_prob_deriv_h[pdf_id * log_prob_deriv_stride + s] +=
            static_cast<float>(variable_factor * occupation_factor);
      }
      this_beta_h[h * num_sequences + s] =
          static_cast<float>(total / inv_arbitrary_scale);
    }
  }
  h2d(this_beta, this_beta_h, beta_elems * sizeof(float));
  h2d(log_prob_deriv, log_prob_deriv_h, deriv_elems * sizeof(float));
  std::free(ft_first_h); std::free(ft_second_h);
  std::free(trans_hmm_state_h); std::free(trans_pdf_id_h);
  std::free(trans_prob_h);
  std::free(probs_h); std::free(this_alpha_h); std::free(next_beta_h);
  std::free(this_beta_h); std::free(log_prob_deriv_h);
"""


def build_chain_hmm_specs():
    variants = []
    abi_specs = []

    # 1 kernel variant: penalize_out_of_range (identical numerics to the
    # bridge's penalize_out_of_range_npu torch path).
    variants.append(VariantSpec(
        penalize_out_of_range_kernel, "penalize_out_of_range_kernel",
        "bm16_bn16", {"BLOCK_M": 16, "BLOCK_N": 16}, SIG_PENALIZE,
        _warm_penalize))
    abi_specs.append(AbiSpec(
        "penalize_out_of_range_f32",
        [("const float*", "in_data"), ("int", "rows"), ("int", "cols"),
         ("int", "in_stride"), ("float", "limit"), ("float", "scale"),
         ("float*", "out_deriv"), ("int", "out_stride"), STREAM],
        "chain_hmm",
        "const int gridX = (rows + 15) / 16;\n"
        "  const int gridY = (cols + 15) / 16;\n"
        "  const int gridZ = 1;",
        [("arg0", "const_cast<float*>(in_data)"), ("arg1", "rows"),
         ("arg2", "cols"), ("arg3", "in_stride"), ("arg4", "limit"),
         ("arg5", "scale"), ("arg6", "out_deriv"), ("arg7", "out_stride")],
        _fields_of(SIG_PENALIZE),
        variant_index=0, guard="rows <= 0 || cols <= 0"))

    abi_specs.append(AbiSpec(
        "chain_hmm_forward_f32",
        [("const int*", "bt_first"), ("const int*", "bt_second"),
         ("const int*", "trans_hmm_state"), ("const int*", "trans_pdf_id"),
         ("const float*", "trans_prob"), ("int", "num_sequences"),
         ("int", "num_hmm_states"), ("const float*", "probs"),
         ("int", "prob_stride"), ("const float*", "prev_alpha"),
         ("float*", "this_alpha"), STREAM],
        "chain_hmm", "", [], [],
        host_fn=lambda spec, variants, sni, hf: _CHAIN_FWD_BODY))
    abi_specs.append(AbiSpec(
        "chain_hmm_backward_f32",
        [("const int*", "ft_first"), ("const int*", "ft_second"),
         ("const int*", "trans_hmm_state"), ("const int*", "trans_pdf_id"),
         ("const float*", "trans_prob"), ("int", "num_sequences"),
         ("int", "num_hmm_states"), ("const float*", "probs"),
         ("int", "prob_stride"), ("const float*", "this_alpha"),
         ("const float*", "next_beta"), ("float*", "this_beta"),
         ("float*", "log_prob_deriv"), ("int", "log_prob_deriv_stride"),
         STREAM],
        "chain_hmm", "", [], [],
        host_fn=lambda spec, variants, sni, hf: _CHAIN_BWD_BODY))
    return variants, abi_specs


# ---------------------------------------------------------------------------
# sparse_ops (7 ABI functions)
#
# Bridge contract (triton_sparse_ops_cabi.cc): all 7 are 1-D grid Triton
# kernels with no constexpr tiles (grid = rows / smat_rows /
# num_selected_rows programs).
# ---------------------------------------------------------------------------

SIG_CFS = {0: "*fp32", 1: "i32", 2: "i32", 3: "i32",
           4: "*i32", 5: "*i32", 6: "*fp32"}
SIG_ASMAT = {0: "*fp32", 1: "i32", 2: "i32", 3: "i32", 4: "fp32",
             5: "*i32", 6: "*i32", 7: "*fp32"}
SIG_TMS = {0: "*fp32", 1: "i32", 2: "i32", 3: "i32",
           4: "*i32", 5: "*i32", 6: "*fp32", 7: "*fp32"}
SIG_SELROWS = {0: "*i32", 1: "*i32", 2: "*fp32", 3: "*i32", 4: "i32",
               5: "*i32", 6: "*i32", 7: "*fp32"}

GRID_X_ROWS = ("const int gridX = rows;\n  const int gridY = 1;\n"
               "  const int gridZ = 1;")
GRID_X_SMATROWS = ("const int gridX = smat_rows;\n  const int gridY = 1;\n"
                   "  const int gridZ = 1;")
GRID_X_SELROWS = ("const int gridX = num_selected_rows;\n"
                  "  const int gridY = 1;\n  const int gridZ = 1;")


def _warm_cfs(jit_fn, constants):
    rows, cols, nz = 8, 17, 19
    mat = torch.zeros(rows, cols, device="npu")
    rp = torch.arange(0, rows + 1, dtype=torch.int32, device="npu")
    ci = torch.zeros(nz, dtype=torch.int32, device="npu")
    val = torch.zeros(nz, device="npu")
    jit_fn[(rows,)](mat, rows, cols, cols, rp, ci, val)


def _warm_cfs_t(jit_fn, constants):
    smat_rows, mat_rows, nz = 8, 17, 19
    mat = torch.zeros(mat_rows, smat_rows, device="npu")
    rp = torch.arange(0, smat_rows + 1, dtype=torch.int32, device="npu")
    ci = torch.zeros(nz, dtype=torch.int32, device="npu")
    val = torch.zeros(nz, device="npu")
    jit_fn[(smat_rows,)](mat, smat_rows, mat_rows, smat_rows, rp, ci, val)


def _warm_asmat(jit_fn, constants):
    rows, cols, nz = 8, 17, 19
    mat = torch.zeros(rows, cols, device="npu")
    rp = torch.arange(0, rows + 1, dtype=torch.int32, device="npu")
    ci = torch.zeros(nz, dtype=torch.int32, device="npu")
    val = torch.zeros(nz, device="npu")
    jit_fn[(rows,)](mat, rows, cols, cols, 0.5, rp, ci, val)


def _warm_asmat_t(jit_fn, constants):
    smat_rows, mat_rows, nz = 8, 17, 19
    mat = torch.zeros(mat_rows, smat_rows, device="npu")
    rp = torch.arange(0, smat_rows + 1, dtype=torch.int32, device="npu")
    ci = torch.zeros(nz, dtype=torch.int32, device="npu")
    val = torch.zeros(nz, device="npu")
    jit_fn[(smat_rows,)](mat, smat_rows, mat_rows, smat_rows, 0.5, rp, ci,
                         val)


def _warm_tms(jit_fn, constants):
    smat_rows, mat_rows, nz = 8, 17, 19
    mat = torch.zeros(mat_rows, smat_rows, device="npu")
    rp = torch.arange(0, smat_rows + 1, dtype=torch.int32, device="npu")
    ci = torch.zeros(nz, dtype=torch.int32, device="npu")
    val = torch.zeros(nz, device="npu")
    tv = torch.zeros(nz, device="npu")
    jit_fn[(smat_rows,)](mat, smat_rows, mat_rows, smat_rows, rp, ci, val, tv)


def _warm_tms_t(jit_fn, constants):
    smat_rows, mat_cols, nz = 8, 17, 19
    mat = torch.zeros(smat_rows, mat_cols, device="npu")
    rp = torch.arange(0, smat_rows + 1, dtype=torch.int32, device="npu")
    ci = torch.zeros(nz, dtype=torch.int32, device="npu")
    val = torch.zeros(nz, device="npu")
    tv = torch.zeros(nz, device="npu")
    jit_fn[(smat_rows,)](mat, smat_rows, mat_cols, mat_cols, rp, ci, val, tv)


def _warm_selrows(jit_fn, constants):
    sel, rows, nz = 5, 8, 19
    orp = torch.arange(0, sel + 1, dtype=torch.int32, device="npu")
    oci = torch.zeros(nz, dtype=torch.int32, device="npu")
    ov = torch.zeros(nz, device="npu")
    ridx = torch.arange(0, sel, dtype=torch.int32, device="npu")
    irp = torch.arange(0, rows + 1, dtype=torch.int32, device="npu")
    ici = torch.zeros(nz, dtype=torch.int32, device="npu")
    iv = torch.zeros(nz, device="npu")
    jit_fn[(sel,)](orp, oci, ov, ridx, sel, irp, ici, iv)


def build_sparse_ops_specs():
    variants = []
    abi_specs = []

    def add(jit_fn, entry, signature, warmup, abi_name, params, grid,
            assignments, guard):
        variants.append(VariantSpec(jit_fn, entry, "rt", {}, signature,
                                    warmup))
        abi_specs.append(AbiSpec(
            abi_name, params, "sparse_ops", grid, assignments,
            _fields_of(signature), variant_index=len(variants) - 1,
            guard=guard))

    add(copy_from_smat_kernel_f32, "copy_from_smat_kernel_f32", SIG_CFS,
        _warm_cfs, "copy_from_smat_f32",
        [("float*", "mat"), ("int", "rows"), ("int", "cols"),
         ("int", "stride"), ("const int*", "row_ptr"),
         ("const int*", "col_idx"), ("const float*", "val"), STREAM],
        GRID_X_ROWS,
        [("arg0", "mat"), ("arg1", "rows"), ("arg2", "cols"),
         ("arg3", "stride"), ("arg4", "const_cast<int*>(row_ptr)"),
         ("arg5", "const_cast<int*>(col_idx)"),
         ("arg6", "const_cast<float*>(val)")],
        "rows <= 0")

    add(copy_from_smat_trans_kernel_f32, "copy_from_smat_trans_kernel_f32",
        SIG_CFS, _warm_cfs_t, "copy_from_smat_trans_f32",
        [("float*", "mat"), ("int", "smat_rows"), ("int", "mat_rows"),
         ("int", "stride"), ("const int*", "row_ptr"),
         ("const int*", "col_idx"), ("const float*", "val"), STREAM],
        GRID_X_SMATROWS,
        [("arg0", "mat"), ("arg1", "smat_rows"), ("arg2", "mat_rows"),
         ("arg3", "stride"), ("arg4", "const_cast<int*>(row_ptr)"),
         ("arg5", "const_cast<int*>(col_idx)"),
         ("arg6", "const_cast<float*>(val)")],
        "smat_rows <= 0")

    add(add_smat_kernel_f32, "add_smat_kernel_f32", SIG_ASMAT, _warm_asmat,
        "add_smat_f32",
        [("float*", "mat"), ("int", "rows"), ("int", "cols"),
         ("int", "stride"), ("float", "alpha"), ("const int*", "row_ptr"),
         ("const int*", "col_idx"), ("const float*", "val"), STREAM],
        GRID_X_ROWS,
        [("arg0", "mat"), ("arg1", "rows"), ("arg2", "cols"),
         ("arg3", "stride"), ("arg4", "alpha"),
         ("arg5", "const_cast<int*>(row_ptr)"),
         ("arg6", "const_cast<int*>(col_idx)"),
         ("arg7", "const_cast<float*>(val)")],
        "rows <= 0")

    add(add_smat_trans_kernel_f32, "add_smat_trans_kernel_f32", SIG_ASMAT,
        _warm_asmat_t, "add_smat_trans_f32",
        [("float*", "mat"), ("int", "smat_rows"), ("int", "mat_rows"),
         ("int", "stride"), ("float", "alpha"), ("const int*", "row_ptr"),
         ("const int*", "col_idx"), ("const float*", "val"), STREAM],
        GRID_X_SMATROWS,
        [("arg0", "mat"), ("arg1", "smat_rows"), ("arg2", "mat_rows"),
         ("arg3", "stride"), ("arg4", "alpha"),
         ("arg5", "const_cast<int*>(row_ptr)"),
         ("arg6", "const_cast<int*>(col_idx)"),
         ("arg7", "const_cast<float*>(val)")],
        "smat_rows <= 0")

    add(trace_mat_smat_kernel_f32, "trace_mat_smat_kernel_f32", SIG_TMS,
        _warm_tms, "trace_mat_smat_f32",
        [("const float*", "mat"), ("int", "smat_rows"), ("int", "mat_rows"),
         ("int", "stride"), ("const int*", "row_ptr"),
         ("const int*", "col_idx"), ("const float*", "val"),
         ("float*", "trace_vec"), STREAM],
        GRID_X_SMATROWS,
        [("arg0", "const_cast<float*>(mat)"), ("arg1", "smat_rows"),
         ("arg2", "mat_rows"), ("arg3", "stride"),
         ("arg4", "const_cast<int*>(row_ptr)"),
         ("arg5", "const_cast<int*>(col_idx)"),
         ("arg6", "const_cast<float*>(val)"), ("arg7", "trace_vec")],
        "smat_rows <= 0")

    add(trace_mat_smat_trans_kernel_f32, "trace_mat_smat_trans_kernel_f32",
        SIG_TMS, _warm_tms_t, "trace_mat_smat_trans_f32",
        [("const float*", "mat"), ("int", "smat_rows"), ("int", "mat_cols"),
         ("int", "stride"), ("const int*", "row_ptr"),
         ("const int*", "col_idx"), ("const float*", "val"),
         ("float*", "trace_vec"), STREAM],
        GRID_X_SMATROWS,
        [("arg0", "const_cast<float*>(mat)"), ("arg1", "smat_rows"),
         ("arg2", "mat_cols"), ("arg3", "stride"),
         ("arg4", "const_cast<int*>(row_ptr)"),
         ("arg5", "const_cast<int*>(col_idx)"),
         ("arg6", "const_cast<float*>(val)"), ("arg7", "trace_vec")],
        "smat_rows <= 0")

    add(select_rows_kernel_f32, "select_rows_kernel_f32", SIG_SELROWS,
        _warm_selrows, "select_rows_f32",
        [("const int*", "out_row_ptr"), ("int*", "out_col_idx"),
         ("float*", "out_val"), ("const int*", "row_indexes"),
         ("int", "num_selected_rows"), ("const int*", "in_row_ptr"),
         ("const int*", "in_col_idx"), ("const float*", "in_val"), STREAM],
        GRID_X_SELROWS,
        [("arg0", "const_cast<int*>(out_row_ptr)"), ("arg1", "out_col_idx"),
         ("arg2", "out_val"), ("arg3", "const_cast<int*>(row_indexes)"),
         ("arg4", "num_selected_rows"),
         ("arg5", "const_cast<int*>(in_row_ptr)"),
         ("arg6", "const_cast<int*>(in_col_idx)"),
         ("arg7", "const_cast<float*>(in_val)")],
        "num_selected_rows <= 0")

    return variants, abi_specs


# ---------------------------------------------------------------------------
# cmvn (cudafeat, 3 ABI functions)
#
# Bridge contract (triton_cmvn_cabi.cc):
#   - compute_cmvn_stats / apply_cmvn: Triton kernels (BLOCK_FRAMES=256 /
#     BLOCK=64, var_norm=mean_norm=True)
#   - apply_cmvn_batched: the bridge does out.copy_(in) then the torch host
#     path apply_cmvn_batched_npu (per-lane full-utterance mean/std with
#     unbiased variance, std clamped to 1e-8; stats/cmvn_window ignored).
#     Replicated below as a host_fn.
# ---------------------------------------------------------------------------

SIG_CMVN_STATS = {0: "*fp32", 1: "*fp32", 2: "i32", 3: "i32", 4: "i32",
                  5: "i32"}
# apply_cmvn_kernel: positions 6 (var_norm), 7 (mean_norm), 17 (BLOCK) are
# constexpr and excluded from the runtime signature.
SIG_CMVN_APPLY = {0: "*fp32", 1: "*fp32", 2: "*fp32", 3: "*fp32", 4: "*fp32",
                  5: "i32", 8: "i32", 9: "i32", 10: "i32", 11: "i32",
                  12: "i32", 13: "i32", 14: "i32", 15: "i32", 16: "i32"}


def _warm_cmvn_stats(jit_fn, constants):
    frames, dim = 64, 40
    data = torch.randn(frames, dim, device="npu")
    stats = torch.zeros(frames, dim * 2, device="npu")
    jit_fn[(dim,)](data, stats, frames, dim, dim, dim * 2, **constants)


def _warm_cmvn_apply(jit_fn, constants):
    rows, cols = 8, 40
    fi = torch.randn(rows, cols, device="npu")
    st = torch.randn(rows, 2 * cols, device="npu")
    fo = torch.empty(rows, cols, device="npu")
    # var_norm/mean_norm sit in the middle of the kernel's positional
    # signature; they must be passed positionally (True, True), so only the
    # trailing BLOCK flows through **constants here.
    assert constants["var_norm"] and constants["mean_norm"]
    jit_fn[(rows,)](fi, st, fi, fi, fo, 100, True, True, rows, cols, 0, 0,
                    cols, 2 * cols, 0, 0, cols, BLOCK=constants["BLOCK"])


_CMVN_BATCHED_BODY = """  if (num_lanes <= 0 || num_frames <= 0 || feat_dim <= 0) return;
  std::fprintf(stderr, "KALDI_TRITON_OP_EVIDENCE module=cmvn "
                       "kernel=triton_apply_cmvn_batched_f32 backend=ascend "
                       "runtime=acl host_impl\\n");
  {
    kaldi_npu_rt::ModuleRuntime& rt = kaldi_npu_rt::module_runtime();
    std::lock_guard<std::recursive_mutex> rt_lock(rt.mutex());
    (void)rt.prepare(kKernelInfos, kNumKernelInfos);
  }
  auto d2h = [](void* dst, const void* src, size_t bytes) {
    if (bytes == 0) return;
    if (rtMemcpy(dst, bytes, src, bytes, RT_MEMCPY_DEVICE_TO_HOST)
        != RT_ERROR_NONE) {
      std::memcpy(dst, src, bytes);
    }
  };
  auto h2d = [](void* dst, const void* src, size_t bytes) {
    if (bytes == 0) return;
    if (rtMemcpy(dst, bytes, src, bytes, RT_MEMCPY_HOST_TO_DEVICE)
        != RT_ERROR_NONE) {
      std::memcpy(dst, src, bytes);
    }
  };
  // gather the logical (lanes, frames, dim) region of in_data
  const size_t region = static_cast<size_t>(num_lanes) * num_frames *
                        feat_dim;
  float* in_h = static_cast<float*>(std::malloc(region * sizeof(float)));
  if (in_h != nullptr) {
    for (int lane = 0; lane < num_lanes; ++lane) {
      for (int fr = 0; fr < num_frames; ++fr) {
        d2h(in_h + (static_cast<size_t>(lane) * num_frames + fr) * feat_dim,
            in_data + static_cast<size_t>(lane) * batch_stride_i +
                static_cast<size_t>(fr) * ldi,
            feat_dim * sizeof(float));
      }
    }
  }
  // per (lane, feat): mean over frames; unbiased sample std, clamped >=1e-8
  float* mean_h = static_cast<float*>(
      std::malloc(static_cast<size_t>(num_lanes) * feat_dim * sizeof(float)));
  float* std_h = static_cast<float*>(
      std::malloc(static_cast<size_t>(num_lanes) * feat_dim * sizeof(float)));
  if (in_h != nullptr && mean_h != nullptr && std_h != nullptr) {
    for (int lane = 0; lane < num_lanes; ++lane) {
      for (int c = 0; c < feat_dim; ++c) {
        const float* col = in_h +
            (static_cast<size_t>(lane) * num_frames) * feat_dim + c;
        double s = 0.0;
        for (int fr = 0; fr < num_frames; ++fr) s += col[fr * feat_dim];
        double mean = s / num_frames;
        double var = 0.0;
        if (num_frames > 1) {
          for (int fr = 0; fr < num_frames; ++fr) {
            double d = col[fr * feat_dim] - mean;
            var += d * d;
          }
          var /= (num_frames - 1);
        } else {
          var = 0.0 / 0.0;  // torch.std of a single frame: NaN
        }
        double sd = __builtin_sqrt(var);
        if (sd < 1e-8) sd = 1e-8;  // clamp(min=1e-8); NaN stays NaN
        mean_h[static_cast<size_t>(lane) * feat_dim + c] =
            static_cast<float>(mean);
        std_h[static_cast<size_t>(lane) * feat_dim + c] =
            static_cast<float>(sd);
      }
    }
    // out = (in - mean) / std, scattered row-wise into out_data
    for (int lane = 0; lane < num_lanes; ++lane) {
      float* stage = static_cast<float*>(
          std::malloc(feat_dim * sizeof(float)));
      if (stage == nullptr) continue;
      for (int fr = 0; fr < num_frames; ++fr) {
        const float* src = in_h +
            (static_cast<size_t>(lane) * num_frames + fr) * feat_dim;
        const float* mu = mean_h + static_cast<size_t>(lane) * feat_dim;
        const float* sd = std_h + static_cast<size_t>(lane) * feat_dim;
        for (int c = 0; c < feat_dim; ++c) {
          double v = (static_cast<double>(src[c]) - mu[c]) / sd[c];
          stage[c] = static_cast<float>(v);
        }
        h2d(out_data + static_cast<size_t>(lane) * batch_stride_o +
                static_cast<size_t>(fr) * ldo,
            stage, feat_dim * sizeof(float));
      }
      std::free(stage);
    }
  }
  std::free(in_h);
  std::free(mean_h);
  std::free(std_h);
"""


def build_cmvn_specs():
    variants = []
    abi_specs = []

    variants.append(VariantSpec(
        compute_cmvn_stats_kernel, "compute_cmvn_stats_kernel", "bfr256",
        {"BLOCK_FRAMES": 256}, SIG_CMVN_STATS, _warm_cmvn_stats))
    abi_specs.append(AbiSpec(
        "compute_cmvn_stats_f32",
        [("const float*", "data"), ("float*", "stats"),
         ("int", "num_frames"), ("int", "feat_dim"), ("int", "ldd"),
         ("int", "lds"), STREAM],
        "cmvn",
        "const int gridX = feat_dim;\n  const int gridY = 1;\n"
        "  const int gridZ = 1;",
        [("arg0", "const_cast<float*>(data)"), ("arg1", "stats"),
         ("arg2", "num_frames"), ("arg3", "feat_dim"), ("arg4", "ldd"),
         ("arg5", "lds")],
        _fields_of(SIG_CMVN_STATS), variant_index=0,
        guard="num_frames <= 0 || feat_dim <= 0"))

    variants.append(VariantSpec(
        apply_cmvn_kernel, "apply_cmvn_kernel", "b64_vt_mt",
        {"var_norm": True, "mean_norm": True, "BLOCK": 64}, SIG_CMVN_APPLY,
        _warm_cmvn_apply))
    abi_specs.append(AbiSpec(
        "apply_cmvn_f32",
        [("const float*", "feat_in"), ("const float*", "stats"),
         ("const float*", "global_stats"), ("const float*", "speaker_stats"),
         ("float*", "feat_out"), ("int", "cmvn_window"),
         ("int", "num_rows"), ("int", "num_cols"),
         ("int", "global_frames"), ("int", "speaker_frames"),
         ("int", "ldi"), ("int", "lds"), ("int", "ldg"), ("int", "ldss"),
         ("int", "ldo"), STREAM],
        "cmvn",
        "const int gridX = num_rows;\n  const int gridY = 1;\n"
        "  const int gridZ = 1;",
        [("arg0", "const_cast<float*>(feat_in)"),
         ("arg1", "const_cast<float*>(stats)"),
         ("arg2", "const_cast<float*>(global_stats)"),
         ("arg3", "const_cast<float*>(speaker_stats)"),
         ("arg4", "feat_out"), ("arg5", "cmvn_window"),
         ("arg8", "num_rows"), ("arg9", "num_cols"),
         ("arg10", "global_frames"), ("arg11", "speaker_frames"),
         ("arg12", "ldi"), ("arg13", "lds"), ("arg14", "ldg"),
         ("arg15", "ldss"), ("arg16", "ldo")],
        _fields_of(SIG_CMVN_APPLY), variant_index=1,
        guard="num_rows <= 0 || num_cols <= 0"))

    abi_specs.append(AbiSpec(
        "apply_cmvn_batched_f32",
        [("const float*", "in_data"), ("const float*", "stats"),
         ("float*", "out_data"), ("int", "cmvn_window"),
         ("int", "num_lanes"), ("int", "num_frames"), ("int", "feat_dim"),
         ("int", "ldi"), ("int", "lds"), ("int", "ldo"),
         ("int", "batch_stride_i"), ("int", "batch_stride_s"),
         ("int", "batch_stride_o"), STREAM],
        "cmvn", "", [], [],
        host_fn=lambda spec, variants, sni, hf: _CMVN_BATCHED_BODY))
    return variants, abi_specs


# ---------------------------------------------------------------------------
# vec_seq_ops (cudamatrix, 14 ABI functions)
#
# Bridge contract (triton_vec_seq_ops_cabi.cc -> kernels.cudamatrix.vec_seq_ops):
#   all 14 functions launch a single Triton kernel; BLOCK=256 for the 1-D
#   kernels, BLOCK_M/BLOCK_N=16 for the 2-D tiles (add_to_rows: BLOCK_M=1).
#   apply_mask's mask is int8.
# ---------------------------------------------------------------------------

SIG_VS_ONE = {0: "*fp32", 1: "i32"}
SIG_VS_SEQ = {0: "*fp32", 1: "i32", 2: "fp32"}
SIG_VS_CEILFLOOR = {0: "*fp32", 1: "fp32", 2: "*fp32", 3: "i32"}
SIG_VS_SPLICE = {0: "*fp32", 1: "*fp32", 2: "*i32", 3: "i32", 4: "i32",
                 5: "i32", 6: "i32", 7: "i32", 8: "i32"}
SIG_VS_ROWRANGES = {0: "*fp32", 1: "i32", 2: "i32", 3: "i32", 4: "*fp32",
                    5: "i32", 6: "i32", 7: "i32", 8: "*i32"}
SIG_VS_ADDTOROWS = {0: "fp32", 1: "*fp32", 2: "*fp32", 3: "*i32", 4: "i32",
                    5: "i32", 6: "i32", 7: "i32"}
SIG_VS_COPYTOROWS = {0: "*fp32", 1: "*fp32", 2: "i32", 3: "i32", 4: "i32",
                     5: "i32"}
SIG_VS_MASK = {0: "*fp32", 1: "*i8", 2: "i32", 3: "i32", 4: "i32", 5: "i32"}
SIG_VS_EQMASK = {0: "*fp32", 1: "*fp32", 2: "*fp32", 3: "i32", 4: "i32",
                 5: "i32", 6: "i32", 7: "i32"}
SIG_VS_MULROWS = {0: "*fp32", 1: "*fp32", 2: "*i32", 3: "i32", 4: "i32",
                  5: "i32", 6: "i32"}
SIG_VS_MATMATDIV = {0: "*fp32", 1: "*fp32", 2: "*fp32", 3: "*fp32", 4: "i32",
                    5: "i32", 6: "i32", 7: "i32", 8: "i32", 9: "i32"}

GRID_N256 = ("const int gridX = (n + 255) / 256;\n"
             "  const int gridY = 1;\n  const int gridZ = 1;")
GRID_DIM256 = ("const int gridX = (dim + 255) / 256;\n"
               "  const int gridY = 1;\n  const int gridZ = 1;")
GRID_OUT_16x16 = ("const int gridX = (out_rows + 15) / 16;\n"
                  "  const int gridY = (out_cols + 15) / 16;\n"
                  "  const int gridZ = 1;")
GRID_RC_16x16 = ("const int gridX = (rows + 15) / 16;\n"
                 "  const int gridY = (cols + 15) / 16;\n"
                 "  const int gridZ = 1;")
GRID_SRC_16x16 = ("const int gridX = (src_rows + 15) / 16;\n"
                  "  const int gridY = (src_cols + 15) / 16;\n"
                  "  const int gridZ = 1;")
GRID_MAT_16x16 = ("const int gridX = (mat_rows + 15) / 16;\n"
                  "  const int gridY = (mat_cols + 15) / 16;\n"
                  "  const int gridZ = 1;")
GRID_ADDR_1x16 = ("const int gridX = (src_rows + 0) / 1;\n"
                  "  const int gridY = (src_cols + 15) / 16;\n"
                  "  const int gridZ = 1;")
GRID_DST_16x16B = ("const int gridX = (dst_rows + 15) / 16;\n"
                   "  const int gridY = (dst_cols + 15) / 16;\n"
                   "  const int gridZ = 1;")


def _warm_vs_one(jit_fn, constants):
    n = 1000
    data = torch.zeros(n, device="npu")
    jit_fn[((n + 255) // 256,)](data, n, **constants)


def _warm_vs_seq(jit_fn, constants):
    n = 1000
    data = torch.zeros(n, device="npu")
    jit_fn[((n + 255) // 256,)](data, n, 2.5, **constants)


def _warm_vs_ceil(jit_fn, constants):
    dim = 300
    v = torch.randn(dim, device="npu")
    count = torch.zeros(dim, device="npu")
    jit_fn[((dim + 255) // 256,)](v, 2.5, count, dim, **constants)


def _warm_vs_floor(jit_fn, constants):
    dim = 300
    v = torch.randn(dim, device="npu")
    count = torch.zeros(dim, device="npu")
    jit_fn[((dim + 255) // 256,)](v, -1.5, count, dim, **constants)


def _warm_vs_splice(jit_fn, constants):
    out_rows, out_cols = 5, 20
    in_rows, in_cols = 8, 4
    y = torch.zeros(out_rows, out_cols, device="npu")
    x = torch.randn(in_rows, in_cols, device="npu")
    off = torch.tensor([2, 0, -1, 1, 3], dtype=torch.int32, device="npu")
    bm, bn = constants["BLOCK_M"], constants["BLOCK_N"]
    jit_fn[((out_rows + bm - 1) // bm, (out_cols + bn - 1) // bn)](
        y, x, off, out_rows, out_cols, out_cols, in_rows, in_cols, in_cols,
        **constants)


def _warm_vs_randomize(jit_fn, constants):
    out_rows, out_cols = 6, 4
    in_rows, in_cols = 6, 4
    y = torch.zeros(out_rows, out_cols, device="npu")
    x = torch.randn(in_rows, in_cols, device="npu")
    copy_from = torch.tensor([2, 0, 5, 1, 3, 4], dtype=torch.int32,
                             device="npu")
    bm, bn = constants["BLOCK_M"], constants["BLOCK_N"]
    jit_fn[((out_rows + bm - 1) // bm, (out_cols + bn - 1) // bn)](
        y, x, copy_from, out_rows, out_cols, out_cols, in_rows, in_cols,
        in_cols, **constants)


def _warm_vs_rowranges(jit_fn, constants):
    rows, cols = 4, 6
    src_rows, src_cols = 5, 6
    data = torch.randn(rows, cols, device="npu")
    src = torch.randn(src_rows, src_cols, device="npu")
    indices = torch.tensor([0, 2, 1, 3, 2, 4, 0, 1], dtype=torch.int32,
                           device="npu")
    bm, bn = constants["BLOCK_M"], constants["BLOCK_N"]
    jit_fn[((rows + bm - 1) // bm, (cols + bn - 1) // bn)](
        data, rows, cols, cols, src, src_rows, src_cols, src_cols, indices,
        **constants)


def _warm_vs_addtorows(jit_fn, constants):
    src_rows, src_cols = 5, 6
    dst = torch.zeros(src_rows, src_cols, device="npu")
    src = torch.randn(src_rows, src_cols, device="npu")
    reorder = torch.tensor([2, 0, 4, 1, 3], dtype=torch.int32, device="npu")
    bm, bn = constants["BLOCK_M"], constants["BLOCK_N"]
    jit_fn[((src_rows + bm - 1) // bm, (src_cols + bn - 1) // bn)](
        0.5, dst, src, reorder, src_rows, src_cols, src_cols, src_cols,
        **constants)


def _warm_vs_copytorows(jit_fn, constants):
    src_rows, src_cols = 5, 6
    dst = torch.zeros(src_rows, src_cols, device="npu")
    src = torch.randn(src_rows, src_cols, device="npu")
    bm, bn = constants["BLOCK_M"], constants["BLOCK_N"]
    jit_fn[((src_rows + bm - 1) // bm, (src_cols + bn - 1) // bn)](
        dst, src, src_rows, src_cols, src_cols, src_cols, **constants)


def _warm_vs_colranges(jit_fn, constants):
    rows, cols = 4, 6
    src_rows, src_cols = 4, 6
    data = torch.zeros(rows, cols, device="npu")
    src = torch.randn(src_rows, src_cols, device="npu")
    indices = torch.tensor([0, 2, 1, 3, 2, 4, 0, 1, 3, 5, 2, 4],
                           dtype=torch.int32, device="npu")
    bm, bn = constants["BLOCK_M"], constants["BLOCK_N"]
    jit_fn[((rows + bm - 1) // bm, (cols + bn - 1) // bn)](
        data, rows, cols, cols, src, src_rows, src_cols, src_cols, indices,
        **constants)


def _warm_vs_mask(jit_fn, constants):
    mat_rows, mat_cols = 5, 6
    mat = torch.randn(mat_rows, mat_cols, device="npu")
    mask = (torch.rand(mat_rows, mat_cols, device="npu") > 0.5).to(
        torch.int8)
    bm, bn = constants["BLOCK_M"], constants["BLOCK_N"]
    jit_fn[((mat_rows + bm - 1) // bm, (mat_cols + bn - 1) // bn)](
        mat, mask, mat_rows, mat_cols, mat_cols, mat_cols, **constants)


def _warm_vs_eqmask(jit_fn, constants):
    rows, cols = 5, 6
    m1 = torch.randn(rows, cols, device="npu")
    m2 = m1.clone()
    m2[0, 0] += 3.0
    mask = torch.zeros(rows, cols, device="npu")
    bm, bn = constants["BLOCK_M"], constants["BLOCK_N"]
    jit_fn[((rows + bm - 1) // bm, (cols + bn - 1) // bn)](
        m1, m2, mask, rows, cols, cols, cols, cols, **constants)


def _warm_vs_mulrows(jit_fn, constants):
    dst_rows, dst_cols = 5, 6
    src_rows = 6
    dst = torch.randn(dst_rows, dst_cols, device="npu")
    src = torch.randn(src_rows, dst_cols, device="npu")
    # include the -1 skip sentinel to exercise the masked gather path
    reorder = torch.tensor([2, -1, 4, 0, 3], dtype=torch.int32, device="npu")
    bm, bn = constants["BLOCK_M"], constants["BLOCK_N"]
    jit_fn[((dst_rows + bm - 1) // bm, (dst_cols + bn - 1) // bn)](
        dst, src, reorder, dst_rows, dst_cols, dst_cols, dst_cols,
        **constants)


def _warm_vs_matmatdiv(jit_fn, constants):
    rows, cols = 5, 6
    a = torch.randn(rows, cols, device="npu")
    b = torch.randn(rows, cols, device="npu")
    c = torch.randn(rows, cols, device="npu")
    c[1, 2] = 0.0
    c[3, 5] = 0.0
    dst = torch.zeros(rows, cols, device="npu")
    bm, bn = constants["BLOCK_M"], constants["BLOCK_N"]
    jit_fn[((rows + bm - 1) // bm, (cols + bn - 1) // bn)](
        a, b, c, dst, rows, cols, cols, cols, cols, cols, **constants)


def build_vec_seq_ops_specs():
    variants = []
    abi_specs = []

    def add(jit_fn, entry, constants, signature, warmup, abi_name, params,
            grid, assignments, guard):
        variants.append(VariantSpec(jit_fn, entry, "rt", constants, signature,
                                    warmup))
        abi_specs.append(AbiSpec(
            abi_name, params, "vec_seq_ops", grid, assignments,
            _fields_of(signature), variant_index=len(variants) - 1,
            guard=guard))

    C256 = {"BLOCK": 256}
    C1616 = {"BLOCK_M": 16, "BLOCK_N": 16}
    C116 = {"BLOCK_M": 1, "BLOCK_N": 16}

    # 1. vec_set_one
    add(vec_set_one_kernel_f32, "vec_set_one_kernel_f32", C256, SIG_VS_ONE,
        _warm_vs_one, "vec_set_one_f32",
        [("float*", "data"), ("int", "n"), STREAM],
        GRID_N256,
        [("arg0", "data"), ("arg1", "n")],
        "n <= 0")

    # 2. sequence
    add(sequence_kernel_f32, "sequence_kernel_f32", C256, SIG_VS_SEQ,
        _warm_vs_seq, "sequence_f32",
        [("float*", "data"), ("int", "n"), ("float", "base"), STREAM],
        GRID_N256,
        [("arg0", "data"), ("arg1", "n"), ("arg2", "base")],
        "n <= 0")

    # 3. splice
    add(splice_kernel_f32, "splice_kernel_f32", C1616, SIG_VS_SPLICE,
        _warm_vs_splice, "splice_f32",
        [("float*", "y"), ("const float*", "x"), ("const int*", "off"),
         ("int", "out_rows"), ("int", "out_cols"), ("int", "out_stride"),
         ("int", "in_rows"), ("int", "in_cols"), ("int", "in_stride"),
         STREAM],
        GRID_OUT_16x16,
        [("arg0", "y"), ("arg1", "const_cast<float*>(x)"),
         ("arg2", "const_cast<int*>(off)"), ("arg3", "out_rows"),
         ("arg4", "out_cols"), ("arg5", "out_stride"), ("arg6", "in_rows"),
         ("arg7", "in_cols"), ("arg8", "in_stride")],
        "out_rows <= 0 || out_cols <= 0")

    # 4. randomize
    add(randomize_kernel_f32, "randomize_kernel_f32", C1616, SIG_VS_SPLICE,
        _warm_vs_randomize, "randomize_f32",
        [("float*", "y"), ("const float*", "x"),
         ("const int*", "copy_from"),
         ("int", "out_rows"), ("int", "out_cols"), ("int", "out_stride"),
         ("int", "in_rows"), ("int", "in_cols"), ("int", "in_stride"),
         STREAM],
        GRID_OUT_16x16,
        [("arg0", "y"), ("arg1", "const_cast<float*>(x)"),
         ("arg2", "const_cast<int*>(copy_from)"), ("arg3", "out_rows"),
         ("arg4", "out_cols"), ("arg5", "out_stride"), ("arg6", "in_rows"),
         ("arg7", "in_cols"), ("arg8", "in_stride")],
        "out_rows <= 0 || out_cols <= 0")

    # 5. vec_apply_ceiling
    add(vec_apply_ceiling_kernel_f32, "vec_apply_ceiling_kernel_f32", C256,
        SIG_VS_CEILFLOOR, _warm_vs_ceil, "vec_apply_ceiling_f32",
        [("float*", "v"), ("float", "ceiling_val"), ("float*", "count"),
         ("int", "dim"), STREAM],
        GRID_DIM256,
        [("arg0", "v"), ("arg1", "ceiling_val"), ("arg2", "count"),
         ("arg3", "dim")],
        "dim <= 0")

    # 6. vec_apply_floor
    add(vec_apply_floor_kernel_f32, "vec_apply_floor_kernel_f32", C256,
        SIG_VS_CEILFLOOR, _warm_vs_floor, "vec_apply_floor_f32",
        [("float*", "v"), ("float", "floor_val"), ("float*", "count"),
         ("int", "dim"), STREAM],
        GRID_DIM256,
        [("arg0", "v"), ("arg1", "floor_val"), ("arg2", "count"),
         ("arg3", "dim")],
        "dim <= 0")

    # 7. add_row_ranges
    add(add_row_ranges_kernel_f32, "add_row_ranges_kernel_f32", C1616,
        SIG_VS_ROWRANGES, _warm_vs_rowranges, "add_row_ranges_f32",
        [("float*", "data"), ("int", "rows"), ("int", "cols"),
         ("int", "stride"), ("const float*", "src"), ("int", "src_rows"),
         ("int", "src_cols"), ("int", "src_stride"),
         ("const int*", "indices"), STREAM],
        GRID_RC_16x16,
        [("arg0", "data"), ("arg1", "rows"), ("arg2", "cols"),
         ("arg3", "stride"), ("arg4", "const_cast<float*>(src)"),
         ("arg5", "src_rows"), ("arg6", "src_cols"), ("arg7", "src_stride"),
         ("arg8", "const_cast<int*>(indices)")],
        "rows <= 0 || cols <= 0")

    # 8. add_to_rows (BLOCK_M=1 for scatter safety)
    add(add_to_rows_kernel_f32, "add_to_rows_kernel_f32", C116,
        SIG_VS_ADDTOROWS, _warm_vs_addtorows, "add_to_rows_f32",
        [("float", "alpha"), ("float*", "dst"), ("const float*", "src"),
         ("const int*", "reorder"), ("int", "src_rows"), ("int", "src_cols"),
         ("int", "src_stride"), ("int", "dst_stride"), STREAM],
        GRID_ADDR_1x16,
        [("arg0", "alpha"), ("arg1", "dst"),
         ("arg2", "const_cast<float*>(src)"),
         ("arg3", "const_cast<int*>(reorder)"), ("arg4", "src_rows"),
         ("arg5", "src_cols"), ("arg6", "src_stride"), ("arg7", "dst_stride")],
        "src_rows <= 0 || src_cols <= 0")

    # 9. copy_to_rows (simplified contiguous-matrix interface)
    add(copy_to_rows_kernel_f32, "copy_to_rows_kernel_f32", C1616,
        SIG_VS_COPYTOROWS, _warm_vs_copytorows, "copy_to_rows_f32",
        [("float*", "dst"), ("const float*", "src"), ("int", "src_rows"),
         ("int", "src_cols"), ("int", "src_stride"), ("int", "dst_stride"),
         STREAM],
        GRID_SRC_16x16,
        [("arg0", "dst"), ("arg1", "const_cast<float*>(src)"),
         ("arg2", "src_rows"), ("arg3", "src_cols"), ("arg4", "src_stride"),
         ("arg5", "dst_stride")],
        "src_rows <= 0 || src_cols <= 0")

    # 10. sum_column_ranges
    add(sum_column_ranges_kernel_f32, "sum_column_ranges_kernel_f32", C1616,
        SIG_VS_ROWRANGES, _warm_vs_colranges, "sum_column_ranges_f32",
        [("float*", "data"), ("int", "rows"), ("int", "cols"),
         ("int", "stride"), ("const float*", "src"), ("int", "src_rows"),
         ("int", "src_cols"), ("int", "src_stride"),
         ("const int*", "indices"), STREAM],
        GRID_RC_16x16,
        [("arg0", "data"), ("arg1", "rows"), ("arg2", "cols"),
         ("arg3", "stride"), ("arg4", "const_cast<float*>(src)"),
         ("arg5", "src_rows"), ("arg6", "src_cols"), ("arg7", "src_stride"),
         ("arg8", "const_cast<int*>(indices)")],
        "rows <= 0 || cols <= 0")

    # 11. apply_mask (mask is int8)
    add(apply_mask_kernel_f32, "apply_mask_kernel_f32", C1616, SIG_VS_MASK,
        _warm_vs_mask, "apply_mask_f32",
        [("float*", "mat"), ("const int8_t*", "mask"), ("int", "mat_rows"),
         ("int", "mat_cols"), ("int", "mat_stride"), ("int", "mask_stride"),
         STREAM],
        GRID_MAT_16x16,
        [("arg0", "mat"), ("arg1", "const_cast<int8_t*>(mask)"),
         ("arg2", "mat_rows"), ("arg3", "mat_cols"), ("arg4", "mat_stride"),
         ("arg5", "mask_stride")],
        "mat_rows <= 0 || mat_cols <= 0")

    # 12. equal_element_mask
    add(equal_element_mask_kernel_f32, "equal_element_mask_kernel_f32", C1616,
        SIG_VS_EQMASK, _warm_vs_eqmask, "equal_element_mask_f32",
        [("const float*", "mat1"), ("const float*", "mat2"),
         ("float*", "mask"), ("int", "rows"), ("int", "cols"),
         ("int", "mat1_stride"), ("int", "mat2_stride"),
         ("int", "mask_stride"), STREAM],
        GRID_RC_16x16,
        [("arg0", "const_cast<float*>(mat1)"),
         ("arg1", "const_cast<float*>(mat2)"), ("arg2", "mask"),
         ("arg3", "rows"), ("arg4", "cols"), ("arg5", "mat1_stride"),
         ("arg6", "mat2_stride"), ("arg7", "mask_stride")],
        "rows <= 0 || cols <= 0")

    # 13. mul_rows
    add(mul_rows_kernel_f32, "mul_rows_kernel_f32", C1616, SIG_VS_MULROWS,
        _warm_vs_mulrows, "mul_rows_f32",
        [("float*", "dst"), ("const float*", "src"),
         ("const int*", "reorder"), ("int", "dst_rows"), ("int", "dst_cols"),
         ("int", "dst_stride"), ("int", "src_stride"), STREAM],
        GRID_DST_16x16B,
        [("arg0", "dst"), ("arg1", "const_cast<float*>(src)"),
         ("arg2", "const_cast<int*>(reorder)"), ("arg3", "dst_rows"),
         ("arg4", "dst_cols"), ("arg5", "dst_stride"), ("arg6", "src_stride")],
        "dst_rows <= 0 || dst_cols <= 0")

    # 14. set_mat_mat_div_mat
    add(set_mat_mat_div_mat_kernel_f32, "set_mat_mat_div_mat_kernel_f32",
        C1616, SIG_VS_MATMATDIV, _warm_vs_matmatdiv,
        "set_mat_mat_div_mat_f32",
        [("const float*", "A"), ("const float*", "B"), ("const float*", "C"),
         ("float*", "dst"), ("int", "rows"), ("int", "cols"),
         ("int", "dst_stride"), ("int", "a_stride"), ("int", "b_stride"),
         ("int", "c_stride"), STREAM],
        GRID_RC_16x16,
        [("arg0", "const_cast<float*>(A)"),
         ("arg1", "const_cast<float*>(B)"),
         ("arg2", "const_cast<float*>(C)"), ("arg3", "dst"),
         ("arg4", "rows"), ("arg5", "cols"), ("arg6", "dst_stride"),
         ("arg7", "a_stride"), ("arg8", "b_stride"), ("arg9", "c_stride")],
        "rows <= 0 || cols <= 0")

    return variants, abi_specs


# ---------------------------------------------------------------------------
# spectral (cudafeat, 6 ABI functions)
#
# Bridge contract (triton_spectral_cabi.cc -> kernels.cudafeat.spectral):
#   - apply_lifter_and_floor_energy / mel_banks_compute / dot_log launch the
#     JIT kernels directly (use_energy=True BLOCK=256, use_log=True
#     BLOCK_F=64, BLOCK=256).
#   - power_spectrum / process_window / extract_window route through the
#     torch host wrappers (power_spectrum_npu / process_window_npu /
#     extract_window_npu); replicated below as host_fn (d2h + CPU loop +
#     h2d).  process_window's tmp_windows/log_energy/dither/energy_floor/ldt
#     and extract_window's frame_length_padded/window_size/sample_offset/
#     wlda are ignored by the bridge, so the host_fn ignores them too
#     (bridge-parity rule).
# ---------------------------------------------------------------------------

SIG_SP_LIFTER = {0: "*fp32", 1: "*fp32", 2: "*fp32", 3: "i32", 4: "i32",
                 5: "fp32", 7: "fp32", 8: "i32"}  # 6 (use_energy), 9 (BLOCK)
SIG_SP_MEL = {0: "*fp32", 1: "*fp32", 2: "*i32", 3: "*i32", 4: "*fp32",
              5: "*i32", 6: "i32", 7: "i32", 8: "fp32", 9: "i32", 10: "i32"}
SIG_SP_DOTLOG = {0: "*fp32", 1: "*fp32", 2: "i32", 3: "i32", 4: "i32"}

GRID_FRAMES = ("const int gridX = num_frames;\n  const int gridY = 1;\n"
               "  const int gridZ = 1;")
GRID_BINS_FRAMES = ("const int gridX = num_bins;\n"
                    "  const int gridY = num_frames;\n"
                    "  const int gridZ = 1;")


def _warm_sp_lifter(jit_fn, constants):
    frames, cols, ldf = 7, 6, 8
    feats = torch.randn(frames, ldf, device="npu")
    lift = torch.randn(cols, device="npu")
    loge = torch.randn(frames, device="npu")
    # use_energy (position 6) sits mid-signature: pass positionally, only
    # the trailing BLOCK flows through kwargs.
    assert constants["use_energy"]
    jit_fn[(frames,)](feats, lift, loge, frames, cols, 0.97, True, 1e-10,
                      ldf, BLOCK=constants["BLOCK"])


def _warm_sp_mel(jit_fn, constants):
    frames, bins, ldf, ldm = 5, 6, 9, 7
    feats = torch.randn(frames, ldf, device="npu")
    mels = torch.zeros(frames, ldm, device="npu")
    offsets = torch.zeros(bins, dtype=torch.int32, device="npu")
    sizes = torch.full((bins,), 3, dtype=torch.int32, device="npu")
    vec_offsets = torch.arange(0, bins * 3, 3, dtype=torch.int32,
                               device="npu")
    vecs_flat = torch.randn(bins * 3, device="npu")
    jit_fn[(bins, frames)](feats, mels, offsets, sizes, vecs_flat,
                           vec_offsets, frames, bins, 1e-10, ldf, ldm,
                           **constants)


def _warm_sp_dotlog(jit_fn, constants):
    frames, fl, lds = 7, 300, 300
    sig = torch.randn(frames, fl, device="npu")
    le = torch.zeros(frames, device="npu")
    jit_fn[(frames,)](sig, le, frames, fl, lds, **constants)


_SP_D2H_H2D = """  auto d2h = [](void* dst, const void* src, size_t bytes) {
    if (bytes == 0) return;
    if (rtMemcpy(dst, bytes, src, bytes, RT_MEMCPY_DEVICE_TO_HOST)
        != RT_ERROR_NONE) {
      std::memcpy(dst, src, bytes);
    }
  };
  auto h2d = [](void* dst, const void* src, size_t bytes) {
    if (bytes == 0) return;
    if (rtMemcpy(dst, bytes, src, bytes, RT_MEMCPY_HOST_TO_DEVICE)
        != RT_ERROR_NONE) {
      std::memcpy(dst, src, bytes);
    }
  };
"""

# power_spectrum: bridge power_spectrum_npu -> power_spectrum_generic with
# use_power=True, layout inferred from (row_length, ldi).
_SP_POWER_BODY = """  if (num_rows <= 0 || row_length <= 0) return;
  std::fprintf(stderr, "KALDI_TRITON_OP_EVIDENCE module=spectral "
                       "kernel=triton_power_spectrum_f32 backend=ascend "
                       "runtime=acl host_impl\\n");
  {
    kaldi_npu_rt::ModuleRuntime& rt = kaldi_npu_rt::module_runtime();
    std::lock_guard<std::recursive_mutex> rt_lock(rt.mutex());
    (void)rt.prepare(kKernelInfos, kNumKernelInfos);
  }
""" + _SP_D2H_H2D + """  const int n_out = row_length / 2 + 1;
  const long long split_width =
      n_out + (n_out > 2 ? (n_out - 2) : 0);
  const bool interleaved = (ldi >= row_length + 1);
  if (!interleaved && ldi < split_width) return;  // unsupported layout
  const size_t in_span =
      static_cast<size_t>(num_rows) * static_cast<size_t>(ldi);
  float* in_h = static_cast<float*>(std::malloc(in_span * sizeof(float)));
  float* out_row = static_cast<float*>(
      std::malloc(static_cast<size_t>(n_out) * sizeof(float)));
  if (in_h == nullptr || out_row == nullptr) {
    std::free(in_h); std::free(out_row); return;
  }
  d2h(in_h, A_in, in_span * sizeof(float));
  for (int r = 0; r < num_rows; ++r) {
    const float* base = in_h + static_cast<size_t>(r) * ldi;
    float* obase = A_out + static_cast<size_t>(r) * ldo;
    out_row[0] = base[0] * base[0];
    for (int k = 1; k + 1 < n_out; ++k) {
      float re, im;
      if (interleaved) {
        re = base[2 * k];
        im = base[2 * k + 1];
      } else {
        // torch power_spectrum_generic split: imag[:,1:-1] =
        // fft_view[:, n_out : n_out + (n_out - 2)]  ->  im(k) at n_out+k-1
        re = base[k];
        im = base[n_out + k - 1];
      }
      out_row[k] = re * re + im * im;
    }
    if (n_out > 1) {
      const float ny = interleaved ? base[row_length] : base[n_out - 1];
      out_row[n_out - 1] = ny * ny;
    }
    h2d(obase, out_row, static_cast<size_t>(n_out) * sizeof(float));
  }
  std::free(in_h);
  std::free(out_row);
"""

# process_window: bridge process_window_npu (preemph + hamming product on the
# windows rows; dither/dc/log_energy handled by the kaldi host upstream).
_SP_PROCESS_BODY = """  if (num_frames <= 0 || frame_length <= 0) return;
  std::fprintf(stderr, "KALDI_TRITON_OP_EVIDENCE module=spectral "
                       "kernel=triton_process_window_f32 backend=ascend "
                       "runtime=acl host_impl\\n");
  {
    kaldi_npu_rt::ModuleRuntime& rt = kaldi_npu_rt::module_runtime();
    std::lock_guard<std::recursive_mutex> rt_lock(rt.mutex());
    (void)rt.prepare(kKernelInfos, kNumKernelInfos);
  }
""" + _SP_D2H_H2D + """  // tmp_windows / log_energy / dither / energy_floor / ldt: ignored,
  // matching the bridge (process_window_npu signature).
  const size_t region =
      static_cast<size_t>(num_frames) * frame_length;
  float* in_h = static_cast<float*>(std::malloc(region * sizeof(float)));
  float* win_h = static_cast<float*>(
      std::malloc(static_cast<size_t>(frame_length) * sizeof(float)));
  if (in_h == nullptr || win_h == nullptr) {
    std::free(in_h); std::free(win_h); return;
  }
  for (int r = 0; r < num_frames; ++r)
    d2h(in_h + static_cast<size_t>(r) * frame_length,
        windows + static_cast<size_t>(r) * ldw,
        static_cast<size_t>(frame_length) * sizeof(float));
  d2h(win_h, windowing,
      static_cast<size_t>(frame_length) * sizeof(float));
  for (int r = 0; r < num_frames; ++r) {
    float* row = in_h + static_cast<size_t>(r) * frame_length;
    const bool do_preemph = (preemph_coeff != 0.0f);
    float prev = row[0];
    for (int i = 0; i < frame_length; ++i) {
      float v = row[i];
      if (do_preemph) {
        // torch: frame[:,1:] = orig[:,1:] - c*orig[:,:-1]; frame[:,0]=orig
        row[i] = (i == 0) ? v : v - preemph_coeff * prev;
        prev = v;
      }
      row[i] *= win_h[i];
    }
    h2d(windows + static_cast<size_t>(r) * ldw, row,
        static_cast<size_t>(frame_length) * sizeof(float));
  }
  std::free(in_h);
  std::free(win_h);
"""

# extract_window: bridge extract_window_npu — windows treated as
# (num_frames, frame_length) with row stride frame_length (wlda ignored),
# fully zeroed, then each row filled from wave[i*frame_shift : +frame_length].
_SP_EXTRACT_BODY = """  if (num_frames <= 0 || frame_length <= 0 || wave_dim <= 0) return;
  std::fprintf(stderr, "KALDI_TRITON_OP_EVIDENCE module=spectral "
                       "kernel=triton_extract_window_f32 backend=ascend "
                       "runtime=acl host_impl\\n");
  {
    kaldi_npu_rt::ModuleRuntime& rt = kaldi_npu_rt::module_runtime();
    std::lock_guard<std::recursive_mutex> rt_lock(rt.mutex());
    (void)rt.prepare(kKernelInfos, kNumKernelInfos);
  }
""" + _SP_D2H_H2D + """  // frame_length_padded / window_size / sample_offset / wlda: ignored,
  // matching the bridge (extract_window_npu signature, stride=frame_length).
  const size_t region =
      static_cast<size_t>(num_frames) * frame_length;
  float* out_h = static_cast<float*>(std::calloc(region, sizeof(float)));
  float* wave_h = static_cast<float*>(
      std::malloc(static_cast<size_t>(wave_dim) * sizeof(float)));
  if (out_h == nullptr || wave_h == nullptr) {
    std::free(out_h); std::free(wave_h); return;
  }
  d2h(wave_h, wave, static_cast<size_t>(wave_dim) * sizeof(float));
  for (int i = 0; i < num_frames; ++i) {
    const long long start =
        static_cast<long long>(i) * frame_shift;
    long long end = start + frame_length;
    if (end > wave_dim) end = wave_dim;
    if (end > start) {
      std::memcpy(out_h + static_cast<size_t>(i) * frame_length,
                  wave_h + start,
                  static_cast<size_t>(end - start) * sizeof(float));
    }
  }
  h2d(windows, out_h, region * sizeof(float));
  std::free(out_h);
  std::free(wave_h);
"""


def build_spectral_specs():
    variants = []
    abi_specs = []

    # 1. apply_lifter_and_floor_energy (kernel, use_energy=True BLOCK=256)
    variants.append(VariantSpec(
        apply_lifter_and_floor_energy_kernel,
        "apply_lifter_and_floor_energy_kernel", "ue256",
        {"use_energy": True, "BLOCK": 256}, SIG_SP_LIFTER, _warm_sp_lifter))
    abi_specs.append(AbiSpec(
        "apply_lifter_and_floor_energy_f32",
        [("float*", "features"), ("const float*", "lifter_coeffs"),
         ("const float*", "log_energy"), ("int", "num_frames"),
         ("int", "num_cols"), ("float", "cepstral_lifter"),
         ("float", "energy_floor"), ("int", "ldf"), STREAM],
        "spectral", GRID_FRAMES,
        [("arg0", "features"),
         ("arg1", "const_cast<float*>(lifter_coeffs)"),
         ("arg2", "const_cast<float*>(log_energy)"),
         ("arg3", "num_frames"), ("arg4", "num_cols"),
         ("arg5", "cepstral_lifter"), ("arg7", "energy_floor"),
         ("arg8", "ldf")],
        _fields_of(SIG_SP_LIFTER), variant_index=0,
        guard="num_frames <= 0 || num_cols <= 0"))

    # 2. power_spectrum (host_fn)
    abi_specs.append(AbiSpec(
        "power_spectrum_f32",
        [("float*", "A_in"), ("float*", "A_out"), ("int", "num_rows"),
         ("int", "row_length"), ("int", "ldi"), ("int", "ldo"), STREAM],
        "spectral", "", [], [],
        host_fn=lambda spec, variants, sni, hf: _SP_POWER_BODY))

    # 3. mel_banks_compute (kernel, use_log=True BLOCK_F=64)
    variants.append(VariantSpec(
        mel_banks_compute_kernel, "mel_banks_compute_kernel", "ul64",
        {"use_log": True, "BLOCK_F": 64}, SIG_SP_MEL, _warm_sp_mel))
    abi_specs.append(AbiSpec(
        "mel_banks_compute_f32",
        [("const float*", "feats"), ("float*", "mels"),
         ("const int*", "offsets"), ("const int*", "sizes"),
         ("const float*", "vecs_flat"), ("const int*", "vec_offsets"),
         ("int", "num_frames"), ("int", "num_bins"),
         ("float", "energy_floor"), ("int", "ldf"), ("int", "ldm"), STREAM],
        "spectral", GRID_BINS_FRAMES,
        [("arg0", "const_cast<float*>(feats)"), ("arg1", "mels"),
         ("arg2", "const_cast<int*>(offsets)"),
         ("arg3", "const_cast<int*>(sizes)"),
         ("arg4", "const_cast<float*>(vecs_flat)"),
         ("arg5", "const_cast<int*>(vec_offsets)"),
         ("arg6", "num_frames"), ("arg7", "num_bins"),
         ("arg8", "energy_floor"), ("arg9", "ldf"), ("arg10", "ldm")],
        _fields_of(SIG_SP_MEL), variant_index=1,
        guard="num_frames <= 0 || num_bins <= 0"))

    # 4. process_window (host_fn)
    abi_specs.append(AbiSpec(
        "process_window_f32",
        [("float*", "windows"), ("float*", "tmp_windows"),
         ("const float*", "windowing"), ("float*", "log_energy"),
         ("int", "num_frames"), ("int", "frame_length"), ("float", "dither"),
         ("float", "energy_floor"), ("float", "preemph_coeff"),
         ("int", "ldt"), ("int", "ldw"), STREAM],
        "spectral", "", [], [],
        host_fn=lambda spec, variants, sni, hf: _SP_PROCESS_BODY))

    # 5. extract_window (host_fn)
    abi_specs.append(AbiSpec(
        "extract_window_f32",
        [("const float*", "wave"), ("float*", "windows"),
         ("int", "num_frames"), ("int", "frame_shift"),
         ("int", "frame_length"), ("int", "frame_length_padded"),
         ("int", "window_size"), ("int", "sample_offset"),
         ("int", "wave_dim"), ("int", "wlda"), STREAM],
        "spectral", "", [], [],
        host_fn=lambda spec, variants, sni, hf: _SP_EXTRACT_BODY))

    # 6. dot_log (kernel, BLOCK=256)
    variants.append(VariantSpec(
        dot_log_kernel, "dot_log_kernel", "b256",
        {"BLOCK": 256}, SIG_SP_DOTLOG, _warm_sp_dotlog))
    abi_specs.append(AbiSpec(
        "dot_log_f32",
        [("float*", "signal_frame"), ("float*", "signal_log_energy"),
         ("int", "num_frames"), ("int", "frame_length"), ("int", "lds"),
         STREAM],
        "spectral", GRID_FRAMES,
        [("arg0", "signal_frame"), ("arg1", "signal_log_energy"),
         ("arg2", "num_frames"), ("arg3", "frame_length"),
         ("arg4", "lds")],
        _fields_of(SIG_SP_DOTLOG), variant_index=2,
        guard="num_frames <= 0 || frame_length <= 0"))

    return variants, abi_specs


# ---------------------------------------------------------------------------
# lstm (cudamatrix, 4 ABI functions)
#
# npu_rt ABI contract (historically lstm_cabi.cc -> aot.ascend.compile_lstm
# adapter for f32; both kernels now live in kernels.cudamatrix.lstm and the
# module is compiled by compile_npu_rt.py):
#   - triton_lstm_nonlinearity_f32: lstm_nonlinearity_kernel_f32,
#     BLOCK_M=4 BLOCK_N=128, grid ((rows+3)/4, (cell_dim+127)/128).
#   - triton_diff_lstm_nonlinearity_f32: diff_lstm_nonlinearity_kernel_f32_
#     stats_f32, BLOCK_M=8 BLOCK_N=64, grid ((cell_dim+63)/64, (rows+7)/8).
#     The adapter converts deriv_sum_in (f64) to a contiguous f32 device
#     buffer, zeroes params_deriv, uses zeroed f32 tmp stats buffers, then
#     accumulates the f32 tmps into the f64 value/deriv_sum_out views.
#     Replicated as a hybrid host_fn (manual rtKernelLaunch + pre/post).
#   - triton_lstm_nonlinearity_f64 / triton_diff_lstm_nonlinearity_f64:
#     pure torch eager fallback on CPU; replicated as double host_fns
#     (sigmoid = 1/(1+exp(-x)), tanh = __builtin_tanh).
# ---------------------------------------------------------------------------

SIG_LSTM_FWD = {0: "*fp32", 1: "*fp32", 2: "*fp32", 3: "i32", 4: "i32",
                5: "i32", 6: "i32", 7: "i32", 8: "i32"}
SIG_LSTM_BWD = {0: "*fp32", 1: "*fp32", 2: "*fp32", 3: "*fp32", 4: "*fp32",
                5: "*fp32", 6: "*fp32", 7: "*fp32", 8: "*fp32", 9: "*fp32",
                10: "i32", 11: "i32", 12: "i32", 13: "i32", 14: "i32",
                15: "i32", 16: "i32", 17: "i32", 18: "i32", 19: "i32",
                20: "i32", 21: "i32", 22: "fp32"}

GRID_LSTM_FWD = ("const int gridX = (num_rows + 3) / 4;\n"
                 "  const int gridY = (cell_dim + 127) / 128;\n"
                 "  const int gridZ = 1;")


def _warm_lstm_fwd(jit_fn, constants):
    rows, cell_dim, dropout_dim = 8, 32, 3
    inp = torch.randn(rows, 5 * cell_dim + dropout_dim, device="npu",
                      dtype=torch.float32)
    params = torch.randn(3, cell_dim, device="npu", dtype=torch.float32)
    out = torch.empty(rows, 2 * cell_dim, device="npu", dtype=torch.float32)
    bm, bn = constants["BLOCK_M"], constants["BLOCK_N"]
    jit_fn[((rows + bm - 1) // bm, (cell_dim + bn - 1) // bn)](
        inp, params, out, rows, cell_dim, inp.stride(0), params.stride(0),
        out.stride(0), 1, **constants)


def _warm_lstm_bwd(jit_fn, constants):
    rows, cell_dim = 8, 32
    inp = torch.randn(rows, 5 * cell_dim + 3, device="npu",
                      dtype=torch.float32)
    params = torch.randn(3, cell_dim, device="npu", dtype=torch.float32)
    od = torch.randn(rows, 2 * cell_dim, device="npu", dtype=torch.float32)
    dsi = torch.randn(5, cell_dim, device="npu", dtype=torch.float32)
    src = torch.randn(10, device="npu", dtype=torch.float32)
    idv = torch.empty_like(inp)
    pdv = torch.zeros_like(params)
    vs = torch.zeros(5, cell_dim, device="npu", dtype=torch.float32)
    ds = torch.zeros(5, cell_dim, device="npu", dtype=torch.float32)
    srs = torch.empty(5, cell_dim, device="npu", dtype=torch.float32)
    bm, bn = constants["BLOCK_M"], constants["BLOCK_N"]
    jit_fn[((cell_dim + bn - 1) // bn, (rows + bm - 1) // bm)](
        inp, params, od, dsi, src, idv, pdv, vs, ds, srs,
        cell_dim, 1, rows, inp.stride(0), params.stride(0), od.stride(0),
        dsi.stride(0), idv.stride(0), pdv.stride(0), vs.stride(0),
        ds.stride(0), srs.stride(0), 1.0, **constants)


_LSTM_D2H_H2D = """  auto d2h = [](void* dst, const void* src, size_t bytes) {
    if (bytes == 0) return;
    if (rtMemcpy(dst, bytes, src, bytes, RT_MEMCPY_DEVICE_TO_HOST)
        != RT_ERROR_NONE) {
      std::memcpy(dst, src, bytes);
    }
  };
  auto h2d = [](void* dst, const void* src, size_t bytes) {
    if (bytes == 0) return;
    if (rtMemcpy(dst, bytes, src, bytes, RT_MEMCPY_HOST_TO_DEVICE)
        != RT_ERROR_NONE) {
      std::memcpy(dst, src, bytes);
    }
  };
"""


def _lstm_prepare():
    return """  {
    kaldi_npu_rt::ModuleRuntime& rt = kaldi_npu_rt::module_runtime();
    std::lock_guard<std::recursive_mutex> rt_lock(rt.mutex());
    (void)rt.prepare(kKernelInfos, kNumKernelInfos);
  }
"""


# ---- f64 forward: torch eager fallback replicated in double ----
_LSTM_FWD64_BODY = """  if (num_rows <= 0 || cell_dim <= 0) return;
  std::fprintf(stderr, "KALDI_TRITON_OP_EVIDENCE module=lstm "
                       "kernel=triton_lstm_nonlinearity_f64 backend=ascend "
                       "runtime=acl host_impl\\n");
""" + _lstm_prepare() + _LSTM_D2H_H2D + """  const long long in_cols =
      5LL * cell_dim + (have_dropout_mask ? 3 : 0);
  const size_t row_bytes =
      static_cast<size_t>(in_cols) * sizeof(double);
  double* in_h = static_cast<double*>(
      std::malloc(static_cast<size_t>(num_rows) * row_bytes));
  double* prm_h = static_cast<double*>(
      std::malloc(static_cast<size_t>(3) * cell_dim * sizeof(double)));
  double* out_row = static_cast<double*>(
      std::malloc(static_cast<size_t>(2) * cell_dim * sizeof(double)));
  if (in_h == nullptr || prm_h == nullptr || out_row == nullptr) {
    std::free(in_h); std::free(prm_h); std::free(out_row); return;
  }
  for (int r = 0; r < num_rows; ++r)
    d2h(in_h + static_cast<size_t>(r) * in_cols,
        in + static_cast<size_t>(r) * in_stride, row_bytes);
  for (int r = 0; r < 3; ++r)
    d2h(prm_h + static_cast<size_t>(r) * cell_dim,
        params + static_cast<size_t>(r) * params_stride,
        static_cast<size_t>(cell_dim) * sizeof(double));
  for (int r = 0; r < num_rows; ++r) {
    const double* row = in_h + static_cast<size_t>(r) * in_cols;
    for (int c = 0; c < cell_dim; ++c) {
      const double ip = row[c], fp = row[cell_dim + c],
                    cp = row[2 * cell_dim + c],
                    op = row[3 * cell_dim + c],
                    cprev = row[4 * cell_dim + c];
      double isc = 1.0, fsc = 1.0, osc = 1.0;
      if (have_dropout_mask) {
        isc = row[5 * cell_dim + 0];
        fsc = row[5 * cell_dim + 1];
        osc = row[5 * cell_dim + 2];
      }
      const double w_ic = prm_h[c], w_fc = prm_h[cell_dim + c],
                    w_oc = prm_h[2 * cell_dim + c];
      const double i_t = 1.0 / (1.0 + __builtin_exp(-(ip + w_ic * cprev)));
      const double f_t = 1.0 / (1.0 + __builtin_exp(-(fp + w_fc * cprev)));
      const double tanh_cp = __builtin_tanh(cp);
      const double c_t = f_t * fsc * cprev + i_t * isc * tanh_cp;
      const double o_t = 1.0 / (1.0 + __builtin_exp(-(op + w_oc * c_t)));
      const double m_t = o_t * osc * __builtin_tanh(c_t);
      out_row[c] = c_t;
      out_row[cell_dim + c] = m_t;
    }
    h2d(out + static_cast<size_t>(r) * out_stride, out_row,
        static_cast<size_t>(2) * cell_dim * sizeof(double));
  }
  std::free(in_h); std::free(prm_h); std::free(out_row);
"""

# ---- f32 backward: hybrid — stats conversion + manual kernel launch ----
def _lstm_bwd32_body(spec, variants, sni, has_ffts):
    bwd = next(v for v in variants
               if v.entry_name == "diff_lstm_nonlinearity_kernel_f32_stats_f32")
    stub = bwd.stub_name  # e.g. ..._bwd_m8_n64_rt
    simt_only = bwd.metadata["force_simt_only"]
    extra_fields = ""
    if has_ffts:
        extra_fields += ("  npu_rt_args.ffts_addr =\n"
                         "      reinterpret_cast<void*>"
                         "(st->ffts_ok ? st->ffts_addr : 0);\n")
    if not simt_only:
        extra_fields += ("  npu_rt_args.syncBlockLock = lock_ptr;\n"
                         "  npu_rt_args.workspace_addr = workspace_ptr;\n")
    body = """  if (cell_dim <= 0 || num_rows <= 0) return;
  std::fprintf(stderr, "KALDI_TRITON_OP_EVIDENCE module=lstm "
                       "kernel=triton_diff_lstm_nonlinearity_f32 backend=ascend "
                       "runtime=acl hybrid_impl\\n");
  rtStream_t launch_stream = kaldi_npu_rt::resolve_launch_stream(stream);
""" + _lstm_prepare() + _LSTM_D2H_H2D + """  // 1. deriv_sum_in (f64 view) -> contiguous f32 device buffer
  const size_t cd5 = static_cast<size_t>(5) * cell_dim;
  double* dsid_h = static_cast<double*>(
      std::malloc(static_cast<size_t>(cell_dim) * sizeof(double)));
  float* dsi_h = static_cast<float*>(std::malloc(cd5 * sizeof(float)));
  if (dsid_h == nullptr || dsi_h == nullptr) {
    std::free(dsid_h); std::free(dsi_h); return;
  }
  for (int r = 0; r < 5; ++r) {
    d2h(dsid_h, deriv_sum_in + static_cast<size_t>(r) * deriv_sum_in_stride,
        static_cast<size_t>(cell_dim) * sizeof(double));
    for (int c = 0; c < cell_dim; ++c)
      dsi_h[static_cast<size_t>(r) * cell_dim + c] =
          static_cast<float>(dsid_h[c]);
  }
  std::free(dsid_h);
  void* dsi_d = nullptr;
  if (rtMalloc(&dsi_d, cd5 * sizeof(float), RT_MEMORY_HBM, 0)
      != RT_ERROR_NONE) {
    std::free(dsi_h); return;
  }
  h2d(dsi_d, dsi_h, cd5 * sizeof(float));
  std::free(dsi_h);
  // 2. zero the params_deriv view (adapter: params_deriv_t.zero_())
  float* zeros_v = static_cast<float*>(
      std::malloc(static_cast<size_t>(cell_dim) * sizeof(float)));
  if (zeros_v == nullptr) { rtFree(dsi_d); return; }
  for (int c = 0; c < cell_dim; ++c) zeros_v[c] = 0.0f;
  for (int r = 0; r < 3; ++r)
    h2d(params_deriv + static_cast<size_t>(r) * params_deriv_stride,
        zeros_v, static_cast<size_t>(cell_dim) * sizeof(float));
  // 3. zeroed f32 tmp stats buffers
  float* z5 = static_cast<float*>(std::malloc(cd5 * sizeof(float)));
  if (z5 == nullptr) { std::free(zeros_v); rtFree(dsi_d); return; }
  for (size_t k = 0; k < cd5; ++k) z5[k] = 0.0f;
  void* vs_d = nullptr;
  void* ds_d = nullptr;
  if (rtMalloc(&vs_d, cd5 * sizeof(float), RT_MEMORY_HBM, 0) != RT_ERROR_NONE
      || rtMalloc(&ds_d, cd5 * sizeof(float), RT_MEMORY_HBM, 0)
             != RT_ERROR_NONE) {
    std::free(z5); std::free(zeros_v); rtFree(dsi_d);
    if (vs_d != nullptr) rtFree(vs_d);
    return;
  }
  h2d(vs_d, z5, cd5 * sizeof(float));
  h2d(ds_d, z5, cd5 * sizeof(float));
  std::free(z5); std::free(zeros_v);
  // 4. launch the stats kernel (BLOCK_M=8, BLOCK_N=64)
  {
    kaldi_npu_rt::ModuleRuntime& rt = kaldi_npu_rt::module_runtime();
    std::lock_guard<std::recursive_mutex> rt_lock(rt.mutex());
    kaldi_npu_rt::DeviceState* st = rt.prepare(kKernelInfos, kNumKernelInfos);
    const kaldi_npu_rt::KernelInfo& info = kKernelInfos[KIDX_bwd_m8_n64];
    if (!st->regs[KIDX_bwd_m8_n64].ok)
      kaldi_npu_rt::launch_failure("diff_lstm_nonlinearity_f32", "kernel registration failed");
    {
      const int gridX = (cell_dim + 63) / 64;
      const int gridY = (num_rows + 7) / 8;
      const int gridZ = 1;
      const auto launch_plan = kaldi_npu_rt::make_launch_plan(
          gridX, gridY, gridZ, info.block_mapping, info.physical_blocks,
          "diff_lstm_nonlinearity_f32");
      const uint32_t blockNum = launch_plan.physical_blocks;
      if (blockNum == 0) return;
      void* workspace_ptr = nullptr;
      if (info.workspace_per_block > 0) {
        workspace_ptr = rt.ensure_workspace(
            st, kaldi_npu_rt::checked_workspace_bytes(info.workspace_per_block,
                launch_plan.logical_blocks, "diff_lstm_nonlinearity_f32"));
        if (workspace_ptr == nullptr) return;
      }
      void* lock_ptr = nullptr;
      if (info.lock_num > 0) {
        lock_ptr = rt.ensure_locks(st, info.lock_num, info.lock_init);
      }
      Args_bwd_m8_n64 npu_rt_args;
      std::memset(&npu_rt_args, 0, sizeof(npu_rt_args));
""" + extra_fields + """      npu_rt_args.arg0 = const_cast<float*>(input);
      npu_rt_args.arg1 = const_cast<float*>(params);
      npu_rt_args.arg2 = const_cast<float*>(output_deriv);
      npu_rt_args.arg3 = static_cast<float*>(dsi_d);
      npu_rt_args.arg4 = const_cast<float*>(self_repair_config);
      npu_rt_args.arg5 = input_deriv;
      npu_rt_args.arg6 = params_deriv;
      npu_rt_args.arg7 = static_cast<float*>(vs_d);
      npu_rt_args.arg8 = static_cast<float*>(ds_d);
      npu_rt_args.arg9 = self_repair_sum_out;
      npu_rt_args.arg10 = cell_dim;
      npu_rt_args.arg11 = have_dropout_mask;
      npu_rt_args.arg12 = num_rows;
      npu_rt_args.arg13 = input_stride;
      npu_rt_args.arg14 = params_stride;
      npu_rt_args.arg15 = output_deriv_stride;
      npu_rt_args.arg16 = cell_dim;  // converted dsi is contiguous
      npu_rt_args.arg17 = input_deriv_stride;
      npu_rt_args.arg18 = params_deriv_stride;
      npu_rt_args.arg19 = cell_dim;  // f32 tmp stats are contiguous
      npu_rt_args.arg20 = cell_dim;
      npu_rt_args.arg21 = self_repair_sum_out_stride;
      npu_rt_args.arg22 = static_cast<float>(count);
      npu_rt_args.gridX = gridX;
      npu_rt_args.gridY = gridY;
      npu_rt_args.gridZ = gridZ;
      rtError_t err = rtKernelLaunch(
          &st->regs[KIDX_bwd_m8_n64].stub, blockNum, &npu_rt_args,
          sizeof(npu_rt_args), nullptr, launch_stream);
      if (err != RT_ERROR_NONE) {
        kaldi_npu_rt::launch_failure("diff_lstm_nonlinearity_f32", "rtKernelLaunch", static_cast<unsigned>(err));
        std::fprintf(stderr,
                     "[npu_rt] triton_diff_lstm_nonlinearity_f32 "
                     "rtKernelLaunch failed: 0x%x\\n",
                     static_cast<unsigned>(err));
      }
    }
  }
  kaldi_npu_rt::sync_launch_stream(launch_stream);
  // 5. accumulate f32 tmps into the f64 value/deriv_sum_out views
  float* vs_h = static_cast<float*>(std::malloc(cd5 * sizeof(float)));
  float* ds_h = static_cast<float*>(std::malloc(cd5 * sizeof(float)));
  double* old_h = static_cast<double*>(
      std::malloc(static_cast<size_t>(cell_dim) * sizeof(double)));
  if (vs_h == nullptr || ds_h == nullptr || old_h == nullptr) {
    std::free(vs_h); std::free(ds_h); std::free(old_h);
    rtFree(vs_d); rtFree(ds_d); rtFree(dsi_d); return;
  }
  d2h(vs_h, vs_d, cd5 * sizeof(float));
  d2h(ds_h, ds_d, cd5 * sizeof(float));
  for (int r = 0; r < 5; ++r) {
    d2h(old_h, value_sum_out + static_cast<size_t>(r) * value_sum_out_stride,
        static_cast<size_t>(cell_dim) * sizeof(double));
    for (int c = 0; c < cell_dim; ++c)
      old_h[c] += static_cast<double>(vs_h[static_cast<size_t>(r) * cell_dim + c]);
    h2d(value_sum_out + static_cast<size_t>(r) * value_sum_out_stride,
        old_h, static_cast<size_t>(cell_dim) * sizeof(double));
  }
  for (int r = 0; r < 5; ++r) {
    d2h(old_h, deriv_sum_out + static_cast<size_t>(r) * deriv_sum_out_stride,
        static_cast<size_t>(cell_dim) * sizeof(double));
    for (int c = 0; c < cell_dim; ++c)
      old_h[c] += static_cast<double>(ds_h[static_cast<size_t>(r) * cell_dim + c]);
    h2d(deriv_sum_out + static_cast<size_t>(r) * deriv_sum_out_stride,
        old_h, static_cast<size_t>(cell_dim) * sizeof(double));
  }
  std::free(vs_h); std::free(ds_h); std::free(old_h);
  rtFree(vs_d); rtFree(ds_d); rtFree(dsi_d);
"""
    return body.replace("KIDX_bwd_m8_n64", f"KIDX_{stub}").replace(
        "Args_bwd_m8_n64", f"Args_{stub}")

# ---- f64 backward: torch eager fallback replicated in double ----
_LSTM_BWD64_BODY = """  if (cell_dim <= 0 || num_rows <= 0) return;
  std::fprintf(stderr, "KALDI_TRITON_OP_EVIDENCE module=lstm "
                       "kernel=triton_diff_lstm_nonlinearity_f64 backend=ascend "
                       "runtime=acl host_impl\\n");
""" + _lstm_prepare() + _LSTM_D2H_H2D + """  const long long in_cols =
      5LL * cell_dim + (have_dropout_mask ? 3 : 0);
  const size_t rowsN = static_cast<size_t>(num_rows);
  const size_t cdN = static_cast<size_t>(cell_dim);
  double* in_h = static_cast<double*>(
      std::malloc(rowsN * static_cast<size_t>(in_cols) * sizeof(double)));
  double* prm_h = static_cast<double*>(std::malloc(3 * cdN * sizeof(double)));
  double* od_h = static_cast<double*>(
      std::malloc(rowsN * 2 * cdN * sizeof(double)));
  double* dsi_h = static_cast<double*>(std::malloc(5 * cdN * sizeof(double)));
  double* src_h = static_cast<double*>(std::malloc(10 * sizeof(double)));
  double* idv_row = static_cast<double*>(std::malloc(5 * cdN * sizeof(double)));
  double* pd_h = static_cast<double*>(std::calloc(3 * cdN, sizeof(double)));
  double* vs_h = static_cast<double*>(std::calloc(5 * cdN, sizeof(double)));
  double* ds_h = static_cast<double*>(std::calloc(5 * cdN, sizeof(double)));
  double* srs_h = static_cast<double*>(std::malloc(5 * cdN * sizeof(double)));
  double* old_h = static_cast<double*>(std::malloc(cdN * sizeof(double)));
  if (in_h == nullptr || prm_h == nullptr || od_h == nullptr ||
      dsi_h == nullptr || src_h == nullptr || idv_row == nullptr ||
      pd_h == nullptr || vs_h == nullptr || ds_h == nullptr ||
      srs_h == nullptr || old_h == nullptr) {
    std::free(in_h); std::free(prm_h); std::free(od_h); std::free(dsi_h);
    std::free(src_h); std::free(idv_row); std::free(pd_h); std::free(vs_h);
    std::free(ds_h); std::free(srs_h); std::free(old_h);
    return;
  }
  for (int r = 0; r < num_rows; ++r) {
    d2h(in_h + static_cast<size_t>(r) * in_cols,
        input + static_cast<size_t>(r) * input_stride,
        static_cast<size_t>(in_cols) * sizeof(double));
    d2h(od_h + static_cast<size_t>(r) * 2 * cell_dim,
        output_deriv + static_cast<size_t>(r) * output_deriv_stride,
        static_cast<size_t>(2) * cell_dim * sizeof(double));
  }
  for (int r = 0; r < 3; ++r)
    d2h(prm_h + static_cast<size_t>(r) * cell_dim,
        params + static_cast<size_t>(r) * params_stride,
        cdN * sizeof(double));
  for (int r = 0; r < 5; ++r)
    d2h(dsi_h + static_cast<size_t>(r) * cell_dim,
        deriv_sum_in + static_cast<size_t>(r) * deriv_sum_in_stride,
        cdN * sizeof(double));
  d2h(src_h, self_repair_config, 10 * sizeof(double));
  for (int r = 0; r < num_rows; ++r) {
    const double* row = in_h + static_cast<size_t>(r) * in_cols;
    const double* odrow = od_h + static_cast<size_t>(r) * 2 * cell_dim;
    for (int c = 0; c < cell_dim; ++c) {
      const double ip = row[c], fp = row[cell_dim + c],
                    cp = row[2 * cell_dim + c],
                    op = row[3 * cell_dim + c],
                    cprev = row[4 * cell_dim + c];
      double isc = 1.0, fsc = 1.0, osc = 1.0;
      if (have_dropout_mask) {
        isc = row[5 * cell_dim + 0];
        fsc = row[5 * cell_dim + 1];
        osc = row[5 * cell_dim + 2];
      }
      const double w_ic = prm_h[c], w_fc = prm_h[cell_dim + c],
                    w_oc = prm_h[2 * cell_dim + c];
      const double i_t = 1.0 / (1.0 + __builtin_exp(-(ip + w_ic * cprev)));
      const double f_t = 1.0 / (1.0 + __builtin_exp(-(fp + w_fc * cprev)));
      const double tanh_cp = __builtin_tanh(cp);
      const double c_t = f_t * fsc * cprev + i_t * isc * tanh_cp;
      const double o_t = 1.0 / (1.0 + __builtin_exp(-(op + w_oc * c_t)));
      const double tanh_c_t = __builtin_tanh(c_t);
      const double i_t_deriv = i_t * (1.0 - i_t);
      const double f_t_deriv = f_t * (1.0 - f_t);
      const double c_part_deriv = 1.0 - tanh_cp * tanh_cp;
      const double o_t_deriv = o_t * (1.0 - o_t);
      const double c_t_deriv = 1.0 - tanh_c_t * tanh_c_t;
      const bool i_act = dsi_h[c] < src_h[0] * count;
      const bool f_act = dsi_h[cell_dim + c] < src_h[1] * count;
      const bool cp_act = dsi_h[2 * cell_dim + c] < src_h[2] * count;
      const bool o_act = dsi_h[3 * cell_dim + c] < src_h[3] * count;
      const bool ct_act = dsi_h[4 * cell_dim + c] < src_h[4] * count;
      const double i_sr = i_act ? src_h[5] : 0.0;
      const double f_sr = f_act ? src_h[6] : 0.0;
      const double cp_sr = cp_act ? src_h[7] : 0.0;
      const double o_sr = o_act ? src_h[8] : 0.0;
      const double ct_sr = ct_act ? src_h[9] : 0.0;
      const double dc_t_out = odrow[c];
      const double dm_t = odrow[cell_dim + c];
      const double dtanh_c_t = o_t * osc * dm_t;
      const double do_t = osc * tanh_c_t * dm_t;
      const double do_t_input = o_t_deriv * do_t - (2.0 * o_t - 1.0) * o_sr;
      const double dc_t = c_t_deriv * dtanh_c_t + dc_t_out +
                          do_t_input * w_oc - tanh_c_t * ct_sr;
      const double dtanh_c_part = i_t * isc * dc_t;
      const double df_t = dc_t * fsc * cprev;
      const double df_t_input = df_t * f_t_deriv - (2.0 * f_t - 1.0) * f_sr;
      const double di_t = dc_t * isc * tanh_cp;
      const double di_t_input = di_t * i_t_deriv - (2.0 * i_t - 1.0) * i_sr;
      const double dc_prev =
          w_ic * di_t_input + w_fc * df_t_input + f_t * fsc * dc_t;
      idv_row[c] = di_t_input;
      idv_row[cell_dim + c] = df_t_input;
      idv_row[2 * cell_dim + c] =
          c_part_deriv * dtanh_c_part - tanh_cp * cp_sr;
      idv_row[3 * cell_dim + c] = do_t_input;
      idv_row[4 * cell_dim + c] = dc_prev;
      pd_h[c] += cprev * di_t_input;
      pd_h[cell_dim + c] += cprev * df_t_input;
      pd_h[2 * cell_dim + c] += c_t * do_t_input;
      vs_h[c] += i_t;
      vs_h[cell_dim + c] += f_t;
      vs_h[2 * cell_dim + c] += tanh_cp;
      vs_h[3 * cell_dim + c] += o_t;
      vs_h[4 * cell_dim + c] += tanh_c_t;
      ds_h[c] += i_t_deriv;
      ds_h[cell_dim + c] += f_t_deriv;
      ds_h[2 * cell_dim + c] += c_part_deriv;
      ds_h[3 * cell_dim + c] += o_t_deriv;
      ds_h[4 * cell_dim + c] += c_t_deriv;
    }
    h2d(input_deriv + static_cast<size_t>(r) * input_deriv_stride, idv_row,
        5 * cdN * sizeof(double));
  }
  for (int r = 0; r < 5; ++r)
    for (int c = 0; c < cell_dim; ++c)
      srs_h[static_cast<size_t>(r) * cell_dim + c] = 0.0;
  for (int c = 0; c < cell_dim; ++c) {
    if (dsi_h[c] < src_h[0] * count) srs_h[c] = static_cast<double>(num_rows);
    if (dsi_h[cell_dim + c] < src_h[1] * count)
      srs_h[cell_dim + c] = static_cast<double>(num_rows);
    if (dsi_h[2 * cell_dim + c] < src_h[2] * count)
      srs_h[2 * cell_dim + c] = static_cast<double>(num_rows);
    if (dsi_h[3 * cell_dim + c] < src_h[3] * count)
      srs_h[3 * cell_dim + c] = static_cast<double>(num_rows);
    if (dsi_h[4 * cell_dim + c] < src_h[4] * count)
      srs_h[4 * cell_dim + c] = static_cast<double>(num_rows);
  }
  for (int r = 0; r < 3; ++r)
    h2d(params_deriv + static_cast<size_t>(r) * params_deriv_stride,
        pd_h + static_cast<size_t>(r) * cell_dim, cdN * sizeof(double));
  for (int r = 0; r < 5; ++r) {
    d2h(old_h, value_sum_out + static_cast<size_t>(r) * value_sum_out_stride,
        cdN * sizeof(double));
    for (int c = 0; c < cell_dim; ++c)
      old_h[c] += vs_h[static_cast<size_t>(r) * cell_dim + c];
    h2d(value_sum_out + static_cast<size_t>(r) * value_sum_out_stride,
        old_h, cdN * sizeof(double));
    d2h(old_h, deriv_sum_out + static_cast<size_t>(r) * deriv_sum_out_stride,
        cdN * sizeof(double));
    for (int c = 0; c < cell_dim; ++c)
      old_h[c] += ds_h[static_cast<size_t>(r) * cell_dim + c];
    h2d(deriv_sum_out + static_cast<size_t>(r) * deriv_sum_out_stride,
        old_h, cdN * sizeof(double));
    h2d(self_repair_sum_out +
            static_cast<size_t>(r) * self_repair_sum_out_stride,
        srs_h + static_cast<size_t>(r) * cell_dim, cdN * sizeof(double));
  }
  std::free(in_h); std::free(prm_h); std::free(od_h); std::free(dsi_h);
  std::free(src_h); std::free(idv_row); std::free(pd_h); std::free(vs_h);
  std::free(ds_h); std::free(srs_h); std::free(old_h);
"""


def build_lstm_specs():
    variants = []
    abi_specs = []

    # variant 0: forward f32 kernel
    variants.append(VariantSpec(
        lstm_nonlinearity_kernel_f32, "lstm_nonlinearity_kernel_f32",
        "fwd_m4_n128", {"BLOCK_M": 4, "BLOCK_N": 128}, SIG_LSTM_FWD,
        _warm_lstm_fwd))
    # variant 1: backward f32 stats kernel (f32 stats buffers)
    variants.append(VariantSpec(
        diff_lstm_nonlinearity_kernel_f32_stats_f32,
        "diff_lstm_nonlinearity_kernel_f32_stats_f32", "bwd_m8_n64",
        {"BLOCK_M": 8, "BLOCK_N": 64}, SIG_LSTM_BWD, _warm_lstm_bwd))

    # 1. triton_lstm_nonlinearity_f32 (kernel)
    abi_specs.append(AbiSpec(
        "lstm_nonlinearity_f32",
        [("const float*", "in"), ("int", "in_stride"),
         ("const float*", "params"), ("int", "params_stride"),
         ("int", "out_stride"), ("int", "cell_dim"),
         ("int", "have_dropout_mask"), ("int", "num_rows"),
         ("float*", "out"), STREAM],
        "lstm", GRID_LSTM_FWD,
        [("arg0", "const_cast<float*>(in)"),
         ("arg1", "const_cast<float*>(params)"), ("arg2", "out"),
         ("arg3", "num_rows"), ("arg4", "cell_dim"), ("arg5", "in_stride"),
         ("arg6", "params_stride"), ("arg7", "out_stride"),
         ("arg8", "have_dropout_mask")],
        _fields_of(SIG_LSTM_FWD), variant_index=0,
        guard="num_rows <= 0 || cell_dim <= 0"))

    # 2. triton_lstm_nonlinearity_f64 (host)
    abi_specs.append(AbiSpec(
        "lstm_nonlinearity_f64",
        [("const double*", "in"), ("int", "in_stride"),
         ("const double*", "params"), ("int", "params_stride"),
         ("int", "out_stride"), ("int", "cell_dim"),
         ("int", "have_dropout_mask"), ("int", "num_rows"),
         ("double*", "out"), STREAM],
        "lstm", "", [], [],
        host_fn=lambda spec, variants, sni, hf: _LSTM_FWD64_BODY))

    # 3. triton_diff_lstm_nonlinearity_f32 (hybrid host + kernel)
    abi_specs.append(AbiSpec(
        "diff_lstm_nonlinearity_f32",
        [("int", "cell_dim"), ("int", "have_dropout_mask"),
         ("int", "num_rows"),
         ("const float*", "input"), ("int", "input_stride"),
         ("const float*", "params"), ("int", "params_stride"),
         ("const float*", "output_deriv"), ("int", "output_deriv_stride"),
         ("const double*", "deriv_sum_in"), ("int", "deriv_sum_in_stride"),
         ("const float*", "self_repair_config"), ("double", "count"),
         ("float*", "input_deriv"), ("int", "input_deriv_stride"),
         ("float*", "params_deriv"), ("int", "params_deriv_stride"),
         ("double*", "value_sum_out"), ("int", "value_sum_out_stride"),
         ("double*", "deriv_sum_out"), ("int", "deriv_sum_out_stride"),
         ("float*", "self_repair_sum_out"),
         ("int", "self_repair_sum_out_stride"), STREAM],
        "lstm", "", [], [],
        host_fn=_lstm_bwd32_body))

    # 4. triton_diff_lstm_nonlinearity_f64 (host)
    abi_specs.append(AbiSpec(
        "diff_lstm_nonlinearity_f64",
        [("int", "cell_dim"), ("int", "have_dropout_mask"),
         ("int", "num_rows"),
         ("const double*", "input"), ("int", "input_stride"),
         ("const double*", "params"), ("int", "params_stride"),
         ("const double*", "output_deriv"), ("int", "output_deriv_stride"),
         ("const double*", "deriv_sum_in"), ("int", "deriv_sum_in_stride"),
         ("const double*", "self_repair_config"), ("double", "count"),
         ("double*", "input_deriv"), ("int", "input_deriv_stride"),
         ("double*", "params_deriv"), ("int", "params_deriv_stride"),
         ("double*", "value_sum_out"), ("int", "value_sum_out_stride"),
         ("double*", "deriv_sum_out"), ("int", "deriv_sum_out_stride"),
         ("double*", "self_repair_sum_out"),
         ("int", "self_repair_sum_out_stride"), STREAM],
        "lstm", "", [], [],
        host_fn=lambda spec, variants, sni, hf: _LSTM_BWD64_BODY))

    return variants, abi_specs


# ---------------------------------------------------------------------------
# cudadecoder / cuda_decoder (22 ABI functions, 29 variants)
# ---------------------------------------------------------------------------

# AOT signature tokens (from aot/ascend/compile_cuda_decoder.py).  Trailing
# tokens with value "0"/"1"/"2"/"256"/"1024" are constexpr positions; they are
# excluded from the SIG dict and live in each variant's constants instead.
_DEC_SIGS = {
    "init_hashmap_kernel": "*i32,*i64,i32,i32,i32,256",
    "initialize_initial_lane_kernel": "*i32,*i32,*i32,*i32,*i32,*i32,*i32,*i32,*i32,*i32,*i32,*i32,*i32,*i32,*i32,fp32,i32,fp32",
    "init_decoding_on_device_kernel": "*i32,i32,i32,*i32,*fp32,i32,i32,i32,i32,i32,i32,*i32,*i32,*i32,i32,i32,i32,i32,i32,fp32,1",
    "load_channels_state_in_lanes_kernel": "*i32,i32,i32,i32,i32,i32,i32,i32,i32,*i32,*fp32,i32,i32,i32,i32,i32,i32,i32,i32",
    "save_channels_state_from_lanes_kernel": "*i32,i32,i32,i32,i32,i32,i32,i32,*i32,*fp32,i32,i32,i32,i32,i32,i32,i32",
    "compute_lane_offsets_kernel": "*i32,*i32,i32,i32,i32,i32,i32,i32,i32,i32,1024",
    "concatenate_lanes_data_kernel_w1": "*i32,*i32,*i32,i32,i32,i32,i32,1,256",
    "concatenate_lanes_data_kernel_w2": "*i32,*i32,*i32,i32,i32,i32,i32,2,1",
    "get_best_cost_step1_kernel_false": "*i32,*i32,*i64,*i32,*fp32,i32,i32,i32,i32,i32,i32,i32,i32,i32,fp32,i32,i32,0,256",
    "get_best_cost_step1_kernel_true": "*i32,*i32,*i64,*i32,*fp32,i32,i32,i32,i32,i32,i32,i32,i32,i32,fp32,i32,i32,1,256",
    "get_best_cost_step2_kernel_false": "*i32,*i32,*i64,*i32,*fp32,*i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,fp32,fp32,i32,i32,0,256",
    "get_best_cost_step2_kernel_true": "*i32,*i32,*i64,*i32,*fp32,*i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,fp32,fp32,i32,i32,1,256",
    "get_best_cost_step3_kernel": "*i32,*i32,i32,i32,i32,i32,i32",
    "compute_costs_histogram_kernel_main": "*i32,*u8,*i32,*i32,*i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,0,256",
    "compute_costs_histogram_kernel_aux": "*i32,*u8,*i32,*i32,*i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,1,256",
    "update_beam_using_histogram_kernel": "*i32,*u8,*i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,256",
    "reset_for_frame_and_estimate_cutoff_kernel": "*i32,*u8,*i32,*i32,*fp32,*i32,*i32,*fp32,*i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,fp32,fp32,i32,256",
    "post_expand_kernel_emit": "*i32,*i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,1",
    "post_expand_kernel_nonemit": "*i32,*i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,0",
    "post_contract_and_preprocess_kernel": "*i32,*i32,i32,i32,i32,i32,i32",
    "nonemitting_preprocess_and_contract_kernel": "*i32,*i32,*i32,*i32,*fp32,*i32,*i32,*i32,*i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,256",
    "expand_arcs_kernel_emit": "*i32,*i32,*i32,*i32,*i32,*i32,*i32,*fp32,*i32,*fp32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,1,256",
    "expand_arcs_kernel_nonemit": "*i32,*i32,*i32,*i32,*i32,*i32,*i32,*fp32,*i32,*fp32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,0,256",
    "fill_hashmap_with_main_q_kernel": "*i32,*i32,*i32,*i32,*i32,*i32,*i64,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,256",
    "emitting_preprocess_step1_kernel": "*i32,*i32,*i32,*i32,*i32,*i32,*i32,*i32,*i64,*i32,*fp32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,fp32,i32,i32,256",
    "emitting_preprocess_step2_kernel": "*i32,*i32,i32,i32,i32,i32,i32,256",
    "emitting_preprocess_step3_kernel": "*i32,*i32,*i32,*i32,*i32,*i64,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,256",
    "emitting_preprocess_step4_kernel": "*i32,*i32,*i32,*fp32,*i32,*fp32,*i32,*i32,*i32,*i64,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,256",
    "clear_hashmap_kernel": "*i32,*i32,*i32,*i64,i32,i32,i32,i32,i32,i32,256",
}


def _dec_sig(variant_key, jit_fn, constants):
    """SIG dict for a decoder variant (constexpr positions excluded)."""
    tokens = _DEC_SIGS[variant_key].split(",")
    if len(tokens) != len(jit_fn.arg_names):
        raise RuntimeError(
            f"signature mismatch for {variant_key}: tokens={len(tokens)} "
            f"args={len(jit_fn.arg_names)}")
    const_idx = {
        jit_fn.arg_names.index(name)
        for name in constants if name in jit_fn.arg_names
    }
    return {idx: tok for idx, tok in enumerate(tokens) if idx not in const_idx}


class _DecWs:
    """Warmup workspace mirroring aot/ascend/compile_cuda_decoder.py."""

    def __init__(self):
        dev = "npu"
        self.dev = dev
        self.max_nlanes, self.hashmap_capacity, self.hashmap_ncols = 4, 17, 23
        self.nlanes, self.num_channels = 2, 4
        self.lane_stride_i32, self.channel_stride_i32 = 16, 16
        self.values_u64 = torch.zeros(
            (self.max_nlanes, self.hashmap_ncols, 2), device=dev, dtype=torch.int64)
        self.values_i32 = self.values_u64.view(torch.int32)
        self.scalars = [torch.zeros(1, device=dev, dtype=torch.int32)
                        for _ in range(12)]
        self.main_q_narcs_and_end = torch.zeros(2, device=dev, dtype=torch.int32)
        self.aux_q_state_and_cost = torch.zeros(2, device=dev, dtype=torch.int32)
        self.aux_q_info = torch.zeros(2, device=dev, dtype=torch.int32)
        self.lane_counters = torch.zeros(
            self.nlanes, self.lane_stride_i32, device=dev, dtype=torch.int32)
        self.h_lane_counters = torch.zeros_like(self.lane_counters)
        self.channel_counters = torch.zeros(
            self.num_channels, self.channel_stride_i32, device=dev,
            dtype=torch.int32)
        self.channel_counters_i64 = self.channel_counters.view(torch.int64)
        self.channel_counters_f32 = self.channel_counters.view(torch.float32)
        self.lane_counters_u8 = self.lane_counters.view(torch.uint8)
        self.main_q_state_and_cost = torch.zeros(
            self.num_channels, 8, 2, device=dev, dtype=torch.int32)
        self.main_q_degrees_prefix_sum = torch.zeros(
            self.num_channels, 8, device=dev, dtype=torch.int32)
        self.main_q_arc_offsets = torch.zeros(
            self.num_channels, 8, device=dev, dtype=torch.int32)
        self.channel_counters[0, 0] = 7
        self.channel_counters[0, 1] = 5
        self.channel_counters[0, 2] = 3
        self.src_w1 = torch.arange(
            self.nlanes * 8, device=dev, dtype=torch.int32).reshape(self.nlanes, 8)
        self.dst_w1 = torch.zeros(16, device=dev, dtype=torch.int32)
        self.lane_offsets = torch.tensor([0, 3, 7], device=dev, dtype=torch.int32)
        self.src_w2 = torch.arange(
            self.nlanes * 8 * 2, device=dev, dtype=torch.int32).reshape(
            self.nlanes, 8, 2)
        self.dst_w2 = torch.zeros(16, 2, device=dev, dtype=torch.int32)
        self.final_costs = torch.zeros(16, device=dev, dtype=torch.float32)
        self.final_tokens = torch.zeros(
            self.nlanes, 8, 2, device=dev, dtype=torch.int32)
        self.histograms = torch.zeros(
            self.nlanes, 256, device=dev, dtype=torch.int32)
        self.main_q_hist = torch.zeros(
            self.num_channels, 8, 2, device=dev, dtype=torch.int32)
        self.aux_q_hist = torch.zeros(
            self.nlanes, 8, 2, device=dev, dtype=torch.int32)
        self.arc_weights = torch.zeros(16, device=dev, dtype=torch.float32)
        self.arc_pdf = torch.zeros(16, device=dev, dtype=torch.int32)
        self.arc_offsets = torch.zeros(17, device=dev, dtype=torch.int32)
        self.loglikes = torch.zeros(self.nlanes, 8, device=dev, dtype=torch.float32)
        self.lane_counters_arcs = torch.zeros(
            self.nlanes, self.lane_stride_i32, device=dev, dtype=torch.int32)
        self.main_q_state_and_cost_arcs = torch.zeros(
            self.num_channels, 8, 2, device=dev, dtype=torch.int32)
        self.main_q_degrees_prefix_sum_arcs = torch.zeros(
            self.num_channels, 8, device=dev, dtype=torch.int32)
        self.main_q_arc_offsets_arcs = torch.zeros(
            self.num_channels, 8, device=dev, dtype=torch.int32)
        self.main_q_acoustic_arcs = torch.zeros(
            self.nlanes, 8, device=dev, dtype=torch.float32)
        self.main_q_info_arcs = torch.zeros(
            self.nlanes, 8, 2, device=dev, dtype=torch.int32)
        self.aux_q_state_and_cost_arcs = torch.zeros(
            self.nlanes, 8, 2, device=dev, dtype=torch.int32)
        self.aux_q_info_arcs = torch.zeros(
            self.nlanes, 8, 2, device=dev, dtype=torch.int32)
        self.arc_ne_offsets = torch.zeros(17, device=dev, dtype=torch.int32)
        self.arc_nextstates = torch.zeros(16, device=dev, dtype=torch.int32)
        self.arc_pdf_ids = torch.zeros(16, device=dev, dtype=torch.int32)
        self.loglikes_arcs = torch.zeros(
            self.nlanes, 8, device=dev, dtype=torch.float32)
        self.state_hash_idx = torch.zeros(
            self.nlanes, 8, device=dev, dtype=torch.int32)
        self.local_idx = torch.zeros(self.nlanes, 8, device=dev, dtype=torch.int32)
        self.extra_prev_prefix = torch.zeros(
            self.nlanes, 8, device=dev, dtype=torch.int32)
        self.block_sums_prefix = torch.zeros(
            self.nlanes, 8, 2, device=dev, dtype=torch.int32)
        self.main_q_info = torch.zeros(
            self.nlanes, 8, 2, device=dev, dtype=torch.int32)
        self.main_q_acoustic = torch.zeros(
            self.nlanes, 8, device=dev, dtype=torch.float32)
        self.main_q_extra_prev_tokens = torch.zeros(
            self.nlanes, 8, 2, device=dev, dtype=torch.int32)
        self.main_q_extra_and_acoustic = torch.zeros(
            self.nlanes, 8, 2, device=dev, dtype=torch.float32)
        self.arc_e_offsets = torch.tensor(
            [0, 1, 3, 4, 4, 4], device=dev, dtype=torch.int32)


def _warm_dec_init_hashmap(jit_fn, constants):
    w = _DecWs()
    block = constants["BLOCK"]
    grid = ((w.max_nlanes * w.hashmap_capacity + block - 1) // block,)
    jit_fn[grid](w.values_i32, w.values_u64, w.hashmap_ncols,
                 w.max_nlanes, w.hashmap_capacity, BLOCK=block)


def _warm_dec_init_lane(jit_fn, constants):
    w = _DecWs()
    jit_fn[(1,)](w.main_q_narcs_and_end, *w.scalars,
                 w.aux_q_state_and_cost, w.aux_q_info, 12.5, 3, 1.25)


def _warm_dec_init_decoding(jit_fn, constants):
    w = _DecWs()
    block = constants["BLOCK"]
    grid = ((5 + block - 1) // block, w.nlanes)
    jit_fn[grid](w.lane_counters, w.lane_stride_i32, 0, w.channel_counters,
                 w.channel_counters_f32, w.channel_stride_i32, 0, 2, 3, 4, 5,
                 w.main_q_state_and_cost, w.main_q_degrees_prefix_sum,
                 w.main_q_arc_offsets, 8, 8, 8, 0, w.nlanes, 12.5, BLOCK=block)


def _warm_dec_load_channels(jit_fn, constants):
    w = _DecWs()
    jit_fn[(w.nlanes,)](
        w.lane_counters, w.lane_stride_i32, 0, 2, 6, 9, 10, 12, 13,
        w.channel_counters, w.channel_counters_f32, w.channel_stride_i32,
        0, 2, 3, 4, 5, 4, w.nlanes)


def _warm_dec_save_channels(jit_fn, constants):
    w = _DecWs()
    jit_fn[(w.nlanes,)](
        w.lane_counters, w.lane_stride_i32, 0, 2, 6, 9, 10, 12,
        w.channel_counters, w.channel_counters_f32, w.channel_stride_i32,
        0, 2, 3, 4, 5, w.nlanes)


def _warm_dec_compute_lane_offsets(jit_fn, constants):
    w = _DecWs()
    jit_fn[(1,)](w.lane_counters, w.h_lane_counters, w.lane_stride_i32,
                 2, 7, 6, 14, 15, 16, w.nlanes, BLOCK=constants["BLOCK"])


def _warm_dec_concatenate(jit_fn, constants):
    w = _DecWs()
    block = constants["BLOCK"]
    if constants["ELEM_WORDS"] == 1:
        grid = ((4 + block - 1) // block, w.nlanes)
        jit_fn[grid](w.src_w1, w.dst_w1, w.lane_offsets, 8, 1, w.nlanes, 4,
                     ELEM_WORDS=1, BLOCK=block)
    else:
        grid = ((4 + block - 1) // block, w.nlanes)
        jit_fn[grid](w.src_w2, w.dst_w2, w.lane_offsets, 8, 1, w.nlanes, 4,
                     ELEM_WORDS=2, BLOCK=block)


def _warm_dec_gbc1(jit_fn, constants):
    w = _DecWs()
    grid = ((8 + 255) // 256, w.nlanes)
    jit_fn[grid](w.lane_counters, w.channel_counters, w.channel_counters_i64,
                 w.main_q_state_and_cost, w.final_costs, w.lane_stride_i32, 0,
                 18, w.channel_stride_i32, 0, 6, 8, 8, 16, 0.0, 8, w.nlanes,
                 USE_FINAL_PROBS=constants["USE_FINAL_PROBS"], BLOCK=256)


def _warm_dec_gbc2(jit_fn, constants):
    w = _DecWs()
    grid = ((8 + 255) // 256, w.nlanes)
    jit_fn[grid](w.lane_counters, w.channel_counters, w.channel_counters_i64,
                 w.main_q_state_and_cost, w.final_costs, w.final_tokens,
                 w.lane_stride_i32, 0, 16, 18, 19, w.channel_stride_i32, 0, 3,
                 6, 8, 8, 8, 16, 10.0, 0.0, 8, w.nlanes,
                 USE_FINAL_PROBS=constants["USE_FINAL_PROBS"], BLOCK=256)


def _warm_dec_gbc3(jit_fn, constants):
    w = _DecWs()
    jit_fn[(w.nlanes,)](w.lane_counters, w.h_lane_counters,
                        w.lane_stride_i32, 12, 14, 15, w.nlanes)


def _warm_dec_histogram(jit_fn, constants):
    w = _DecWs()
    grid = ((8 + 255) // 256, w.nlanes)
    jit_fn[grid](w.lane_counters, w.lane_counters_u8, w.main_q_hist,
                 w.aux_q_hist, w.histograms, w.lane_stride_i32, 0, 5, 2, 73,
                 8, 9, 10, 8, 8, 256, 2, 8, w.nlanes,
                 USE_AUX_Q=constants["USE_AUX_Q"], BLOCK=256)


def _warm_dec_update_beam(jit_fn, constants):
    w = _DecWs()
    jit_fn[(w.nlanes,)](w.lane_counters, w.lane_counters_u8, w.histograms,
                        w.lane_stride_i32, 73, 12, 13, 15, 11, 8, 10, 256, 2,
                        w.nlanes, BLOCK=256)


def _warm_dec_reset_frame(jit_fn, constants):
    w = _DecWs()
    jit_fn[(w.nlanes,)](
        w.lane_counters, w.lane_counters_u8, w.channel_counters,
        w.main_q_state_and_cost, w.arc_weights, w.arc_pdf, w.arc_offsets,
        w.loglikes, w.histograms, w.lane_stride_i32, 0, 2, 3, 4, 9, 8, 11, 12,
        13, 15, 19, 73, w.channel_stride_i32, 5, 8, 256, 17, 16, 16, 8, 12.5,
        1.1, w.nlanes, BLOCK=256)


def _warm_dec_post_expand(jit_fn, constants):
    w = _DecWs()
    jit_fn[(w.nlanes,)](
        w.lane_counters, w.h_lane_counters, w.lane_stride_i32, 5, 8, 4, 3, 2,
        3, 9, 10, 6, 9, 11, 12, 13, 15, 8, 9, 10, 4, w.nlanes,
        IS_EMITTING=constants["IS_EMITTING"])


def _warm_dec_post_contract(jit_fn, constants):
    w = _DecWs()
    jit_fn[(w.nlanes,)](w.lane_counters, w.h_lane_counters,
                        w.lane_stride_i32, 2, 8, 7, w.nlanes)


def _warm_dec_nonemitting(jit_fn, constants):
    w = _DecWs()
    grid = ((8 + 255) // 256, w.nlanes)
    jit_fn[grid](
        w.lane_counters_arcs, w.main_q_state_and_cost_arcs,
        w.main_q_degrees_prefix_sum_arcs, w.main_q_arc_offsets_arcs,
        w.main_q_acoustic_arcs, w.main_q_info_arcs,
        w.aux_q_state_and_cost_arcs, w.aux_q_info_arcs, w.arc_ne_offsets,
        w.lane_stride_i32, 0, 2, 3, 4, 5, 7, 8, 8, 8, 8, 8, 8, 8,
        w.arc_ne_offsets.numel(), 8, 8, w.nlanes, BLOCK=256)


def _warm_dec_expand_arcs(jit_fn, constants):
    w = _DecWs()
    grid = ((8 + 255) // 256, w.nlanes)
    jit_fn[grid](
        w.lane_counters_arcs, w.main_q_state_and_cost_arcs,
        w.main_q_degrees_prefix_sum_arcs, w.main_q_arc_offsets_arcs,
        w.aux_q_state_and_cost_arcs, w.aux_q_info_arcs, w.arc_nextstates,
        w.arc_weights, w.arc_pdf_ids, w.loglikes_arcs, w.lane_stride_i32,
        0, 2, 5, 6, 4, 7, 8, 3, 9, 8, 8, 8, 8, 8, w.arc_nextstates.numel(),
        w.arc_weights.numel(), w.arc_pdf_ids.numel(),
        w.loglikes_arcs.shape[1], 8, 8, w.nlanes,
        IS_EMITTING=constants["IS_EMITTING"], BLOCK=256)


def _warm_dec_fill_hashmap(jit_fn, constants):
    w = _DecWs()
    grid = ((8 + 255) // 256, w.nlanes)
    jit_fn[grid](
        w.lane_counters, w.channel_counters, w.main_q_state_and_cost,
        w.state_hash_idx, w.local_idx, w.values_i32, w.values_u64,
        w.lane_stride_i32, 0, 2, 11, 15, 19, 9, w.channel_stride_i32, 7, 8, 8,
        8, w.hashmap_ncols, w.hashmap_capacity, 8, w.nlanes, BLOCK=256)


def _warm_dec_emit_prep1(jit_fn, constants):
    w = _DecWs()
    grid = ((8 + 255) // 256, w.nlanes)
    jit_fn[grid](
        w.lane_counters, w.main_q_state_and_cost, w.main_q_arc_offsets,
        w.main_q_degrees_prefix_sum, w.extra_prev_prefix,
        w.block_sums_prefix, w.state_hash_idx, w.values_i32, w.values_u64,
        w.arc_e_offsets, w.final_costs, w.lane_stride_i32, 0, 2, 15, 12, 8, 8,
        8, 8, 8, 8, w.hashmap_ncols, w.arc_e_offsets.numel(),
        w.final_costs.numel(), 0.0, 8, w.nlanes, BLOCK=256)


def _warm_dec_emit_prep2(jit_fn, constants):
    w = _DecWs()
    jit_fn[(w.nlanes,)](w.lane_counters, w.block_sums_prefix,
                        w.lane_stride_i32, 2, 6, 8, w.nlanes,
                        BLOCK=constants["BLOCK"])


def _warm_dec_emit_prep3(jit_fn, constants):
    w = _DecWs()
    grid = ((8 + 255) // 256, w.nlanes)
    jit_fn[grid](
        w.lane_counters, w.main_q_degrees_prefix_sum, w.extra_prev_prefix,
        w.block_sums_prefix, w.state_hash_idx, w.values_u64,
        w.lane_stride_i32, 0, 2, 8, 8, 8, 8, w.hashmap_ncols, 8, w.nlanes,
        BLOCK=256)


def _warm_dec_emit_prep4(jit_fn, constants):
    w = _DecWs()
    grid = ((8 + 255) // 256, w.nlanes)
    jit_fn[grid](
        w.lane_counters, w.main_q_state_and_cost, w.main_q_info,
        w.main_q_acoustic, w.main_q_extra_prev_tokens,
        w.main_q_extra_and_acoustic, w.local_idx, w.state_hash_idx,
        w.values_i32, w.values_u64, w.lane_stride_i32, 0, 2, 10, 8, 8, 8, 8,
        8, 8, 8, w.hashmap_ncols, 8, w.nlanes, BLOCK=256)


def _warm_dec_clear_hashmap(jit_fn, constants):
    w = _DecWs()
    grid = ((8 + 255) // 256, w.nlanes)
    jit_fn[grid](w.lane_counters, w.state_hash_idx, w.values_i32,
                 w.values_u64, w.lane_stride_i32, 2, 8, w.hashmap_ncols, 8,
                 w.nlanes, BLOCK=256)


def _dec_map_assignments(abi_params, kernel_arg_names):
    """Map ABI params to kernel arg fields (ABI order == kernel arg order).

    Special cases: the bridge receives ONE void* hashmap_values param but the
    kernels take it twice (int32 + int64 views of the same buffer); and
    max_main_q_end / elem_words / use_final_probs / use_aux_q / is_emitting
    are ABI-only (grid / variant-select inputs, not kernel args).
    """
    dropped = {"max_main_q_end", "elem_words", "use_final_probs",
               "use_aux_q", "is_emitting"}
    assignments = []
    ki = 0
    for ctype, pname in abi_params:
        if ctype == "CUstream" or pname in dropped:
            continue
        kaname = kernel_arg_names[ki]
        if kaname == "hashmap_values_i32":
            assignments.append((f"arg{ki}", f"(int32_t*){pname}"))
            assignments.append((f"arg{ki + 1}", f"(int64_t*){pname}"))
            ki += 2
        elif kaname == "hashmap_values_u64":
            assignments.append((f"arg{ki}", f"(int64_t*){pname}"))
            ki += 1
        else:
            if kaname != pname:
                raise RuntimeError(
                    f"decoder ABI/kernel arg mismatch: abi={pname} "
                    f"kernel={kaname}")
            assignments.append((f"arg{ki}", pname))
            ki += 1
    if ki != len(kernel_arg_names):
        raise RuntimeError(
            f"decoder arg mapping incomplete: {ki} mapped, "
            f"{len(kernel_arg_names)} kernel args")
    return assignments


# (abi_name, guard, grid_code, variant_select-expr)
_DEC_ABI_META = {
    "init_hashmap": (
        "max_nlanes <= 0 || hashmap_capacity <= 0",
        "const int gridX = max_nlanes * hashmap_capacity;\n"
        "  const int gridY = 1;\n  const int gridZ = 1;", None),
    "initialize_initial_lane": (
        None,
        "const int gridX = 1;\n  const int gridY = 1;\n  const int gridZ = 1;",
        None),
    "init_decoding_on_device": (
        "nlanes <= 0 || max_main_q_end <= 0",
        "const int gridX = max_main_q_end;\n"
        "  const int gridY = nlanes;\n  const int gridZ = 1;", None),
    "load_channels_state_in_lanes": (
        "nlanes <= 0",
        "const int gridX = nlanes;\n  const int gridY = 1;\n"
        "  const int gridZ = 1;", None),
    "save_channels_state_from_lanes": (
        "nlanes <= 0",
        "const int gridX = nlanes;\n  const int gridY = 1;\n"
        "  const int gridZ = 1;", None),
    "compute_lane_offsets": (
        "nlanes <= 0",
        "const int gridX = 1;\n  const int gridY = 1;\n"
        "  const int gridZ = 1;", None),
    "concatenate_lanes_data": (
        "nlanes <= 0 || max_vec_size <= 0",
        "const int cblk = (elem_words == 2) ? 1 : 256;\n"
        "  const int gridX = (max_vec_size + cblk - 1) / cblk;\n"
        "  const int gridY = nlanes;\n  const int gridZ = 1;",
        "((elem_words == 2) ? 1 : 0)"),
    "get_best_cost_step1": (
        "nlanes <= 0 || q_limit <= 0",
        "const int gridX = (q_limit + 255) / 256;\n"
        "  const int gridY = nlanes;\n  const int gridZ = 1;",
        "(use_final_probs ? 1 : 0)"),
    "get_best_cost_step2": (
        "nlanes <= 0 || q_limit <= 0",
        "const int gridX = (q_limit + 255) / 256;\n"
        "  const int gridY = nlanes;\n  const int gridZ = 1;",
        "(use_final_probs ? 1 : 0)"),
    "get_best_cost_step3": (
        "nlanes <= 0",
        "const int gridX = nlanes;\n  const int gridY = 1;\n"
        "  const int gridZ = 1;", None),
    "compute_costs_histogram": (
        "nlanes <= 0 || q_limit <= 0",
        "const int gridX = (q_limit + 255) / 256;\n"
        "  const int gridY = nlanes;\n  const int gridZ = 1;",
        "(use_aux_q ? 1 : 0)"),
    "update_beam_using_histogram": (
        "nlanes <= 0",
        "const int gridX = nlanes;\n  const int gridY = 1;\n"
        "  const int gridZ = 1;", None),
    "reset_for_frame_and_estimate_cutoff": (
        "nlanes <= 0",
        "const int gridX = nlanes;\n  const int gridY = 1;\n"
        "  const int gridZ = 1;", None),
    "post_expand": (
        "nlanes <= 0",
        "const int gridX = nlanes;\n  const int gridY = 1;\n"
        "  const int gridZ = 1;",
        "(is_emitting ? 0 : 1)"),
    "post_contract_and_preprocess": (
        "nlanes <= 0",
        "const int gridX = nlanes;\n  const int gridY = 1;\n"
        "  const int gridZ = 1;", None),
    "nonemitting_preprocess_and_contract": (
        "nlanes <= 0 || q_limit <= 0",
        "const int gridX = (q_limit + 255) / 256;\n"
        "  const int gridY = nlanes;\n  const int gridZ = 1;", None),
    "expand_arcs": (
        "nlanes <= 0 || q_limit <= 0",
        "const int gridX = (q_limit + 255) / 256;\n"
        "  const int gridY = nlanes;\n  const int gridZ = 1;",
        "(is_emitting ? 0 : 1)"),
    "fill_hashmap_with_main_q": (
        "nlanes <= 0 || q_limit <= 0",
        "const int gridX = (q_limit + 255) / 256;\n"
        "  const int gridY = nlanes;\n  const int gridZ = 1;", None),
    "emitting_preprocess_step1": (
        "nlanes <= 0 || q_limit <= 0",
        "const int gridX = (q_limit + 255) / 256;\n"
        "  const int gridY = nlanes;\n  const int gridZ = 1;", None),
    "emitting_preprocess_step2": (
        "nlanes <= 0",
        "const int gridX = nlanes;\n  const int gridY = 1;\n"
        "  const int gridZ = 1;", None),
    "emitting_preprocess_step3": (
        "nlanes <= 0 || q_limit <= 0",
        "const int gridX = (q_limit + 255) / 256;\n"
        "  const int gridY = nlanes;\n  const int gridZ = 1;", None),
    "emitting_preprocess_step4": (
        "nlanes <= 0 || q_limit <= 0",
        "const int gridX = (q_limit + 255) / 256;\n"
        "  const int gridY = nlanes;\n  const int gridZ = 1;", None),
    "clear_hashmap": (
        "nlanes <= 0 || q_limit <= 0",
        "const int gridX = (q_limit + 255) / 256;\n"
        "  const int gridY = nlanes;\n  const int gridZ = 1;", None),
}

# variant tuples in fixed order (index order = ABI variant base offsets):
# (jit_fn, entry_name, stub_suffix, constants, warmup, sig_key)
_DEC_VARIANTS = [
    (init_hashmap_kernel, "init_hashmap_kernel", "b1", {"BLOCK": 1},
     _warm_dec_init_hashmap, "init_hashmap_kernel"),
    (initialize_initial_lane_kernel, "initialize_initial_lane_kernel", "s0",
     {}, _warm_dec_init_lane, "initialize_initial_lane_kernel"),
    (init_decoding_on_device_kernel, "init_decoding_on_device_kernel", "b1",
     {"BLOCK": 1}, _warm_dec_init_decoding, "init_decoding_on_device_kernel"),
    (load_channels_state_in_lanes_kernel,
     "load_channels_state_in_lanes_kernel", "s0", {},
     _warm_dec_load_channels, "load_channels_state_in_lanes_kernel"),
    (save_channels_state_from_lanes_kernel,
     "save_channels_state_from_lanes_kernel", "s0", {},
     _warm_dec_save_channels, "save_channels_state_from_lanes_kernel"),
    (compute_lane_offsets_kernel, "compute_lane_offsets_kernel", "b1024",
     {"BLOCK": 1024}, _warm_dec_compute_lane_offsets,
     "compute_lane_offsets_kernel"),
    (concatenate_lanes_data_kernel, "concatenate_lanes_data_kernel", "w1",
     {"ELEM_WORDS": 1, "BLOCK": 256}, _warm_dec_concatenate,
     "concatenate_lanes_data_kernel_w1"),
    (concatenate_lanes_data_kernel, "concatenate_lanes_data_kernel", "w2",
     {"ELEM_WORDS": 2, "BLOCK": 1}, _warm_dec_concatenate,
     "concatenate_lanes_data_kernel_w2"),
    (get_best_cost_step1_kernel, "get_best_cost_step1_kernel", "uf0",
     {"USE_FINAL_PROBS": False, "BLOCK": 256}, _warm_dec_gbc1,
     "get_best_cost_step1_kernel_false"),
    (get_best_cost_step1_kernel, "get_best_cost_step1_kernel", "uf1",
     {"USE_FINAL_PROBS": True, "BLOCK": 256}, _warm_dec_gbc1,
     "get_best_cost_step1_kernel_true"),
    (get_best_cost_step2_kernel, "get_best_cost_step2_kernel", "uf0",
     {"USE_FINAL_PROBS": False, "BLOCK": 256}, _warm_dec_gbc2,
     "get_best_cost_step2_kernel_false"),
    (get_best_cost_step2_kernel, "get_best_cost_step2_kernel", "uf1",
     {"USE_FINAL_PROBS": True, "BLOCK": 256}, _warm_dec_gbc2,
     "get_best_cost_step2_kernel_true"),
    (get_best_cost_step3_kernel, "get_best_cost_step3_kernel", "s0", {},
     _warm_dec_gbc3, "get_best_cost_step3_kernel"),
    (compute_costs_histogram_kernel, "compute_costs_histogram_kernel", "main",
     {"USE_AUX_Q": False, "BLOCK": 256}, _warm_dec_histogram,
     "compute_costs_histogram_kernel_main"),
    (compute_costs_histogram_kernel, "compute_costs_histogram_kernel", "aux",
     {"USE_AUX_Q": True, "BLOCK": 256}, _warm_dec_histogram,
     "compute_costs_histogram_kernel_aux"),
    (update_beam_using_histogram_kernel, "update_beam_using_histogram_kernel",
     "b256", {"BLOCK": 256}, _warm_dec_update_beam,
     "update_beam_using_histogram_kernel"),
    (reset_for_frame_and_estimate_cutoff_kernel,
     "reset_for_frame_and_estimate_cutoff_kernel", "b256", {"BLOCK": 256},
     _warm_dec_reset_frame, "reset_for_frame_and_estimate_cutoff_kernel"),
    (post_expand_kernel, "post_expand_kernel", "emit",
     {"IS_EMITTING": True}, _warm_dec_post_expand,
     "post_expand_kernel_emit"),
    (post_expand_kernel, "post_expand_kernel", "nonemit",
     {"IS_EMITTING": False}, _warm_dec_post_expand,
     "post_expand_kernel_nonemit"),
    (post_contract_and_preprocess_kernel,
     "post_contract_and_preprocess_kernel", "s0", {},
     _warm_dec_post_contract, "post_contract_and_preprocess_kernel"),
    (nonemitting_preprocess_and_contract_kernel,
     "nonemitting_preprocess_and_contract_kernel", "b256", {"BLOCK": 256},
     _warm_dec_nonemitting, "nonemitting_preprocess_and_contract_kernel"),
    (expand_arcs_kernel, "expand_arcs_kernel", "emit",
     {"IS_EMITTING": True, "BLOCK": 256}, _warm_dec_expand_arcs,
     "expand_arcs_kernel_emit"),
    (expand_arcs_kernel, "expand_arcs_kernel", "nonemit",
     {"IS_EMITTING": False, "BLOCK": 256}, _warm_dec_expand_arcs,
     "expand_arcs_kernel_nonemit"),
    (fill_hashmap_with_main_q_kernel, "fill_hashmap_with_main_q_kernel",
     "b256", {"BLOCK": 256}, _warm_dec_fill_hashmap,
     "fill_hashmap_with_main_q_kernel"),
    (emitting_preprocess_step1_kernel, "emitting_preprocess_step1_kernel",
     "b256", {"BLOCK": 256}, _warm_dec_emit_prep1,
     "emitting_preprocess_step1_kernel"),
    (emitting_preprocess_step2_kernel, "emitting_preprocess_step2_kernel",
     "b256", {"BLOCK": 256}, _warm_dec_emit_prep2,
     "emitting_preprocess_step2_kernel"),
    (emitting_preprocess_step3_kernel, "emitting_preprocess_step3_kernel",
     "b256", {"BLOCK": 256}, _warm_dec_emit_prep3,
     "emitting_preprocess_step3_kernel"),
    (emitting_preprocess_step4_kernel, "emitting_preprocess_step4_kernel",
     "b256", {"BLOCK": 256}, _warm_dec_emit_prep4,
     "emitting_preprocess_step4_kernel"),
    (clear_hashmap_kernel, "clear_hashmap_kernel", "b256", {"BLOCK": 256},
     _warm_dec_clear_hashmap, "clear_hashmap_kernel"),
]

# which variant indices each ABI function dispatches over (must match the
# variant_select expressions above)
_DEC_ABI_VARIANTS = {
    "init_hashmap": [0],
    "initialize_initial_lane": [1],
    "init_decoding_on_device": [2],
    "load_channels_state_in_lanes": [3],
    "save_channels_state_from_lanes": [4],
    "compute_lane_offsets": [5],
    "concatenate_lanes_data": [6, 7],
    "get_best_cost_step1": [8, 9],
    "get_best_cost_step2": [10, 11],
    "get_best_cost_step3": [12],
    "compute_costs_histogram": [13, 14],
    "update_beam_using_histogram": [15],
    "reset_for_frame_and_estimate_cutoff": [16],
    "post_expand": [17, 18],
    "post_contract_and_preprocess": [19],
    "nonemitting_preprocess_and_contract": [20],
    "expand_arcs": [21, 22],
    "fill_hashmap_with_main_q": [23],
    "emitting_preprocess_step1": [24],
    "emitting_preprocess_step2": [25],
    "emitting_preprocess_step3": [26],
    "emitting_preprocess_step4": [27],
    "clear_hashmap": [28],
}


def build_cuda_decoder_specs():
    # exact ABI param lists come straight from the header template
    header = (Path(__file__).resolve().parent / "header_templates" /
              "cudadecoder" / "triton_cuda_decoder.h").read_text(
                  encoding="utf-8")
    abi_params = {}
    for match in re.finditer(
            r"void\s+(triton_decoder_\w+)\s*\((.*?)\)\s*;", header,
            re.DOTALL):
        name = match.group(1)
        if name.endswith("_init"):
            continue
        raw = " ".join(match.group(2).split())
        params = []
        for item in raw.split(","):
            item = item.strip()
            if not item:
                continue
            ctype, pname = item.rsplit(" ", 1)
            params.append((ctype, pname))
        abi_params[name[len("triton_decoder_"):]] = params

    variants = []
    for jit_fn, entry, suffix, constants, warmup, sig_key in _DEC_VARIANTS:
        variants.append(VariantSpec(
            jit_fn, entry, suffix, constants, _dec_sig(sig_key, jit_fn,
                                                       constants), warmup))

    abi_specs = []
    for abi_name, idxs in _DEC_ABI_VARIANTS.items():
        if abi_name not in abi_params:
            raise RuntimeError(f"decoder ABI fn missing from header: {abi_name}")
        params = abi_params[abi_name]
        guard, grid_code, select = _DEC_ABI_META[abi_name]
        base = idxs[0]
        kernel_args = [
            a for a in variants[base].jit_fn.arg_names
            if a not in variants[base].constants
        ]
        sig = _dec_sig(_DEC_VARIANTS[base][5], variants[base].jit_fn,
                       variants[base].constants)
        select_code = None
        if select is not None:
            select_code = f"const int kIdx = {base} + ({select});"
        # Emit triton_decoder_<name> ABI symbols (NOT triton_<name>): the
        # bridge CABI .so, the generated triton_cuda_decoder.h header and the
        # kaldi cuda-decoder-kernels.cu call sites all use the triton_decoder_
        # prefix, so the npu_rt .so must keep it to stay a drop-in replacement
        # for the C++ link path.  Unprefixed lookups above stay as-is.
        abi_specs.append(AbiSpec(
            f"decoder_{abi_name}", params, "cuda_decoder", grid_code,
            _dec_map_assignments(params, kernel_args),
            _fields_of(sig), variant_index=base, variant_select=select_code,
            guard=guard))
    return variants, abi_specs


# ===========================================================================
# Remaining module conversions (2026-11-30, second wave): 12 modules from the
# PROGRESS_ASCEND.md 27-module table that were still on the legacy 4-layer
# path.  ABI parameter contracts come from header_templates/ (the headers the
# bridge compilers emit); warmups/grid formulas mirror the per-module bridge
# compile scripts and dispatch-test input construction.
# ===========================================================================

from kernels.cudamatrix.add_diag_vec_mat import (  # noqa: E402
    add_diag_vec_mat_kernel_f32,
)
from kernels.cudamatrix.grad_ops import (  # noqa: E402
    diff_group_pnorm_kernel_f32,
    diff_normalize_per_row_kernel_f32,
)
from kernels.cudamatrix.training_ops import (  # noqa: E402
    set_bias_params_kernel_f32,
    regularize_l1_kernel_f32,
    find_row_max_id_kernel_f32,
)
from kernels.cudafeat.batched_cmvn import (  # noqa: E402
    batched_compute_cmvn_stats_kernel_f32,
    batched_apply_cmvn_kernel_f32,
)

GRID_16x16_RC = ("const int gridX = (rows + 15) / 16;\n"
                 "  const int gridY = (cols + 15) / 16;\n"
                 "  const int gridZ = 1;")


# ---------------------------------------------------------------------------
# add_diag_vec_mat (1 ABI function)
# ---------------------------------------------------------------------------

SIG_ADD_DIAG_VEC_MAT = {0: "*fp32", 1: "*fp32", 2: "*fp32", 3: "fp32",
                        4: "fp32", 5: "i32", 6: "i32", 7: "i32", 8: "i32",
                        9: "i32"}


def _warm_add_diag_vec_mat(jit_fn, constants):
    rows, cols = 64, 64
    mat = torch.randn(rows, cols, device="npu")
    # over-allocated so the non-1 col stride stays in bounds
    mat2 = torch.randn(rows, cols * 2, device="npu")
    vec = torch.randn(rows, device="npu")
    block = constants["BLOCK"]
    jit_fn[((rows * cols + block - 1) // block,)](
        mat, mat2, vec, 1.0, 1.0, rows, cols, cols, cols * 2, 2, **constants)


def build_add_diag_vec_mat_specs():
    variants = [VariantSpec(
        add_diag_vec_mat_kernel_f32, "add_diag_vec_mat_kernel_f32", "bm32bn32",
        {"BLOCK": 1024}, SIG_ADD_DIAG_VEC_MAT, _warm_add_diag_vec_mat)]
    abi = [AbiSpec(
        "add_diag_vec_mat_f32",
        [("float*", "mat"), ("const float*", "mat2"), ("const float*", "vec"),
         ("float", "alpha"), ("float", "beta"), ("int", "rows"),
         ("int", "cols"), ("int", "mat_stride"), ("int", "mat2_row_stride"),
         ("int", "mat2_col_stride"), STREAM],
        "add_diag_vec_mat",
        # flat 1-D grid like the CUDA original and the JIT launcher
        ("const int gridX = (rows * cols + 1023) / 1024;\n"
         "  const int gridY = 1;\n  const int gridZ = 1;"),
        [("arg0", "mat"), ("arg1", "const_cast<float*>(mat2)"),
         ("arg2", "const_cast<float*>(vec)"), ("arg3", "alpha"),
         ("arg4", "beta"), ("arg5", "rows"), ("arg6", "cols"),
         ("arg7", "mat_stride"), ("arg8", "mat2_row_stride"),
         ("arg9", "mat2_col_stride")],
        _fields_of(SIG_ADD_DIAG_VEC_MAT), variant_index=0,
        guard="rows <= 0 || cols <= 0")]
    return variants, abi


# ---------------------------------------------------------------------------
# grad_ops (2 ABI functions)
# ---------------------------------------------------------------------------

SIG_DIFF_GROUP_PNORM = {0: "*fp32", 1: "*fp32", 2: "*fp32", 3: "*fp32",
                        4: "i32", 5: "i32", 6: "i32", 7: "i32", 8: "i32",
                        9: "i32", 10: "i32", 11: "fp32"}
SIG_DIFF_NORMALIZE = {0: "*fp32", 1: "*fp32", 2: "*fp32", 3: "i32", 4: "i32",
                      5: "i32", 6: "i32", 7: "i32", 8: "fp32", 9: "i32",
                      10: "i32"}


def _warm_diff_group_pnorm(jit_fn, constants):
    rows, cols, group_size = 64, 128, 16
    num_groups = cols // group_size
    iv = torch.randn(rows, cols, device="npu")
    ov = torch.randn(rows, num_groups, device="npu").abs() + 0.5
    od = torch.randn(rows, num_groups, device="npu")
    out = torch.zeros_like(iv)
    jit_fn[(4, 2)](out, iv, ov, od, rows, cols, out.stride(0), iv.stride(0),
                   ov.stride(0), od.stride(0), group_size, 2.0, **constants)


def _warm_diff_normalize_per_row(jit_fn, constants):
    rows, cols = 8, 256
    iv = torch.randn(rows, cols, device="npu")
    od = torch.randn(rows, cols, device="npu")
    out = torch.randn(rows, cols, device="npu")
    jit_fn[(rows,)](out, iv, od, rows, cols, out.stride(0), iv.stride(0),
                    od.stride(0), 1.0, 0, 0, **constants)


def build_grad_ops_specs():
    variants = [VariantSpec(
        diff_group_pnorm_kernel_f32, "diff_group_pnorm_kernel_f32", "bm32bn32",
        {"BLOCK_M": 32, "BLOCK_N": 32}, SIG_DIFF_GROUP_PNORM,
        _warm_diff_group_pnorm)]
    abi = [AbiSpec(
        "diff_group_pnorm_f32",
        [("float*", "id"), ("const float*", "iv"), ("const float*", "ov"),
         ("const float*", "od"), ("int", "rows"), ("int", "cols"),
         ("int", "id_stride"), ("int", "iv_stride"), ("int", "ov_stride"),
         ("int", "od_stride"), ("int", "group_size"), ("float", "power"),
         STREAM],
        "grad_ops",
        ("const int gridX = (cols + 31) / 32;\n"
         "  const int gridY = (rows + 31) / 32;\n  const int gridZ = 1;"),
        [("arg0", "id"), ("arg1", "const_cast<float*>(iv)"),
         ("arg2", "const_cast<float*>(ov)"), ("arg3", "const_cast<float*>(od)"),
         ("arg4", "rows"), ("arg5", "cols"), ("arg6", "id_stride"),
         ("arg7", "iv_stride"), ("arg8", "ov_stride"), ("arg9", "od_stride"),
         ("arg10", "group_size"), ("arg11", "power")],
        _fields_of(SIG_DIFF_GROUP_PNORM), variant_index=0,
        guard="rows <= 0 || cols <= 0")]
    variants.append(VariantSpec(
        diff_normalize_per_row_kernel_f32, "diff_normalize_per_row_kernel_f32",
        "bn256", {"BLOCK_N": 256}, SIG_DIFF_NORMALIZE,
        _warm_diff_normalize_per_row))
    abi.append(AbiSpec(
        "diff_normalize_per_row_f32",
        [("float*", "id"), ("const float*", "iv"), ("const float*", "od"),
         ("int", "rows"), ("int", "cols"), ("int", "id_stride"),
         ("int", "iv_stride"), ("int", "od_stride"), ("float", "target_rms"),
         ("int", "add_log_stddev"), ("int", "in_place"), STREAM],
        "grad_ops", GRID_ROWS,
        [("arg0", "id"), ("arg1", "const_cast<float*>(iv)"),
         ("arg2", "const_cast<float*>(od)"), ("arg3", "rows"),
         ("arg4", "cols"), ("arg5", "id_stride"), ("arg6", "iv_stride"),
         ("arg7", "od_stride"), ("arg8", "target_rms"),
         ("arg9", "add_log_stddev"), ("arg10", "in_place")],
        _fields_of(SIG_DIFF_NORMALIZE), variant_index=1,
        guard="rows <= 0 || cols <= 0"))
    return variants, abi


# ---------------------------------------------------------------------------
# training_ops (3 ABI functions)
# ---------------------------------------------------------------------------

SIG_SET_BIAS = {0: "*fp32", 1: "*fp32", 2: "fp32", 3: "fp32", 4: "fp32",
                5: "*i32", 6: "i32"}
SIG_REG_L1 = {0: "*fp32", 1: "*fp32", 2: "fp32", 3: "fp32", 4: "i32",
              5: "i32", 6: "i32", 7: "i32"}
SIG_FIND_ROW_MAX = {0: "*fp32", 1: "*fp32", 2: "*i32", 3: "i32", 4: "i32",
                    5: "i32"}


def _warm_set_bias_params(jit_fn, constants):
    dim = 256
    v = torch.randn(dim, device="npu")
    a = torch.rand(dim, device="npu")
    flag = torch.zeros(1, dtype=torch.int32, device="npu")
    jit_fn[(2,)](v, a, 0.05, 2.0, 128.0, flag, dim, **constants)


def _warm_regularize_l1(jit_fn, constants):
    rows, cols = 32, 64
    wei = torch.randn(rows, cols, device="npu")
    grad = torch.randn(rows, cols, device="npu")
    jit_fn[(2, 4)](wei, grad, 0.01, 0.01, rows, cols, cols, cols, **constants)


def _warm_find_row_max_id(jit_fn, constants):
    rows, cols = 16, 256
    mat = torch.randn(rows, cols, device="npu")
    vec_val = torch.zeros(rows, device="npu")
    vec_id = torch.zeros(rows, dtype=torch.int32, device="npu")
    jit_fn[(rows,)](mat, vec_val, vec_id, rows, cols, cols, **constants)


def build_training_ops_specs():
    variants = [VariantSpec(
        set_bias_params_kernel_f32, "set_bias_params_kernel_f32", "b128",
        {"BLOCK": 128}, SIG_SET_BIAS, _warm_set_bias_params)]
    abi = [AbiSpec(
        "set_bias_params_f32",
        [("float*", "v"), ("const float*", "a"), ("float", "param_1"),
         ("float", "param_2"), ("float", "param_3"), ("int*", "flag"),
         ("int", "dim"), STREAM],
        "training_ops",
        ("const int gridX = (dim + 127) / 128;\n"
         "  const int gridY = 1;\n  const int gridZ = 1;"),
        [("arg0", "v"), ("arg1", "const_cast<float*>(a)"), ("arg2", "param_1"),
         ("arg3", "param_2"), ("arg4", "param_3"), ("arg5", "flag"),
         ("arg6", "dim")],
        _fields_of(SIG_SET_BIAS), variant_index=0, guard="dim <= 0")]
    variants.append(VariantSpec(
        regularize_l1_kernel_f32, "regularize_l1_kernel_f32", "bm16bn16",
        {"BLOCK_M": 16, "BLOCK_N": 16}, SIG_REG_L1, _warm_regularize_l1))
    abi.append(AbiSpec(
        "regularize_l1_f32",
        [("float*", "wei"), ("float*", "grad"), ("float", "l1"),
         ("float", "lr"), ("int", "rows"), ("int", "cols"), ("int", "stride"),
         ("int", "grad_stride"), STREAM],
        "training_ops", GRID_16x16_RC,
        [("arg0", "wei"), ("arg1", "grad"), ("arg2", "l1"), ("arg3", "lr"),
         ("arg4", "rows"), ("arg5", "cols"), ("arg6", "stride"),
         ("arg7", "grad_stride")],
        _fields_of(SIG_REG_L1), variant_index=1,
        guard="rows <= 0 || cols <= 0"))
    variants.append(VariantSpec(
        find_row_max_id_kernel_f32, "find_row_max_id_kernel_f32", "bk128",
        {"BLOCK_K": 128}, SIG_FIND_ROW_MAX, _warm_find_row_max_id))
    abi.append(AbiSpec(
        "find_row_max_id_f32",
        [("const float*", "mat"), ("float*", "vec_val"),
         ("int32_t*", "vec_id"), ("int", "rows"), ("int", "cols"),
         ("int", "stride"), STREAM],
        "training_ops", GRID_ROWS,
        [("arg0", "const_cast<float*>(mat)"), ("arg1", "vec_val"),
         ("arg2", "vec_id"), ("arg3", "rows"), ("arg4", "cols"),
         ("arg5", "stride")],
        _fields_of(SIG_FIND_ROW_MAX), variant_index=2,
        guard="rows <= 0 || cols <= 0"))
    return variants, abi


# ---------------------------------------------------------------------------
# batched_cmvn (2 ABI functions)
# ---------------------------------------------------------------------------

SIG_BCMVN_STATS = {0: "*i32", 1: "*fp32", 2: "i32", 3: "i32", 4: "*fp32",
                   5: "i32", 6: "i32", 7: "i32", 8: "i32", 9: "i32",
                   10: "i32", 11: "i32"}
SIG_BCMVN_APPLY = {0: "*i32", 1: "*fp32", 2: "i32", 3: "i32", 4: "*fp32",
                   5: "i32", 6: "*fp32", 7: "i32", 8: "i32", 9: "i32",
                   10: "i32", 11: "i32", 12: "i32", 13: "i32", 14: "i32"}


def _bcmvn_common():
    feat_dim, chunk_size, scf, cmn_window = 8, 16, 4, 8
    num_frags = (chunk_size + cmn_window) // scf
    ldi, stridei, lds = feat_dim, chunk_size * feat_dim, feat_dim * num_frags * 2
    num_lanes = 2
    lanes = torch.tensor(
        [0, 0, 0, chunk_size, 0, 0, 0,
         1, 0, 0, chunk_size, 0, 0, 0],
        dtype=torch.int32, device="npu")
    in_data = torch.randn(num_lanes, chunk_size, ldi, device="npu")
    stats = torch.zeros(2, lds, device="npu")
    out = torch.zeros(num_lanes, chunk_size, ldi, device="npu")
    return (feat_dim, chunk_size, scf, cmn_window, num_frags, ldi, stridei,
            lds, num_lanes, lanes, in_data, stats, out)


def _warm_bcmvn_stats(jit_fn, constants):
    (feat_dim, chunk_size, scf, cmn_window, num_frags, ldi, stridei, lds,
     num_lanes, lanes, in_data, stats, _out) = _bcmvn_common()
    jit_fn[(feat_dim, num_lanes)](
        lanes, in_data, ldi, stridei, stats, lds, feat_dim, chunk_size, scf,
        cmn_window, num_frags, num_lanes, **constants)


def _warm_bcmvn_apply(jit_fn, constants):
    (feat_dim, chunk_size, scf, cmn_window, num_frags, ldi, stridei, lds,
     num_lanes, lanes, in_data, stats, out) = _bcmvn_common()
    jit_fn[(chunk_size, num_lanes)](
        lanes, in_data, ldi, stridei, stats, lds, out, ldi, stridei,
        cmn_window, feat_dim, chunk_size, scf, num_frags, num_lanes,
        **constants)


def build_batched_cmvn_specs():
    variants = [VariantSpec(
        batched_compute_cmvn_stats_kernel_f32,
        "batched_compute_cmvn_stats_kernel_f32", "bf128",
        {"BLOCK_FRAMES": 128}, SIG_BCMVN_STATS, _warm_bcmvn_stats)]
    abi = [AbiSpec(
        "batched_compute_cmvn_stats_f32",
        [("const int32_t*", "lanes_data"), ("const float*", "in_data"),
         ("int", "ldi"), ("int", "stridei"), ("float*", "stats_data"),
         ("int", "lds"), ("int", "feat_dim"), ("int", "chunk_size"),
         ("int", "stats_coarsening_factor"), ("int", "cmn_window"),
         ("int", "num_fragments"), ("int", "num_lanes"), STREAM],
        "batched_cmvn",
        ("const int gridX = feat_dim;\n"
         "  const int gridY = num_lanes;\n  const int gridZ = 1;"),
        [("arg0", "const_cast<int32_t*>(lanes_data)"),
         ("arg1", "const_cast<float*>(in_data)"), ("arg2", "ldi"),
         ("arg3", "stridei"), ("arg4", "stats_data"), ("arg5", "lds"),
         ("arg6", "feat_dim"), ("arg7", "chunk_size"),
         ("arg8", "stats_coarsening_factor"), ("arg9", "cmn_window"),
         ("arg10", "num_fragments"), ("arg11", "num_lanes")],
        _fields_of(SIG_BCMVN_STATS), variant_index=0,
        guard="num_lanes <= 0 || feat_dim <= 0")]
    variants.append(VariantSpec(
        batched_apply_cmvn_kernel_f32, "batched_apply_cmvn_kernel_f32",
        "bf64",
        {"var_norm": True, "mean_norm": True, "BLOCK_FEAT": 64},
        SIG_BCMVN_APPLY, _warm_bcmvn_apply))
    abi.append(AbiSpec(
        "batched_apply_cmvn_f32",
        [("const int32_t*", "lanes_data"), ("const float*", "in_data"),
         ("int", "ldi"), ("int", "stridei"), ("const float*", "stats_data"),
         ("int", "lds"), ("float*", "out_data"), ("int", "ldo"),
         ("int", "strideo"), ("int", "cmvn_window"), ("int", "feat_dim"),
         ("int", "chunk_size"), ("int", "stats_coarsening_factor"),
         ("int", "num_fragments"), ("int", "num_lanes"), STREAM],
        "batched_cmvn",
        ("const int gridX = chunk_size;\n"
         "  const int gridY = num_lanes;\n  const int gridZ = 1;"),
        [("arg0", "const_cast<int32_t*>(lanes_data)"),
         ("arg1", "const_cast<float*>(in_data)"), ("arg2", "ldi"),
         ("arg3", "stridei"), ("arg4", "const_cast<float*>(stats_data)"),
         ("arg5", "lds"), ("arg6", "out_data"), ("arg7", "ldo"),
         ("arg8", "strideo"), ("arg9", "cmvn_window"), ("arg10", "feat_dim"),
         ("arg11", "chunk_size"), ("arg12", "stats_coarsening_factor"),
         ("arg13", "num_fragments"), ("arg14", "num_lanes")],
        _fields_of(SIG_BCMVN_APPLY), variant_index=1,
        guard="num_lanes <= 0 || feat_dim <= 0 || chunk_size <= 0"))
    return variants, abi


# ---------------------------------------------------------------------------
# trace_and_diag (10 ABI functions)
# ---------------------------------------------------------------------------

SIG_TRACE_TRANS = {0: "*fp32", 1: "*fp32", 2: "*fp32", 3: "i32", 4: "i32",
                   5: "i32", 6: "i32"}
SIG_TRACE_MM = {0: "*fp32", 1: "*fp32", 2: "*fp32", 3: "i32", 4: "i32",
                5: "i32", 6: "i32"}
SIG_ADD_DIAG_MM = {0: "*fp32", 1: "*fp32", 2: "*fp32", 3: "fp32", 4: "fp32",
                   5: "i32", 6: "i32", 7: "i32", 8: "i32"}
SIG_SET_DIAG = {0: "*fp32", 1: "fp32", 2: "i32", 3: "i32", 4: "i32"}
SIG_PACKED = {0: "*fp32", 1: "fp32", 2: "i32"}
SIG_VEC_PACKED = {0: "*fp32", 1: "*fp32", 2: "i32"}


def _warm_trace_trans(jit_fn, constants):
    rows, cols = 32, 48
    A = torch.randn(rows, cols, device="npu")
    B = torch.randn(rows, cols, device="npu")
    result = torch.zeros(1, device="npu")
    grid = ((rows + constants["BLOCK_M"] - 1) // constants["BLOCK_M"],
            (cols + constants["BLOCK_N"] - 1) // constants["BLOCK_N"])
    jit_fn[grid](result, A, B, rows, cols, cols, cols, num_warps=1,
                 **constants)


def _warm_trace_mm(jit_fn, constants):
    A_rows, A_cols = 32, 48
    A = torch.randn(A_rows, A_cols, device="npu")
    B = torch.randn(A_cols, A_rows, device="npu")
    partial = torch.zeros(1, device="npu")
    grid = ((A_rows + constants["BLOCK_M"] - 1) // constants["BLOCK_M"],
            (A_cols + constants["BLOCK_K"] - 1) // constants["BLOCK_K"])
    jit_fn[grid](partial, A, B, A_rows, A_cols, A_cols, A_rows, num_warps=1,
                 **constants)


def _warm_MNT(jit_fn, constants):
    rows, cols = 32, 48
    v = torch.randn(rows, device="npu")
    M = torch.randn(rows, cols, device="npu")
    N = torch.randn(rows, cols, device="npu")
    jit_fn[(rows,)](v, M, N, 0.5, 0.25, rows, cols, M.stride(0),
                    N.stride(0), **constants)


def _warm_MTN(jit_fn, constants):
    rows, cols = 32, 48
    v = torch.randn(cols, device="npu")
    M = torch.randn(rows, cols, device="npu")
    N = torch.randn(rows, cols, device="npu")
    jit_fn[(cols,)](v, M, N, 0.5, 0.25, cols, rows, M.stride(0),
                    N.stride(0), **constants)


def _warm_MN(jit_fn, constants):
    out_dim, reduce_dim = 48, 32
    v = torch.randn(out_dim, device="npu")
    M = torch.randn(out_dim, reduce_dim, device="npu")
    N = torch.randn(reduce_dim, out_dim, device="npu")
    jit_fn[(out_dim,)](v, M, N, 0.5, 0.25, out_dim, reduce_dim, M.stride(0),
                       N.stride(0), **constants)


def _warm_set_diag(jit_fn, constants):
    rows, cols = 32, 48
    mat = torch.randn(rows, cols, device="npu")
    block = constants["BLOCK"]
    jit_fn[((min(rows, cols) + block - 1) // block,)](
        mat, 0.5, rows, cols, cols, **constants)


def _warm_packed(jit_fn, constants):
    dim = 48
    mat = torch.randn(dim * (dim + 1) // 2, device="npu")
    block = constants["BLOCK"]
    jit_fn[((dim + block - 1) // block,)](mat, 0.5, dim, **constants)


def _warm_vec_copy_packed(jit_fn, constants):
    dim = 48
    src = torch.randn(dim * (dim + 1) // 2, device="npu")
    dst = torch.zeros(dim, device="npu")
    block = constants["BLOCK"]
    jit_fn[((dim + block - 1) // block,)](dst, src, dim, **constants)


GRID_TRACE_TRANS = ("const int gridX = (rows + 7) / 8;\n"
                    "  const int gridY = (cols + 15) / 16;\n"
                    "  const int gridZ = 1;")
GRID_TRACE_MM = ("const int gridX = (A_rows + 7) / 8;\n"
                 "  const int gridY = (A_cols + 15) / 16;\n"
                 "  const int gridZ = 1;")
GRID_COLS = ("const int gridX = cols;\n  const int gridY = 1;\n"
             "  const int gridZ = 1;")
GRID_SET_DIAG = ("const int gridX = (std::min(rows, cols) + 63) / 64;\n"
                 "  const int gridY = 1;\n  const int gridZ = 1;")
GRID_DIM64 = ("const int gridX = (dim + 63) / 64;\n"
              "  const int gridY = 1;\n  const int gridZ = 1;")


def build_trace_diag_specs():
    variants = []
    abi = []

    def one(jit_fn, entry, suffix, constants, signature, warmup, abi_name,
           params, grid_code, assignments, guard):
        variants.append(VariantSpec(jit_fn, entry, suffix, constants,
                                    signature, warmup))
        abi.append(AbiSpec(abi_name, params, "trace_and_diag", grid_code,
                           assignments, _fields_of(signature),
                           variant_index=len(variants) - 1, guard=guard))

    one(trace_mat_mat_trans_kernel_f32, "trace_mat_mat_trans_kernel_f32",
        "bm8bn16", {"BLOCK_M": 8, "BLOCK_N": 16}, SIG_TRACE_TRANS,
        _warm_trace_trans, "trace_mat_mat_trans_f32",
        [("float*", "result"), ("const float*", "A"), ("const float*", "B"),
         ("int", "rows"), ("int", "cols"), ("int", "A_stride"),
         ("int", "B_stride"), STREAM],
        GRID_TRACE_TRANS,
        [("arg0", "result"), ("arg1", "const_cast<float*>(A)"),
         ("arg2", "const_cast<float*>(B)"), ("arg3", "rows"),
         ("arg4", "cols"), ("arg5", "A_stride"), ("arg6", "B_stride")],
        "rows <= 0 || cols <= 0")

    one(trace_mat_mat_kernel_f32, "trace_mat_mat_kernel_f32", "bm8bk16p3",
        {"BLOCK_M": 8, "BLOCK_K": 16, "PARTIAL_COLS": 3}, SIG_TRACE_MM,
        _warm_trace_mm, "trace_mat_mat_f32",
        [("float*", "result"), ("const float*", "A"), ("const float*", "B"),
         ("int", "A_rows"), ("int", "A_cols"), ("int", "A_stride"),
         ("int", "B_stride"), STREAM],
        GRID_TRACE_MM,
        [("arg0", "result"), ("arg1", "const_cast<float*>(A)"),
         ("arg2", "const_cast<float*>(B)"), ("arg3", "A_rows"),
         ("arg4", "A_cols"), ("arg5", "A_stride"), ("arg6", "B_stride")],
        "A_rows <= 0 || A_cols <= 0")

    one(add_diag_mat_mat_MNT_kernel_f32, "add_diag_mat_mat_MNT_kernel_f32",
        "bk64", {"BLOCK_K": 64}, SIG_ADD_DIAG_MM, _warm_MNT,
        "add_diag_mat_mat_MNT_f32",
        [("float*", "v"), ("const float*", "M"), ("const float*", "N"),
         ("float", "alpha"), ("float", "beta"), ("int", "rows"),
         ("int", "cols"), ("int", "M_stride"), ("int", "N_stride"), STREAM],
        GRID_ROWS,
        [("arg0", "v"), ("arg1", "const_cast<float*>(M)"),
         ("arg2", "const_cast<float*>(N)"), ("arg3", "alpha"),
         ("arg4", "beta"), ("arg5", "rows"), ("arg6", "cols"),
         ("arg7", "M_stride"), ("arg8", "N_stride")],
        "rows <= 0 || cols <= 0")

    one(add_diag_mat_mat_MTN_kernel_f32, "add_diag_mat_mat_MTN_kernel_f32",
        "bk64", {"BLOCK_K": 64}, SIG_ADD_DIAG_MM, _warm_MTN,
        "add_diag_mat_mat_MTN_f32",
        [("float*", "v"), ("const float*", "M"), ("const float*", "N"),
         ("float", "alpha"), ("float", "beta"), ("int", "cols"),
         ("int", "rows"), ("int", "M_stride"), ("int", "N_stride"), STREAM],
        GRID_COLS,
        [("arg0", "v"), ("arg1", "const_cast<float*>(M)"),
         ("arg2", "const_cast<float*>(N)"), ("arg3", "alpha"),
         ("arg4", "beta"), ("arg5", "cols"), ("arg6", "rows"),
         ("arg7", "M_stride"), ("arg8", "N_stride")],
        "rows <= 0 || cols <= 0")

    # MN: ABI (cols, rows) == kernel (out_dim, reduce_dim); one program per
    # output j -> gridX = cols (= out_dim).
    one(add_diag_mat_mat_MN_kernel_f32, "add_diag_mat_mat_MN_kernel_f32",
        "bk64", {"BLOCK_K": 64}, SIG_ADD_DIAG_MM, _warm_MN,
        "add_diag_mat_mat_MN_f32",
        [("float*", "v"), ("const float*", "M"), ("const float*", "N"),
         ("float", "alpha"), ("float", "beta"), ("int", "cols"),
         ("int", "rows"), ("int", "M_stride"), ("int", "N_stride"), STREAM],
        GRID_COLS,
        [("arg0", "v"), ("arg1", "const_cast<float*>(M)"),
         ("arg2", "const_cast<float*>(N)"), ("arg3", "alpha"),
         ("arg4", "beta"), ("arg5", "cols"), ("arg6", "rows"),
         ("arg7", "M_stride"), ("arg8", "N_stride")],
        "rows <= 0 || cols <= 0")

    one(set_diag_kernel_f32, "set_diag_kernel_f32", "b64", {"BLOCK": 64},
        SIG_SET_DIAG, _warm_set_diag, "set_diag_f32",
        [("float*", "mat"), ("float", "value"), ("int", "rows"),
         ("int", "cols"), ("int", "stride"), STREAM],
        GRID_SET_DIAG,
        [("arg0", "mat"), ("arg1", "value"), ("arg2", "rows"),
         ("arg3", "cols"), ("arg4", "stride")],
        "rows <= 0 || cols <= 0")

    one(set_diag_packed_kernel_f32, "set_diag_packed_kernel_f32", "b64",
        {"BLOCK": 64}, SIG_PACKED, _warm_packed, "set_diag_packed_f32",
        [("float*", "mat"), ("float", "value"), ("int", "dim"), STREAM],
        GRID_DIM64,
        [("arg0", "mat"), ("arg1", "value"), ("arg2", "dim")],
        "dim <= 0")

    one(add_diag_packed_kernel_f32, "add_diag_packed_kernel_f32", "b64",
        {"BLOCK": 64}, SIG_PACKED, _warm_packed, "add_diag_packed_f32",
        [("float*", "mat"), ("float", "value"), ("int", "dim"), STREAM],
        GRID_DIM64,
        [("arg0", "mat"), ("arg1", "value"), ("arg2", "dim")],
        "dim <= 0")

    one(scale_diag_packed_kernel_f32, "scale_diag_packed_kernel_f32", "b64",
        {"BLOCK": 64}, SIG_PACKED, _warm_packed, "scale_diag_packed_f32",
        [("float*", "mat"), ("float", "value"), ("int", "dim"), STREAM],
        GRID_DIM64,
        [("arg0", "mat"), ("arg1", "value"), ("arg2", "dim")],
        "dim <= 0")

    one(vec_copy_diag_from_packed_kernel_f32,
        "vec_copy_diag_from_packed_kernel_f32", "b64", {"BLOCK": 64},
        SIG_VEC_PACKED, _warm_vec_copy_packed,
        "vec_copy_diag_from_packed_f32",
        [("float*", "dst"), ("const float*", "src"), ("int", "dim"), STREAM],
        GRID_DIM64,
        [("arg0", "dst"), ("arg1", "const_cast<float*>(src)"),
         ("arg2", "dim")],
        "dim <= 0")

    return variants, abi


# ---------------------------------------------------------------------------
# indexed_ops (7 ABI functions)
# ---------------------------------------------------------------------------

SIG_MLOOKUP = {0: "*fp32", 1: "i32", 2: "i32", 3: "i32", 4: "*i32", 5: "i32",
               6: "*fp32"}
SIG_COMP_OBJ = {0: "*i32", 1: "i32", 2: "*fp32", 3: "i32", 4: "i32", 5: "i32",
                6: "*fp32", 7: "i32", 8: "i32", 9: "i32", 10: "*fp32"}
SIG_ADD_ELEMS = {0: "*fp32", 1: "i32", 2: "i32", 3: "i32", 4: "fp32",
                 5: "*i32", 6: "i32"}
SIG_ADD_IDX_VALS = {0: "i32", 1: "i32", 2: "i32", 3: "fp32", 4: "*i32",
                    5: "*fp32", 6: "i32", 7: "*fp32"}
SIG_ADD_TO_ELEMS = {0: "fp32", 1: "*fp32", 2: "i32", 3: "i32", 4: "i32",
                    5: "*i32"}
SIG_VEC_COPY_ELEMS = {0: "*fp32", 1: "i32", 2: "*fp32", 3: "i32", 4: "i32",
                      5: "*i32"}
SIG_SY_ADD_TR2 = {0: "fp32", 1: "fp32", 2: "*fp32", 3: "i32", 4: "i32",
                  5: "i32", 6: "*fp32", 7: "i32", 8: "i32", 9: "i32"}

EMPTY_CONSTS = {}


def _pack_matrix_elements(elems):
    """stride-3 int32 [row, col, weight_bits] like MatrixElement<float>."""
    import struct
    flat = []
    for row, col, weight in elems:
        bits = struct.unpack("<i", struct.pack("<f", weight))[0]
        flat.extend((row, col, bits))
    return torch.tensor(flat, dtype=torch.int32, device="npu")


def _warm_matrix_lookup(jit_fn, constants):
    rows, cols, size = 8, 12, 5
    data = torch.randn(rows, cols, device="npu")
    indices = torch.tensor([2, 0, 5, 1, 6, 4, 3, 2, 5, 7],
                           dtype=torch.int32, device="npu")
    out = torch.empty(size, device="npu")
    jit_fn[(size,)](data, rows, cols, cols, indices, size, out)


def _warm_comp_obj(jit_fn, constants):
    rows, cols, s = 8, 12, 5
    z = torch.rand(rows, cols, device="npu") + 0.1
    z2 = torch.randn(rows, cols, device="npu")
    t = torch.zeros(2, device="npu")
    x_data = _pack_matrix_elements(
        [(0, 1, 0.5), (2, 3, 1.5), (4, 5, 2.0), (6, 7, 0.25), (7, 11, 1.0)])
    jit_fn[(s,)](x_data, s, z, rows, cols, z.stride(0),
                 z2, rows, cols, z2.stride(0), t)


def _warm_matrix_add_elements(jit_fn, constants):
    rows, cols, num = 8, 12, 4
    data = torch.randn(rows, cols, device="npu")
    x_data = _pack_matrix_elements(
        [(0, 1, 0.5), (2, 3, 1.5), (4, 5, 2.0), (6, 7, 0.25)])
    jit_fn[(num,)](data, rows, cols, cols, 0.5, x_data, num)


def _warm_matrix_add_indexed_values(jit_fn, constants):
    rows, cols, s = 8, 12, 5
    data = torch.randn(rows, cols, device="npu")
    indices = torch.tensor([2, 0, 5, 1, 6, 4, 3, 2, 5, 7],
                           dtype=torch.int32, device="npu")
    x = torch.randn(s, device="npu")
    jit_fn[(s,)](rows, cols, cols, 0.5, indices, x, s, data)


def _warm_matrix_add_to_elements(jit_fn, constants):
    rows, cols = 8, 12
    mat = torch.randn(rows, cols, device="npu")
    elements = torch.tensor([0, 3, 5, -1, 2, 7, 4, 11],
                            dtype=torch.int32, device="npu")
    jit_fn[(rows,)](0.5, mat, rows, cols, cols, elements)


def _warm_vector_copy_elements(jit_fn, constants):
    dim, mat_stride = 8, 12
    src = torch.randn(dim, mat_stride, device="npu")
    data = torch.zeros(dim, device="npu")
    elements = torch.tensor([2, 0, 5, 1, 6, 4, 3, 2],
                            dtype=torch.int32, device="npu")
    jit_fn[(dim,)](data, dim, src, mat_stride, 0, elements)


def _warm_sy_add_tr2(jit_fn, constants):
    n = 8
    T = torch.tril(torch.randn(n, n, device="npu"))
    S = torch.randn(n, n, device="npu")
    jit_fn[(n * n,)](1.0, 0.5, T, n, n, n, S, n, n, n)


def build_indexed_ops_specs():
    variants = []
    abi = []

    def one(jit_fn, entry, signature, warmup, abi_name, params, grid_code,
            assignments, guard):
        variants.append(VariantSpec(jit_fn, entry, "v1", EMPTY_CONSTS,
                                    signature, warmup))
        abi.append(AbiSpec(abi_name, params, "indexed_ops", grid_code,
                           assignments, _fields_of(signature),
                           variant_index=len(variants) - 1, guard=guard))

    one(matrix_lookup_kernel_f32, "matrix_lookup_kernel_f32", SIG_MLOOKUP,
        _warm_matrix_lookup, "matrix_lookup_f32",
        [("const float*", "data"), ("int", "rows"), ("int", "cols"),
         ("int", "stride"), ("const int32_t*", "indices_data"),
         ("int", "indices_size"), ("float*", "output"), STREAM],
        ("const int gridX = indices_size;\n  const int gridY = 1;\n"
         "  const int gridZ = 1;"),
        [("arg0", "const_cast<float*>(data)"), ("arg1", "rows"),
         ("arg2", "cols"), ("arg3", "stride"),
         ("arg4", "const_cast<int32_t*>(indices_data)"),
         ("arg5", "indices_size"), ("arg6", "output")],
        "indices_size <= 0")

    one(comp_obj_deriv_kernel_f32, "comp_obj_deriv_kernel_f32", SIG_COMP_OBJ,
        _warm_comp_obj, "comp_obj_deriv_f32",
        [("const int32_t*", "x_data"), ("int", "s"), ("const float*", "z"),
         ("int", "z_rows"), ("int", "z_cols"), ("int", "z_stride"),
         ("float*", "z2"), ("int", "z2_rows"), ("int", "z2_cols"),
         ("int", "z2_stride"), ("float*", "t"), STREAM],
        ("const int gridX = s;\n  const int gridY = 1;\n"
         "  const int gridZ = 1;"),
        [("arg0", "const_cast<int32_t*>(x_data)"), ("arg1", "s"),
         ("arg2", "const_cast<float*>(z)"), ("arg3", "z_rows"),
         ("arg4", "z_cols"), ("arg5", "z_stride"), ("arg6", "z2"),
         ("arg7", "z2_rows"), ("arg8", "z2_cols"), ("arg9", "z2_stride"),
         ("arg10", "t")],
        "s <= 0")

    one(matrix_add_elements_kernel_f32, "matrix_add_elements_kernel_f32",
        SIG_ADD_ELEMS, _warm_matrix_add_elements, "matrix_add_elements_f32",
        [("float*", "data"), ("int", "rows"), ("int", "cols"),
         ("int", "stride"), ("float", "alpha"),
         ("const int32_t*", "x_data"), ("int", "num_elements"), STREAM],
        ("const int gridX = num_elements;\n  const int gridY = 1;\n"
         "  const int gridZ = 1;"),
        [("arg0", "data"), ("arg1", "rows"), ("arg2", "cols"),
         ("arg3", "stride"), ("arg4", "alpha"),
         ("arg5", "const_cast<int32_t*>(x_data)"), ("arg6", "num_elements")],
        "num_elements <= 0")

    one(matrix_add_indexed_values_kernel_f32,
        "matrix_add_indexed_values_kernel_f32", SIG_ADD_IDX_VALS,
        _warm_matrix_add_indexed_values, "matrix_add_indexed_values_f32",
        [("int", "rows"), ("int", "cols"), ("int", "stride"),
         ("float", "alpha"), ("const int32_t*", "indices_data"),
         ("const float*", "x"), ("int", "s"), ("float*", "data"), STREAM],
        ("const int gridX = s;\n  const int gridY = 1;\n"
         "  const int gridZ = 1;"),
        [("arg0", "rows"), ("arg1", "cols"), ("arg2", "stride"),
         ("arg3", "alpha"), ("arg4", "const_cast<int32_t*>(indices_data)"),
         ("arg5", "const_cast<float*>(x)"), ("arg6", "s"), ("arg7", "data")],
        "s <= 0")

    one(matrix_add_to_elements_kernel_f32, "matrix_add_to_elements_kernel_f32",
        SIG_ADD_TO_ELEMS, _warm_matrix_add_to_elements,
        "matrix_add_to_elements_f32",
        [("float", "alpha"), ("float*", "mat"), ("int", "rows"),
         ("int", "cols"), ("int", "stride"), ("const int32_t*", "elements"),
         STREAM],
        ("const int gridX = rows;\n  const int gridY = 1;\n"
         "  const int gridZ = 1;"),
        [("arg0", "alpha"), ("arg1", "mat"), ("arg2", "rows"),
         ("arg3", "cols"), ("arg4", "stride"),
         ("arg5", "const_cast<int32_t*>(elements)")],
        "rows <= 0")

    one(vector_copy_elements_kernel_f32, "vector_copy_elements_kernel_f32",
        SIG_VEC_COPY_ELEMS, _warm_vector_copy_elements,
        "vector_copy_elements_f32",
        [("float*", "data"), ("int", "dim"), ("const float*", "src_mat"),
         ("int", "mat_stride"), ("int", "transpose"),
         ("const int32_t*", "elements"), STREAM],
        ("const int gridX = dim;\n  const int gridY = 1;\n"
         "  const int gridZ = 1;"),
        [("arg0", "data"), ("arg1", "dim"),
         ("arg2", "const_cast<float*>(src_mat)"), ("arg3", "mat_stride"),
         ("arg4", "transpose"), ("arg5", "const_cast<int32_t*>(elements)")],
        "dim <= 0")

    one(sy_add_tr2_kernel_f32, "sy_add_tr2_kernel_f32", SIG_SY_ADD_TR2,
        _warm_sy_add_tr2, "sy_add_tr2_f32",
        [("float", "alpha"), ("float", "beta"), ("const float*", "T"),
         ("int", "T_rows"), ("int", "T_cols"), ("int", "T_stride"),
         ("float*", "S"), ("int", "S_rows"), ("int", "S_cols"),
         ("int", "S_stride"), STREAM],
        ("const int gridX = T_rows * T_rows;\n  const int gridY = 1;\n"
         "  const int gridZ = 1;"),
        [("arg0", "alpha"), ("arg1", "beta"),
         ("arg2", "const_cast<float*>(T)"), ("arg3", "T_rows"),
         ("arg4", "T_cols"), ("arg5", "T_stride"), ("arg6", "S"),
         ("arg7", "S_rows"), ("arg8", "S_cols"), ("arg9", "S_stride")],
        "T_rows <= 0 || T_cols <= 0")

    return variants, abi


# ---------------------------------------------------------------------------
# reduction_ext (5 ABI functions; 21 variants -- MODE is constexpr)
# ---------------------------------------------------------------------------

SIG_FROB = {0: "*fp32", 1: "*fp32", 2: "i32", 3: "i32", 4: "i32"}
SIG_TR_MAT = {0: "*fp32", 1: "*fp32", 2: "i32", 3: "i32", 4: "i32",
              5: "fp32"}
SIG_GROUP = {0: "*fp32", 1: "*fp32", 2: "i32", 3: "i32", 4: "i32", 5: "i32",
             6: "i32", 7: "fp32"}
SIG_VEC_TR = {0: "*fp32", 1: "*fp32", 2: "i32", 3: "fp32"}

# mode index -> warmup power (mirrors reduction_ext._resolve_mode)
_MODE_POWER = {0: 0.0, 1: 1.0, 2: 2.0, 3: float("inf"), 4: 3.0}

# C++ mode resolution from the runtime `power` argument (kaldi dispatch
# passes power; the ABI ignores its own `mode` hint).  Must stay in sync
# with _resolve_mode().
_MODE_SELECT = ("const int kMode =\n"
                "      (power == 0.0f) ? 0\n"
                "      : (power == 1.0f) ? 1\n"
                "      : (power == 2.0f) ? 2\n"
                "      : (std::isinf(power) ? 3 : 4);")


def _warm_frobenius(jit_fn, constants):
    rows, cols = 64, 96
    mat = torch.randn(rows, cols, device="npu")
    out = torch.zeros(1, device="npu")
    jit_fn[(rows,)](out, mat, rows, cols, cols, **constants)


def _make_warm_tr_cols(mode):
    power = _MODE_POWER[mode]

    def warm(jit_fn, constants):
        rows, cols = 64, 96
        mat = torch.randn(rows, cols, device="npu")
        out = torch.zeros(rows, device="npu")
        jit_fn[(rows,)](out, mat, rows, cols, cols, power, **constants)
    return warm


def _make_warm_tr_rows(mode):
    power = _MODE_POWER[mode]

    def warm(jit_fn, constants):
        rows, cols = 64, 96
        mat = torch.randn(rows, cols, device="npu")
        out = torch.zeros(cols, device="npu")
        jit_fn[(cols,)](out, mat, rows, cols, cols, power, **constants)
    return warm


def _make_warm_group(mode):
    power = _MODE_POWER[mode]

    def warm(jit_fn, constants):
        rows, y_cols, group_size = 32, 16, 4
        src_stride = y_cols * group_size
        x = torch.randn(rows, src_stride, device="npu")
        y = torch.zeros(rows, y_cols, device="npu")
        grid = ((rows + constants["BLOCK_M"] - 1) // constants["BLOCK_M"],
                y_cols)
        jit_fn[grid](y, x, rows, y_cols, src_stride, y_cols, group_size,
                     power, **constants)
    return warm


def _make_warm_vec_tr(mode):
    power = _MODE_POWER[mode]

    def warm(jit_fn, constants):
        dim = 2048
        vec = torch.randn(dim, device="npu")
        out = torch.zeros(1, device="npu")
        jit_fn[((dim + constants["BLOCK"] - 1) // constants["BLOCK"],)](
            out, vec, dim, power, **constants)
    return warm


def build_reduction_ext_specs():
    variants = []
    abi = []

    # 0: frobenius (single variant, atomic accumulate; caller pre-zeroes)
    variants.append(VariantSpec(
        frobenius_norm_kernel_f32, "frobenius_norm_kernel_f32", "bc32",
        {"BLOCK_COLS": 32}, SIG_FROB, _warm_frobenius))
    abi.append(AbiSpec(
        "frobenius_norm_f32",
        [("float*", "result"), ("const float*", "mat"), ("int", "rows"),
         ("int", "cols"), ("int", "mat_stride"), STREAM],
        "reduction_ext",
        ("const int gridX = rows;\n  const int gridY = 1;\n"
         "  const int gridZ = 1;"),
        [("arg0", "result"), ("arg1", "const_cast<float*>(mat)"),
         ("arg2", "rows"), ("arg3", "cols"), ("arg4", "mat_stride")],
        _fields_of(SIG_FROB), variant_index=0,
        guard="rows <= 0 || cols <= 0"))

    def mode_dispatch(jit_fn, entry, constants, signature, warmups, abi_name,
                      params, grid_code, assignments, guard):
        base = len(variants)
        for mode, warm in enumerate(warmups):
            variants.append(VariantSpec(
                jit_fn, entry, f"m{mode}", dict(constants, MODE=mode),
                signature, warm))
        abi.append(AbiSpec(
            abi_name, params, "reduction_ext", grid_code, assignments,
            _fields_of(signature), variant_index=base,
            variant_select=_MODE_SELECT + f"\n  const int kIdx = {base} + kMode;",
            guard=guard))

    mode_dispatch(
        transform_reduce_mat_cols_kernel_f32,
        "transform_reduce_mat_cols_kernel_f32",
        {"BLOCK_COLS": 32}, SIG_TR_MAT,
        [_make_warm_tr_cols(m) for m in range(5)],
        "transform_reduce_mat_cols_f32",
        [("float*", "result"), ("const float*", "mat"), ("int", "rows"),
         ("int", "cols"), ("int", "mat_stride"), ("float", "power"), STREAM],
        ("const int gridX = rows;\n  const int gridY = 1;\n"
         "  const int gridZ = 1;"),
        [("arg0", "result"), ("arg1", "const_cast<float*>(mat)"),
         ("arg2", "rows"), ("arg3", "cols"), ("arg4", "mat_stride"),
         ("arg5", "power")],
        "rows <= 0 || cols <= 0")

    mode_dispatch(
        transform_reduce_mat_rows_kernel_f32,
        "transform_reduce_mat_rows_kernel_f32",
        {"BLOCK_ROWS": 32}, SIG_TR_MAT,
        [_make_warm_tr_rows(m) for m in range(5)],
        "transform_reduce_mat_rows_f32",
        [("float*", "result"), ("const float*", "mat"), ("int", "rows"),
         ("int", "cols"), ("int", "mat_stride"), ("float", "power"), STREAM],
        ("const int gridX = cols;\n  const int gridY = 1;\n"
         "  const int gridZ = 1;"),
        [("arg0", "result"), ("arg1", "const_cast<float*>(mat)"),
         ("arg2", "rows"), ("arg3", "cols"), ("arg4", "mat_stride"),
         ("arg5", "power")],
        "rows <= 0 || cols <= 0")

    mode_dispatch(
        group_transform_reduce_kernel_f32,
        "group_transform_reduce_kernel_f32",
        {"BLOCK_M": 1, "BLOCK_GS": 32}, SIG_GROUP,
        [_make_warm_group(m) for m in range(5)],
        "group_transform_reduce_f32",
        [("float*", "y"), ("const float*", "x"), ("int", "rows"),
         ("int", "y_cols"), ("int", "src_stride"), ("int", "y_stride"),
         ("int", "group_size"), ("float", "power"), STREAM],
        ("const int gridX = rows;\n  const int gridY = y_cols;\n"
         "  const int gridZ = 1;"),
        [("arg0", "y"), ("arg1", "const_cast<float*>(x)"),
         ("arg2", "rows"), ("arg3", "y_cols"), ("arg4", "src_stride"),
         ("arg5", "y_stride"), ("arg6", "group_size"), ("arg7", "power")],
        "rows <= 0 || y_cols <= 0 || group_size <= 0")

    mode_dispatch(
        vec_transform_reduce_kernel_f32,
        "vec_transform_reduce_kernel_f32",
        {"BLOCK": 32}, SIG_VEC_TR,
        [_make_warm_vec_tr(m) for m in range(5)],
        "vec_transform_reduce_f32",
        [("float*", "result"), ("const float*", "vec"), ("int", "dim"),
         ("float", "power"), STREAM],
        ("const int gridX = (dim + 31) / 32;\n  const int gridY = 1;\n"
         "  const int gridZ = 1;"),
        [("arg0", "result"), ("arg1", "const_cast<float*>(vec)"),
         ("arg2", "dim"), ("arg3", "power")],
        "dim <= 0")

    return variants, abi


# ===========================================================================
# activation_diff (cudamatrix) — 8 ABI fns; mul_rows_group_mat_f32 already
# lives in triton_vec_rowcol.so (header comment in triton_activation_diff.h).
# ===========================================================================

SIG_DIFF_ACT = {0: "*fp32", 1: "*fp32", 2: "*fp32", 3: "i32", 4: "i32",
                5: "i32", 6: "i32", 7: "i32"}
SIG_PARAMETRIC_RELU = {0: "*fp32", 1: "*fp32", 2: "*fp32", 3: "*fp32",
                       4: "i32", 5: "i32", 6: "i32", 7: "i32"}
SIG_DIFF_PARAMETRIC_RELU = {0: "*fp32", 1: "*fp32", 2: "*fp32", 3: "*fp32",
                            4: "*fp32", 5: "i32", 6: "i32", 7: "i32",
                            8: "i32", 9: "i32"}
SIG_GROUP_PNORM = {0: "*fp32", 1: "*fp32", 2: "i32", 3: "i32", 4: "i32",
                   5: "fp32", 6: "i32", 7: "i32"}
SIG_GROUP_MAX = {0: "*fp32", 1: "*fp32", 2: "i32", 3: "i32", 4: "i32",
                 5: "i32", 6: "i32"}
SIG_CALC_GROUP_MAX_DERIV = {0: "*fp32", 1: "*fp32", 2: "*fp32", 3: "i32",
                            4: "i32", 5: "i32", 6: "i32", 7: "i32", 8: "i32"}
SIG_DIFF_XENT = {0: "*fp32", 1: "*fp32", 2: "*i32", 3: "i32", 4: "i32",
                 5: "i32", 6: "i32"}

GRID_DIFF_ACT = ("const int gridX = rows;\n"
                 "  const int gridY = (cols + 31) / 32;\n"
                 "  const int gridZ = 1;")
GRID_RELU_8 = ("const int gridX = (rows + 7) / 8;\n"
               "  const int gridY = (cols + 7) / 8;\n"
               "  const int gridZ = 1;")
GRID_GROUP = ("const int gridX = rows;\n"
              "  const int gridY = in_cols / group_size;\n"
              "  const int gridZ = 1;")
GRID_XENT = ("const int gridX = (rows + 127) / 128;\n"
             "  const int gridY = 1;\n  const int gridZ = 1;")


def _warm_diff_act(jit_fn, constants):
    rows, cols = 64, 128
    y = torch.sigmoid(torch.randn(rows, cols, device="npu"))
    e = torch.randn(rows, cols, device="npu")
    eout = torch.empty_like(e)
    jit_fn[(rows, (cols + 31) // 32)](eout, e, y, rows, cols, cols, cols,
                                      cols, **constants)


def _warm_parametric_relu(jit_fn, constants):
    rows, cols = 64, 128
    x = torch.randn(rows, cols, device="npu")
    a = torch.ones(cols, device="npu")
    b = torch.full((cols,), 0.25, device="npu")
    y = torch.empty_like(x)
    jit_fn[((rows + 7) // 8, (cols + 7) // 8)](y, x, a, b, rows, cols, cols,
                                               cols, **constants)


def _warm_diff_parametric_relu(jit_fn, constants):
    rows, cols = 64, 128
    x = torch.randn(rows, cols, device="npu")
    alpha = 0.25
    y = torch.where(x > 0, x, alpha * x)
    e = torch.randn(rows, cols, device="npu")
    a = torch.ones(cols, device="npu")
    b = torch.full((cols,), alpha, device="npu")
    eout = torch.empty_like(e)
    jit_fn[((rows + 7) // 8, (cols + 7) // 8)](eout, e, y, a, b, rows, cols,
                                               cols, cols, cols, **constants)


def _warm_group_pnorm(jit_fn, constants):
    rows, cols, group_size = 64, 128, 16
    num_groups = cols // group_size
    x = torch.randn(rows, cols, device="npu")
    y = torch.zeros(rows, num_groups, device="npu")
    jit_fn[(rows, num_groups)](y, x, rows, cols, group_size, 2.0, cols,
                               num_groups, **constants)


def _warm_group_max(jit_fn, constants):
    rows, cols, group_size = 64, 128, 16
    num_groups = cols // group_size
    x = torch.randn(rows, cols, device="npu")
    y = torch.empty(rows, num_groups, device="npu")
    jit_fn[(rows, num_groups)](y, x, rows, cols, group_size, cols,
                               num_groups, **constants)


def _warm_calc_group_max_deriv(jit_fn, constants):
    rows, cols, group_size = 64, 128, 16
    num_groups = cols // group_size
    vec = torch.randn(rows, cols, device="npu")
    maxv = torch.zeros(rows, num_groups, device="npu")
    for g in range(num_groups):
        maxv[:, g] = vec[:, g * group_size:(g + 1) * group_size].max(dim=1).values
    deriv = torch.empty_like(vec)
    jit_fn[((rows + 7) // 8, (cols + 7) // 8)](deriv, vec, maxv, rows, cols,
                                               group_size, cols, num_groups,
                                               cols, **constants)


def _warm_diff_xent(jit_fn, constants):
    rows, cols = 64, 128
    probs = torch.softmax(torch.randn(rows, cols, device="npu"), dim=1)
    labels = torch.randint(0, cols, (rows,), device="npu", dtype=torch.int32)
    log_post = torch.empty(rows, device="npu")
    jit_fn[((rows + 127) // 128,)](log_post, probs, labels, rows, cols, cols,
                                   rows, **constants)


def build_activation_diff_specs():
    variants = []
    abi = []

    def one(jit_fn, entry, suffix, constants, signature, warmup, abi_name,
            params, grid_code, assignments, guard):
        variants.append(VariantSpec(jit_fn, entry, suffix, constants,
                                    signature, warmup))
        abi.append(AbiSpec(abi_name, params, "activation_diff", grid_code,
                           assignments, _fields_of(signature),
                           variant_index=len(variants) - 1, guard=guard))

    one(diff_sigmoid_kernel_f32, "diff_sigmoid_kernel_f32", "bm1bn32",
        {"BLOCK_M": 1, "BLOCK_N": 32}, SIG_DIFF_ACT, _warm_diff_act,
        "diff_sigmoid_f32",
        [("float*", "eout"), ("const float*", "e"), ("const float*", "y"),
         ("int", "rows"), ("int", "cols"), ("int", "y_stride"),
         ("int", "e_stride"), ("int", "eout_stride"), STREAM],
        GRID_DIFF_ACT,
        [("arg0", "eout"), ("arg1", "const_cast<float*>(e)"),
         ("arg2", "const_cast<float*>(y)"), ("arg3", "rows"),
         ("arg4", "cols"), ("arg5", "y_stride"), ("arg6", "e_stride"),
         ("arg7", "eout_stride")],
        "rows <= 0 || cols <= 0")

    one(diff_tanh_kernel_f32, "diff_tanh_kernel_f32", "bm1bn32",
        {"BLOCK_M": 1, "BLOCK_N": 32}, SIG_DIFF_ACT, _warm_diff_act,
        "diff_tanh_f32",
        [("float*", "eout"), ("const float*", "e"), ("const float*", "y"),
         ("int", "rows"), ("int", "cols"), ("int", "y_stride"),
         ("int", "e_stride"), ("int", "eout_stride"), STREAM],
        GRID_DIFF_ACT,
        [("arg0", "eout"), ("arg1", "const_cast<float*>(e)"),
         ("arg2", "const_cast<float*>(y)"), ("arg3", "rows"),
         ("arg4", "cols"), ("arg5", "y_stride"), ("arg6", "e_stride"),
         ("arg7", "eout_stride")],
        "rows <= 0 || cols <= 0")

    one(parametric_relu_kernel_f32, "parametric_relu_kernel_f32", "bm8bn8",
        {"BLOCK_M": 8, "BLOCK_N": 8}, SIG_PARAMETRIC_RELU,
        _warm_parametric_relu, "parametric_relu_f32",
        [("float*", "y"), ("const float*", "x"), ("const float*", "a"),
         ("const float*", "b"), ("int", "rows"), ("int", "cols"),
         ("int", "x_stride"), ("int", "y_stride"), STREAM],
        GRID_RELU_8,
        [("arg0", "y"), ("arg1", "const_cast<float*>(x)"),
         ("arg2", "const_cast<float*>(a)"), ("arg3", "const_cast<float*>(b)"),
         ("arg4", "rows"), ("arg5", "cols"), ("arg6", "x_stride"),
         ("arg7", "y_stride")],
        "rows <= 0 || cols <= 0")

    one(diff_parametric_relu_kernel_f32, "diff_parametric_relu_kernel_f32",
        "bm8bn8", {"BLOCK_M": 8, "BLOCK_N": 8}, SIG_DIFF_PARAMETRIC_RELU,
        _warm_diff_parametric_relu, "diff_parametric_relu_f32",
        [("float*", "eout"), ("const float*", "e"), ("const float*", "y"),
         ("const float*", "a"), ("const float*", "b"), ("int", "rows"),
         ("int", "cols"), ("int", "y_stride"), ("int", "e_stride"),
         ("int", "eout_stride"), STREAM],
        GRID_RELU_8,
        [("arg0", "eout"), ("arg1", "const_cast<float*>(e)"),
         ("arg2", "const_cast<float*>(y)"), ("arg3", "const_cast<float*>(a)"),
         ("arg4", "const_cast<float*>(b)"), ("arg5", "rows"),
         ("arg6", "cols"), ("arg7", "y_stride"), ("arg8", "e_stride"),
         ("arg9", "eout_stride")],
        "rows <= 0 || cols <= 0")

    # BLOCK_GS=32 covers the dispatch guard `group_size <= 32`
    # (cu-kernels.h cuda_group_pnorm / cuda_group_max); masked padding lanes
    # are loaded as 0.0 and do not change the reduction result.
    one(group_pnorm_kernel_f32, "group_pnorm_kernel_f32", "bm1bgs32",
        {"BLOCK_M": 1, "BLOCK_GS": 32}, SIG_GROUP_PNORM, _warm_group_pnorm,
        "group_pnorm_f32",
        [("float*", "y"), ("const float*", "x"), ("int", "rows"),
         ("int", "in_cols"), ("int", "group_size"), ("float", "p"),
         ("int", "x_stride"), ("int", "y_stride"), STREAM],
        GRID_GROUP,
        [("arg0", "y"), ("arg1", "const_cast<float*>(x)"), ("arg2", "rows"),
         ("arg3", "in_cols"), ("arg4", "group_size"), ("arg5", "p"),
         ("arg6", "x_stride"), ("arg7", "y_stride")],
        "rows <= 0 || in_cols <= 0")

    one(group_max_kernel_f32, "group_max_kernel_f32", "bm1bgs32",
        {"BLOCK_M": 1, "BLOCK_GS": 32}, SIG_GROUP_MAX, _warm_group_max,
        "group_max_f32",
        [("float*", "y"), ("const float*", "x"), ("int", "rows"),
         ("int", "in_cols"), ("int", "group_size"), ("int", "x_stride"),
         ("int", "y_stride"), STREAM],
        GRID_GROUP,
        [("arg0", "y"), ("arg1", "const_cast<float*>(x)"), ("arg2", "rows"),
         ("arg3", "in_cols"), ("arg4", "group_size"), ("arg5", "x_stride"),
         ("arg6", "y_stride")],
        "rows <= 0 || in_cols <= 0")

    one(calc_group_max_deriv_kernel_f32, "calc_group_max_deriv_kernel_f32",
        "bm8bn8", {"BLOCK_M": 8, "BLOCK_N": 8}, SIG_CALC_GROUP_MAX_DERIV,
        _warm_calc_group_max_deriv, "calc_group_max_deriv_f32",
        [("float*", "deriv"), ("const float*", "vec"),
         ("const float*", "maxv"), ("int", "rows"), ("int", "in_cols"),
         ("int", "group_size"), ("int", "vec_stride"), ("int", "maxv_stride"),
         ("int", "deriv_stride"), STREAM],
        ("const int gridX = (rows + 7) / 8;\n"
         "  const int gridY = (in_cols + 7) / 8;\n  const int gridZ = 1;"),
        [("arg0", "deriv"), ("arg1", "const_cast<float*>(vec)"),
         ("arg2", "const_cast<float*>(maxv)"), ("arg3", "rows"),
         ("arg4", "in_cols"), ("arg5", "group_size"), ("arg6", "vec_stride"),
         ("arg7", "maxv_stride"), ("arg8", "deriv_stride")],
        "rows <= 0 || in_cols <= 0")

    # kernel arg6 (vec_tgt_size) is not in the header ABI; it equals rows.
    one(diff_xent_kernel_f32, "diff_xent_kernel_f32", "bm128",
        {"BLOCK_M": 128}, SIG_DIFF_XENT, _warm_diff_xent, "diff_xent_f32",
        [("float*", "vec_log_post"), ("float*", "mat_net_out"),
         ("const int32_t*", "vec_tgt"), ("int", "rows"), ("int", "cols"),
         ("int", "mat_stride"), STREAM],
        GRID_XENT,
        [("arg0", "vec_log_post"), ("arg1", "mat_net_out"),
         ("arg2", "const_cast<int32_t*>(vec_tgt)"), ("arg3", "rows"),
         ("arg4", "cols"), ("arg5", "mat_stride"), ("arg6", "rows")],
        "rows <= 0 || cols <= 0")

    return variants, abi


# ===========================================================================
# batched_spectral (cudafeat) — 7 ABI fns, 42 variants.
# Bool ABI flags (use_power / use_energy / use_log / snip_edges / the 5
# process_window flags) select constexpr variants at the C++ level.
# ===========================================================================

SIG_POWER = {0: "*fp32", 1: "*fp32", 2: "i32", 3: "i32", 4: "i32"}
SIG_UPDATE_STASH = {0: "*i32", 1: "i32", 2: "*fp32", 3: "i32", 4: "*fp32",
                    5: "i32", 6: "i32"}
SIG_DOT_LOG = {0: "*fp32", 1: "*fp32", 2: "i32", 3: "i32", 4: "i32",
               5: "i32"}
SIG_LIFTER = {0: "*i32", 1: "i32", 2: "i32", 3: "i32", 4: "fp32", 5: "fp32",
              6: "*fp32", 7: "i32", 8: "*fp32", 9: "*fp32", 10: "i32"}
SIG_MEL = {0: "*i32", 1: "i32", 2: "i32", 3: "*fp32", 4: "*fp32", 5: "*i32",
           6: "*i32", 7: "*fp32", 8: "*i32", 9: "i32", 10: "fp32", 11: "i32",
           12: "i32"}
SIG_PROCESS_WINDOW = {0: "*i32", 1: "i32", 2: "i32", 3: "i32", 4: "fp32",
                      5: "fp32", 6: "fp32", 7: "*fp32", 8: "i32", 9: "*fp32",
                      10: "*fp32", 11: "i32", 12: "*fp32", 13: "i32"}
SIG_EXTRACT = {0: "*i32", 1: "i32", 2: "i32", 3: "i32", 4: "i32", 5: "i32",
               6: "i32", 8: "*fp32", 9: "i32", 10: "*fp32", 11: "i32",
               12: "i32", 13: "*fp32", 14: "i32", 15: "i32"}

GRID_ROWS_1 = ("const int gridX = total_rows;\n  const int gridY = 1;\n"
               "  const int gridZ = 1;")
GRID_FRAMES_LANES = ("const int gridX = max_chunk_frames;\n"
                     "  const int gridY = num_lanes;\n"
                     "  const int gridZ = 1;")
GRID_MEL = ("const int gridX = num_bins;\n"
            "  const int gridY = max_chunk_frames;\n"
            "  const int gridZ = num_lanes;")


def _spectral_lanes(num_lanes, num_chunk_samples, num_chunk_frames):
    lanes = torch.zeros(num_lanes * 7, dtype=torch.int32, device="npu")
    for lane in range(num_lanes):
        base = lane * 7
        lanes[base + 0] = lane
        lanes[base + 1] = num_chunk_samples
        lanes[base + 2] = 0
        lanes[base + 3] = num_chunk_frames
        lanes[base + 4] = 0
        lanes[base + 5] = 1
        lanes[base + 6] = 1
    return lanes


def _warm_power(jit_fn, constants):
    row_length = 256
    ldi, ldo = row_length + 2, row_length // 2 + 1
    a_in = torch.randn(2, ldi, dtype=torch.float32, device="npu")
    a_out = torch.zeros(2, ldo, dtype=torch.float32, device="npu")
    jit_fn[(2,)](a_in, a_out, row_length, ldi, ldo, **constants)


def _warm_update_stash(jit_fn, constants):
    num_lanes, ldw, num_stash, lds = 2, 256, 128, 128
    lanes = _spectral_lanes(num_lanes, num_chunk_samples=ldw,
                            num_chunk_frames=2)
    wave = torch.randn(num_lanes, ldw, dtype=torch.float32, device="npu")
    stash = torch.zeros(num_lanes, lds, dtype=torch.float32, device="npu")
    jit_fn[(num_lanes,)](lanes, num_lanes, wave, ldw, stash, num_stash, lds,
                         **constants)


def _warm_dot_log(jit_fn, constants):
    max_chunk_frames, num_lanes, frame_length = 2, 2, 128
    lds, lde = frame_length, max_chunk_frames
    signal_frame = torch.randn(num_lanes * max_chunk_frames, lds,
                               dtype=torch.float32, device="npu")
    log_energy = torch.zeros(num_lanes, lde, dtype=torch.float32,
                             device="npu")
    jit_fn[(max_chunk_frames, num_lanes)](signal_frame, log_energy,
                                          max_chunk_frames, frame_length,
                                          lds, lde, **constants)


def _warm_apply_lifter(jit_fn, constants):
    num_lanes, max_chunk_frames, num_cols = 2, 2, 40
    ldl, ldf = max_chunk_frames, num_cols
    lanes = _spectral_lanes(num_lanes, num_chunk_samples=160,
                            num_chunk_frames=max_chunk_frames)
    features = torch.randn(num_lanes * max_chunk_frames, ldf,
                           dtype=torch.float32, device="npu")
    lifter = torch.ones(num_cols, dtype=torch.float32, device="npu")
    log_energy = torch.zeros(num_lanes, ldl, dtype=torch.float32,
                             device="npu")
    jit_fn[(max_chunk_frames, num_lanes)](
        lanes, num_lanes, max_chunk_frames, num_cols, 22.0, 1e-5,
        log_energy, ldl, lifter, features, ldf, **constants)


def _warm_mel_banks(jit_fn, constants):
    num_lanes, max_chunk_frames, num_bins, ldf = 2, 2, 2, 16
    ldm = num_bins
    lanes = _spectral_lanes(num_lanes, num_chunk_samples=160,
                            num_chunk_frames=max_chunk_frames)
    feats = torch.randn(num_lanes * max_chunk_frames, ldf,
                        dtype=torch.float32, device="npu").abs_()
    mels = torch.zeros(num_lanes * max_chunk_frames, ldm,
                       dtype=torch.float32, device="npu")
    offsets = torch.tensor([0, 8], dtype=torch.int32, device="npu")
    sizes = torch.tensor([8, 8], dtype=torch.int32, device="npu")
    vecs_flat = torch.rand(16, dtype=torch.float32, device="npu")
    vec_offsets = torch.tensor([0, 8], dtype=torch.int32, device="npu")
    jit_fn[(num_bins, max_chunk_frames, num_lanes)](
        lanes, num_lanes, max_chunk_frames, feats, mels, offsets, sizes,
        vecs_flat, vec_offsets, num_bins, 1e-5, ldf, ldm, **constants)


def _make_warm_process_window():
    def warm(jit_fn, constants):
        num_lanes, max_chunk_frames, frame_length = 2, 2, 128
        lde, ldt, ldw = max_chunk_frames, frame_length, frame_length
        lanes = _spectral_lanes(num_lanes, num_chunk_samples=160,
                                num_chunk_frames=max_chunk_frames)
        windows = torch.randn(num_lanes * max_chunk_frames, ldw,
                              dtype=torch.float32, device="npu")
        tmp_windows = torch.randn(num_lanes * max_chunk_frames, ldt,
                                  dtype=torch.float32, device="npu")
        windowing = torch.hann_window(frame_length, dtype=torch.float32,
                                      device="npu")
        log_energy = torch.zeros(num_lanes, lde, dtype=torch.float32,
                                 device="npu")
        jit_fn[(max_chunk_frames, num_lanes)](
            lanes, num_lanes, max_chunk_frames, frame_length, 0.1, 1e-5,
            0.97, log_energy, lde, windowing, tmp_windows, ldt, windows,
            ldw, **constants)
    return warm


def _warm_extract_window(jit_fn, constants):
    num_lanes, max_chunk_frames = 2, 2
    frame_shift, frame_length = 160, 512
    frame_length_padded, window_size = 512, 512
    ldw, wlda, ssize, lds = 512, 512, 128, 128
    lanes = _spectral_lanes(num_lanes, num_chunk_samples=ldw,
                            num_chunk_frames=max_chunk_frames)
    wave = torch.randn(num_lanes, ldw, dtype=torch.float32, device="npu")
    windows = torch.zeros(num_lanes * max_chunk_frames, wlda,
                          dtype=torch.float32, device="npu")
    stash = torch.zeros(num_lanes, lds, dtype=torch.float32, device="npu")
    jit_fn[(max_chunk_frames, num_lanes)](
        lanes, num_lanes, max_chunk_frames, frame_shift, frame_length,
        frame_length_padded, window_size,
        wave_ptr=wave, ldw=ldw, windows_ptr=windows,
        window_size_wlda=window_size, wlda=wlda, stash_ptr=stash,
        ssize=ssize, lds=lds, **constants)


def build_batched_spectral_specs():
    variants = []
    abi = []

    def one(jit_fn, entry, suffix, constants, signature, warmup, abi_name,
            params, grid_code, assignments, guard, variant_select=None):
        idx = len(variants)
        variants.append(VariantSpec(jit_fn, entry, suffix, constants,
                                    signature, warmup))
        abi.append(AbiSpec(abi_name, params, "batched_spectral", grid_code,
                           assignments, _fields_of(signature),
                           variant_index=idx, guard=guard,
                           variant_select=variant_select))

    def add_flag_variants(jit_fn, entry, flag_name, flag_values, stub_fmt,
                          base_constants, signature, warmup, abi_name, params,
                          grid_code, assignments, guard, select_fmt):
        """2-variant (bool) module member: kIdx = flag ? 0 : 1."""
        first = len(variants)
        for flag in flag_values:
            constants = dict(base_constants)
            constants[flag_name] = flag
            variants.append(VariantSpec(
                jit_fn, entry, stub_fmt.format(flag=int(flag)), constants,
                signature, warmup))
        abi.append(AbiSpec(
            abi_name, params, "batched_spectral", grid_code, assignments,
            _fields_of(signature), variant_index=first, guard=guard,
            variant_select=select_fmt.format(flag=flag_name, base=first)))

    # --- power_spectrum: use_power {True, False} ---
    add_flag_variants(
        batched_power_spectrum_kernel_f32, "batched_power_spectrum_kernel_f32",
        "use_power", (True, False), "pw{flag}", {"BLOCK": 128}, SIG_POWER,
        _warm_power, "batched_power_spectrum_f32",
        [("float*", "A_in"), ("float*", "A_out"), ("int", "total_rows"),
         ("int", "row_length"), ("int", "ldi"), ("int", "ldo"),
         ("bool", "use_power"), STREAM],
        GRID_ROWS_1,
        [("arg0", "A_in"), ("arg1", "A_out"), ("arg2", "row_length"),
         ("arg3", "ldi"), ("arg4", "ldo")],
        "total_rows <= 0",
        "const int kIdx = {base} + ({flag} ? 0 : 1);")

    # --- update_stash: single variant ---
    one(batched_update_stash_kernel_f32, "batched_update_stash_kernel_f32",
        "b256", {"BLOCK": 256}, SIG_UPDATE_STASH, _warm_update_stash,
        "batched_update_stash_f32",
        [("const int32_t*", "lanes_data"), ("int", "num_lanes"),
         ("const float*", "wave"), ("int", "ldw"), ("float*", "stash"),
         ("int", "num_stash"), ("int", "lds"), STREAM],
        ("const int gridX = num_lanes;\n  const int gridY = 1;\n"
         "  const int gridZ = 1;"),
        [("arg0", "const_cast<int32_t*>(lanes_data)"), ("arg1", "num_lanes"),
         ("arg2", "const_cast<float*>(wave)"), ("arg3", "ldw"),
         ("arg4", "stash"), ("arg5", "num_stash"), ("arg6", "lds")],
        "num_lanes <= 0")

    # --- dot_log: single variant (num_lanes arrives via the grid only) ---
    one(batched_dot_log_kernel_f32, "batched_dot_log_kernel_f32", "b256",
        {"BLOCK": 256}, SIG_DOT_LOG, _warm_dot_log, "batched_dot_log_f32",
        [("float*", "signal_frame"), ("float*", "signal_log_energy"),
         ("int", "max_chunk_frames"), ("int", "num_lanes"),
         ("int", "frame_length"), ("int", "lds"), ("int", "lde"), STREAM],
        GRID_FRAMES_LANES,
        [("arg0", "signal_frame"), ("arg1", "signal_log_energy"),
         ("arg2", "max_chunk_frames"), ("arg3", "frame_length"),
         ("arg4", "lds"), ("arg5", "lde")],
        "max_chunk_frames <= 0 || num_lanes <= 0")

    # --- apply_lifter_and_floor_energy: use_energy {True, False} ---
    add_flag_variants(
        batched_apply_lifter_and_floor_energy_kernel_f32,
        "batched_apply_lifter_and_floor_energy_kernel_f32", "use_energy",
        (True, False), "ue{flag}", {"BLOCK": 256}, SIG_LIFTER,
        _warm_apply_lifter, "batched_apply_lifter_and_floor_energy_f32",
        [("const int32_t*", "lanes_data"), ("int", "num_lanes"),
         ("int", "max_chunk_frames"), ("int", "num_cols"),
         ("float", "cepstral_lifter"), ("float", "energy_floor"),
         ("float*", "log_energy"), ("int", "ldl"),
         ("const float*", "lifter_coeffs"), ("float*", "features"),
         ("int", "ldf"), ("bool", "use_energy"), STREAM],
        GRID_FRAMES_LANES,
        [("arg0", "const_cast<int32_t*>(lanes_data)"), ("arg1", "num_lanes"),
         ("arg2", "max_chunk_frames"), ("arg3", "num_cols"),
         ("arg4", "cepstral_lifter"), ("arg5", "energy_floor"),
         ("arg6", "log_energy"), ("arg7", "ldl"),
         ("arg8", "const_cast<float*>(lifter_coeffs)"),
         ("arg9", "features"), ("arg10", "ldf")],
        "max_chunk_frames <= 0 || num_lanes <= 0",
        "const int kIdx = {base} + ({flag} ? 0 : 1);")

    # --- mel_banks_compute: use_log {True, False} ---
    add_flag_variants(
        batched_mel_banks_compute_kernel_f32,
        "batched_mel_banks_compute_kernel_f32", "use_log", (True, False),
        "ul{flag}", {"BLOCK_F": 64}, SIG_MEL, _warm_mel_banks,
        "batched_mel_banks_compute_f32",
        [("const int32_t*", "lanes_data"), ("int", "num_lanes"),
         ("int", "max_chunk_frames"), ("const float*", "feats"),
         ("float*", "mels"), ("const int*", "offsets"), ("const int*", "sizes"),
         ("const float*", "vecs_flat"), ("const int*", "vec_offsets"),
         ("int", "num_bins"), ("float", "energy_floor"), ("int", "ldf"),
         ("int", "ldm"), ("bool", "use_log"), STREAM],
        GRID_MEL,
        [("arg0", "const_cast<int32_t*>(lanes_data)"), ("arg1", "num_lanes"),
         ("arg2", "max_chunk_frames"), ("arg3", "const_cast<float*>(feats)"),
         ("arg4", "mels"), ("arg5", "const_cast<int*>(offsets)"),
         ("arg6", "const_cast<int*>(sizes)"),
         ("arg7", "const_cast<float*>(vecs_flat)"),
         ("arg8", "const_cast<int*>(vec_offsets)"), ("arg9", "num_bins"),
         ("arg10", "energy_floor"), ("arg11", "ldf"), ("arg12", "ldm")],
        "num_bins <= 0 || num_lanes <= 0",
        "const int kIdx = {base} + ({flag} ? 0 : 1);")

    # --- process_window: 32 variants (5 constexpr flags) ---
    pw_first = len(variants)
    warm_pw = _make_warm_process_window()
    pw_flags = ("remove_dc_offset", "need_raw_log_energy",
                "compute_log_energy", "has_dither", "has_preemph")
    # Match the C++ selector's bit weights below: the first flag is bit 0.
    # itertools.product would make it the most significant bit instead.
    for index in range(1 << len(pw_flags)):
        bits = tuple(bool(index & (1 << bit)) for bit in range(len(pw_flags)))
        constants = dict(zip(pw_flags, bits))
        constants["BLOCK"] = 256
        stub = "pw" + "".join("1" if b else "0" for b in bits)
        variants.append(VariantSpec(
            batched_process_window_kernel_f32,
            "batched_process_window_kernel_f32", stub, constants,
            SIG_PROCESS_WINDOW, warm_pw))
    abi.append(AbiSpec(
        "batched_process_window_f32",
        [("const int32_t*", "lanes_data"), ("int", "num_lanes"),
         ("int", "max_chunk_frames"), ("int", "frame_length"),
         ("float", "dither"), ("float", "energy_floor"),
         ("float", "preemph_coeff"), ("float*", "log_energy"),
         ("int", "lde"), ("const float*", "windowing"),
         ("float*", "tmp_windows"), ("int", "ldt"), ("float*", "windows"),
         ("int", "ldw"), ("bool", "remove_dc_offset"),
         ("bool", "need_raw_log_energy"), ("bool", "compute_log_energy"),
         ("bool", "has_dither"), ("bool", "has_preemph"), STREAM],
        "batched_spectral", GRID_FRAMES_LANES,
        [("arg0", "const_cast<int32_t*>(lanes_data)"), ("arg1", "num_lanes"),
         ("arg2", "max_chunk_frames"), ("arg3", "frame_length"),
         ("arg4", "dither"), ("arg5", "energy_floor"),
         ("arg6", "preemph_coeff"), ("arg7", "log_energy"), ("arg8", "lde"),
         ("arg9", "const_cast<float*>(windowing)"),
         ("arg10", "tmp_windows"), ("arg11", "ldt"), ("arg12", "windows"),
         ("arg13", "ldw")],
        _fields_of(SIG_PROCESS_WINDOW), variant_index=pw_first,
        guard="max_chunk_frames <= 0 || num_lanes <= 0",
        variant_select=(
            f"const int kIdx = {pw_first} + ((remove_dc_offset ? 1 : 0)\n"
            "    + (need_raw_log_energy ? 2 : 0)\n"
            "    + (compute_log_energy ? 4 : 0)\n"
            "    + (has_dither ? 8 : 0)\n"
            "    + (has_preemph ? 16 : 0));")))

    # --- extract_window: snip_edges {True, False} ---
    add_flag_variants(
        batched_extract_window_kernel_f32, "batched_extract_window_kernel_f32",
        "snip_edges", (True, False), "se{flag}", {"BLOCK": 256},
        SIG_EXTRACT, _warm_extract_window, "batched_extract_window_f32",
        [("const int32_t*", "lanes_data"), ("int", "num_lanes"),
         ("int", "max_chunk_frames"), ("int", "frame_shift"),
         ("int", "frame_length"), ("int", "frame_length_padded"),
         ("int", "window_size"), ("const float*", "wave"), ("int", "ldw"),
         ("float*", "windows"), ("int", "wlda"), ("float*", "stash"),
         ("int", "ssize"), ("int", "lds"), ("bool", "snip_edges"), STREAM],
        GRID_FRAMES_LANES,
        [("arg0", "const_cast<int32_t*>(lanes_data)"), ("arg1", "num_lanes"),
         ("arg2", "max_chunk_frames"), ("arg3", "frame_shift"),
         ("arg4", "frame_length"), ("arg5", "frame_length_padded"),
         ("arg6", "window_size"), ("arg8", "const_cast<float*>(wave)"),
         ("arg9", "ldw"), ("arg10", "windows"), ("arg11", "window_size"),
         ("arg12", "wlda"), ("arg13", "stash"), ("arg14", "ssize"),
         ("arg15", "lds")],
        "max_chunk_frames <= 0 || num_lanes <= 0",
        "const int kIdx = {base} + ({flag} ? 0 : 1);")

    return variants, abi


# ===========================================================================
# batched_ivector (cudafeat) — 11 ABI fns, all 1:1 with kernel params.
# LaneDesc: 7 ints per lane [channel, num_chunk_samples, current_sample,
# num_chunk_frames, current_frame, last, first].
# ===========================================================================

SIG_SQUARE = {0: "*fp32", 1: "i32", 2: "i32", 3: "*fp32", 4: "i32",
              5: "i32", 6: "i32", 7: "i32", 8: "i32"}
SIG_ZERO_INVALID = {0: "*i32", 1: "*fp32", 2: "i32", 3: "i32", 4: "i32",
                    5: "i32", 6: "i32", 7: "i32"}
SIG_SPLICE = {0: "*i32", 1: "*fp32", 2: "i32", 3: "i32", 4: "*fp32",
              5: "i32", 6: "i32", 7: "*fp32", 8: "i32", 9: "i32", 10: "i32",
              11: "i32", 12: "i32", 13: "i32", 14: "i32"}
SIG_SHIFT = {0: "*i32", 1: "*fp32", 2: "i32", 3: "i32", 4: "*fp32", 5: "i32",
             6: "i32", 7: "i32", 8: "i32", 9: "i32", 10: "i32"}
SIG_STASH = {0: "*i32", 1: "*fp32", 2: "i32", 3: "i32", 4: "*fp32", 5: "i32",
             6: "i32", 7: "i32", 8: "i32", 9: "i32", 10: "i32"}
SIG_LIN_QUAD = {0: "*i32", 1: "*fp32", 2: "i32", 3: "i32", 4: "*fp32",
                5: "i32", 6: "i32", 7: "fp32", 8: "fp32", 9: "i32",
                10: "i32"}
SIG_LINEAR_TERM = {0: "*fp32", 1: "i32", 2: "*fp32", 3: "i32", 4: "i32",
                   5: "*fp32", 6: "i32", 7: "i32", 8: "i32", 9: "i32",
                   10: "i32"}
SIG_SP_TO_DENSE = {0: "*i32", 1: "*fp32", 2: "i32", 3: "*fp32", 4: "i32",
                   5: "i32", 6: "i32", 7: "i32"}
SIG_SUM_POST = {0: "*i32", 1: "*fp32", 2: "i32", 3: "i32", 4: "*fp32",
                5: "i32", 6: "i32", 7: "i32", 8: "fp32", 9: "i32"}
SIG_INIT_CHANNELS = {0: "*i32", 1: "*fp32", 2: "i32", 3: "*fp32", 4: "i32",
                     5: "i32", 6: "i32", 7: "i32", 8: "i32"}
SIG_APPLY_STASH = {0: "*i32", 1: "*fp32", 2: "*fp32", 3: "i32", 4: "*fp32",
                   5: "i32", 6: "i32", 7: "*fp32", 8: "i32", 9: "i32",
                   10: "i32", 11: "i32", 12: "i32"}


def _ivector_lanes(num_lanes, chunk_frames, num_chunk_samples=256):
    lanes = torch.zeros(num_lanes * 7, dtype=torch.int32, device="npu")
    for lane in range(num_lanes):
        base = lane * 7
        lanes[base + 0] = lane            # channel
        lanes[base + 1] = num_chunk_samples
        lanes[base + 2] = 0               # current_sample
        lanes[base + 3] = chunk_frames    # num_chunk_frames
        lanes[base + 4] = 0               # current_frame
        lanes[base + 5] = 1               # last
        lanes[base + 6] = 1               # first
    return lanes


def _warm_square(jit_fn, constants):
    chunk_frames, num_cols, num_lanes = 8, 16, 2
    ldf, stridef, lds, strides = num_cols, chunk_frames * num_cols, num_cols, \
        chunk_frames * num_cols
    feats = torch.randn(num_lanes * chunk_frames * num_cols,
                        dtype=torch.float32, device="npu")
    feats_sq = torch.zeros_like(feats)
    grid = ((chunk_frames + 31) // 32, (num_cols + 31) // 32, num_lanes)
    jit_fn[grid](feats, ldf, stridef, feats_sq, lds, strides, chunk_frames,
                 num_cols, num_lanes, **constants)


def _warm_zero_invalid(jit_fn, constants):
    chunk_size, num_gauss, right, num_lanes = 16, 8, 2, 2
    ldp, stridep = num_gauss, chunk_size * num_gauss
    lanes = _ivector_lanes(num_lanes, chunk_frames=chunk_size)
    posteriors = torch.randn(num_lanes * chunk_size * num_gauss,
                             dtype=torch.float32, device="npu")
    grid = ((num_gauss + 31) // 32, (chunk_size + 31) // 32, num_lanes)
    jit_fn[grid](lanes, posteriors, ldp, stridep, chunk_size, num_gauss,
                 right, num_lanes, **constants)


def _warm_splice(jit_fn, constants):
    chunk_size, feat_dim, left, right, num_lanes = 16, 16, 2, 2, 2
    ldi, stridei = feat_dim, chunk_size * feat_dim
    ldst, stridest = feat_dim, 4 * feat_dim
    ldo = (left + right + 1) * feat_dim
    strideo = chunk_size * ldo
    lanes = _ivector_lanes(num_lanes, chunk_frames=chunk_size)
    feats_in = torch.randn(num_lanes * stridei, dtype=torch.float32,
                           device="npu")
    feats_stash = torch.randn(2 * stridest, dtype=torch.float32, device="npu")
    feats_out = torch.zeros(num_lanes * strideo, dtype=torch.float32,
                            device="npu")
    jit_fn[(chunk_size, num_lanes)](
        lanes, feats_in, ldi, stridei, feats_stash, ldst, stridest, feats_out,
        ldo, strideo, chunk_size, feat_dim, left, right, num_lanes,
        **constants)


def _warm_shift(jit_fn, constants):
    ssize, feat_dim, chunk_size, num_lanes = 4, 16, 16, 2
    lds, strides = feat_dim, ssize * feat_dim
    lanes = _ivector_lanes(num_lanes, chunk_frames=chunk_size)
    stash = torch.randn(2 * strides, dtype=torch.float32, device="npu")
    source = stash.clone()
    jit_fn[(num_lanes, ssize)](lanes, source, lds, strides, stash, ssize,
                               lds, strides, chunk_size, feat_dim, num_lanes,
                               **constants)


def _warm_stash(jit_fn, constants):
    ssize, feat_dim, chunk_size, num_lanes = 4, 16, 16, 2
    ldf, stridef = feat_dim, chunk_size * feat_dim
    lds, strides = feat_dim, ssize * feat_dim
    lanes = _ivector_lanes(num_lanes, chunk_frames=chunk_size)
    feats = torch.randn(num_lanes * stridef, dtype=torch.float32,
                        device="npu")
    stash = torch.zeros(2 * strides, dtype=torch.float32, device="npu")
    jit_fn[(ssize, num_lanes)](lanes, feats, ldf, stridef, stash, ssize, lds,
                               strides, chunk_size, feat_dim, num_lanes,
                               **constants)


def _warm_lin_quad(jit_fn, constants):
    ivector_dim, num_lanes = 128, 2
    ldq, strideq, stridel = ivector_dim, ivector_dim * ivector_dim, ivector_dim
    lanes = _ivector_lanes(num_lanes, chunk_frames=16)
    quadratic = torch.randn(num_lanes * strideq, dtype=torch.float32,
                            device="npu")
    linear = torch.randn(num_lanes * stridel, dtype=torch.float32,
                         device="npu")
    jit_fn[(num_lanes,)](lanes, quadratic, ldq, strideq, linear, stridel,
                         ivector_dim, 1.0, 1.0, 0, num_lanes, **constants)


def _warm_linear_term(jit_fn, constants):
    num_gauss, feat_dim, ivector_dim, num_lanes = 8, 16, 128, 2
    lds, ldx, stridex, stridel = ivector_dim, feat_dim, num_gauss * feat_dim, \
        ivector_dim
    sigma = torch.randn(num_gauss * feat_dim * lds, dtype=torch.float32,
                        device="npu")
    X = torch.randn(num_lanes * stridex, dtype=torch.float32, device="npu")
    linear = torch.zeros(num_lanes * stridel, dtype=torch.float32,
                         device="npu")
    jit_fn[(num_gauss,)](sigma, lds, X, ldx, stridex, linear, stridel,
                         num_gauss, feat_dim, ivector_dim, num_lanes,
                         **constants)


def _warm_sp_to_dense(jit_fn, constants):
    n, num_lanes = 32, 2
    strides, lda, stridea = n * (n + 1) // 2, n, n * n
    lanes = _ivector_lanes(num_lanes, chunk_frames=16)
    A_sp = torch.randn(num_lanes * strides, dtype=torch.float32, device="npu")
    A = torch.zeros(num_lanes * stridea, dtype=torch.float32, device="npu")
    grid = ((n + 31) // 32, (n + 31) // 32, num_lanes)
    jit_fn[grid](lanes, A_sp, strides, A, lda, stridea, n, num_lanes,
                 **constants)


def _warm_sum_post(jit_fn, constants):
    chunk_size, num_gauss, num_lanes = 16, 8, 2
    ldp, stridep, strideg = num_gauss, chunk_size * num_gauss, num_gauss
    lanes = _ivector_lanes(num_lanes, chunk_frames=chunk_size)
    posteriors = torch.rand(num_lanes * stridep, dtype=torch.float32,
                            device="npu")
    gamma = torch.zeros(num_lanes * strideg, dtype=torch.float32,
                        device="npu")
    grid = ((num_gauss + 127) // 128, num_lanes)
    jit_fn[grid](lanes, posteriors, ldp, stridep, gamma, strideg, chunk_size,
                 num_gauss, 1.0, num_lanes, **constants)


def _warm_init_channels(jit_fn, constants):
    num_gauss, feat_dim, num_lanes = 8, 16, 2
    strideg, ldx, stridex = num_gauss, feat_dim, num_gauss * feat_dim
    lanes = _ivector_lanes(num_lanes, chunk_frames=16)
    gamma = torch.zeros(num_lanes * strideg, dtype=torch.float32,
                        device="npu")
    X = torch.zeros(num_lanes * stridex, dtype=torch.float32, device="npu")
    jit_fn[(num_lanes,)](lanes, gamma, strideg, X, ldx, stridex, num_gauss,
                         feat_dim, num_lanes, **constants)


def _warm_apply_stash(jit_fn, constants):
    num_gauss, feat_dim, num_lanes = 8, 16, 2
    strideg, ldx, stridex = num_gauss, feat_dim, num_gauss * feat_dim
    lds, strides = feat_dim, num_gauss * feat_dim
    lanes = _ivector_lanes(num_lanes, chunk_frames=16)
    gamma = torch.rand(num_lanes * strideg, dtype=torch.float32, device="npu")
    gamma_stash = torch.zeros(num_lanes * strideg, dtype=torch.float32,
                              device="npu")
    X = torch.randn(num_lanes * stridex, dtype=torch.float32, device="npu")
    X_stash = torch.zeros(num_lanes * strides, dtype=torch.float32,
                          device="npu")
    jit_fn[(num_lanes,)](lanes, gamma, gamma_stash, strideg, X, ldx, stridex,
                         X_stash, lds, strides, num_gauss, feat_dim,
                         num_lanes, **constants)


def build_batched_ivector_specs():
    variants = []
    abi = []

    def one(jit_fn, suffix, constants, signature, warmup, abi_name, params,
            grid_code, assignments, guard):
        idx = len(variants)
        variants.append(VariantSpec(jit_fn, jit_fn.__name__, suffix,
                                    constants, signature, warmup))
        abi.append(AbiSpec(abi_name, params, "batched_ivector", grid_code,
                           assignments, _fields_of(signature),
                           variant_index=idx, guard=guard))

    def ld(name):
        return ("const_cast<int32_t*>", name) if name == "lanes_data" else \
            ("const_cast<float*>", name)

    # --- batched_square_matrix ---
    one(batched_square_matrix_kernel_f32, "bm32bn32",
        {"BLOCK_M": 32, "BLOCK_N": 32}, SIG_SQUARE, _warm_square,
        "batched_square_matrix_f32",
        [("const float*", "feats"), ("int", "ldf"), ("int", "stridef"),
         ("float*", "feats_sq"), ("int", "lds"), ("int", "strides"),
         ("int", "chunk_frames"), ("int", "num_cols"), ("int", "num_lanes"),
         STREAM],
        ("const int gridX = (chunk_frames + 31) / 32;\n"
         "  const int gridY = (num_cols + 31) / 32;\n"
         "  const int gridZ = num_lanes;"),
        [("arg0", "const_cast<float*>(feats)"), ("arg1", "ldf"),
         ("arg2", "stridef"), ("arg3", "feats_sq"), ("arg4", "lds"),
         ("arg5", "strides"), ("arg6", "chunk_frames"), ("arg7", "num_cols"),
         ("arg8", "num_lanes")],
        "num_lanes <= 0 || chunk_frames <= 0")

    # --- batched_zero_invalid_posteriors ---
    one(batched_zero_invalid_posteriors_kernel_f32, "bm32bn32",
        {"BLOCK_M": 32, "BLOCK_N": 32}, SIG_ZERO_INVALID,
        _warm_zero_invalid, "batched_zero_invalid_posteriors_f32",
        [("const int32_t*", "lanes_data"), ("float*", "posteriors"),
         ("int", "ldp"), ("int", "stridep"), ("int", "chunk_size"),
         ("int", "num_gauss"), ("int", "right"), ("int", "num_lanes"),
         STREAM],
        ("const int gridX = (num_gauss + 31) / 32;\n"
         "  const int gridY = (chunk_size + 31) / 32;\n"
         "  const int gridZ = num_lanes;"),
        [("arg0", "const_cast<int32_t*>(lanes_data)"),
         ("arg1", "posteriors"), ("arg2", "ldp"), ("arg3", "stridep"),
         ("arg4", "chunk_size"), ("arg5", "num_gauss"), ("arg6", "right"),
         ("arg7", "num_lanes")],
        "num_lanes <= 0 || chunk_size <= 0")

    # --- batched_splice_features ---
    one(batched_splice_features_kernel_f32, "bc32",
        {"BLOCK_C": 32}, SIG_SPLICE, _warm_splice,
        "batched_splice_features_f32",
        [("const int32_t*", "lanes_data"), ("const float*", "feats_in"),
         ("int", "ldi"), ("int", "stridei"), ("const float*", "feats_stash"),
         ("int", "ldst"), ("int", "stridest"), ("float*", "feats_out"),
         ("int", "ldo"), ("int", "strideo"), ("int", "chunk_size"),
         ("int", "feat_dim"), ("int", "left"), ("int", "right"),
         ("int", "num_lanes"), STREAM],
        ("const int gridX = chunk_size;\n  const int gridY = num_lanes;\n"
         "  const int gridZ = 1;"),
        [("arg0", "const_cast<int32_t*>(lanes_data)"),
         ("arg1", "const_cast<float*>(feats_in)"), ("arg2", "ldi"),
         ("arg3", "stridei"), ("arg4", "const_cast<float*>(feats_stash)"),
         ("arg5", "ldst"), ("arg6", "stridest"), ("arg7", "feats_out"),
         ("arg8", "ldo"), ("arg9", "strideo"), ("arg10", "chunk_size"),
         ("arg11", "feat_dim"), ("arg12", "left"), ("arg13", "right"),
         ("arg14", "num_lanes")],
        "num_lanes <= 0 || chunk_size <= 0")

    # --- batched_shift_feats (grid: (num_lanes, ssize)) ---
    one(batched_shift_feats_kernel_f32, "bc32",
        {"BLOCK_C": 32}, SIG_SHIFT, _warm_shift, "batched_shift_feats_f32",
        [("const int32_t*", "lanes_data"), ("const float*", "feats"),
         ("int", "ldf"), ("int", "stridef"), ("float*", "stash"),
         ("int", "ssize"), ("int", "lds"), ("int", "strides"),
         ("int", "chunk_size"), ("int", "feat_dim"), ("int", "num_lanes"),
         STREAM],
        ("const int gridX = num_lanes;\n  const int gridY = ssize;\n"
         "  const int gridZ = 1;"),
        [("arg0", "const_cast<int32_t*>(lanes_data)"),
         ("arg1", "const_cast<float*>(feats)"), ("arg2", "ldf"),
         ("arg3", "stridef"), ("arg4", "stash"), ("arg5", "ssize"),
         ("arg6", "lds"), ("arg7", "strides"), ("arg8", "chunk_size"),
         ("arg9", "feat_dim"), ("arg10", "num_lanes")],
        "num_lanes <= 0 || ssize <= 0")

    # --- batched_stash_feats (grid: (ssize, num_lanes)) ---
    one(batched_stash_feats_kernel_f32, "bc32",
        {"BLOCK_C": 32}, SIG_STASH, _warm_stash, "batched_stash_feats_f32",
        [("const int32_t*", "lanes_data"), ("const float*", "feats"),
         ("int", "ldf"), ("int", "stridef"), ("float*", "stash"),
         ("int", "ssize"), ("int", "lds"), ("int", "strides"),
         ("int", "chunk_size"), ("int", "feat_dim"), ("int", "num_lanes"),
         STREAM],
        ("const int gridX = ssize;\n  const int gridY = num_lanes;\n"
         "  const int gridZ = 1;"),
        [("arg0", "const_cast<int32_t*>(lanes_data)"),
         ("arg1", "const_cast<float*>(feats)"), ("arg2", "ldf"),
         ("arg3", "stridef"), ("arg4", "stash"), ("arg5", "ssize"),
         ("arg6", "lds"), ("arg7", "strides"), ("arg8", "chunk_size"),
         ("arg9", "feat_dim"), ("arg10", "num_lanes")],
        "num_lanes <= 0 || ssize <= 0")

    # --- batched_update_linear_quadratic ---
    one(batched_update_linear_quadratic_kernel_f32, "bd128",
        {"BLOCK_D": 128}, SIG_LIN_QUAD, _warm_lin_quad,
        "batched_update_linear_quadratic_f32",
        [("const int32_t*", "lanes_data"), ("float*", "quadratic"),
         ("int", "ldq"), ("int", "strideq"), ("float*", "linear"),
         ("int", "stridel"), ("int", "ivector_dim"), ("float", "prior_offset"),
         ("float", "posterior_scale"), ("int", "max_count"),
         ("int", "num_lanes"), STREAM],
        ("const int gridX = num_lanes;\n  const int gridY = 1;\n"
         "  const int gridZ = 1;"),
        [("arg0", "const_cast<int32_t*>(lanes_data)"), ("arg1", "quadratic"),
         ("arg2", "ldq"), ("arg3", "strideq"), ("arg4", "linear"),
         ("arg5", "stridel"), ("arg6", "ivector_dim"),
         ("arg7", "prior_offset"), ("arg8", "posterior_scale"),
         ("arg9", "max_count"), ("arg10", "num_lanes")],
        "num_lanes <= 0")

    # --- batched_compute_linear_term ---
    one(batched_compute_linear_term_kernel_f32, "bc128br16",
        {"BLOCK_C": 128, "BLOCK_R": 16}, SIG_LINEAR_TERM,
        _warm_linear_term, "batched_compute_linear_term_f32",
        [("const float*", "sigma"), ("int", "lds"), ("const float*", "X"),
         ("int", "ldx"), ("int", "stridex"), ("float*", "linear"),
         ("int", "stridel"), ("int", "num_gauss"), ("int", "feat_dim"),
         ("int", "ivector_dim"), ("int", "num_lanes"), STREAM],
        ("const int gridX = num_gauss;\n  const int gridY = 1;\n"
         "  const int gridZ = 1;"),
        [("arg0", "const_cast<float*>(sigma)"), ("arg1", "lds"),
         ("arg2", "const_cast<float*>(X)"), ("arg3", "ldx"),
         ("arg4", "stridex"), ("arg5", "linear"), ("arg6", "stridel"),
         ("arg7", "num_gauss"), ("arg8", "feat_dim"),
         ("arg9", "ivector_dim"), ("arg10", "num_lanes")],
        "num_gauss <= 0 || num_lanes <= 0")

    # --- batched_convert_sp_to_dense ---
    one(batched_convert_sp_to_dense_kernel_f32, "bm32bn32",
        {"BLOCK_M": 32, "BLOCK_N": 32}, SIG_SP_TO_DENSE,
        _warm_sp_to_dense, "batched_convert_sp_to_dense_f32",
        [("const int32_t*", "lanes_data"), ("const float*", "A_sp"),
         ("int", "strides"), ("float*", "A"), ("int", "lda"),
         ("int", "stridea"), ("int", "n"), ("int", "num_lanes"), STREAM],
        ("const int gridX = (n + 31) / 32;\n"
         "  const int gridY = (n + 31) / 32;\n"
         "  const int gridZ = num_lanes;"),
        [("arg0", "const_cast<int32_t*>(lanes_data)"),
         ("arg1", "const_cast<float*>(A_sp)"), ("arg2", "strides"),
         ("arg3", "A"), ("arg4", "lda"), ("arg5", "stridea"), ("arg6", "n"),
         ("arg7", "num_lanes")],
        "n <= 0 || num_lanes <= 0")

    # --- batched_sum_posteriors ---
    one(batched_sum_posteriors_kernel_f32, "bn128",
        {"BLOCK_N": 128}, SIG_SUM_POST, _warm_sum_post,
        "batched_sum_posteriors_f32",
        [("const int32_t*", "lanes_data"), ("const float*", "posteriors"),
         ("int", "ldp"), ("int", "stridep"), ("float*", "gamma"),
         ("int", "strideg"), ("int", "chunk_size"), ("int", "num_gauss"),
         ("float", "post_scale"), ("int", "num_lanes"), STREAM],
        ("const int gridX = (num_gauss + 127) / 128;\n"
         "  const int gridY = num_lanes;\n"
         "  const int gridZ = 1;"),
        [("arg0", "const_cast<int32_t*>(lanes_data)"),
         ("arg1", "const_cast<float*>(posteriors)"), ("arg2", "ldp"),
         ("arg3", "stridep"), ("arg4", "gamma"), ("arg5", "strideg"),
         ("arg6", "chunk_size"), ("arg7", "num_gauss"),
         ("arg8", "post_scale"), ("arg9", "num_lanes")],
        "num_lanes <= 0 || chunk_size <= 0")

    # --- batched_initialize_channels ---
    one(batched_initialize_channels_kernel_f32, "bn32bc32",
        {"BLOCK_N": 32, "BLOCK_C": 32}, SIG_INIT_CHANNELS,
        _warm_init_channels, "batched_initialize_channels_f32",
        [("const int32_t*", "lanes_data"), ("float*", "gamma"),
         ("int", "strideg"), ("float*", "X"), ("int", "ldx"),
         ("int", "stridex"), ("int", "num_gauss"), ("int", "feat_dim"),
         ("int", "num_lanes"), STREAM],
        ("const int gridX = num_lanes;\n  const int gridY = 1;\n"
         "  const int gridZ = 1;"),
        [("arg0", "const_cast<int32_t*>(lanes_data)"), ("arg1", "gamma"),
         ("arg2", "strideg"), ("arg3", "X"), ("arg4", "ldx"),
         ("arg5", "stridex"), ("arg6", "num_gauss"), ("arg7", "feat_dim"),
         ("arg8", "num_lanes")],
        "num_lanes <= 0")

    # --- batched_apply_and_update_stash ---
    one(batched_apply_and_update_stash_kernel_f32, "bn32bc32",
        {"BLOCK_N": 32, "BLOCK_C": 32}, SIG_APPLY_STASH,
        _warm_apply_stash, "batched_apply_and_update_stash_f32",
        [("const int32_t*", "lanes_data"), ("float*", "gamma"),
         ("float*", "gamma_stash"), ("int", "strideg"), ("float*", "X"),
         ("int", "ldx"), ("int", "stridex"), ("float*", "X_stash"),
         ("int", "lds"), ("int", "strides"), ("int", "num_gauss"),
         ("int", "feat_dim"), ("int", "num_lanes"), STREAM],
        ("const int gridX = num_lanes;\n  const int gridY = 1;\n"
         "  const int gridZ = 1;"),
        [("arg0", "const_cast<int32_t*>(lanes_data)"), ("arg1", "gamma"),
         ("arg2", "gamma_stash"), ("arg3", "strideg"), ("arg4", "X"),
         ("arg5", "ldx"), ("arg6", "stridex"), ("arg7", "X_stash"),
         ("arg8", "lds"), ("arg9", "strides"), ("arg10", "num_gauss"),
         ("arg11", "feat_dim"), ("arg12", "num_lanes")],
        "num_lanes <= 0")

    return variants, abi


# ===========================================================================
# batched_nnet3 (cudadecoder) — 3 ABI fns.  The kernels take a trailing
# max_frames runtime arg that the C++ ABI derives from the batch strides
# (same formula as the NVIDIA 3-layer launcher in aot/nvidia).
# Slot assignment: 6 int64 fields per slot
# [ichannel, n_frames_in_context, n_new_frames, features_ptr, ivectors_ptr,
#  0].
# ===========================================================================

SIG_NNET3_BUILD = {i: ("*i64" if i == 0 else "*fp32" if i <= 3 else "i32")
                   for i in range(15)}   # max_frames at 14 (derived)
SIG_NNET3_FLUSH = {i: ("*i64" if i == 0 else "*fp32" if i <= 3 else "i32")
                   for i in range(14)}   # max_frames at 13 (derived)
SIG_NNET3_SAVE = {i: ("*i64" if i == 0 else "*fp32" if i <= 2 else "i32")
                  for i in range(13)}    # max_frames at 12 (derived)


def _nnet3_make_assign(feature_ptr, ivector_ptr, ichannel, n_ctx, n_new):
    return torch.tensor(
        [ichannel, n_ctx, n_new, feature_ptr, ivector_ptr, 0],
        dtype=torch.int64, device="npu")


def _nnet3_fixtures():
    input_dim, ivector_dim, batch_size = 64, 32, 2
    total_left, total_right = 4, 3
    total_context = total_left + total_right
    max_frames = 16
    ctx = torch.randn(batch_size * total_context, input_dim,
                      dtype=torch.float32, device="npu")
    out = torch.zeros(batch_size * max_frames, input_dim,
                      dtype=torch.float32, device="npu")
    ivecs = torch.zeros(batch_size, ivector_dim, dtype=torch.float32,
                        device="npu")
    feats = torch.randn(batch_size * 8, input_dim, dtype=torch.float32,
                        device="npu")
    slot0_ivec = torch.randn(ivector_dim, dtype=torch.float32, device="npu")
    slot1_ivec = torch.randn(ivector_dim, dtype=torch.float32, device="npu")
    assign = torch.cat([
        _nnet3_make_assign(feats.data_ptr(), slot0_ivec.data_ptr(), 0, 0, 5),
        _nnet3_make_assign((feats[8:]).data_ptr(), slot1_ivec.data_ptr(),
                           1, 3, 4),
    ])
    assign_flush = torch.cat([
        _nnet3_make_assign(feats.data_ptr(), slot0_ivec.data_ptr(), 0, 5, 0),
        _nnet3_make_assign((feats[8:]).data_ptr(), slot1_ivec.data_ptr(),
                           1, 4, 0),
    ])
    grid = (1, max_frames, batch_size)
    ctx_ch, ctx_fr = total_context * input_dim, input_dim
    bctx_b, bctx_f = max_frames * input_dim, input_dim
    return dict(input_dim=input_dim, ivector_dim=ivector_dim,
                batch_size=batch_size, total_left=total_left,
                total_right=total_right, total_context=total_context,
                max_frames=max_frames, ctx=ctx, out=out, ivecs=ivecs,
                assign=assign, assign_flush=assign_flush, grid=grid,
                ctx_ch=ctx_ch, ctx_fr=ctx_fr, bctx_b=bctx_b, bctx_f=bctx_f,
                feat_fr=input_dim, ivec_ld=ivector_dim)


def _warm_nnet3_build(jit_fn, constants):
    f = _nnet3_fixtures()
    jit_fn[f["grid"]](f["assign"], f["ctx"], f["out"], f["ivecs"],
                      f["batch_size"], f["input_dim"], f["ivector_dim"],
                      f["total_left"], f["ctx_ch"], f["ctx_fr"], f["bctx_b"],
                      f["bctx_f"], f["feat_fr"], f["ivec_ld"],
                      f["max_frames"], num_warps=2, **constants)


def _warm_nnet3_flush(jit_fn, constants):
    f = _nnet3_fixtures()
    jit_fn[f["grid"]](f["assign_flush"], f["ctx"], f["out"], f["ivecs"],
                      f["batch_size"], f["input_dim"], f["ivector_dim"],
                      f["total_right"], f["ctx_ch"], f["ctx_fr"], f["bctx_b"],
                      f["bctx_f"], f["ivec_ld"],
                      f["max_frames"], num_warps=2, **constants)


def _warm_nnet3_save(jit_fn, constants):
    f = _nnet3_fixtures()
    jit_fn[f["grid"]](f["assign_flush"], f["ctx"], f["out"],
                      f["batch_size"], f["input_dim"], f["total_left"],
                      f["total_right"], f["total_context"],
                      f["ctx_ch"], f["ctx_fr"], f["bctx_b"], f["bctx_f"],
                      f["max_frames"], num_warps=2, **constants)


GRID_NNET3_BUILD = (
    "const int max_dim = (input_dim > ivector_dim) ? input_dim : ivector_dim;\n"
    "  const int max_frames = (batch_size == 0)\n"
    "      ? 0 : (d_batch_with_context_batch_stride /\n"
    "             d_batch_with_context_frame_stride);\n"
    "  const int gridX = (max_dim + 127) / 128;\n"
    "  const int gridY = max_frames;\n"
    "  const int gridZ = batch_size;")
GRID_NNET3_SAVE = (
    "const int max_frames = (batch_size == 0)\n"
    "      ? 0 : (d_batch_with_context_batch_stride /\n"
    "             d_batch_with_context_frame_stride);\n"
    "  const int gridX = (input_dim + 127) / 128;\n"
    "  const int gridY = max_frames;\n"
    "  const int gridZ = batch_size;")


def build_batched_nnet3_specs():
    variants = []
    abi = []

    def one(jit_fn, suffix, signature, warmup, abi_name, params, grid_code,
            assignments, guard):
        idx = len(variants)
        variants.append(VariantSpec(jit_fn, jit_fn.__name__, suffix,
                                    {"BLOCK_D": 128}, signature, warmup))
        abi.append(AbiSpec(abi_name, params, "batched_nnet3", grid_code,
                           assignments, _fields_of(signature),
                           variant_index=idx, guard=guard))

    # --- build_batch_with_context ---
    one(build_batch_with_context_kernel_f32, "bd128", SIG_NNET3_BUILD,
        _warm_nnet3_build, "build_batch_with_context_f32",
        [("const int64_t*", "d_batch_slot_assignement"),
         ("const float*", "d_all_context_frames"),
         ("float*", "d_batch_with_context"), ("float*", "d_batch_ivectors"),
         ("int", "batch_size"), ("int", "input_dim"), ("int", "ivector_dim"),
         ("int", "total_nnet_left_context"),
         ("int", "d_all_context_frames_channel_stride"),
         ("int", "d_all_context_frames_frame_stride"),
         ("int", "d_batch_with_context_batch_stride"),
         ("int", "d_batch_with_context_frame_stride"),
         ("int", "d_features_frame_stride"), ("int", "d_batch_ivectors_stride"),
         STREAM],
        GRID_NNET3_BUILD,
        [("arg0", "const_cast<int64_t*>(d_batch_slot_assignement)"),
         ("arg1", "const_cast<float*>(d_all_context_frames)"),
         ("arg2", "d_batch_with_context"), ("arg3", "d_batch_ivectors"),
         ("arg4", "batch_size"), ("arg5", "input_dim"),
         ("arg6", "ivector_dim"), ("arg7", "total_nnet_left_context"),
         ("arg8", "d_all_context_frames_channel_stride"),
         ("arg9", "d_all_context_frames_frame_stride"),
         ("arg10", "d_batch_with_context_batch_stride"),
         ("arg11", "d_batch_with_context_frame_stride"),
         ("arg12", "d_features_frame_stride"),
         ("arg13", "d_batch_ivectors_stride"), ("arg14", "max_frames")],
        "batch_size <= 0")

    # --- build_batch_with_context_context_flush ---
    one(build_batch_with_context_context_flush_kernel_f32, "bd128",
        SIG_NNET3_FLUSH, _warm_nnet3_flush,
        "build_batch_with_context_context_flush_f32",
        [("const int64_t*", "d_batch_slot_assignement"),
         ("const float*", "d_all_context_frames"),
         ("float*", "d_batch_with_context"), ("float*", "d_batch_ivectors"),
         ("int", "batch_size"), ("int", "input_dim"), ("int", "ivector_dim"),
         ("int", "total_nnet_right_context"),
         ("int", "d_all_context_frames_channel_stride"),
         ("int", "d_all_context_frames_frame_stride"),
         ("int", "d_batch_with_context_batch_stride"),
         ("int", "d_batch_with_context_frame_stride"),
         ("int", "d_batch_ivectors_stride"), STREAM],
        GRID_NNET3_BUILD,
        [("arg0", "const_cast<int64_t*>(d_batch_slot_assignement)"),
         ("arg1", "const_cast<float*>(d_all_context_frames)"),
         ("arg2", "d_batch_with_context"), ("arg3", "d_batch_ivectors"),
         ("arg4", "batch_size"), ("arg5", "input_dim"),
         ("arg6", "ivector_dim"), ("arg7", "total_nnet_right_context"),
         ("arg8", "d_all_context_frames_channel_stride"),
         ("arg9", "d_all_context_frames_frame_stride"),
         ("arg10", "d_batch_with_context_batch_stride"),
         ("arg11", "d_batch_with_context_frame_stride"),
         ("arg12", "d_batch_ivectors_stride"), ("arg13", "max_frames")],
        "batch_size <= 0")

    # --- save_context_from_batch ---
    one(save_context_from_batch_kernel_f32, "bd128", SIG_NNET3_SAVE,
        _warm_nnet3_save, "save_context_from_batch_f32",
        [("const int64_t*", "d_batch_slot_assignement"),
         ("float*", "d_all_context_frames"),
         ("const float*", "d_batch_with_context"), ("int", "batch_size"),
         ("int", "input_dim"), ("int", "total_nnet_left_context"),
         ("int", "total_nnet_right_context"), ("int", "total_nnet_context"),
         ("int", "d_all_context_frames_channel_stride"),
         ("int", "d_all_context_frames_frame_stride"),
         ("int", "d_batch_with_context_batch_stride"),
         ("int", "d_batch_with_context_frame_stride"), STREAM],
        GRID_NNET3_SAVE,
        [("arg0", "const_cast<int64_t*>(d_batch_slot_assignement)"),
         ("arg1", "d_all_context_frames"),
         ("arg2", "const_cast<float*>(d_batch_with_context)"),
         ("arg3", "batch_size"), ("arg4", "input_dim"),
         ("arg5", "total_nnet_left_context"),
         ("arg6", "total_nnet_right_context"),
         ("arg7", "total_nnet_context"),
         ("arg8", "d_all_context_frames_channel_stride"),
         ("arg9", "d_all_context_frames_frame_stride"),
         ("arg10", "d_batch_with_context_batch_stride"),
         ("arg11", "d_batch_with_context_frame_stride"),
         ("arg12", "max_frames")],
        "batch_size <= 0")

    return variants, abi


def build_batch_copy_specs():
    """One kernel copies a descriptor table of independent FP32 matrices."""
    from kernels.cudamatrix.batch_copy_npu import batch_copy_mats_kernel_f32

    def warm(fn, constants):
        source = torch.randn(3, 32, device='npu')
        output = torch.zeros_like(source)
        descriptors = torch.tensor([
            [source.data_ptr() + i * 128, output.data_ptr() + i * 128,
             1, 32, 32, 32, 0, 0] for i in range(3)
        ], dtype=torch.int64, device='npu')
        fn[(3, 2)](descriptors, **constants)

    variant = VariantSpec(batch_copy_mats_kernel_f32,
                          'batch_copy_mats_kernel_f32', 'bm16_bn16',
                          {'BLOCK_M': 16, 'BLOCK_N': 16}, {0: '*i64'}, warm)
    abi = AbiSpec(
        'batch_copy_device_f32',
        [('const int64_t*', 'descriptors'), ('int', 'count'),
         ('int', 'tiles'), ('CUstream', 'stream')],
        'batch_copy',
        'const int gridX = count;\n  const int gridY = tiles;\n  const int gridZ = 1;',
        [('arg0', 'const_cast<int64_t*>(descriptors)')],
        [('int64_t*', 'arg0')], variant_index=0,
        guard='count <= 0 || tiles <= 0')
    return [variant], [abi]
