"""Shared add-diag-vec-mat kernel source."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import triton.language as tl


_COMPAT_PATH = Path(__file__).resolve().parents[1] / "compat.py"
_SPEC = spec_from_file_location("kaldi_shared_compat_add_diag_vec_mat", _COMPAT_PATH)
_COMPAT = module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(_COMPAT)
kaldi_jit = _COMPAT.kaldi_jit


@kaldi_jit(
    do_not_specialize=["mat2_col_stride", "mat2_row_stride", "mat_stride", "rows", "cols"]
)
def add_diag_vec_mat_kernel_f32(
    mat_ptr,
    mat2_ptr,
    vec_ptr,
    alpha,
    beta,
    rows,
    cols,
    mat_stride,
    mat2_row_stride,
    mat2_col_stride,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    total = rows * cols
    mask = offs < total

    row = offs // cols
    col = offs - row * cols

    mat_offs = row * mat_stride + col
    mat2_offs = row * mat2_row_stride + col * mat2_col_stride

    vec_vals = tl.load(vec_ptr + row, mask=mask, other=0.0)
    mat_vals = tl.load(mat_ptr + mat_offs, mask=mask, other=0.0)
    mat2_vals = tl.load(mat2_ptr + mat2_offs, mask=mask, other=0.0)
    result = alpha * vec_vals * mat2_vals + beta * mat_vals
    tl.store(mat_ptr + mat_offs, result, mask=mask)


def add_diag_vec_mat(
    alpha: float,
    mat,
    mat_dim_rows: int,
    mat_dim_cols: int,
    mat_stride: int,
    vec,
    mat2,
    mat2_row_stride: int,
    mat2_col_stride: int,
    beta: float,
    BLOCK_M: int,
    BLOCK_N: int,
):
    block = BLOCK_M * BLOCK_N
    grid = ((mat_dim_rows * mat_dim_cols + block - 1) // block,)

    add_diag_vec_mat_kernel_f32[grid](
        mat,
        mat2,
        vec,
        alpha,
        beta,
        mat_dim_rows,
        mat_dim_cols,
        mat_stride,
        mat2_row_stride,
        mat2_col_stride,
        BLOCK=block,
    )
    return mat


def add_diag_vec_mat_triton(alpha: float, mat, mat_dim_rows: int, mat_dim_cols: int,
                            mat_stride: int, vec, mat2,
                            mat2_row_stride: int, mat2_col_stride: int, beta: float,
                            BLOCK_M: int = 16, BLOCK_N: int = 16):
    return add_diag_vec_mat(
        alpha,
        mat,
        mat_dim_rows,
        mat_dim_cols,
        mat_stride,
        vec,
        mat2,
        mat2_row_stride,
        mat2_col_stride,
        beta,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
    )


def add_diag_vec_mat_npu(alpha: float, mat, mat_dim_rows: int, mat_dim_cols: int,
                         mat_stride: int, vec, mat2,
                         mat2_row_stride: int, mat2_col_stride: int, beta: float,
                         BLOCK_M: int = 32, BLOCK_N: int = 32):
    return add_diag_vec_mat(
        alpha,
        mat,
        mat_dim_rows,
        mat_dim_cols,
        mat_stride,
        vec,
        mat2,
        mat2_row_stride,
        mat2_col_stride,
        beta,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
    )
