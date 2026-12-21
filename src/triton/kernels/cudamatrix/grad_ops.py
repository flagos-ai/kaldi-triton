"""
Shared Triton implementations of gradient kernels from cu-kernels.cu (A4).

Kernels implemented:
    - diff_group_pnorm_kernel_f32
    - diff_normalize_per_row_kernel_f32
"""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import torch
import triton.language as tl

_COMPAT_PATH = Path(__file__).resolve().parents[1] / "compat.py"
_SPEC = spec_from_file_location("kaldi_shared_compat_" + Path(__file__).stem, _COMPAT_PATH)
_COMPAT = module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(_COMPAT)
kaldi_jit = _COMPAT.kaldi_jit


@kaldi_jit(
    do_not_specialize=[
        "rows",
        "cols",
        "id_stride",
        "iv_stride",
        "ov_stride",
        "od_stride",
        "group_size",
        "power",
    ]
)
def diff_group_pnorm_kernel_f32(
    id_ptr,
    iv_ptr,
    ov_ptr,
    od_ptr,
    rows,
    cols,
    id_stride,
    iv_stride,
    ov_stride,
    od_stride,
    group_size,
    power,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_x = tl.program_id(0)
    pid_y = tl.program_id(1)

    offs_n = pid_x * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = pid_y * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_n = offs_n < cols
    mask_m = offs_m < rows
    mask = mask_m[:, None] & mask_n[None, :]

    src_j = offs_n // group_size
    num_groups = cols // group_size
    safe_src_j = tl.minimum(src_j, num_groups - 1)

    iv_offs = offs_m[:, None] * iv_stride + offs_n[None, :]
    ov_offs = offs_m[:, None] * ov_stride + safe_src_j[None, :]
    od_offs = offs_m[:, None] * od_stride + safe_src_j[None, :]
    id_offs = offs_m[:, None] * id_stride + offs_n[None, :]

    iv_vals = tl.load(iv_ptr + iv_offs, mask=mask, other=0.0)
    ov_vals = tl.load(ov_ptr + ov_offs, mask=mask, other=1.0)
    od_vals = tl.load(od_ptr + od_offs, mask=mask, other=0.0)

    abs_iv = tl.abs(iv_vals)
    sign_iv = tl.where(iv_vals >= 0.0, 1.0, -1.0)
    ov_pos = ov_vals > 0.0

    safe_ov_p2 = tl.where(ov_pos, ov_vals, 1.0)
    ans_p2 = tl.where(ov_pos, iv_vals / safe_ov_p2, 0.0)
    ans_p1 = tl.where(iv_vals == 0.0, 0.0, sign_iv)
    ans_inf = tl.where(ov_pos, sign_iv * tl.where(abs_iv == ov_vals, 1.0, 0.0), 0.0)

    safe_abs = tl.maximum(abs_iv, 1e-30)
    safe_ov = tl.maximum(ov_vals, 1e-30)
    ans_gen = tl.where(
        ov_pos,
        sign_iv * tl.exp((power - 1.0) * tl.log(safe_abs))
        * tl.exp((1.0 - power) * tl.log(safe_ov)),
        0.0,
    )

    INF_THRESHOLD: tl.constexpr = 1e38
    ans = tl.where(
        power == 2.0,
        ans_p2,
        tl.where(
            power == 1.0,
            ans_p1,
            tl.where(power > INF_THRESHOLD, ans_inf, ans_gen),
        ),
    )
    tl.store(id_ptr + id_offs, ans * od_vals, mask=mask)


@kaldi_jit(
    do_not_specialize=[
        "rows",
        "cols",
        "id_stride",
        "iv_stride",
        "od_stride",
        "target_rms",
        "add_log_stddev",
        "in_place",
    ]
)
def diff_normalize_per_row_kernel_f32(
    id_ptr,
    iv_ptr,
    od_ptr,
    rows,
    cols,
    id_stride,
    iv_stride,
    od_stride,
    target_rms,
    add_log_stddev,
    in_place,
    BLOCK_N: tl.constexpr,
):
    K_SQ_FLOOR: tl.constexpr = 1.3552527156068805425e-20
    K_INV_FLOOR: tl.constexpr = 8589934592.0

    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < cols

    iv_base = iv_ptr + row * iv_stride
    od_base = od_ptr + row * od_stride
    id_base = id_ptr + row * id_stride

    iv_vals = tl.load(iv_base + offs, mask=mask, other=0.0)
    od_vals = tl.load(od_base + offs, mask=mask, other=0.0)

    dot_products = tl.sum(iv_vals * od_vals, axis=0)
    in_norm = tl.sum(iv_vals * iv_vals, axis=0)

    log_stddev_deriv = tl.where(
        add_log_stddev != 0,
        tl.load(od_base + cols) / tl.maximum(in_norm, cols * K_SQ_FLOOR),
        0.0,
    )

    inv_d_scaled = 1.0 / (cols * target_rms * target_rms)
    normed = in_norm * inv_d_scaled
    inv_norm = 1.0 / tl.sqrt(tl.maximum(normed, K_SQ_FLOOR))
    f = tl.where(inv_norm == K_INV_FLOOR, 0.0, inv_norm)
    dot_products = dot_products * f * f * f * inv_d_scaled

    id_vals = tl.load(id_base + offs, mask=mask, other=0.0)
    id_vals = id_vals + tl.where(add_log_stddev != 0, log_stddev_deriv * iv_vals, 0.0)
    id_vals = tl.where(in_place != 0, id_vals * f, id_vals + f * od_vals)
    id_vals = id_vals - dot_products * iv_vals

    tl.store(id_base + offs, id_vals, mask=mask)


def _next_pow2(n):
    p = 1
    while p < n:
        p <<= 1
    return p


def diff_group_pnorm_triton(
    iv: torch.Tensor,
    ov: torch.Tensor,
    od: torch.Tensor,
    group_size: int,
    power: float,
    BLOCK_M: int = 16,
    BLOCK_N: int = 16,
) -> torch.Tensor:
    rows, cols = iv.shape
    id_out = torch.zeros_like(iv)
    grid = ((cols + BLOCK_N - 1) // BLOCK_N, (rows + BLOCK_M - 1) // BLOCK_M)
    diff_group_pnorm_kernel_f32[grid](
        id_out,
        iv,
        ov,
        od,
        rows,
        cols,
        id_out.stride(0),
        iv.stride(0),
        ov.stride(0),
        od.stride(0),
        group_size,
        float(power),
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
    )
    return id_out


def diff_normalize_per_row_triton(
    id_in: torch.Tensor,
    iv: torch.Tensor,
    od: torch.Tensor,
    target_rms: float = 1.0,
    add_log_stddev: bool = False,
    in_place: bool = False,
    BLOCK_N: int = None,
) -> torch.Tensor:
    rows, cols = iv.shape
    if BLOCK_N is None:
        BLOCK_N = max(_next_pow2(cols), 32)
    grid = (rows,)
    diff_normalize_per_row_kernel_f32[grid](
        id_in,
        iv,
        od,
        rows,
        cols,
        id_in.stride(0),
        iv.stride(0),
        od.stride(0),
        float(target_rms),
        int(add_log_stddev),
        int(in_place),
        BLOCK_N=BLOCK_N,
    )
    return id_in


def diff_group_pnorm_npu(
    iv: torch.Tensor,
    ov: torch.Tensor,
    od: torch.Tensor,
    group_size: int,
    power: float,
    BLOCK_M: int = 16,
    BLOCK_N: int = 16,
) -> torch.Tensor:
    return diff_group_pnorm_triton(
        iv, ov, od, group_size, power, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N
    )


def diff_normalize_per_row_npu(
    id_in: torch.Tensor,
    iv: torch.Tensor,
    od: torch.Tensor,
    target_rms: float = 1.0,
    add_log_stddev: bool = False,
    in_place: bool = False,
    BLOCK_N: int = None,
) -> torch.Tensor:
    return diff_normalize_per_row_triton(
        id_in,
        iv,
        od,
        target_rms=target_rms,
        add_log_stddev=add_log_stddev,
        in_place=in_place,
        BLOCK_N=BLOCK_N,
    )
