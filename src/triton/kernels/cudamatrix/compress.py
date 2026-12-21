"""
Shared Triton implementations of integer compression/decompression kernels.

Corresponds to kernels in src/cudamatrix/cu-kernels.cu (A6):
  _cuda_compress_uint8_sign, _cuda_compress_bounds_check<I>,
  _cuda_compress_no_bounds_check<I>, _cuda_uncompress<I>

Type naming exception (A6): no _f32 suffix in C-ABI symbol names.
"""

import math
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import triton
import triton.language as tl

try:
    import torch
except Exception:  # pragma: no cover
    torch = None

_COMPAT_PATH = Path(__file__).resolve().parents[1] / "compat.py"
_SPEC = spec_from_file_location("kaldi_shared_compat_" + Path(__file__).stem, _COMPAT_PATH)
_COMPAT = module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(_COMPAT)
kaldi_jit = _COMPAT.kaldi_jit


BLOCK_R = 8
BLOCK_C = 32

DTYPE_INT8 = 0
DTYPE_UINT8 = 1
DTYPE_INT16 = 2
DTYPE_UINT16 = 3


@kaldi_jit(do_not_specialize=["rows", "cols", "src_stride", "dest_stride"])
def compress_uint8_sign_kernel(
    src_ptr,
    rows,
    cols,
    src_stride,
    dest_ptr,
    dest_stride,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)

    row_off = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    col_off = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)

    row_mask = row_off < rows
    col_mask = col_off < cols
    mask = row_mask[:, None] & col_mask[None, :]
    safe_row = tl.minimum(row_off, rows - 1)
    safe_col = tl.minimum(col_off, cols - 1)

    src_idx = safe_row[:, None] * src_stride + safe_col[None, :]
    src = tl.load(src_ptr + src_idx, mask=mask, other=0.0)
    out = tl.where(
        src > 0.0,
        tl.full(src.shape, 1, dtype=tl.uint8),
        tl.full(src.shape, 0, dtype=tl.uint8),
    )
    dest_idx = safe_row[:, None] * dest_stride + safe_col[None, :]
    tl.store(dest_ptr + dest_idx, out, mask=mask)


@kaldi_jit(do_not_specialize=["rows", "cols", "src_stride", "dest_stride", "inv_scale"])
def compress_bounds_check_kernel(
    src_ptr,
    rows,
    cols,
    src_stride,
    dest_ptr,
    dest_stride,
    inv_scale,
    DTYPE: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)

    row_off = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    col_off = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)

    row_mask = row_off < rows
    col_mask = col_off < cols
    mask = row_mask[:, None] & col_mask[None, :]
    safe_row = tl.minimum(row_off, rows - 1)
    safe_col = tl.minimum(col_off, cols - 1)

    src_idx = safe_row[:, None] * src_stride + safe_col[None, :]
    src = tl.load(src_ptr + src_idx, mask=mask, other=0.0)
    scaled = src * inv_scale
    # CUDA's __float2int_rn uses round-to-nearest-even.  Do the same
    # explicitly instead of using the away-from-zero half-way rule; the
    # latter differs for exact x.5 inputs and is observable in int16 output.
    lower = tl.floor(scaled)
    lower_i = lower.to(tl.int32)
    fraction = scaled - lower
    val = tl.where(
        fraction < 0.5,
        lower,
        tl.where(
            fraction > 0.5,
            lower + 1.0,
            tl.where((lower_i & 1) == 0, lower, lower + 1.0),
        ),
    )

    if DTYPE == 0:
        out = tl.clamp(val, -128.0, 127.0).to(tl.int8)
    elif DTYPE == 1:
        out = tl.clamp(val, 0.0, 255.0).to(tl.uint8)
    elif DTYPE == 2:
        out = tl.clamp(val, -32768.0, 32767.0).to(tl.int16)
    else:
        v = tl.clamp(val, 0.0, 65535.0).to(tl.int32)
        out = tl.where(v > 32767, (v - 65536).to(tl.int16), v.to(tl.int16))

    dest_idx = safe_row[:, None] * dest_stride + safe_col[None, :]
    tl.store(dest_ptr + dest_idx, out, mask=mask)


@kaldi_jit(do_not_specialize=["rows", "cols", "src_stride", "dest_stride", "inv_scale"])
def compress_no_bounds_check_kernel(
    src_ptr,
    rows,
    cols,
    src_stride,
    dest_ptr,
    dest_stride,
    inv_scale,
    DTYPE: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)

    row_off = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    col_off = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)

    row_mask = row_off < rows
    col_mask = col_off < cols
    mask = row_mask[:, None] & col_mask[None, :]
    safe_row = tl.minimum(row_off, rows - 1)
    safe_col = tl.minimum(col_off, cols - 1)

    src_idx = safe_row[:, None] * src_stride + safe_col[None, :]
    src = tl.load(src_ptr + src_idx, mask=mask, other=0.0)
    scaled = src * inv_scale
    # Match CUDA __float2int_rn (round-to-nearest-even), including ties.
    lower = tl.floor(scaled)
    lower_i = lower.to(tl.int32)
    fraction = scaled - lower
    val = tl.where(
        fraction < 0.5,
        lower,
        tl.where(
            fraction > 0.5,
            lower + 1.0,
            tl.where((lower_i & 1) == 0, lower, lower + 1.0),
        ),
    )

    if DTYPE == 0:
        out = val.to(tl.int8)
    elif DTYPE == 1:
        out = val.to(tl.uint8)
    elif DTYPE == 2:
        # The native path first rounds to int and then converts to int16;
        # preserve that narrowing conversion explicitly because Triton
        # float-to-int16 conversion saturates on the boundary (e.g. 32768).
        v = val.to(tl.int32)
        v = tl.where(v > 32767, v - 65536, tl.where(v < -32768, v + 65536, v))
        out = v.to(tl.int16)
    else:
        v = val.to(tl.int32)
        out = tl.where(v > 32767, (v - 65536).to(tl.int16), v.to(tl.int16))

    dest_idx = safe_row[:, None] * dest_stride + safe_col[None, :]
    tl.store(dest_ptr + dest_idx, out, mask=mask)


@kaldi_jit(do_not_specialize=["rows", "cols", "dest_stride", "src_stride", "scale"])
def uncompress_kernel(
    dest_ptr,
    rows,
    cols,
    dest_stride,
    src_ptr,
    src_stride,
    scale,
    DTYPE: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)

    row_off = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    col_off = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)

    row_mask = row_off < rows
    col_mask = col_off < cols
    mask = row_mask[:, None] & col_mask[None, :]
    safe_row = tl.minimum(row_off, rows - 1)
    safe_col = tl.minimum(col_off, cols - 1)

    src_idx = safe_row[:, None] * src_stride + safe_col[None, :]
    if DTYPE == 0:
        src = tl.load(src_ptr + src_idx, mask=mask, other=0).to(tl.int8)
        src_f32 = src.to(tl.float32)
    elif DTYPE == 1:
        src = tl.load(src_ptr + src_idx, mask=mask, other=0).to(tl.uint8)
        src_f32 = src.to(tl.float32)
    elif DTYPE == 2:
        src = tl.load(src_ptr + src_idx, mask=mask, other=0).to(tl.int16)
        src_f32 = src.to(tl.float32)
    else:
        src = tl.load(src_ptr + src_idx, mask=mask, other=0).to(tl.int16)
        src_i32 = src.to(tl.int32)
        src_f32 = tl.where(src_i32 < 0, src_i32 + 65536, src_i32).to(tl.float32)

    out = src_f32 * scale
    dest_idx = safe_row[:, None] * dest_stride + safe_col[None, :]
    tl.store(dest_ptr + dest_idx, out, mask=mask)


def _grid(rows, cols, block_r, block_c):
    return (math.ceil(rows / block_r), math.ceil(cols / block_c))


def compress_uint8_sign_triton(src, rows, cols, src_stride, dest, dest_stride,
                               BLOCK_R: int = BLOCK_R, BLOCK_C: int = BLOCK_C):
    compress_uint8_sign_kernel[_grid(rows, cols, BLOCK_R, BLOCK_C)](
        src, rows, cols, src_stride, dest, dest_stride, BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C
    )
    return dest


def compress_bounds_check_triton(src, rows, cols, src_stride, dest, dest_stride,
                                 inv_scale, dtype_code,
                                 BLOCK_R: int = BLOCK_R, BLOCK_C: int = BLOCK_C):
    compress_bounds_check_kernel[_grid(rows, cols, BLOCK_R, BLOCK_C)](
        src,
        rows,
        cols,
        src_stride,
        dest,
        dest_stride,
        float(inv_scale),
        DTYPE=int(dtype_code),
        BLOCK_R=BLOCK_R,
        BLOCK_C=BLOCK_C,
    )
    return dest


def compress_no_bounds_check_triton(src, rows, cols, src_stride, dest, dest_stride,
                                    inv_scale, dtype_code,
                                    BLOCK_R: int = BLOCK_R, BLOCK_C: int = BLOCK_C):
    compress_no_bounds_check_kernel[_grid(rows, cols, BLOCK_R, BLOCK_C)](
        src,
        rows,
        cols,
        src_stride,
        dest,
        dest_stride,
        float(inv_scale),
        DTYPE=int(dtype_code),
        BLOCK_R=BLOCK_R,
        BLOCK_C=BLOCK_C,
    )
    return dest


def uncompress_triton(dest, rows, cols, dest_stride, src, src_stride,
                      scale, dtype_code,
                      BLOCK_R: int = BLOCK_R, BLOCK_C: int = BLOCK_C):
    uncompress_kernel[_grid(rows, cols, BLOCK_R, BLOCK_C)](
        dest,
        rows,
        cols,
        dest_stride,
        src,
        src_stride,
        float(scale),
        DTYPE=int(dtype_code),
        BLOCK_R=BLOCK_R,
        BLOCK_C=BLOCK_C,
    )
    return dest


def _launch_compress_uint8_sign(src, dest, rows, cols, src_stride, dest_stride,
                                block_r: int = BLOCK_R, block_c: int = BLOCK_C):
    return compress_uint8_sign_triton(
        src, rows, cols, src_stride, dest, dest_stride, BLOCK_R=block_r, BLOCK_C=block_c
    )


def _launch_compress_bounds_check(src, dest, rows, cols, src_stride, dest_stride,
                                  inv_scale: float, dtype_code: int,
                                  block_r: int = BLOCK_R, block_c: int = BLOCK_C):
    return compress_bounds_check_triton(
        src,
        rows,
        cols,
        src_stride,
        dest,
        dest_stride,
        inv_scale,
        dtype_code,
        BLOCK_R=block_r,
        BLOCK_C=block_c,
    )


def _launch_compress_no_bounds_check(src, dest, rows, cols, src_stride, dest_stride,
                                     inv_scale: float, dtype_code: int,
                                     block_r: int = BLOCK_R, block_c: int = BLOCK_C):
    return compress_no_bounds_check_triton(
        src,
        rows,
        cols,
        src_stride,
        dest,
        dest_stride,
        inv_scale,
        dtype_code,
        BLOCK_R=block_r,
        BLOCK_C=block_c,
    )


def _launch_uncompress(dest, src, rows, cols, dest_stride, src_stride,
                       scale: float, dtype_code: int,
                       block_r: int = BLOCK_R, block_c: int = BLOCK_C):
    return uncompress_triton(
        dest,
        rows,
        cols,
        dest_stride,
        src,
        src_stride,
        scale,
        dtype_code,
        BLOCK_R=block_r,
        BLOCK_C=block_c,
    )


def _as_tensor(x):
    if hasattr(x, "tensor") and callable(getattr(x, "tensor")):
        return x.tensor()
    return x


def _shape2d(obj):
    obj = _as_tensor(obj)
    if hasattr(obj, "shape"):
        shape = tuple(int(x) for x in obj.shape)
    elif hasattr(obj, "size"):
        shape = tuple(int(x) for x in obj.size())
    else:
        raise TypeError(f"unsupported tensor-like object: {type(obj)!r}")
    if len(shape) < 2:
        raise ValueError(f"expected 2D shape, got {shape}")
    return shape[0], shape[1]


def _stride0(obj):
    obj = _as_tensor(obj)
    if hasattr(obj, "stride"):
        try:
            return int(obj.stride(0))
        except TypeError:
            strides = obj.stride()
            if len(strides) > 0:
                return int(strides[0])
    _, cols = _shape2d(obj)
    return cols


def _require_torch():
    if torch is None:
        raise RuntimeError("torch is required for *_npu helper entrypoints")


def compress_uint8_sign_npu(src, dest=None):
    _require_torch()
    src_t = _as_tensor(src)
    rows, cols = _shape2d(src_t)
    if dest is None:
        dest = torch.empty((rows, cols), dtype=torch.uint8, device=src_t.device)
    dest_t = _as_tensor(dest)
    return _launch_compress_uint8_sign(
        src_t, dest_t, rows, cols, _stride0(src_t), _stride0(dest_t)
    )


def compress_bounds_check_npu(src, inv_scale: float, dtype_code: int, dest=None):
    _require_torch()
    src_t = _as_tensor(src)
    rows, cols = _shape2d(src_t)
    if dest is None:
        if dtype_code == DTYPE_INT8:
            dtype = torch.int8
        elif dtype_code == DTYPE_UINT8:
            dtype = torch.uint8
        else:
            dtype = torch.int16
        dest = torch.empty((rows, cols), dtype=dtype, device=src_t.device)
    dest_t = _as_tensor(dest)
    return _launch_compress_bounds_check(
        src_t,
        dest_t,
        rows,
        cols,
        _stride0(src_t),
        _stride0(dest_t),
        inv_scale,
        dtype_code,
    )


def compress_no_bounds_check_npu(src, inv_scale: float, dtype_code: int, dest=None):
    _require_torch()
    src_t = _as_tensor(src)
    rows, cols = _shape2d(src_t)
    if dest is None:
        if dtype_code == DTYPE_INT8:
            dtype = torch.int8
        elif dtype_code == DTYPE_UINT8:
            dtype = torch.uint8
        else:
            dtype = torch.int16
        dest = torch.empty((rows, cols), dtype=dtype, device=src_t.device)
    dest_t = _as_tensor(dest)
    return _launch_compress_no_bounds_check(
        src_t,
        dest_t,
        rows,
        cols,
        _stride0(src_t),
        _stride0(dest_t),
        inv_scale,
        dtype_code,
    )


def uncompress_npu(src, scale: float, dtype_code: int, dest=None):
    _require_torch()
    src_t = _as_tensor(src)
    rows, cols = _shape2d(src_t)
    if dest is None:
        dest = torch.empty((rows, cols), dtype=torch.float32, device=src_t.device)
    dest_t = _as_tensor(dest)
    return _launch_uncompress(
        dest_t,
        src_t,
        rows,
        cols,
        _stride0(dest_t),
        _stride0(src_t),
        scale,
        dtype_code,
    )


__all__ = [
    "BLOCK_R",
    "BLOCK_C",
    "DTYPE_INT8",
    "DTYPE_UINT8",
    "DTYPE_INT16",
    "DTYPE_UINT16",
    "compress_uint8_sign_kernel",
    "compress_bounds_check_kernel",
    "compress_no_bounds_check_kernel",
    "uncompress_kernel",
    "compress_uint8_sign_triton",
    "compress_bounds_check_triton",
    "compress_no_bounds_check_triton",
    "uncompress_triton",
    "_launch_compress_uint8_sign",
    "_launch_compress_bounds_check",
    "_launch_compress_no_bounds_check",
    "_launch_uncompress",
    "compress_uint8_sign_npu",
    "compress_bounds_check_npu",
    "compress_no_bounds_check_npu",
    "uncompress_npu",
]
