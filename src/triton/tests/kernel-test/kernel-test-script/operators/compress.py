"""Shared compress logical operators with backend switch."""

from __future__ import annotations

import ctypes
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from operators._shared_cuda import MatrixDim, dim3, ensure_cuda, synchronize_runtime_device, TORCH_DEVICE
from runtime.artifact_loader import load_public_library


SRC_ROOT = Path(__file__).resolve().parents[6] / "src" / "triton"

DTYPE_INT8 = 0
DTYPE_UINT8 = 1
DTYPE_INT16 = 2
DTYPE_UINT16 = 3


@dataclass(frozen=True)
class CaseSpec:
    case_id: str
    op: str
    description: str
    params: dict[str, Any] = field(default_factory=dict)
    atol: float = 1e-4
    rtol: float = 1e-4


DEFAULT_CASE_SPECS = (
    CaseSpec(
        "compress_uint8_sign_padded",
        "compress_uint8_sign",
        "uint8 sign compression with padded strides",
        {"rows": 17, "cols": 31, "src_stride": 40, "dest_stride": 36},
    ),
    CaseSpec(
        "compress_bounds_check_int8",
        "compress_bounds_check",
        "bounds-check compression to int8",
        {"rows": 33, "cols": 23, "src_stride": 32, "dest_stride": 28, "inv_scale": 1.0, "dtype_code": DTYPE_INT8},
    ),
    CaseSpec(
        "compress_bounds_check_uint16",
        "compress_bounds_check",
        "bounds-check compression to uint16-like int16 storage",
        {"rows": 19, "cols": 27, "src_stride": 32, "dest_stride": 32, "inv_scale": 1.0 / 256.0, "dtype_code": DTYPE_UINT16},
    ),
    CaseSpec(
        "compress_no_bounds_check_int16",
        "compress_no_bounds_check",
        "no-bounds-check compression to int16",
        {"rows": 21, "cols": 25, "src_stride": 32, "dest_stride": 32, "inv_scale": 1.0, "dtype_code": DTYPE_INT16, "safe_range": True},
    ),
    CaseSpec(
        "compress_no_bounds_check_uint16_safe",
        "compress_no_bounds_check",
        "no-bounds-check compression to uint16-like int16 safe range",
        {"rows": 15, "cols": 29, "src_stride": 36, "dest_stride": 36, "inv_scale": 1.0 / 256.0, "dtype_code": DTYPE_UINT16, "safe_range": True},
    ),
    CaseSpec(
        "uncompress_uint8_scale64",
        "uncompress",
        "uncompress uint8 with scale",
        {"rows": 23, "cols": 17, "src_stride": 24, "dest_stride": 24, "scale": 64.0, "dtype_code": DTYPE_UINT8},
    ),
    CaseSpec(
        "uncompress_uint16_scale256",
        "uncompress",
        "uncompress uint16-like int16 storage with scale",
        {"rows": 31, "cols": 13, "src_stride": 16, "dest_stride": 16, "scale": 256.0, "dtype_code": DTYPE_UINT16},
    ),
)


def make_case_tensors(spec: CaseSpec) -> dict[str, torch.Tensor]:
    p = spec.params
    op = spec.op
    rows = int(p["rows"])
    cols = int(p["cols"])

    if op == "compress_uint8_sign":
        return {
            "src": _make_f32_matrix(rows, cols, int(p["src_stride"])),
            "dest": _make_int_matrix(rows, cols, int(p["dest_stride"]), dtype=torch.uint8),
        }

    if op in {"compress_bounds_check", "compress_no_bounds_check"}:
        dtype_code = int(p["dtype_code"])
        inv_scale = float(p["inv_scale"])
        safe_range = bool(p.get("safe_range", False))
        src = _make_compress_input(
            rows,
            cols,
            int(p["src_stride"]),
            dtype_code=dtype_code,
            inv_scale=inv_scale,
            safe_range=safe_range,
        )
        dest_dtype = _dest_dtype(dtype_code)
        return {
            "src": src,
            "dest": _make_int_matrix(rows, cols, int(p["dest_stride"]), dtype=dest_dtype),
        }

    if op == "uncompress":
        dtype_code = int(p["dtype_code"])
        src_dtype = _dest_dtype(dtype_code)
        src = _make_int_source(
            rows,
            cols,
            int(p["src_stride"]),
            dtype_code=dtype_code,
            dtype=src_dtype,
        )
        return {
            "src": src,
            "dest": _make_f32_matrix(rows, cols, int(p["dest_stride"]), fill_zero=True),
        }

    raise ValueError(f"Unsupported op: {op}")


def run_operator(backend: str, **kwargs) -> torch.Tensor:
    if backend == "cuda":
        return _run_cuda(**kwargs)
    if backend == "triton":
        return _run_triton(**kwargs)
    raise ValueError(f"Unsupported backend: {backend}")


def _run_triton(**kwargs) -> torch.Tensor:
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))

    from kernels.cudamatrix.compress import (
        compress_bounds_check_triton,
        compress_no_bounds_check_triton,
        compress_uint8_sign_triton,
        uncompress_triton,
    )

    op = kwargs["op"]
    rows = int(kwargs["rows"])
    cols = int(kwargs["cols"])

    if op == "compress_uint8_sign":
        out = kwargs["dest"].clone()
        compress_uint8_sign_triton(kwargs["src"], rows, cols, int(kwargs["src_stride"]), out, int(kwargs["dest_stride"]))
        if kwargs.get("synchronize", True):
            _synchronize_for(out)
        return out.contiguous()
    if op == "compress_bounds_check":
        out = kwargs["dest"].clone()
        compress_bounds_check_triton(
            kwargs["src"],
            rows,
            cols,
            int(kwargs["src_stride"]),
            out,
            int(kwargs["dest_stride"]),
            float(kwargs["inv_scale"]),
            int(kwargs["dtype_code"]),
        )
        if kwargs.get("synchronize", True):
            _synchronize_for(out)
        return out.contiguous()
    if op == "compress_no_bounds_check":
        out = kwargs["dest"].clone()
        compress_no_bounds_check_triton(
            kwargs["src"],
            rows,
            cols,
            int(kwargs["src_stride"]),
            out,
            int(kwargs["dest_stride"]),
            float(kwargs["inv_scale"]),
            int(kwargs["dtype_code"]),
        )
        if kwargs.get("synchronize", True):
            _synchronize_for(out)
        return out.contiguous()
    if op == "uncompress":
        out = kwargs["dest"].clone()
        uncompress_triton(
            out,
            rows,
            cols,
            int(kwargs["dest_stride"]),
            kwargs["src"],
            int(kwargs["src_stride"]),
            float(kwargs["scale"]),
            int(kwargs["dtype_code"]),
        )
        if kwargs.get("synchronize", True):
            _synchronize_for(out)
        return out.contiguous()
    raise ValueError(f"Unsupported Triton op: {op}")


def _run_cuda(**kwargs) -> torch.Tensor:
    funcs = _load_cuda_functions()
    op = kwargs["op"]
    rows = int(kwargs["rows"])
    cols = int(kwargs["cols"])

    if op == "compress_uint8_sign":
        out = kwargs["dest"].clone()
        funcs["compress_uint8_sign"](
            dim3((cols + 31) // 32, (rows + 31) // 32, 1), dim3(32, 32, 1),
            _ptr(kwargs["src"]),
            MatrixDim(rows, cols, int(kwargs["src_stride"])),
            _ptr(out),
            ctypes.c_int(int(kwargs["dest_stride"])),
        )
        if kwargs.get("synchronize", True):
            synchronize_runtime_device()
        return out.contiguous()
    if op == "compress_bounds_check":
        out = kwargs["dest"].clone()
        funcs[_compress_key("compress_bounds_check", int(kwargs["dtype_code"]))](
            dim3((cols + 31) // 32, (rows + 31) // 32, 1), dim3(32, 32, 1),
            _ptr(kwargs["src"]),
            MatrixDim(rows, cols, int(kwargs["src_stride"])),
            _ptr(out),
            ctypes.c_int(int(kwargs["dest_stride"])),
            ctypes.c_float(float(kwargs["inv_scale"])),
            ctypes.c_bool(True),
        )
        if kwargs.get("synchronize", True):
            synchronize_runtime_device()
        return out.contiguous()
    if op == "compress_no_bounds_check":
        out = kwargs["dest"].clone()
        funcs[_compress_key("compress_no_bounds_check", int(kwargs["dtype_code"]))](
            dim3((cols + 31) // 32, (rows + 31) // 32, 1), dim3(32, 32, 1),
            _ptr(kwargs["src"]),
            MatrixDim(rows, cols, int(kwargs["src_stride"])),
            _ptr(out),
            ctypes.c_int(int(kwargs["dest_stride"])),
            ctypes.c_float(float(kwargs["inv_scale"])),
            ctypes.c_bool(False),
        )
        if kwargs.get("synchronize", True):
            synchronize_runtime_device()
        return out.contiguous()
    if op == "uncompress":
        out = kwargs["dest"].clone()
        funcs[_compress_key("uncompress", int(kwargs["dtype_code"]))](
            dim3((cols + 31) // 32, (rows + 31) // 32, 1), dim3(32, 32, 1),
            _ptr(out),
            MatrixDim(rows, cols, int(kwargs["dest_stride"])),
            _ptr(kwargs["src"]),
            ctypes.c_int(int(kwargs["src_stride"])),
            ctypes.c_float(float(kwargs["scale"])),
        )
        if kwargs.get("synchronize", True):
            synchronize_runtime_device()
        return out.contiguous()
    raise ValueError(f"Unsupported CUDA op: {op}")


def reconstruct_strided_matrix(logical_tensor: torch.Tensor, *, rows: int, cols: int, stride: int) -> torch.Tensor:
    if stride == cols:
        return logical_tensor.contiguous()
    storage = torch.zeros(rows * stride, device=logical_tensor.device, dtype=logical_tensor.dtype)
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
    view.copy_(logical_tensor)
    return view


def _make_f32_matrix(rows: int, cols: int, stride: int, *, fill_zero: bool = False) -> torch.Tensor:
    if stride < cols:
        raise ValueError(f"stride ({stride}) must be >= cols ({cols})")
    storage = torch.zeros(rows * stride, device=TORCH_DEVICE, dtype=torch.float32)
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
    if not fill_zero:
        view.copy_(torch.randn(rows, cols, device=TORCH_DEVICE, dtype=torch.float32))
    return view


def _make_int_matrix(rows: int, cols: int, stride: int, *, dtype: torch.dtype) -> torch.Tensor:
    if stride < cols:
        raise ValueError(f"stride ({stride}) must be >= cols ({cols})")
    storage = torch.zeros(rows * stride, device=TORCH_DEVICE, dtype=dtype)
    return torch.as_strided(storage, (rows, cols), (stride, 1))


def _make_compress_input(rows: int, cols: int, stride: int, *, dtype_code: int, inv_scale: float, safe_range: bool) -> torch.Tensor:
    src = _make_f32_matrix(rows, cols, stride)
    if safe_range:
        if dtype_code == DTYPE_INT8:
            low, high = -120.0, 120.0
        elif dtype_code == DTYPE_UINT8:
            low, high = 0.0, 250.0
        elif dtype_code == DTYPE_INT16:
            low, high = -32000.0, 32000.0
        else:
            low, high = 0.0, 32000.0
        q = torch.empty(rows, cols, device=TORCH_DEVICE, dtype=torch.float32).uniform_(low, high)
        src.copy_(q / inv_scale)
    return src


def _make_int_source(rows: int, cols: int, stride: int, *, dtype_code: int, dtype: torch.dtype) -> torch.Tensor:
    src = _make_int_matrix(rows, cols, stride, dtype=dtype)
    if dtype_code == DTYPE_INT8:
        src.copy_(torch.randint(-128, 128, (rows, cols), device=TORCH_DEVICE, dtype=torch.int8))
    elif dtype_code == DTYPE_UINT8:
        src.copy_(torch.randint(0, 256, (rows, cols), device=TORCH_DEVICE, dtype=torch.uint8))
    elif dtype_code == DTYPE_INT16:
        src.copy_(torch.randint(-32768, 32768, (rows, cols), device=TORCH_DEVICE, dtype=torch.int16))
    elif dtype_code == DTYPE_UINT16:
        # Use safe non-negative range to avoid ambiguity when represented as int16.
        src.copy_(torch.randint(0, 30001, (rows, cols), device=TORCH_DEVICE, dtype=torch.int16))
    else:
        raise ValueError(f"Unsupported dtype_code: {dtype_code}")
    return src


def _dest_dtype(dtype_code: int) -> torch.dtype:
    if dtype_code == DTYPE_INT8:
        return torch.int8
    if dtype_code == DTYPE_UINT8:
        return torch.uint8
    if dtype_code in {DTYPE_INT16, DTYPE_UINT16}:
        return torch.int16
    raise ValueError(f"Unsupported dtype_code: {dtype_code}")


def _compress_key(prefix: str, dtype_code: int) -> str:
    suffix = {
        DTYPE_INT8: "int8",
        DTYPE_UINT8: "uint8",
        DTYPE_INT16: "int16",
        DTYPE_UINT16: "uint16",
    }[dtype_code]
    return f"{prefix}_{suffix}"


def _ptr(tensor: torch.Tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(tensor.data_ptr())


def _load_cuda_functions() -> dict[str, ctypes._CFuncPtr]:
    global _CUDA_FUNCS
    if _CUDA_FUNCS is not None:
        return _CUDA_FUNCS
    lib = load_public_library("public.cudamatrix")
    matrix_compress_args = [dim3, dim3, ctypes.c_void_p, MatrixDim, ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_bool]
    matrix_uncompress_args = [dim3, dim3, ctypes.c_void_p, MatrixDim, ctypes.c_void_p, ctypes.c_int, ctypes.c_float]
    _CUDA_FUNCS = {
        "compress_uint8_sign": _bind(
            lib.cuda_compress_uint8_sign,
            [dim3, dim3, ctypes.c_void_p, MatrixDim, ctypes.c_void_p, ctypes.c_int],
        ),
        "compress_bounds_check_int8": _bind(
            lib.cuda_compress_int8, matrix_compress_args,
        ),
        "compress_bounds_check_uint8": _bind(
            lib.cuda_compress_uint8, matrix_compress_args,
        ),
        "compress_bounds_check_int16": _bind(
            lib.cuda_compress_int16, matrix_compress_args,
        ),
        "compress_bounds_check_uint16": _bind(
            lib.cuda_compress_uint16, matrix_compress_args,
        ),
        "compress_no_bounds_check_int8": _bind(
            lib.cuda_compress_int8, matrix_compress_args,
        ),
        "compress_no_bounds_check_uint8": _bind(
            lib.cuda_compress_uint8, matrix_compress_args,
        ),
        "compress_no_bounds_check_int16": _bind(
            lib.cuda_compress_int16, matrix_compress_args,
        ),
        "compress_no_bounds_check_uint16": _bind(
            lib.cuda_compress_uint16, matrix_compress_args,
        ),
        "uncompress_int8": _bind(
            lib.cuda_uncompress_int8, matrix_uncompress_args,
        ),
        "uncompress_uint8": _bind(
            lib.cuda_uncompress_uint8, matrix_uncompress_args,
        ),
        "uncompress_int16": _bind(
            lib.cuda_uncompress_int16, matrix_uncompress_args,
        ),
        "uncompress_uint16": _bind(
            lib.cuda_uncompress_uint16, matrix_uncompress_args,
        ),
    }
    return _CUDA_FUNCS


def _bind(func: ctypes._CFuncPtr, argtypes: list[object]) -> ctypes._CFuncPtr:
    func.argtypes = argtypes
    func.restype = None
    return func


def _synchronize_for(tensor: torch.Tensor) -> None:
    device_type = tensor.device.type
    if device_type == "cuda":
        synchronize_runtime_device()
        return
    if device_type == "npu":
        torch.npu.synchronize()
        return
    if device_type == "mlu":
        torch.mlu.synchronize()
        return
    if device_type == "musa":
        torch.musa.synchronize()
        return
    raise RuntimeError(f"Unsupported device for synchronization: {device_type}")


_CUDA_FUNCS: dict[str, ctypes._CFuncPtr] | None = None


__all__ = [
    "CaseSpec",
    "DEFAULT_CASE_SPECS",
    "DTYPE_INT8",
    "DTYPE_UINT8",
    "DTYPE_INT16",
    "DTYPE_UINT16",
    "ensure_cuda",
    "make_case_tensors",
    "reconstruct_strided_matrix",
    "run_operator",
]
