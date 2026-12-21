"""Shared reduction_ext logical operators with backend switch."""

from __future__ import annotations

import ctypes
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from operators._shared_cuda import MatrixDim, dim3, ensure_cuda, synchronize_runtime_device, TORCH_DEVICE
from runtime.artifact_loader import load_public_library


SRC_ROOT = Path(__file__).resolve().parents[6] / "src" / "triton"


@dataclass(frozen=True)
class CaseSpec:
    case_id: str
    op: str
    description: str
    params: dict[str, Any] = field(default_factory=dict)
    atol: float = 1e-4
    rtol: float = 1e-4


DEFAULT_CASE_SPECS = (
    CaseSpec("frobenius_small", "frobenius_norm_sq", "frobenius norm small", {"rows": 8, "cols": 16, "mat_stride": 16}),
    CaseSpec("frobenius_compat", "frobenius_norm_sq", "frobenius norm compat", {"rows": 64, "cols": 40, "mat_stride": 48}),
    CaseSpec("transform_cols_l0", "transform_reduce_mat_cols", "row reduction l0", {"rows": 16, "cols": 32, "mat_stride": 32, "power": 0.0}),
    CaseSpec("transform_cols_l1", "transform_reduce_mat_cols", "row reduction l1", {"rows": 64, "cols": 40, "mat_stride": 48, "power": 1.0}),
    CaseSpec("transform_cols_l2", "transform_reduce_mat_cols", "row reduction l2", {"rows": 17, "cols": 33, "mat_stride": 40, "power": 2.0}),
    CaseSpec("transform_cols_linf", "transform_reduce_mat_cols", "row reduction linf", {"rows": 96, "cols": 40, "mat_stride": 48, "power": float("inf")}),
    CaseSpec("transform_cols_lp", "transform_reduce_mat_cols", "row reduction lp", {"rows": 19, "cols": 23, "mat_stride": 32, "power": 3.0}, atol=3e-4, rtol=3e-4),
    CaseSpec("transform_rows_l1", "transform_reduce_mat_rows", "col reduction l1", {"rows": 16, "cols": 32, "mat_stride": 32, "power": 1.0}),
    CaseSpec("transform_rows_l2", "transform_reduce_mat_rows", "col reduction l2", {"rows": 65, "cols": 31, "mat_stride": 40, "power": 2.0}),
    CaseSpec("group_reduce_basic", "group_transform_reduce", "group reduction basic", {"rows": 8, "cols": 24, "group_size": 3, "src_stride": 32, "y_stride": 8, "power": 2.0}),
    CaseSpec("group_reduce_lp", "group_transform_reduce", "group reduction lp", {"rows": 17, "cols": 24, "group_size": 3, "src_stride": 32, "y_stride": 10, "power": 3.0}, atol=3e-4, rtol=3e-4),
    CaseSpec("vec_reduce_l0", "vec_transform_reduce", "vector reduction l0", {"dim": 4096, "power": 0.0}),
    CaseSpec("vec_reduce_linf", "vec_transform_reduce", "vector reduction linf", {"dim": 4096, "power": float("inf")}),
)


def make_case_tensors(spec: CaseSpec) -> dict[str, torch.Tensor]:
    p = spec.params
    if spec.op == "frobenius_norm_sq":
        rows = int(p["rows"])
        cols = int(p["cols"])
        stride = int(p.get("mat_stride", cols))
        return {"mat": _make_matrix(rows, cols, stride), "result": torch.zeros(1, device=TORCH_DEVICE, dtype=torch.float32)}

    if spec.op == "transform_reduce_mat_cols":
        rows = int(p["rows"])
        cols = int(p["cols"])
        stride = int(p.get("mat_stride", cols))
        return {"mat": _make_matrix(rows, cols, stride), "result": torch.zeros(rows, device=TORCH_DEVICE, dtype=torch.float32)}

    if spec.op == "transform_reduce_mat_rows":
        rows = int(p["rows"])
        cols = int(p["cols"])
        stride = int(p.get("mat_stride", cols))
        return {"mat": _make_matrix(rows, cols, stride), "result": torch.zeros(cols, device=TORCH_DEVICE, dtype=torch.float32)}

    if spec.op == "group_transform_reduce":
        rows = int(p["rows"])
        cols = int(p["cols"])
        group_size = int(p["group_size"])
        src_stride = int(p.get("src_stride", cols))
        y_cols = cols // group_size
        y_stride = int(p.get("y_stride", y_cols))
        return {
            "x": _make_matrix(rows, cols, src_stride),
            "y": torch.zeros(rows * y_stride, device=TORCH_DEVICE, dtype=torch.float32).as_strided((rows, y_cols), (y_stride, 1)),
        }

    if spec.op == "vec_transform_reduce":
        dim = int(p["dim"])
        return {"vec": torch.randn(dim, device=TORCH_DEVICE, dtype=torch.float32), "result": torch.zeros(1, device=TORCH_DEVICE, dtype=torch.float32)}

    raise ValueError(f"Unsupported op: {spec.op}")


def run_operator(
    backend: str,
    *,
    op: str,
    mat: torch.Tensor | None = None,
    result: torch.Tensor | None = None,
    x: torch.Tensor | None = None,
    y: torch.Tensor | None = None,
    vec: torch.Tensor | None = None,
    rows: int,
    cols: int | None = None,
    mat_stride: int | None = None,
    src_stride: int | None = None,
    y_stride: int | None = None,
    group_size: int | None = None,
    dim: int | None = None,
    power: float = 1.0,
    _l1_workspace: dict[str, torch.Tensor] | None = None,
) -> torch.Tensor:
    if backend == "cuda":
        return _run_cuda(
            op=op,
            mat=mat,
            result=result,
            x=x,
            y=y,
            vec=vec,
            rows=rows,
            cols=cols,
            mat_stride=mat_stride,
            src_stride=src_stride,
            y_stride=y_stride,
            group_size=group_size,
            dim=dim,
            power=power,
            _l1_workspace=_l1_workspace,
        )
    if backend == "triton":
        return _run_triton(
            op=op,
            mat=mat,
            result=result,
            x=x,
            y=y,
            vec=vec,
            rows=rows,
            cols=cols,
            mat_stride=mat_stride,
            src_stride=src_stride,
            y_stride=y_stride,
            group_size=group_size,
            dim=dim,
            power=power,
            _l1_workspace=_l1_workspace,
        )
    raise ValueError(f"Unsupported backend: {backend}")


def make_l1_workspace(backend: str, **kwargs) -> dict[str, torch.Tensor] | None:
    """Keep the Frobenius accumulator outside the CUDA-event interval."""
    del backend
    if kwargs["op"] != "frobenius_norm_sq":
        return None
    return {"result": torch.zeros_like(kwargs["result"])}


def _run_triton(**kwargs) -> torch.Tensor:
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))

    from kernels.cudamatrix.reduction_ext import (
        frobenius_norm_triton,
        group_transform_reduce_triton,
        transform_reduce_mat_cols_triton,
        transform_reduce_mat_rows_triton,
        vec_transform_reduce_triton,
    )

    op = kwargs["op"]
    workspace = kwargs.get("_l1_workspace")
    mode = _mode_from_power(float(kwargs["power"]))
    if op == "frobenius_norm_sq":
        out = workspace["result"] if workspace is not None else kwargs["result"].clone()
        out = frobenius_norm_triton(kwargs["mat"], result=out)
        synchronize_runtime_device()
        return out.contiguous()

    if op == "transform_reduce_mat_cols":
        out = transform_reduce_mat_cols_triton(kwargs["mat"], power=float(kwargs["power"]), mode=mode)
        synchronize_runtime_device()
        return out.contiguous()

    if op == "transform_reduce_mat_rows":
        out = transform_reduce_mat_rows_triton(kwargs["mat"], power=float(kwargs["power"]), mode=mode)
        synchronize_runtime_device()
        return out.contiguous()

    if op == "group_transform_reduce":
        out = group_transform_reduce_triton(
            kwargs["x"],
            int(kwargs["group_size"]),
            power=float(kwargs["power"]),
            mode=mode,
        )
        synchronize_runtime_device()
        return out.contiguous()

    if op == "vec_transform_reduce":
        out = vec_transform_reduce_triton(kwargs["vec"], power=float(kwargs["power"]), mode=mode)
        synchronize_runtime_device()
        return out.contiguous()

    raise ValueError(f"Unsupported Triton op: {op}")


def _run_cuda(**kwargs) -> torch.Tensor:
    funcs = _load_cuda_functions()
    op = kwargs["op"]
    workspace = kwargs.get("_l1_workspace")
    if op == "frobenius_norm_sq":
        out = workspace["result"] if workspace is not None else kwargs["result"].clone()
        funcs["frobenius_norm"](
            _ptr(kwargs["mat"]),
            _ptr(kwargs["mat"]),
            MatrixDim(int(kwargs["rows"]), int(kwargs["cols"]), int(kwargs["mat_stride"])),
            ctypes.c_int(int(kwargs["mat_stride"])),
            _ptr(out),
        )
        synchronize_runtime_device()
        return out.contiguous()

    if op == "transform_reduce_mat_cols":
        out = kwargs["result"].clone()
        funcs["transform_reduce_mat_cols"](
            ctypes.c_int(int(kwargs["rows"])), ctypes.c_int(256), _ptr(out), _ptr(kwargs["mat"]),
            MatrixDim(int(kwargs["rows"]), int(kwargs["cols"]), int(kwargs["mat_stride"])),
            ctypes.c_float(float(kwargs["power"])),
        )
        synchronize_runtime_device()
        return out.contiguous()

    if op == "transform_reduce_mat_rows":
        out = kwargs["result"].clone()
        funcs["transform_reduce_mat_rows"](
            ctypes.c_int(int(kwargs["cols"])), ctypes.c_int(256), _ptr(out), _ptr(kwargs["mat"]),
            MatrixDim(int(kwargs["rows"]), int(kwargs["cols"]), int(kwargs["mat_stride"])),
            ctypes.c_float(float(kwargs["power"])),
        )
        synchronize_runtime_device()
        return out.contiguous()

    if op == "group_transform_reduce":
        group_size = int(kwargs["group_size"])
        y_cols = int(kwargs["cols"] // group_size)
        out = _clone_matrix_with_stride(
            kwargs["y"], int(kwargs["rows"]), y_cols, int(kwargs["y_stride"])
        )
        # Match the native GroupPnorm launch geometry: a full 256-thread
        # block, split into power-of-two reductions for the small groups.
        threads_x = 256
        while threads_x * 3 // 2 >= group_size:
            threads_x //= 2
        if group_size == 1:
            threads_x = 1
        is_special_power = float(kwargs["power"]) in {0.0, 1.0, 2.0, float("inf")}
        group_func = "group_transform_reduce" if is_special_power else "group_pnorm"
        grid = (
            dim3(int(kwargs["rows"]), 1, 1)
            if is_special_power
            else dim3((int(kwargs["cols"]) // group_size + 31) // 32, (int(kwargs["rows"]) + 31) // 32, 1)
        )
        block = dim3(threads_x, 256 // threads_x, 1) if is_special_power else dim3(32, 32, 1)
        funcs[group_func](
            grid, block, _ptr(out), _ptr(kwargs["x"]),
            MatrixDim(int(kwargs["rows"]), y_cols, int(kwargs["y_stride"])),
            ctypes.c_int(int(kwargs["src_stride"])), ctypes.c_int(group_size), ctypes.c_float(float(kwargs["power"])),
        )
        synchronize_runtime_device()
        return out.contiguous()

    if op == "vec_transform_reduce":
        out = kwargs["result"].clone()
        funcs["vec_transform_reduce"](
            ctypes.c_int(1), ctypes.c_int(256), _ptr(kwargs["vec"]), _ptr(out),
            ctypes.c_int(int(kwargs["dim"])), ctypes.c_int(1), ctypes.c_float(float(kwargs["power"])),
        )
        synchronize_runtime_device()
        return out.contiguous()

    raise ValueError(f"Unsupported CUDA op: {op}")


def _load_cuda_functions() -> dict[str, ctypes._CFuncPtr]:
    global _CUDA_FUNCS
    if _CUDA_FUNCS is not None:
        return _CUDA_FUNCS
    public_lib = load_public_library("public.cudamatrix")
    _CUDA_FUNCS = {
        "frobenius_norm": _bind(public_lib.cudaF_trace_mat_mat_trans, [ctypes.c_void_p, ctypes.c_void_p, MatrixDim, ctypes.c_int, ctypes.c_void_p]),
        "transform_reduce_mat_cols": _bind(public_lib.cudaF_transform_reduce_mat_cols_pnorm, [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, MatrixDim, ctypes.c_float]),
        "transform_reduce_mat_rows": _bind(public_lib.cudaF_transform_reduce_mat_rows_pnorm, [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, MatrixDim, ctypes.c_float]),
        "group_transform_reduce": _bind(public_lib.cudaF_group_spec_pnorm, [dim3, dim3, ctypes.c_void_p, ctypes.c_void_p, MatrixDim, ctypes.c_int, ctypes.c_int, ctypes.c_float]),
        "group_pnorm": _bind(public_lib.cudaF_group_pnorm, [dim3, dim3, ctypes.c_void_p, ctypes.c_void_p, MatrixDim, ctypes.c_int, ctypes.c_int, ctypes.c_float]),
        "vec_transform_reduce": _bind(public_lib.cudaF_vec_transform_reduce_pnorm, [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_float]),
    }
    return _CUDA_FUNCS


def _bind(func: ctypes._CFuncPtr, argtypes: list[object]) -> ctypes._CFuncPtr:
    func.argtypes = argtypes
    func.restype = None
    return func


def _ptr(tensor: torch.Tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(tensor.data_ptr())


def _make_matrix(rows: int, cols: int, stride: int) -> torch.Tensor:
    if stride < cols:
        raise ValueError(f"stride ({stride}) must be >= cols ({cols})")
    storage = torch.empty(rows * stride, device=TORCH_DEVICE, dtype=torch.float32)
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
    view.copy_(torch.randn(rows, cols, device=TORCH_DEVICE, dtype=torch.float32))
    return view


def _clone_matrix_with_stride(tensor: torch.Tensor, rows: int, cols: int, stride: int) -> torch.Tensor:
    """Clone logical values while retaining the CUDA ABI's padded stride."""
    storage = torch.zeros(rows * stride, device=tensor.device, dtype=tensor.dtype)
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
    view.copy_(tensor)
    return view


def _mode_from_power(power: float) -> int:
    if power == 0.0:
        return 0
    if power == 1.0:
        return 1
    if power == 2.0:
        return 2
    if math.isinf(power):
        return 3
    return 4


def _transform_reduce_reference(tensor: torch.Tensor, *, dim: int, power: float) -> torch.Tensor:
    values = tensor.float()
    if power == 0.0:
        return (values != 0).float().sum(dim=dim)
    if power == 1.0:
        return values.abs().sum(dim=dim)
    if power == 2.0:
        return torch.norm(values, p=2, dim=dim)
    if math.isinf(power):
        return values.abs().amax(dim=dim)
    return torch.norm(values, p=power, dim=dim)


_CUDA_FUNCS: dict[str, ctypes._CFuncPtr] | None = None
