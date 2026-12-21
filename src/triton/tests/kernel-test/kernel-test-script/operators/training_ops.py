"""Shared training_ops logical operators with backend switch."""

from __future__ import annotations

import ctypes
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from operators._shared_cuda import MatrixDim, dim3, ensure_cuda, load_cuda_library, synchronize_runtime_device, TORCH_DEVICE


REPO_ROOT = Path(__file__).resolve().parents[6]
SRC_ROOT = REPO_ROOT / "src" / "triton"
CU1DBLOCK = 256
CU2DBLOCK = 16


@dataclass(frozen=True)
class CaseSpec:
    case_id: str
    op: str
    description: str
    params: dict[str, Any] = field(default_factory=dict)
    atol: float = 1e-4
    rtol: float = 1e-4


DEFAULT_CASE_SPECS = (
    CaseSpec("set_bias_params_valid_small", "set_bias_params", "set bias params valid small", {"dim": 8, "param_1": 0.05, "param_2": 2.0, "param_3": 1000.0, "invalid_ratio": False}),
    CaseSpec("set_bias_params_valid_large", "set_bias_params", "set bias params valid large", {"dim": 1024, "param_1": 0.05, "param_2": 2.0, "param_3": 1000.0, "invalid_ratio": False}),
    CaseSpec("set_bias_params_invalid", "set_bias_params", "set bias params with invalid ratio", {"dim": 128, "param_1": 0.05, "param_2": 2.0, "param_3": 1000.0, "invalid_ratio": True}),
    CaseSpec("regularize_l1_small", "regularize_l1", "regularize l1 small", {"rows": 4, "cols": 4, "stride": 4, "grad_stride": 4, "l1": 0.01, "lr": 0.001}),
    CaseSpec("regularize_l1_rect", "regularize_l1", "regularize l1 rectangle", {"rows": 33, "cols": 17, "stride": 17, "grad_stride": 17, "l1": 0.01, "lr": 0.001}),
    CaseSpec("regularize_l1_sign_change", "regularize_l1", "regularize l1 sign change", {"rows": 8, "cols": 8, "stride": 8, "grad_stride": 8, "l1": 0.1, "lr": 0.1, "sign_change": True}),
    CaseSpec("find_row_max_small", "find_row_max_id", "find row max id small", {"rows": 8, "cols": 16, "stride": 16, "with_val": False}),
    CaseSpec("find_row_max_large", "find_row_max_id", "find row max id large", {"rows": 128, "cols": 256, "stride": 256, "with_val": False}),
    CaseSpec("find_row_max_equal_rows", "find_row_max_id", "find row max id all equal", {"rows": 4, "cols": 8, "stride": 8, "with_val": False, "all_equal": True}),
)


def make_case_tensors(spec: CaseSpec) -> dict[str, torch.Tensor]:
    params = spec.params
    op = spec.op

    if op == "set_bias_params":
        dim = int(params["dim"])
        param_3 = float(params["param_3"])
        a = torch.rand(dim, device=TORCH_DEVICE, dtype=torch.float32) * param_3 * 0.9 + 1.0
        if bool(params.get("invalid_ratio", False)):
            a = a.clone()
            a[0] = -1.0
            a[dim // 2] = param_3 * 1.1
        v = torch.rand(dim, device=TORCH_DEVICE, dtype=torch.float32) * 2.0 - 1.0
        flag = torch.zeros(1, device=TORCH_DEVICE, dtype=torch.int32)
        return {"v": v, "a": a, "flag": flag}

    if op == "regularize_l1":
        rows = int(params["rows"])
        cols = int(params["cols"])
        stride = int(params.get("stride", cols))
        grad_stride = int(params.get("grad_stride", cols))
        if bool(params.get("sign_change", False)):
            wei = torch.full((rows, cols), 0.005, device=TORCH_DEVICE, dtype=torch.float32)
            grad = torch.full((rows, cols), 100.0, device=TORCH_DEVICE, dtype=torch.float32)
        else:
            wei = _make_matrix(rows, cols, stride=stride)
            wei[wei.abs() < 0.1] = 0.3
            grad = _make_matrix(rows, cols, stride=grad_stride) * 0.1
        return {"wei": wei, "grad": grad}

    if op == "find_row_max_id":
        rows = int(params["rows"])
        cols = int(params["cols"])
        stride = int(params.get("stride", cols))
        mat = _make_matrix(rows, cols, stride=stride)
        if bool(params.get("all_equal", False)):
            mat.fill_(1.0)
        else:
            mat[0, 0] = 999.0
        vec_id = torch.zeros(rows, device=TORCH_DEVICE, dtype=torch.int32)
        if bool(params.get("with_val", True)):
            vec_val = torch.zeros(rows, device=TORCH_DEVICE, dtype=torch.float32)
            return {"mat": mat, "vec_id": vec_id, "vec_val": vec_val}
        return {"mat": mat, "vec_id": vec_id}

    raise ValueError(f"Unsupported op: {op}")


def run_operator(
    backend: str,
    *,
    op: str,
    v: torch.Tensor | None = None,
    a: torch.Tensor | None = None,
    flag: torch.Tensor | None = None,
    wei: torch.Tensor | None = None,
    grad: torch.Tensor | None = None,
    mat: torch.Tensor | None = None,
    vec_id: torch.Tensor | None = None,
    vec_val: torch.Tensor | None = None,
    dim: int | None = None,
    rows: int | None = None,
    cols: int | None = None,
    stride: int | None = None,
    grad_stride: int | None = None,
    with_val: bool = True,
    param_1: float = 0.05,
    param_2: float = 2.0,
    param_3: float = 1000.0,
    l1: float = 0.01,
    lr: float = 0.001,
) -> torch.Tensor:
    if backend == "cuda":
        return _run_cuda(
            op=op,
            v=v,
            a=a,
            flag=flag,
            wei=wei,
            grad=grad,
            mat=mat,
            vec_id=vec_id,
            vec_val=vec_val,
            dim=dim,
            rows=rows,
            cols=cols,
            stride=stride,
            grad_stride=grad_stride,
            with_val=with_val,
            param_1=param_1,
            param_2=param_2,
            param_3=param_3,
            l1=l1,
            lr=lr,
        )
    if backend == "triton":
        return _run_triton(
            op=op,
            v=v,
            a=a,
            flag=flag,
            wei=wei,
            grad=grad,
            mat=mat,
            vec_id=vec_id,
            vec_val=vec_val,
            dim=dim,
            rows=rows,
            cols=cols,
            stride=stride,
            grad_stride=grad_stride,
            with_val=with_val,
            param_1=param_1,
            param_2=param_2,
            param_3=param_3,
            l1=l1,
            lr=lr,
        )
    raise ValueError(f"Unsupported backend: {backend}")


def _run_triton(**kwargs) -> torch.Tensor:
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))

    from kernels.cudamatrix.training_ops import (
        find_row_max_id_triton,
        regularize_l1_triton,
        set_bias_params_triton,
    )

    op = kwargs["op"]

    if op == "set_bias_params":
        out_v = kwargs["v"].clone()
        out_flag = kwargs["flag"].clone()
        set_bias_params_triton(
            out_v,
            kwargs["a"],
            float(kwargs["param_1"]),
            float(kwargs["param_2"]),
            float(kwargs["param_3"]),
            out_flag,
            int(kwargs["dim"]),
        )
        synchronize_runtime_device()
        return torch.cat([out_v.contiguous(), out_flag.float().contiguous()])

    if op == "regularize_l1":
        out_wei = kwargs["wei"].clone()
        out_grad = kwargs["grad"].clone()
        regularize_l1_triton(
            out_wei,
            out_grad,
            float(kwargs["l1"]),
            float(kwargs["lr"]),
            int(kwargs["rows"]),
            int(kwargs["cols"]),
            int(kwargs["stride"]),
            int(kwargs["grad_stride"]),
        )
        synchronize_runtime_device()
        return torch.cat([out_wei.contiguous().flatten(), out_grad.contiguous().flatten()])

    if op == "find_row_max_id":
        out_vec_id = kwargs["vec_id"].clone()
        # Triton JIT Python path does not accept None for pointer args.
        # Keep dispatch-nullptr semantics by validating vec_id output only when with_val=False.
        if kwargs["with_val"]:
            out_vec_val = kwargs["vec_val"].clone()
        else:
            out_vec_val = torch.empty(int(kwargs["rows"]), device=kwargs["mat"].device, dtype=torch.float32)
        find_row_max_id_triton(
            kwargs["mat"],
            out_vec_val,
            out_vec_id,
            int(kwargs["rows"]),
            int(kwargs["cols"]),
            int(kwargs["stride"]),
        )
        synchronize_runtime_device()
        if kwargs["with_val"]:
            return torch.cat([out_vec_val.contiguous(), out_vec_id.float().contiguous()])
        return out_vec_id.float().contiguous()

    raise ValueError(f"Unsupported Triton op: {op}")


def _run_cuda(**kwargs) -> torch.Tensor:
    funcs = _load_cuda_functions()
    op = kwargs["op"]

    if op == "set_bias_params":
        out_v = kwargs["v"].clone()
        out_flag = kwargs["flag"].clone()
        grid_x, block_x = _vector_launch(int(kwargs["dim"]))
        funcs["set_bias_params"](
            grid_x,
            block_x,
            _ptr(out_v),
            _ptr(kwargs["a"]),
            ctypes.c_float(float(kwargs["param_1"])),
            ctypes.c_float(float(kwargs["param_2"])),
            ctypes.c_float(float(kwargs["param_3"])),
            _ptr(out_flag),
            ctypes.c_int(int(kwargs["dim"])),
        )
        synchronize_runtime_device()
        return torch.cat([out_v.contiguous(), out_flag.float().contiguous()])

    if op == "regularize_l1":
        out_wei = kwargs["wei"].clone()
        out_grad = kwargs["grad"].clone()
        grid, block = _matrix_launch(int(kwargs["rows"]), int(kwargs["cols"]))
        funcs["regularize_l1"](
            grid,
            block,
            _ptr(out_wei),
            _ptr(out_grad),
            ctypes.c_float(float(kwargs["l1"])),
            ctypes.c_float(float(kwargs["lr"])),
            MatrixDim(int(kwargs["rows"]), int(kwargs["cols"]), int(kwargs["stride"])),
            ctypes.c_int(int(kwargs["grad_stride"])),
        )
        synchronize_runtime_device()
        return torch.cat([out_wei.contiguous().flatten(), out_grad.contiguous().flatten()])

    if op == "find_row_max_id":
        out_vec_id = kwargs["vec_id"].clone()
        out_vec_val = kwargs["vec_val"].clone() if kwargs["with_val"] else None
        grid = dim3(int(kwargs["rows"]), 1, 1)
        block = dim3(CU1DBLOCK, 1, 1)
        funcs["find_row_max_id"](
            grid,
            block,
            _ptr(kwargs["mat"]),
            _ptr(out_vec_val) if out_vec_val is not None else ctypes.c_void_p(0),
            _ptr(out_vec_id),
            MatrixDim(int(kwargs["rows"]), int(kwargs["cols"]), int(kwargs["stride"])),
        )
        synchronize_runtime_device()
        if kwargs["with_val"]:
            return torch.cat([out_vec_val.contiguous(), out_vec_id.float().contiguous()])
        return out_vec_id.float().contiguous()

    raise ValueError(f"Unsupported CUDA op: {op}")


def _vector_launch(dim: int) -> tuple[int, int]:
    block = CU1DBLOCK
    grid = (dim + CU1DBLOCK - 1) // CU1DBLOCK
    return grid, block


def _matrix_launch(rows: int, cols: int) -> tuple[dim3, dim3]:
    block = dim3(CU2DBLOCK, CU2DBLOCK, 1)
    grid = dim3((cols + CU2DBLOCK - 1) // CU2DBLOCK, (rows + CU2DBLOCK - 1) // CU2DBLOCK, 1)
    return grid, block


def _make_matrix(rows: int, cols: int, *, stride: int | None = None) -> torch.Tensor:
    stride = stride or cols
    if stride < cols:
        raise ValueError(f"stride ({stride}) must be >= cols ({cols})")
    storage = torch.zeros(rows * stride, device=TORCH_DEVICE, dtype=torch.float32)
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
    view.copy_(torch.randn(rows, cols, device=TORCH_DEVICE, dtype=torch.float32))
    return view


def reconstruct_strided_matrix(logical_tensor: torch.Tensor, *, rows: int, cols: int, stride: int) -> torch.Tensor:
    if stride == cols:
        return logical_tensor.contiguous()
    storage = torch.zeros(rows * stride, device=logical_tensor.device, dtype=logical_tensor.dtype)
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
    view.copy_(logical_tensor)
    return view


def _ptr(tensor: torch.Tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(tensor.data_ptr())


def _load_cuda_functions() -> dict[str, ctypes._CFuncPtr]:
    global _CUDA_FUNCS
    if _CUDA_FUNCS is not None:
        return _CUDA_FUNCS
    lib = load_cuda_library()
    _CUDA_FUNCS = {
        "set_bias_params": _bind(
            lib.cudaF_set_bias_params,
            [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_void_p, ctypes.c_int],
        ),
        "regularize_l1": _bind(
            lib.cudaF_regularize_l1,
            [dim3, dim3, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float, ctypes.c_float, MatrixDim, ctypes.c_int],
        ),
        "find_row_max_id": _bind(
            lib.cudaF_find_row_max_id,
            [dim3, dim3, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, MatrixDim],
        ),
    }
    return _CUDA_FUNCS


def _bind(func: ctypes._CFuncPtr, argtypes: list[object]) -> ctypes._CFuncPtr:
    func.argtypes = argtypes
    func.restype = None
    return func


_CUDA_FUNCS: dict[str, ctypes._CFuncPtr] | None = None


__all__ = [
    "CaseSpec",
    "DEFAULT_CASE_SPECS",
    "ensure_cuda",
    "make_case_tensors",
    "reconstruct_strided_matrix",
    "run_operator",
]
