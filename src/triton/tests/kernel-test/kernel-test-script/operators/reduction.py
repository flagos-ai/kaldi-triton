"""Shared reduction logical operators with backend switch."""

from __future__ import annotations

import ctypes
import sys
from dataclasses import dataclass
from pathlib import Path

import torch

from operators._shared_cuda import MatrixDim, ensure_cuda, load_cuda_library, synchronize_runtime_device, TORCH_DEVICE


REPO_ROOT = Path(__file__).resolve().parents[6]
SRC_ROOT = REPO_ROOT / "src" / "triton"
VEC_BLOCK = 256
VECTOR_REDUCTION_OPS = {"vec_sum", "vec_min", "vec_max"}


@dataclass(frozen=True)
class CaseSpec:
    case_id: str
    op: str
    rows: int
    cols: int
    description: str
    mat_stride: int | None = None
    alpha: float = 1.0
    beta: float = 0.0
    atol: float = 1e-4
    rtol: float = 1e-4


DEFAULT_CASE_SPECS = (
    CaseSpec("reduce_sum_small", "reduce_sum", 8, 16, "reduce sum small"),
    CaseSpec("reduce_sum_compat", "reduce_sum", 187, 233, "reduce sum compat"),
    CaseSpec("reduce_sum_padded", "reduce_sum", 64, 60, "reduce sum padded", mat_stride=64),
    CaseSpec("reduce_sum_single_row", "reduce_sum", 1, 64, "reduce sum single row"),
    CaseSpec("reduce_max_small", "reduce_max", 8, 16, "reduce max small"),
    CaseSpec("reduce_max_compat", "reduce_max", 211, 123, "reduce max compat"),
    CaseSpec("reduce_max_padded", "reduce_max", 64, 60, "reduce max padded", mat_stride=64),
    CaseSpec("reduce_max_single_col", "reduce_max", 64, 1, "reduce max single col"),
    CaseSpec("reduce_min_small", "reduce_min", 8, 16, "reduce min small"),
    CaseSpec("reduce_min_compat", "reduce_min", 193, 117, "reduce min compat"),
    CaseSpec("reduce_min_padded", "reduce_min", 64, 60, "reduce min padded", mat_stride=64),
    CaseSpec("reduce_min_single_col", "reduce_min", 64, 1, "reduce min single col"),
    CaseSpec("add_row_sum_mat_compat", "add_row_sum_mat", 4321, 19, "add row sum mat compat", alpha=0.1, beta=0.7),
    CaseSpec("add_row_sum_mat_large", "add_row_sum_mat", 1000, 990, "add row sum mat large", alpha=0.5, beta=0.7),
    CaseSpec("add_row_sum_mat_padded", "add_row_sum_mat", 73, 41, "add row sum mat padded", mat_stride=48, alpha=-0.5, beta=0.25),
    CaseSpec("add_row_sum_mat_beta0", "add_row_sum_mat", 64, 64, "add row sum mat beta zero", alpha=1.0, beta=0.0),
    CaseSpec("add_col_sum_mat_compat", "add_col_sum_mat", 19, 4321, "add col sum mat compat", alpha=0.5, beta=0.7),
    CaseSpec("add_col_sum_mat_large", "add_col_sum_mat", 1000, 990, "add col sum mat large", alpha=0.5, beta=0.7),
    CaseSpec("add_col_sum_mat_padded", "add_col_sum_mat", 57, 91, "add col sum mat padded", mat_stride=96, alpha=-0.5, beta=0.3),
    CaseSpec("add_col_sum_mat_beta0", "add_col_sum_mat", 64, 64, "add col sum mat beta zero", alpha=1.0, beta=0.0),
    CaseSpec("vec_sum_basic", "vec_sum", 1, 1025, "vector sum direct"),
    CaseSpec("vec_min_basic", "vec_min", 1, 1025, "vector min direct"),
    CaseSpec("vec_max_basic", "vec_max", 1, 1025, "vector max direct"),
)


def make_case_tensors(spec: CaseSpec) -> dict[str, torch.Tensor]:
    if spec.op in VECTOR_REDUCTION_OPS:
        return {"mat": torch.randn(spec.cols, device=TORCH_DEVICE, dtype=torch.float32)}
    mat = _make_strided_matrix(spec.rows, spec.cols, stride=spec.mat_stride)
    tensors: dict[str, torch.Tensor] = {"mat": mat}
    if spec.op == "add_row_sum_mat":
        tensors["result_init"] = torch.randn(spec.cols, device=TORCH_DEVICE, dtype=torch.float32)
    elif spec.op == "add_col_sum_mat":
        tensors["result_init"] = torch.randn(spec.rows, device=TORCH_DEVICE, dtype=torch.float32)
    return tensors


def run_operator(
    backend: str,
    *,
    op: str,
    mat: torch.Tensor,
    rows: int,
    cols: int,
    mat_stride: int,
    alpha: float = 1.0,
    beta: float = 0.0,
    result_init: torch.Tensor | None = None,
    synchronize: bool = True,
    _l1_workspace: dict[str, torch.Tensor] | None = None,
) -> torch.Tensor:
    if backend == "cuda":
        return _run_cuda(
            op=op,
            mat=mat,
            rows=rows,
            cols=cols,
            mat_stride=mat_stride,
            alpha=alpha,
            beta=beta,
            result_init=result_init,
            synchronize=synchronize,
            _l1_workspace=_l1_workspace,
        )
    if backend == "triton":
        return _run_triton(
            op=op,
            mat=mat,
            rows=rows,
            cols=cols,
            mat_stride=mat_stride,
            alpha=alpha,
            beta=beta,
            result_init=result_init,
            synchronize=synchronize,
            _l1_workspace=_l1_workspace,
        )
    raise ValueError(f"Unsupported backend: {backend}")


def make_l1_workspace(backend: str, **kwargs) -> dict[str, torch.Tensor] | None:
    """Preallocate every mutable reduction output used by the L1 call."""
    del backend
    op = kwargs["op"]
    if op in {"reduce_sum", "reduce_max", "reduce_min"}:
        rows = int(kwargs["rows"])
        if op == "reduce_sum":
            row = torch.empty(rows, device=kwargs["mat"].device, dtype=kwargs["mat"].dtype)
            out = torch.empty(1, device=kwargs["mat"].device, dtype=kwargs["mat"].dtype)
        elif op == "reduce_max":
            row = torch.empty(rows, device=kwargs["mat"].device, dtype=kwargs["mat"].dtype)
            out = torch.empty(1, device=kwargs["mat"].device, dtype=kwargs["mat"].dtype)
        else:
            row = torch.empty(rows, device=kwargs["mat"].device, dtype=kwargs["mat"].dtype)
            out = torch.empty(1, device=kwargs["mat"].device, dtype=kwargs["mat"].dtype)
        return {"row": row, "out": out}
    if op not in {"add_row_sum_mat", "add_col_sum_mat"}:
        return None
    workspace = {"out": kwargs["result_init"].clone()}
    if kwargs["op"] == "add_row_sum_mat":
        # The native baseline needs this temporary vector.  Keeping it in the
        # workspace makes both sides' L1 interval device work only.
        workspace["scratch"] = torch.empty(
            kwargs["cols"] * 2,
            device=kwargs["mat"].device,
            dtype=kwargs["mat"].dtype,
        )
    return workspace


def _run_triton(**kwargs) -> torch.Tensor:
    device_type = kwargs["mat"].device.type
    if device_type == "npu":
        return _run_npu(**kwargs)
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))
    from kernels.cudamatrix.reduction import (
        add_col_sum_mat_triton,
        add_row_sum_mat_triton,
        max_mat_cols_triton,
        min_mat_cols_triton,
        sum_mat_cols_triton,
        vec_max_triton,
        vec_min_triton,
        vec_sum_triton,
        vec_max_store,
        vec_min_store,
        vec_sum_store,
    )

    op = kwargs["op"]
    mat = kwargs["mat"]
    rows = kwargs["rows"]
    workspace = kwargs.get("_l1_workspace")
    if op in VECTOR_REDUCTION_OPS:
        if op == "vec_sum":
            out = vec_sum_triton(mat)
        elif op == "vec_min":
            out = vec_min_triton(mat)
        else:
            out = vec_max_triton(mat)
        if kwargs.get("synchronize", True):
            _synchronize_for_device(device_type)
        return out.contiguous()
    if op == "reduce_sum":
        row_sum = workspace["row"] if workspace is not None else torch.zeros(rows, device=mat.device, dtype=mat.dtype)
        sum_mat_cols_triton(mat, row_sum)
        if rows == 1:
            if kwargs.get("synchronize", True):
                _synchronize_for_device(device_type)
            return row_sum.contiguous()
        out = workspace["out"] if workspace is not None else vec_sum_triton(row_sum)
        if workspace is not None:
            vec_sum_store(out, row_sum)
        if kwargs.get("synchronize", True):
            _synchronize_for_device(device_type)
        return out.contiguous()
    if op == "reduce_max":
        row_max = workspace["row"] if workspace is not None else torch.full((rows,), float("-inf"), device=mat.device, dtype=mat.dtype)
        max_mat_cols_triton(mat, row_max)
        if rows == 1:
            if kwargs.get("synchronize", True):
                _synchronize_for_device(device_type)
            return row_max.contiguous()
        out = workspace["out"] if workspace is not None else vec_max_triton(row_max)
        if workspace is not None:
            vec_max_store(out, row_max)
        if kwargs.get("synchronize", True):
            _synchronize_for_device(device_type)
        return out.contiguous()
    if op == "reduce_min":
        row_min = workspace["row"] if workspace is not None else torch.full((rows,), float("inf"), device=mat.device, dtype=mat.dtype)
        min_mat_cols_triton(mat, row_min)
        if rows == 1:
            if kwargs.get("synchronize", True):
                _synchronize_for_device(device_type)
            return row_min.contiguous()
        out = workspace["out"] if workspace is not None else vec_min_triton(row_min)
        if workspace is not None:
            vec_min_store(out, row_min)
        if kwargs.get("synchronize", True):
            _synchronize_for_device(device_type)
        return out.contiguous()
    if op == "add_row_sum_mat":
        out = workspace["out"] if workspace is not None else kwargs["result_init"].clone()
        add_row_sum_mat_triton(mat, out, alpha=kwargs["alpha"], beta=kwargs["beta"])
        if kwargs.get("synchronize", True):
            _synchronize_for_device(device_type)
        return out.contiguous()
    if op == "add_col_sum_mat":
        out = workspace["out"] if workspace is not None else kwargs["result_init"].clone()
        add_col_sum_mat_triton(mat, out, alpha=kwargs["alpha"], beta=kwargs["beta"])
        if kwargs.get("synchronize", True):
            _synchronize_for_device(device_type)
        return out.contiguous()
    raise ValueError(f"Unsupported Triton op: {op}")


def _run_npu(**kwargs) -> torch.Tensor:
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))
    from kernels.cudamatrix.reduction import (
        add_col_sum_mat_npu,
        add_row_sum_mat_npu,
        max_mat_cols_npu,
        min_mat_cols_npu,
        sum_mat_cols_npu,
        vec_max_npu,
        vec_min_npu,
        vec_sum_npu,
    )

    op = kwargs["op"]
    mat = kwargs["mat"]
    workspace = kwargs.get("_l1_workspace")
    rows = kwargs["rows"]
    cols = kwargs["cols"]
    if op == "reduce_sum":
        col_sum = torch.zeros(rows, device=mat.device, dtype=mat.dtype)
        sum_mat_cols_npu(col_sum, mat, rows, cols)
        _synchronize_for_device(mat.device.type)
        return vec_sum_npu(col_sum).contiguous()
    if op == "reduce_max":
        col_max = torch.full((rows,), float("-inf"), device=mat.device, dtype=mat.dtype)
        max_mat_cols_npu(col_max, mat, rows, cols)
        _synchronize_for_device(mat.device.type)
        return vec_max_npu(col_max).contiguous()
    if op == "reduce_min":
        col_min = torch.full((rows,), float("inf"), device=mat.device, dtype=mat.dtype)
        min_mat_cols_npu(col_min, mat, rows, cols)
        _synchronize_for_device(mat.device.type)
        return vec_min_npu(col_min).contiguous()
    if op == "add_row_sum_mat":
        out = workspace["out"] if workspace is not None else kwargs["result_init"].clone()
        add_row_sum_mat_npu(out, mat, alpha=kwargs["alpha"], beta=kwargs["beta"])
        _synchronize_for_device(out.device.type)
        return out.contiguous()
    if op == "add_col_sum_mat":
        out = kwargs["result_init"].clone()
        add_col_sum_mat_npu(out, mat, alpha=kwargs["alpha"], beta=kwargs["beta"])
        _synchronize_for_device(out.device.type)
        return out.contiguous()
    raise ValueError(f"Unsupported NPU op: {op}")


def _synchronize_for_device(device_type: str) -> None:
    if device_type == "cuda":
        synchronize_runtime_device()
        return
    if device_type == "npu" and hasattr(torch, "npu"):
        torch.npu.synchronize()
        return
    if device_type == "mlu" and hasattr(torch, "mlu"):
        torch.mlu.synchronize()
        return
    if device_type == "musa" and hasattr(torch, "musa"):
        torch.musa.synchronize()
        return
    raise RuntimeError(f"Unsupported device for synchronization: {device_type}")


def _run_cuda(**kwargs) -> torch.Tensor:
    funcs = _load_cuda_functions()
    op = kwargs["op"]
    rows = kwargs["rows"]
    cols = kwargs["cols"]
    mat = kwargs["mat"]
    workspace = kwargs.get("_l1_workspace")
    if op in VECTOR_REDUCTION_OPS:
        out = _cuda_vec_reduce(funcs[op], mat)
        if kwargs.get("synchronize", True):
            synchronize_runtime_device()
        return out.contiguous()
    mat_dim = MatrixDim(rows, cols, kwargs["mat_stride"])

    if op in {"reduce_sum", "reduce_max", "reduce_min"}:
        if op == "reduce_sum":
            col_reduce = workspace["row"] if workspace is not None else torch.zeros(rows, device=mat.device, dtype=mat.dtype)
            funcs["sum_mat_cols"](ctypes.c_int(rows), ctypes.c_int(VEC_BLOCK), _ptr(col_reduce), _ptr(mat), mat_dim)
            out = _cuda_vec_reduce(funcs["vec_sum"], col_reduce, output=workspace["out"] if workspace is not None else None)
        elif op == "reduce_max":
            col_reduce = workspace["row"] if workspace is not None else torch.full((rows,), float("-inf"), device=mat.device, dtype=mat.dtype)
            funcs["max_mat_cols"](ctypes.c_int(rows), ctypes.c_int(VEC_BLOCK), _ptr(col_reduce), _ptr(mat), mat_dim)
            out = _cuda_vec_reduce(funcs["vec_max"], col_reduce, output=workspace["out"] if workspace is not None else None)
        else:
            col_reduce = workspace["row"] if workspace is not None else torch.full((rows,), float("inf"), device=mat.device, dtype=mat.dtype)
            funcs["min_mat_cols"](ctypes.c_int(rows), ctypes.c_int(VEC_BLOCK), _ptr(col_reduce), _ptr(mat), mat_dim)
            out = _cuda_vec_reduce(funcs["vec_min"], col_reduce, output=workspace["out"] if workspace is not None else None)
        if kwargs.get("synchronize", True):
            synchronize_runtime_device()
        return out.contiguous()

    out = workspace["out"] if workspace is not None else kwargs["result_init"].clone()
    if op == "add_row_sum_mat":
        scratch = workspace["scratch"] if workspace is not None else torch.empty(
            cols * 2, device=mat.device, dtype=mat.dtype
        )
        funcs["add_row_sum_mat"](
            _ptr(out),
            _ptr(mat),
            _ptr(scratch),
            mat_dim,
            ctypes.c_float(float(kwargs["alpha"])),
            ctypes.c_float(float(kwargs["beta"])),
        )
    elif op == "add_col_sum_mat":
        funcs["add_col_sum_mat"](
            ctypes.c_int(rows),
            ctypes.c_int(VEC_BLOCK),
            _ptr(out),
            _ptr(mat),
            mat_dim,
            ctypes.c_float(float(kwargs["alpha"])),
            ctypes.c_float(float(kwargs["beta"])),
        )
    else:
        raise ValueError(f"Unsupported CUDA op: {op}")
    if kwargs.get("synchronize", True):
        synchronize_runtime_device()
    return out.contiguous()


def _make_strided_matrix(rows: int, cols: int, *, stride: int | None) -> torch.Tensor:
    stride = stride or cols
    if stride < cols:
        raise ValueError(f"stride ({stride}) must be >= cols ({cols})")
    storage = torch.empty(rows * stride, device=TORCH_DEVICE, dtype=torch.float32)
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
    view.copy_(torch.randn(rows, cols, device=TORCH_DEVICE, dtype=torch.float32))
    return view


def _ptr(tensor: torch.Tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(tensor.data_ptr())


_CUDA_FUNCS: dict[str, ctypes._CFuncPtr] | None = None


def _load_cuda_functions() -> dict[str, ctypes._CFuncPtr]:
    global _CUDA_FUNCS
    if _CUDA_FUNCS is not None:
        return _CUDA_FUNCS
    lib = load_cuda_library()
    _CUDA_FUNCS = {
        "sum_mat_cols": _bind(lib.cudaF_sum_mat_cols, [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, MatrixDim]),
        "max_mat_cols": _bind(lib.cudaF_max_mat_cols, [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, MatrixDim]),
        "min_mat_cols": _bind(lib.cudaF_min_mat_cols, [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, MatrixDim]),
        "vec_sum": _bind(lib.cudaF_vec_sum, [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]),
        "vec_max": _bind(lib.cudaF_vec_max, [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]),
        "vec_min": _bind(lib.cudaF_vec_min, [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]),
        "add_row_sum_mat": _bind(
            lib.cudaF_add_row_sum_mat,
            [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, MatrixDim, ctypes.c_float, ctypes.c_float],
        ),
        "add_col_sum_mat": _bind(
            lib.cudaF_add_col_sum_mat,
            [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, MatrixDim, ctypes.c_float, ctypes.c_float],
        ),
    }
    return _CUDA_FUNCS


def _bind(func: ctypes._CFuncPtr, argtypes: list[object]) -> ctypes._CFuncPtr:
    func.argtypes = argtypes
    func.restype = None
    return func


def _cuda_vec_reduce(func: ctypes._CFuncPtr, vec: torch.Tensor, *, output: torch.Tensor | None = None) -> torch.Tensor:
    current = vec.contiguous()
    dim = int(current.numel())
    if dim == 1:
        return current
    while True:
        grid = (dim + VEC_BLOCK - 1) // VEC_BLOCK
        if grid > 256:
            grid = 256
        out = output if grid == 1 and output is not None else torch.empty(grid, device=current.device, dtype=current.dtype)
        func(
            ctypes.c_int(grid),
            ctypes.c_int(VEC_BLOCK),
            _ptr(current),
            _ptr(out),
            ctypes.c_int(dim),
            ctypes.c_int(1),
        )
        if grid == 1:
            return out
        current = out
        dim = grid


def reconstruct_strided_matrix(logical_tensor: torch.Tensor, *, rows: int, cols: int, stride: int) -> torch.Tensor:
    if stride == cols:
        return logical_tensor.contiguous()
    storage = torch.zeros(rows * stride, device=logical_tensor.device, dtype=logical_tensor.dtype)
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
    view.copy_(logical_tensor)
    return view


__all__ = [
    "CaseSpec",
    "DEFAULT_CASE_SPECS",
    "ensure_cuda",
    "make_case_tensors",
    "reconstruct_strided_matrix",
    "run_operator",
]
