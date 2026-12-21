"""Shared vec_rowcol logical operators with backend switch."""

from __future__ import annotations

import ctypes
import sys
from dataclasses import dataclass
from pathlib import Path

import torch

from operators._shared_cuda import MatrixDim, dim3, ensure_cuda, load_cuda_library, synchronize_runtime_device, TORCH_DEVICE


REPO_ROOT = Path(__file__).resolve().parents[6]
SRC_ROOT = REPO_ROOT / "src" / "triton"
BLOCK_M = 16
BLOCK_N = 16
VECTOR_OPS = {"vec_mul_elements", "add_vec_vec", "replace_value"}


@dataclass(frozen=True)
class CaseSpec:
    case_id: str
    op: str
    rows: int
    cols: int
    description: str
    mat_stride: int | None = None
    vec_preset: str = "signed"
    alpha: float = 1.0
    beta: float = 1.0
    mat2_stride: int | None = None
    orig: float = 0.0
    changed: float = 0.0
    atol: float = 1e-4
    rtol: float = 1e-4


DEFAULT_CASE_SPECS = (
    CaseSpec("mul_cols_vec_small", "mul_cols_vec", 8, 8, "mul cols vec small"),
    CaseSpec("mul_cols_vec_compat", "mul_cols_vec", 100, 99, "mul cols vec kaldi compat"),
    CaseSpec("mul_cols_vec_padded", "mul_cols_vec", 64, 60, "mul cols vec padded", mat_stride=64),
    CaseSpec("mul_cols_vec_irregular", "mul_cols_vec", 63, 65, "mul cols vec irregular", mat_stride=80),
    CaseSpec("mul_rows_vec_small", "mul_rows_vec", 8, 8, "mul rows vec small"),
    CaseSpec("mul_rows_vec_compat", "mul_rows_vec", 128, 160, "mul rows vec compat"),
    CaseSpec("mul_rows_vec_padded", "mul_rows_vec", 64, 60, "mul rows vec padded", mat_stride=64),
    CaseSpec("mul_rows_vec_irregular", "mul_rows_vec", 97, 33, "mul rows vec irregular", mat_stride=48),
    CaseSpec("div_rows_vec_small", "div_rows_vec", 8, 8, "div rows vec small", vec_preset="positive"),
    CaseSpec("div_rows_vec_compat", "div_rows_vec", 1000, 5, "div rows vec kaldi compat", vec_preset="positive"),
    CaseSpec("div_rows_vec_padded", "div_rows_vec", 64, 60, "div rows vec padded", mat_stride=64, vec_preset="positive"),
    CaseSpec("div_rows_vec_irregular", "div_rows_vec", 113, 17, "div rows vec irregular", mat_stride=32, vec_preset="positive"),
    CaseSpec("add_vec_to_cols_compat", "add_vec_to_cols", 100, 99, "add vec to cols kaldi compat", alpha=0.5, beta=1.0),
    CaseSpec("add_vec_to_cols_beta0", "add_vec_to_cols", 64, 64, "add vec to cols beta zero", alpha=1.0, beta=0.0),
    CaseSpec("add_vec_to_cols_beta_half", "add_vec_to_cols", 64, 64, "add vec to cols beta half", alpha=2.0, beta=0.5),
    CaseSpec("add_vec_to_cols_padded", "add_vec_to_cols", 73, 41, "add vec to cols padded", mat_stride=48, alpha=-0.5, beta=0.25),
    CaseSpec("add_vec_to_rows_compat", "add_vec_to_rows", 100, 99, "add vec to rows kaldi compat", alpha=0.5, beta=1.0),
    CaseSpec("add_vec_to_rows_beta0", "add_vec_to_rows", 64, 64, "add vec to rows beta zero", alpha=1.0, beta=0.0),
    CaseSpec("add_vec_to_rows_beta_half", "add_vec_to_rows", 64, 64, "add vec to rows beta half", alpha=2.0, beta=0.5),
    CaseSpec("add_vec_to_rows_padded", "add_vec_to_rows", 57, 91, "add vec to rows padded", mat_stride=96, alpha=1.75, beta=0.25),
    CaseSpec("add_mat_diag_vec_unit", "add_mat_diag_vec", 64, 64, "add mat diag vec unit", alpha=1.0, beta=1.0),
    CaseSpec("add_mat_diag_vec_beta0", "add_mat_diag_vec", 64, 64, "add mat diag vec beta zero", alpha=2.0, beta=0.0),
    CaseSpec("add_mat_diag_vec_padded", "add_mat_diag_vec", 64, 60, "add mat diag vec padded", mat_stride=64, mat2_stride=64, alpha=1.0, beta=1.0),
    CaseSpec("add_mat_diag_vec_compat", "add_mat_diag_vec", 180, 144, "add mat diag vec kaldi compat", alpha=0.43243, beta=1.423),
    CaseSpec("vec_mul_elements_basic", "vec_mul_elements", 1, 1025, "vector elementwise multiply"),
    CaseSpec("add_vec_vec_alpha_beta", "add_vec_vec", 1, 1025, "vector axpby elements", alpha=0.75, beta=-0.25),
    CaseSpec("replace_value_exact", "replace_value", 1, 1025, "replace exact vector values", orig=0.0, changed=3.25),
)


def make_case_tensors(spec: CaseSpec) -> dict[str, torch.Tensor | int]:
    if spec.op in VECTOR_OPS:
        mat = _make_vector(spec.cols, preset="signed")
        # Ensure the exact-equality replacement ABI has matching elements.
        if spec.op == "replace_value":
            mat[::9] = spec.orig
            return {"mat": mat, "vec": torch.empty(0, device=TORCH_DEVICE, dtype=mat.dtype)}
        vec = _make_vector(spec.cols, preset="signed")
        tensors: dict[str, torch.Tensor | int] = {"mat": mat, "vec": vec}
        if spec.op == "add_vec_vec":
            tensors["mat2"] = _make_vector(spec.cols, preset="signed")
        return tensors
    mat = _make_strided_matrix(spec.rows, spec.cols, stride=spec.mat_stride)
    if spec.op == "mul_cols_vec":
        vec = _make_vector(spec.cols, preset=spec.vec_preset)
        return {"mat": mat, "vec": vec}
    if spec.op in {"mul_rows_vec", "div_rows_vec", "add_vec_to_cols"}:
        vec = _make_vector(spec.rows, preset=spec.vec_preset)
        return {"mat": mat, "vec": vec}
    if spec.op == "add_vec_to_rows":
        vec = _make_vector(spec.cols, preset=spec.vec_preset)
        return {"mat": mat, "vec": vec}
    if spec.op == "add_mat_diag_vec":
        vec = _make_vector(spec.cols, preset=spec.vec_preset)
        mat2 = _make_strided_matrix(spec.rows, spec.cols, stride=spec.mat2_stride or spec.mat_stride)
        return {"mat": mat, "vec": vec, "mat2": mat2}
    raise ValueError(f"Unsupported op: {spec.op}")


def run_operator(
    backend: str,
    *,
    op: str,
    mat: torch.Tensor,
    rows: int,
    cols: int,
    mat_stride: int,
    vec: torch.Tensor,
    alpha: float = 1.0,
    beta: float = 1.0,
    mat2: torch.Tensor | None = None,
    mat2_stride: int | None = None,
    orig: float = 0.0,
    changed: float = 0.0,
    synchronize: bool = True,
) -> torch.Tensor:
    if backend == "cuda":
        return _run_cuda(
            op=op,
            mat=mat,
            rows=rows,
            cols=cols,
            mat_stride=mat_stride,
            vec=vec,
            alpha=alpha,
            beta=beta,
            mat2=mat2,
            mat2_stride=mat2_stride,
            orig=orig,
            changed=changed,
            synchronize=synchronize,
        )
    if backend == "triton":
        return _run_triton(
            op=op,
            mat=mat,
            rows=rows,
            cols=cols,
            mat_stride=mat_stride,
            vec=vec,
            alpha=alpha,
            beta=beta,
            mat2=mat2,
            mat2_stride=mat2_stride,
            orig=orig,
            changed=changed,
            synchronize=synchronize,
        )
    raise ValueError(f"Unsupported backend: {backend}")


def mathematical_reference(
    *,
    op: str,
    mat: torch.Tensor,
    vec: torch.Tensor,
    alpha: float = 1.0,
    beta: float = 1.0,
    mat2: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute the logical vec_rowcol result without calling a device kernel."""
    if op == "mul_cols_vec":
        return mat * vec.unsqueeze(0)
    if op == "mul_rows_vec":
        return mat * vec.unsqueeze(1)
    if op == "div_rows_vec":
        return mat / vec.unsqueeze(1)
    if op == "add_vec_to_cols":
        return float(alpha) * vec.unsqueeze(1) + float(beta) * mat
    if op == "add_vec_to_rows":
        return float(alpha) * vec.unsqueeze(0) + float(beta) * mat
    if op == "add_mat_diag_vec":
        if mat2 is None:
            raise ValueError("mat2 is required for add_mat_diag_vec")
        return float(alpha) * mat2 * vec.unsqueeze(0) + float(beta) * mat
    if op == "vec_mul_elements":
        return mat * vec
    if op == "add_vec_vec":
        if mat2 is None:
            raise ValueError("mat2 is required for add_vec_vec")
        return float(alpha) * vec * mat2 + float(beta) * mat
    if op == "replace_value":
        return torch.where(mat == float(alpha), torch.full_like(mat, float(beta)), mat)
    raise ValueError(f"Unsupported op: {op}")


def _copy_to_strided_matrix(
    logical_tensor: torch.Tensor,
    *,
    rows: int,
    cols: int,
    stride: int,
) -> torch.Tensor:
    if tuple(logical_tensor.shape) != (rows, cols):
        raise ValueError(
            f"logical tensor shape {tuple(logical_tensor.shape)} does not match "
            f"rows/cols ({rows}, {cols})"
        )
    if stride < cols:
        raise ValueError(f"stride ({stride}) must be >= cols ({cols})")

    storage = torch.empty(rows * stride, device=logical_tensor.device, dtype=logical_tensor.dtype)
    out = torch.as_strided(storage, (rows, cols), (stride, 1))
    out.copy_(logical_tensor)
    if out.stride() != (stride, 1):
        raise RuntimeError(
            f"output stride {out.stride()} does not match kernel stride ({stride}, 1)"
        )
    return out


def _run_triton(**kwargs) -> torch.Tensor:
    device_type = kwargs["mat"].device.type
    if device_type == "npu":
        return _run_npu(**kwargs)
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))
    from kernels.cudamatrix.vec_rowcol import (
        add_mat_diag_vec_triton,
        add_vec_to_cols_triton,
        add_vec_to_rows_triton,
        div_rows_vec_triton,
        mul_cols_vec_triton,
        mul_rows_vec_triton,
        vec_mul_elements_triton,
        add_vec_vec_triton,
        replace_value_triton,
    )

    op = kwargs["op"]
    if op in VECTOR_OPS:
        out = kwargs["mat"].clone()
        if op == "vec_mul_elements":
            vec_mul_elements_triton(out, kwargs["vec"], int(out.numel()))
        elif op == "add_vec_vec":
            if kwargs["mat2"] is None:
                raise ValueError("add_vec_vec requires mat2")
            add_vec_vec_triton(out, kwargs["vec"], kwargs["mat2"], int(out.numel()), float(kwargs["alpha"]), float(kwargs["beta"]))
        else:
            replace_value_triton(out, int(out.numel()), float(kwargs["orig"]), float(kwargs["changed"]))
        if kwargs.get("synchronize", True):
            _synchronize_for_device(out.device.type)
        return out.contiguous()

    out = _copy_to_strided_matrix(
        kwargs["mat"],
        rows=int(kwargs["rows"]),
        cols=int(kwargs["cols"]),
        stride=int(kwargs["mat_stride"]),
    )
    if op == "mul_cols_vec":
        mul_cols_vec_triton(out, kwargs["vec"], kwargs["rows"], kwargs["cols"], kwargs["mat_stride"])
    elif op == "mul_rows_vec":
        mul_rows_vec_triton(out, kwargs["vec"], kwargs["rows"], kwargs["cols"], kwargs["mat_stride"])
    elif op == "div_rows_vec":
        div_rows_vec_triton(out, kwargs["vec"], kwargs["rows"], kwargs["cols"], kwargs["mat_stride"])
    elif op == "add_vec_to_cols":
        add_vec_to_cols_triton(
            out,
            kwargs["vec"],
            kwargs["rows"],
            kwargs["cols"],
            kwargs["mat_stride"],
            kwargs["alpha"],
            kwargs["beta"],
        )
    elif op == "add_vec_to_rows":
        add_vec_to_rows_triton(
            out,
            kwargs["vec"],
            kwargs["rows"],
            kwargs["cols"],
            kwargs["mat_stride"],
            kwargs["alpha"],
            kwargs["beta"],
        )
    elif op == "add_mat_diag_vec":
        add_mat_diag_vec_triton(
            out,
            kwargs["mat2"],
            kwargs["vec"],
            kwargs["rows"],
            kwargs["cols"],
            kwargs["mat_stride"],
            int(kwargs["mat2_stride"]),
            kwargs["alpha"],
            kwargs["beta"],
        )
    else:
        raise ValueError(f"Unsupported Triton op: {op}")
    if kwargs.get("synchronize", True):
        _synchronize_for_device(device_type)
    return out.contiguous()


def _run_npu(**kwargs) -> torch.Tensor:
    import torch_npu  # noqa: F401

    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))
    from kernels.cudamatrix.vec_rowcol import (
        add_mat_diag_vec_npu,
        add_vec_to_cols_npu,
        add_vec_to_rows_npu,
        div_rows_vec_npu,
        mul_cols_vec_npu,
        mul_rows_vec_npu,
    )

    out = _copy_to_strided_matrix(
        kwargs["mat"],
        rows=int(kwargs["rows"]),
        cols=int(kwargs["cols"]),
        stride=int(kwargs["mat_stride"]),
    )
    op = kwargs["op"]
    if op == "mul_cols_vec":
        mul_cols_vec_npu(out, kwargs["vec"], kwargs["rows"], kwargs["cols"], kwargs["mat_stride"])
    elif op == "mul_rows_vec":
        mul_rows_vec_npu(out, kwargs["vec"], kwargs["rows"], kwargs["cols"], kwargs["mat_stride"])
    elif op == "div_rows_vec":
        div_rows_vec_npu(out, kwargs["vec"], kwargs["rows"], kwargs["cols"], kwargs["mat_stride"])
    elif op == "add_vec_to_cols":
        add_vec_to_cols_npu(
            out,
            kwargs["vec"],
            kwargs["rows"],
            kwargs["cols"],
            kwargs["mat_stride"],
            kwargs["alpha"],
            kwargs["beta"],
        )
    elif op == "add_vec_to_rows":
        add_vec_to_rows_npu(
            out,
            kwargs["vec"],
            kwargs["rows"],
            kwargs["cols"],
            kwargs["mat_stride"],
            kwargs["alpha"],
            kwargs["beta"],
        )
    elif op == "add_mat_diag_vec":
        add_mat_diag_vec_npu(
            out,
            kwargs["mat2"],
            kwargs["vec"],
            kwargs["rows"],
            kwargs["cols"],
            kwargs["mat_stride"],
            int(kwargs["mat2_stride"]),
            kwargs["alpha"],
            kwargs["beta"],
        )
    else:
        raise ValueError(f"Unsupported NPU op: {op}")
    if kwargs.get("synchronize", True):
        _synchronize_for_device(out.device.type)
    return out.contiguous()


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
    if op in VECTOR_OPS:
        out = kwargs["mat"].clone()
        blocks = (int(out.numel()) + 255) // 256
        if op == "vec_mul_elements":
            funcs["vec_mul_elements"](ctypes.c_int(blocks), ctypes.c_int(256), _ptr(out), _ptr(kwargs["vec"]), ctypes.c_int(int(out.numel())))
        elif op == "add_vec_vec":
            if kwargs["mat2"] is None:
                raise ValueError("add_vec_vec requires mat2")
            funcs["add_vec_vec"](ctypes.c_int(blocks), ctypes.c_int(256), ctypes.c_float(float(kwargs["alpha"])), _ptr(out), _ptr(kwargs["vec"]), _ptr(kwargs["mat2"]), ctypes.c_float(float(kwargs["beta"])), ctypes.c_int(int(out.numel())))
        else:
            funcs["replace_value"](ctypes.c_int(blocks), ctypes.c_int(256), _ptr(out), ctypes.c_int(int(out.numel())), ctypes.c_float(float(kwargs["orig"])), ctypes.c_float(float(kwargs["changed"])))
        if kwargs.get("synchronize", True):
            synchronize_runtime_device()
        return out.contiguous()
    rows = kwargs["rows"]
    cols = kwargs["cols"]
    mat_stride = kwargs["mat_stride"]
    out = _copy_to_strided_matrix(
        kwargs["mat"],
        rows=int(rows),
        cols=int(cols),
        stride=int(mat_stride),
    )
    grid = dim3((cols + BLOCK_N - 1) // BLOCK_N, (rows + BLOCK_M - 1) // BLOCK_M, 1)
    block = dim3(BLOCK_N, BLOCK_M, 1)
    mat_dim = MatrixDim(rows, cols, mat_stride)
    if op == "mul_cols_vec":
        funcs["mul_cols_vec"](grid, block, _ptr(out), _ptr(kwargs["vec"]), mat_dim)
    elif op == "mul_rows_vec":
        funcs["mul_rows_vec"](grid, block, _ptr(out), _ptr(kwargs["vec"]), mat_dim)
    elif op == "div_rows_vec":
        funcs["div_rows_vec"](grid, block, _ptr(out), _ptr(kwargs["vec"]), mat_dim)
    elif op == "add_vec_to_cols":
        funcs["add_vec_to_cols"](
            grid,
            block,
            ctypes.c_float(float(kwargs["alpha"])),
            _ptr(kwargs["vec"]),
            ctypes.c_float(float(kwargs["beta"])),
            _ptr(out),
            mat_dim,
        )
    elif op == "add_vec_to_rows":
        funcs["add_vec_to_rows"](
            grid,
            block,
            ctypes.c_float(float(kwargs["alpha"])),
            _ptr(kwargs["vec"]),
            ctypes.c_float(float(kwargs["beta"])),
            _ptr(out),
            mat_dim,
        )
    elif op == "add_mat_diag_vec":
        funcs["add_mat_diag_vec"](
            grid,
            block,
            ctypes.c_float(float(kwargs["alpha"])),
            _ptr(out),
            mat_dim,
            _ptr(kwargs["mat2"]),
            ctypes.c_int(int(kwargs["mat2_stride"])),
            ctypes.c_int(1),
            _ptr(kwargs["vec"]),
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


def _make_vector(dim: int, *, preset: str) -> torch.Tensor:
    if preset == "positive":
        return torch.rand(dim, device=TORCH_DEVICE, dtype=torch.float32) * 2.9 + 0.1
    if preset == "signed":
        return torch.randn(dim, device=TORCH_DEVICE, dtype=torch.float32)
    raise ValueError(f"Unsupported vector preset: {preset}")


def _ptr(tensor: torch.Tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(tensor.data_ptr())


_CUDA_FUNCS: dict[str, ctypes._CFuncPtr] | None = None


def _load_cuda_functions() -> dict[str, ctypes._CFuncPtr]:
    global _CUDA_FUNCS
    if _CUDA_FUNCS is not None:
        return _CUDA_FUNCS
    lib = load_cuda_library()
    _CUDA_FUNCS = {
        "mul_cols_vec": _bind(lib.cudaF_mul_cols_vec, [dim3, dim3, ctypes.c_void_p, ctypes.c_void_p, MatrixDim]),
        "mul_rows_vec": _bind(lib.cudaF_mul_rows_vec, [dim3, dim3, ctypes.c_void_p, ctypes.c_void_p, MatrixDim]),
        "div_rows_vec": _bind(lib.cudaF_div_rows_vec, [dim3, dim3, ctypes.c_void_p, ctypes.c_void_p, MatrixDim]),
        "add_vec_to_cols": _bind(
            lib.cudaF_add_vec_to_cols,
            [dim3, dim3, ctypes.c_float, ctypes.c_void_p, ctypes.c_float, ctypes.c_void_p, MatrixDim],
        ),
        "add_vec_to_rows": _bind(
            lib.cudaF_add_vec_to_rows,
            [dim3, dim3, ctypes.c_float, ctypes.c_void_p, ctypes.c_float, ctypes.c_void_p, MatrixDim],
        ),
        "add_mat_diag_vec": _bind(
            lib.cudaF_add_mat_diag_vec,
            [dim3, dim3, ctypes.c_float, ctypes.c_void_p, MatrixDim, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_float],
        ),
        "vec_mul_elements": _bind(lib.cudaF_vec_mul_elements, [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]),
        "add_vec_vec": _bind(lib.cudaF_add_vec_vec, [ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float, ctypes.c_int]),
        "replace_value": _bind(lib.cudaF_replace_value, [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_float]),
    }
    return _CUDA_FUNCS


def _bind(func: ctypes._CFuncPtr, argtypes: list[object]) -> ctypes._CFuncPtr:
    func.argtypes = argtypes
    func.restype = None
    return func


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
    "mathematical_reference",
    "reconstruct_strided_matrix",
    "run_operator",
]
