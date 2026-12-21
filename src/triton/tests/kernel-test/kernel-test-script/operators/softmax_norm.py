"""Shared softmax_norm logical operators with backend switch."""

from __future__ import annotations

import ctypes
import sys
from dataclasses import dataclass
from pathlib import Path

import torch

from operators._shared_cuda import MatrixDim, dim3, ensure_cuda, load_cuda_library, synchronize_runtime_device, TORCH_DEVICE


REPO_ROOT = Path(__file__).resolve().parents[6]
SRC_ROOT = REPO_ROOT / "src" / "triton"
BLOCK_N = 256


@dataclass(frozen=True)
class CaseSpec:
    case_id: str
    op: str
    rows: int
    cols: int
    description: str
    input_stride: int | None = None
    target_rms: float = 1.0
    add_log_stddev: bool = False
    preset: str = "scaled_signed"
    atol: float = 1e-4
    rtol: float = 1e-3


DEFAULT_CASE_SPECS = (
    CaseSpec("softmax_small", "softmax", 4, 8, "softmax small", atol=5e-4),
    CaseSpec("softmax_compat", "softmax", 20, 30, "softmax kaldi compat", atol=5e-4),
    CaseSpec("softmax_large", "softmax", 128, 256, "softmax large", atol=5e-4),
    CaseSpec("softmax_padded", "softmax", 33, 100, "softmax padded", input_stride=128, atol=5e-4),
    CaseSpec("log_softmax_small", "log_softmax", 4, 8, "log softmax small", atol=5e-4),
    CaseSpec("log_softmax_compat", "log_softmax", 64, 128, "log softmax compat", atol=5e-4),
    CaseSpec("log_softmax_large", "log_softmax", 128, 300, "log softmax large", atol=5e-4),
    CaseSpec("log_softmax_padded", "log_softmax", 33, 100, "log softmax padded", input_stride=128, atol=5e-4),
    CaseSpec("diff_softmax_small", "diff_softmax", 4, 8, "diff softmax small"),
    CaseSpec("diff_softmax_medium", "diff_softmax", 64, 128, "diff softmax medium"),
    CaseSpec("diff_softmax_single_row", "diff_softmax", 1, 64, "diff softmax single row"),
    CaseSpec("diff_softmax_padded", "diff_softmax", 33, 33, "diff softmax padded", input_stride=64),
    CaseSpec("diff_log_softmax_small", "diff_log_softmax", 4, 8, "diff log softmax small"),
    CaseSpec("diff_log_softmax_medium", "diff_log_softmax", 64, 128, "diff log softmax medium"),
    CaseSpec("diff_log_softmax_single_row", "diff_log_softmax", 1, 64, "diff log softmax single row"),
    CaseSpec("diff_log_softmax_padded", "diff_log_softmax", 33, 33, "diff log softmax padded", input_stride=64),
    CaseSpec("normalize_basic", "normalize_per_row", 64, 128, "normalize per row basic", target_rms=1.0, add_log_stddev=False),
    CaseSpec("normalize_compat", "normalize_per_row", 20, 30, "normalize per row compat", target_rms=0.3456, add_log_stddev=True),
    CaseSpec("normalize_v2_relu", "normalize_per_row", 128, 1024, "normalize per row v2 relu", target_rms=0.3456, add_log_stddev=False, preset="relu_scaled"),
    CaseSpec("normalize_near_zero", "normalize_per_row", 32, 64, "normalize per row near zero", target_rms=1.0, add_log_stddev=False, preset="near_zero"),
)


def make_case_tensors(spec: CaseSpec) -> dict[str, torch.Tensor]:
    input_stride = spec.input_stride or spec.cols
    if spec.op in {"softmax", "log_softmax", "normalize_per_row"}:
        inp = _make_input_matrix(spec.rows, spec.cols, stride=input_stride, preset=spec.preset)
        return {"input": inp}
    if spec.op == "diff_softmax":
        value = _make_strided_matrix(spec.rows, spec.cols, stride=input_stride)
        value.copy_(torch.softmax(torch.randn(spec.rows, spec.cols, device=TORCH_DEVICE, dtype=torch.float32) * 5.0, dim=1))
        diff = _make_strided_matrix(spec.rows, spec.cols, stride=input_stride)
        diff.copy_(torch.randn(spec.rows, spec.cols, device=TORCH_DEVICE, dtype=torch.float32))
        return {"value": value, "diff": diff}
    if spec.op == "diff_log_softmax":
        out_value = _make_strided_matrix(spec.rows, spec.cols, stride=input_stride)
        out_value.copy_(torch.log_softmax(torch.randn(spec.rows, spec.cols, device=TORCH_DEVICE, dtype=torch.float32) * 5.0, dim=1))
        out_deriv = _make_strided_matrix(spec.rows, spec.cols, stride=input_stride)
        out_deriv.copy_(torch.randn(spec.rows, spec.cols, device=TORCH_DEVICE, dtype=torch.float32))
        return {"out_value": out_value, "out_deriv": out_deriv}
    raise ValueError(f"Unsupported op: {spec.op}")


def run_operator(
    backend: str,
    *,
    op: str,
    rows: int,
    cols: int,
    input: torch.Tensor | None = None,
    input_stride: int | None = None,
    value: torch.Tensor | None = None,
    value_stride: int | None = None,
    diff: torch.Tensor | None = None,
    diff_stride: int | None = None,
    out_value: torch.Tensor | None = None,
    out_value_stride: int | None = None,
    out_deriv: torch.Tensor | None = None,
    out_deriv_stride: int | None = None,
    target_rms: float = 1.0,
    add_log_stddev: bool = False,
    synchronize: bool = True,
) -> torch.Tensor:
    if backend == "cuda":
        return _run_cuda(
            op=op,
            rows=rows,
            cols=cols,
            input=input,
            input_stride=input_stride,
            value=value,
            value_stride=value_stride,
            diff=diff,
            diff_stride=diff_stride,
            out_value=out_value,
            out_value_stride=out_value_stride,
            out_deriv=out_deriv,
            out_deriv_stride=out_deriv_stride,
            target_rms=target_rms,
            add_log_stddev=add_log_stddev,
            synchronize=synchronize,
        )
    if backend == "triton":
        return _run_triton(
            op=op,
            rows=rows,
            cols=cols,
            input=input,
            input_stride=input_stride,
            value=value,
            value_stride=value_stride,
            diff=diff,
            diff_stride=diff_stride,
            out_value=out_value,
            out_value_stride=out_value_stride,
            out_deriv=out_deriv,
            out_deriv_stride=out_deriv_stride,
            target_rms=target_rms,
            add_log_stddev=add_log_stddev,
            synchronize=synchronize,
        )
    raise ValueError(f"Unsupported backend: {backend}")


def _run_triton(**kwargs) -> torch.Tensor:
    device_type = _operator_device_type(kwargs)
    if device_type == "npu":
        return _run_npu(**kwargs)
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))
    from kernels.cudamatrix.softmax_norm import (
        diff_log_softmax_triton,
        diff_softmax_triton,
        log_softmax_triton,
        normalize_per_row_triton,
        softmax_triton,
    )

    op = kwargs["op"]
    if op == "softmax":
        out = _allocate_matrix(kwargs["rows"], kwargs["cols"], stride=int(kwargs["input_stride"]), device=kwargs["input"].device, dtype=kwargs["input"].dtype)
        softmax_triton(kwargs["input"], out=out)
    elif op == "log_softmax":
        out = _allocate_matrix(kwargs["rows"], kwargs["cols"], stride=int(kwargs["input_stride"]), device=kwargs["input"].device, dtype=kwargs["input"].dtype)
        log_softmax_triton(kwargs["input"], out=out)
    elif op == "diff_softmax":
        out = _allocate_matrix(kwargs["rows"], kwargs["cols"], stride=int(kwargs["value_stride"]), device=kwargs["value"].device, dtype=kwargs["value"].dtype)
        diff_softmax_triton(kwargs["value"], kwargs["diff"], out=out)
    elif op == "diff_log_softmax":
        out = _allocate_matrix(kwargs["rows"], kwargs["cols"], stride=int(kwargs["out_value_stride"]), device=kwargs["out_value"].device, dtype=kwargs["out_value"].dtype)
        diff_log_softmax_triton(kwargs["out_value"], kwargs["out_deriv"], in_deriv=out)
    elif op == "normalize_per_row":
        out = normalize_per_row_triton(kwargs["input"], target_rms=kwargs["target_rms"], add_log_stddev=kwargs["add_log_stddev"])
    else:
        raise ValueError(f"Unsupported Triton op: {op}")
    if kwargs.get("synchronize", True):
        _synchronize_for_device(device_type)
    return out.contiguous()


def _run_npu(**kwargs) -> torch.Tensor:
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))
    from kernels.cudamatrix.softmax_norm import (
        diff_log_softmax_npu,
        diff_softmax_npu,
        log_softmax_npu,
        normalize_per_row_npu,
        softmax_npu,
    )

    op = kwargs["op"]
    if op == "softmax":
        out = _allocate_matrix(kwargs["rows"], kwargs["cols"], stride=int(kwargs["input_stride"]), device=kwargs["input"].device, dtype=kwargs["input"].dtype)
        softmax_npu(out, kwargs["input"], kwargs["rows"], kwargs["cols"], int(kwargs["input_stride"]), int(out.stride(0)))
    elif op == "log_softmax":
        out = _allocate_matrix(kwargs["rows"], kwargs["cols"], stride=int(kwargs["input_stride"]), device=kwargs["input"].device, dtype=kwargs["input"].dtype)
        log_softmax_npu(out, kwargs["input"], kwargs["rows"], kwargs["cols"], int(kwargs["input_stride"]), int(out.stride(0)))
    elif op == "diff_softmax":
        out = _allocate_matrix(kwargs["rows"], kwargs["cols"], stride=int(kwargs["value_stride"]), device=kwargs["value"].device, dtype=kwargs["value"].dtype)
        diff_softmax_npu(out, kwargs["value"], kwargs["diff"], kwargs["rows"], kwargs["cols"], int(kwargs["value_stride"]), int(kwargs["diff_stride"]), int(out.stride(0)))
    elif op == "diff_log_softmax":
        out = _allocate_matrix(kwargs["rows"], kwargs["cols"], stride=int(kwargs["out_value_stride"]), device=kwargs["out_value"].device, dtype=kwargs["out_value"].dtype)
        diff_log_softmax_npu(out, kwargs["out_value"], kwargs["out_deriv"], kwargs["rows"], kwargs["cols"], int(kwargs["out_value_stride"]), int(kwargs["out_deriv_stride"]), int(out.stride(0)))
    elif op == "normalize_per_row":
        out_cols = kwargs["cols"] + 1 if kwargs["add_log_stddev"] else kwargs["cols"]
        out = _allocate_matrix(kwargs["rows"], out_cols, stride=out_cols, device=kwargs["input"].device, dtype=kwargs["input"].dtype)
        normalize_per_row_npu(
            out,
            kwargs["input"],
            kwargs["rows"],
            kwargs["cols"],
            int(kwargs["input_stride"]),
            int(out.stride(0)),
            target_rms=kwargs["target_rms"],
            add_log_stddev=kwargs["add_log_stddev"],
        )
    else:
        raise ValueError(f"Unsupported NPU op: {op}")
    if kwargs.get("synchronize", True):
        _synchronize_for_device(out.device.type)
    return out.contiguous()


def _operator_device_type(kwargs: dict[str, torch.Tensor | int | float | bool | None]) -> str:
    for key in ("input", "value", "diff", "out_value", "out_deriv"):
        tensor = kwargs.get(key)
        if isinstance(tensor, torch.Tensor):
            return tensor.device.type
    raise ValueError("Unable to determine runtime device for softmax_norm operator.")


def _synchronize_for_device(device_type: str) -> None:
    if device_type == "cuda":
        synchronize_runtime_device()
        return
    if device_type == "musa" and hasattr(torch, "musa"):
        torch.musa.synchronize()
        return
    if device_type == "npu" and hasattr(torch, "npu"):
        torch.npu.synchronize()
        return
    if device_type == "mlu" and hasattr(torch, "mlu"):
        torch.mlu.synchronize()
        return
    raise RuntimeError(f"Unsupported device for synchronization: {device_type}")


def _run_cuda(**kwargs) -> torch.Tensor:
    funcs = _load_cuda_functions()
    rows = kwargs["rows"]
    cols = kwargs["cols"]
    softmax_grid = ctypes.c_size_t(rows)
    softmax_block = ctypes.c_size_t(BLOCK_N)
    diff_grid = dim3(rows, 1, 1)
    diff_block = dim3(BLOCK_N, 1, 1)
    op = kwargs["op"]

    if op == "softmax":
        out = _allocate_matrix(rows, cols, stride=int(kwargs["input_stride"]), device=kwargs["input"].device, dtype=kwargs["input"].dtype)
        funcs["softmax_reduce"](
            softmax_grid,
            softmax_block,
            _ptr(out),
            _ptr(kwargs["input"]),
            MatrixDim(rows, cols, int(out.stride(0))),
            ctypes.c_int(int(kwargs["input_stride"])),
        )
    elif op == "log_softmax":
        out = _allocate_matrix(rows, cols, stride=int(kwargs["input_stride"]), device=kwargs["input"].device, dtype=kwargs["input"].dtype)
        funcs["log_softmax_reduce"](
            softmax_grid,
            softmax_block,
            _ptr(out),
            _ptr(kwargs["input"]),
            MatrixDim(rows, cols, int(out.stride(0))),
            ctypes.c_int(int(kwargs["input_stride"])),
        )
    elif op == "diff_softmax":
        out = _allocate_matrix(rows, cols, stride=int(kwargs["value_stride"]), device=kwargs["value"].device, dtype=kwargs["value"].dtype)
        funcs["diff_softmax"](
            diff_grid,
            diff_block,
            _ptr(out),
            MatrixDim(rows, cols, int(out.stride(0))),
            _ptr(kwargs["value"]),
            ctypes.c_int(int(kwargs["value_stride"])),
            _ptr(kwargs["diff"]),
            ctypes.c_int(int(kwargs["diff_stride"])),
        )
    elif op == "diff_log_softmax":
        out = _allocate_matrix(rows, cols, stride=int(kwargs["out_value_stride"]), device=kwargs["out_value"].device, dtype=kwargs["out_value"].dtype)
        funcs["diff_log_softmax"](
            diff_grid,
            diff_block,
            MatrixDim(rows, cols, int(out.stride(0))),
            _ptr(kwargs["out_value"]),
            ctypes.c_int(int(kwargs["out_value_stride"])),
            _ptr(kwargs["out_deriv"]),
            ctypes.c_int(int(kwargs["out_deriv_stride"])),
            _ptr(out),
        )
    elif op == "normalize_per_row":
        out_cols = cols + 1 if kwargs["add_log_stddev"] else cols
        out = torch.empty((rows, out_cols), device=kwargs["input"].device, dtype=kwargs["input"].dtype)
        funcs["normalize_per_row"](
            softmax_grid,
            softmax_block,
            _ptr(out),
            ctypes.c_int(int(out.stride(0))),
            _ptr(kwargs["input"]),
            MatrixDim(rows, cols, int(kwargs["input_stride"])),
            ctypes.c_float(float(kwargs["target_rms"])),
            ctypes.c_bool(bool(kwargs["add_log_stddev"])),
        )
    else:
        raise ValueError(f"Unsupported CUDA op: {op}")
    if kwargs.get("synchronize", True):
        synchronize_runtime_device()
    return out.contiguous()


def _make_input_matrix(rows: int, cols: int, *, stride: int, preset: str) -> torch.Tensor:
    mat = _make_strided_matrix(rows, cols, stride=stride)
    if preset == "scaled_signed":
        mat.copy_(torch.randn(rows, cols, device=TORCH_DEVICE, dtype=torch.float32) * 5.0)
    elif preset == "relu_scaled":
        mat.copy_(torch.clamp(torch.randn(rows, cols, device=TORCH_DEVICE, dtype=torch.float32) * 5.0, min=0.0))
    elif preset == "near_zero":
        mat.zero_()
        mat[0, 0] = 1e-8
    else:
        raise ValueError(f"Unsupported preset: {preset}")
    return mat


def _make_strided_matrix(rows: int, cols: int, *, stride: int) -> torch.Tensor:
    if stride < cols:
        raise ValueError(f"stride ({stride}) must be >= cols ({cols})")
    storage = torch.empty(rows * stride, device=TORCH_DEVICE, dtype=torch.float32)
    return torch.as_strided(storage, (rows, cols), (stride, 1))


def _allocate_matrix(rows: int, cols: int, *, stride: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    storage = torch.empty(rows * stride, device=device, dtype=dtype)
    return torch.as_strided(storage, (rows, cols), (stride, 1))


def _ptr(tensor: torch.Tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(tensor.data_ptr())


_CUDA_FUNCS: dict[str, ctypes._CFuncPtr] | None = None


def _load_cuda_functions() -> dict[str, ctypes._CFuncPtr]:
    global _CUDA_FUNCS
    if _CUDA_FUNCS is not None:
        return _CUDA_FUNCS
    lib = load_cuda_library()
    _CUDA_FUNCS = {
        "softmax_reduce": _bind(
            lib.cudaF_softmax_reduce,
            [ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p, MatrixDim, ctypes.c_int],
        ),
        "log_softmax_reduce": _bind(
            lib.cudaF_log_softmax_reduce,
            [ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p, MatrixDim, ctypes.c_int],
        ),
        "diff_softmax": _bind(
            lib.cudaF_diff_softmax,
            [dim3, dim3, ctypes.c_void_p, MatrixDim, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int],
        ),
        "diff_log_softmax": _bind(
            lib.cudaF_diff_log_softmax,
            [dim3, dim3, MatrixDim, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p],
        ),
        "normalize_per_row": _bind(
            lib.cudaF_normalize_per_row,
            [ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, MatrixDim, ctypes.c_float, ctypes.c_bool],
        ),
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
    "reconstruct_strided_matrix",
    "run_operator",
]
