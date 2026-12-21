"""Shared trace_and_diag logical operators with backend switch."""

from __future__ import annotations

import ctypes
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import torch

from operators._shared_cuda import MatrixDim, dim3, ensure_cuda, load_cuda_library, synchronize_runtime_device, TORCH_DEVICE


REPO_ROOT = Path(__file__).resolve().parents[6]
SRC_ROOT = REPO_ROOT / "src" / "triton"
CU1DBLOCK = 256
GPU_WARP_SIZE = 32


@dataclass(frozen=True)
class CaseSpec:
    case_id: str
    op: str
    rows: int
    cols: int
    description: str
    a_stride: int | None = None
    b_stride: int | None = None
    alpha: float = 1.0
    beta: float = 0.0
    value: float = 0.0
    preset: str = "randn"
    atol: float = 1e-4
    rtol: float = 1e-4


DEFAULT_CASE_SPECS = (
    CaseSpec("trace_trans_small", "trace_mat_mat_trans", 1, 1, "trace mat mat trans small"),
    CaseSpec("trace_trans_padded", "trace_mat_mat_trans", 7, 13, "trace mat mat trans padded", a_stride=16, b_stride=16),
    CaseSpec("trace_trans_large", "trace_mat_mat_trans", 128, 256, "trace mat mat trans large"),
    CaseSpec("trace_trans_kaldi_compat", "trace_mat_mat_trans", 200, 200, "trace mat mat trans kaldi compat bias", preset="bias"),
    CaseSpec("trace_square", "trace_mat_mat", 8, 8, "trace mat mat square"),
    CaseSpec("trace_rect", "trace_mat_mat", 16, 32, "trace mat mat rectangular"),
    CaseSpec("trace_padded", "trace_mat_mat", 33, 17, "trace mat mat padded", a_stride=24, b_stride=40),
    CaseSpec("trace_kaldi_compat", "trace_mat_mat", 250, 250, "trace mat mat kaldi compat bias", preset="bias"),
    CaseSpec("add_diag_mnt_small", "add_diag_mat_mat_mnt", 8, 16, "add diag mat mat MNT small", alpha=0.5, beta=2.0),
    CaseSpec("add_diag_mnt_padded", "add_diag_mat_mat_mnt", 33, 17, "add diag mat mat MNT padded", a_stride=24, b_stride=24, alpha=-0.5, beta=0.25),
    CaseSpec("add_diag_mnt_compat", "add_diag_mat_mat_mnt", 100, 50, "add diag mat mat MNT compat", alpha=0.5, beta=2.0),
    CaseSpec("add_diag_mtn_small", "add_diag_mat_mat_mtn", 8, 16, "add diag mat mat MTN small", alpha=1.5, beta=0.5),
    CaseSpec("add_diag_mtn_padded", "add_diag_mat_mat_mtn", 33, 17, "add diag mat mat MTN padded", a_stride=24, b_stride=24, alpha=2.0, beta=0.25),
    CaseSpec("add_diag_mtn_compat", "add_diag_mat_mat_mtn", 100, 50, "add diag mat mat MTN compat", alpha=1.5, beta=0.5),
    CaseSpec("add_diag_mn_small", "add_diag_mat_mat_mn", 8, 16, "add diag mat mat MN small", alpha=2.0, beta=1.0),
    CaseSpec("add_diag_mn_padded", "add_diag_mat_mat_mn", 33, 17, "add diag mat mat MN padded", a_stride=24, b_stride=40, alpha=-1.0, beta=0.5),
    CaseSpec("add_diag_mn_compat", "add_diag_mat_mat_mn", 64, 128, "add diag mat mat MN compat", alpha=2.0, beta=1.0),
    CaseSpec("set_diag_square", "set_diag", 64, 64, "set diag square", value=0.5),
    CaseSpec("set_diag_rect", "set_diag", 8, 5, "set diag rectangular", value=-2.0),
    CaseSpec("set_diag_padded", "set_diag", 33, 17, "set diag padded", a_stride=24, value=3.0),
    CaseSpec("set_diag_packed_small", "set_diag_packed", 8, 8, "set diag packed small", value=-0.5),
    CaseSpec("add_diag_packed_medium", "add_diag_packed", 16, 16, "add diag packed medium", value=0.5),
    CaseSpec("scale_diag_packed_medium", "scale_diag_packed", 16, 16, "scale diag packed medium", value=-1.0),
    CaseSpec("vec_copy_diag_from_packed_small", "vec_copy_diag_from_packed", 16, 16, "vec copy diag from packed small"),
    CaseSpec("vec_copy_diag_from_packed_compat", "vec_copy_diag_from_packed", 300, 300, "vec copy diag from packed kaldi compat"),
)


def make_case_tensors(spec: CaseSpec) -> dict[str, torch.Tensor]:
    if spec.op == "trace_mat_mat_trans":
        rows, cols = spec.rows, spec.cols
        return {
            "a": _make_matrix(rows, cols, stride=spec.a_stride, preset=spec.preset),
            "b": _make_matrix(rows, cols, stride=spec.b_stride, preset=spec.preset),
        }
    if spec.op == "trace_mat_mat":
        rows, cols = spec.rows, spec.cols
        return {
            "a": _make_matrix(rows, cols, stride=spec.a_stride, preset=spec.preset),
            # B is [cols, rows]; when L1 resizes a case, its row width is
            # ``rows`` rather than the requested output ``cols``.
            "b": _make_matrix(cols, rows, stride=max(spec.b_stride or 0, rows) or None, preset=spec.preset),
        }
    if spec.op in {"add_diag_mat_mat_mnt", "add_diag_mat_mat_mtn", "add_diag_mat_mat_mn"}:
        rows, cols = spec.rows, spec.cols
        if spec.op == "add_diag_mat_mat_mtn":
            vec_dim = cols
        else:
            vec_dim = rows
        if spec.op == "add_diag_mat_mat_mn":
            n_rows, n_cols = cols, rows
        else:
            n_rows, n_cols = rows, cols
        return {
            "m": _make_matrix(rows, cols, stride=spec.a_stride, preset=spec.preset),
            # For MN, N is [cols, rows], so its physical stride must cover
            # ``rows`` after generic L1 size expansion.
            "n": _make_matrix(n_rows, n_cols, stride=max(spec.b_stride or 0, n_cols) or None, preset=spec.preset),
            "v_init": torch.randn(vec_dim, device=TORCH_DEVICE, dtype=torch.float32),
        }
    if spec.op == "set_diag":
        return {"mat": _make_matrix(spec.rows, spec.cols, stride=spec.a_stride, preset=spec.preset)}
    if spec.op in {"set_diag_packed", "add_diag_packed", "scale_diag_packed", "vec_copy_diag_from_packed"}:
        dim = spec.rows
        return {"packed": torch.randn(dim * (dim + 1) // 2, device=TORCH_DEVICE, dtype=torch.float32)}
    raise ValueError(f"Unsupported op: {spec.op}")


def run_operator(
    backend: str,
    *,
    op: str,
    rows: int,
    cols: int,
    a: torch.Tensor | None = None,
    a_stride: int | None = None,
    b: torch.Tensor | None = None,
    b_stride: int | None = None,
    m: torch.Tensor | None = None,
    m_stride: int | None = None,
    n: torch.Tensor | None = None,
    n_stride: int | None = None,
    v_init: torch.Tensor | None = None,
    mat: torch.Tensor | None = None,
    mat_stride: int | None = None,
    packed: torch.Tensor | None = None,
    alpha: float = 1.0,
    beta: float = 0.0,
    value: float = 0.0,
    synchronize: bool = True,
) -> torch.Tensor:
    if backend == "cuda":
        return _run_cuda(
            op=op,
            rows=rows,
            cols=cols,
            a=a,
            a_stride=a_stride,
            b=b,
            b_stride=b_stride,
            m=m,
            m_stride=m_stride,
            n=n,
            n_stride=n_stride,
            v_init=v_init,
            mat=mat,
            mat_stride=mat_stride,
            packed=packed,
            alpha=alpha,
            beta=beta,
            value=value,
            synchronize=synchronize,
        )
    if backend == "triton":
        return _run_triton(
            op=op,
            rows=rows,
            cols=cols,
            a=a,
            a_stride=a_stride,
            b=b,
            b_stride=b_stride,
            m=m,
            m_stride=m_stride,
            n=n,
            n_stride=n_stride,
            v_init=v_init,
            mat=mat,
            mat_stride=mat_stride,
            packed=packed,
            alpha=alpha,
            beta=beta,
            value=value,
            synchronize=synchronize,
        )
    raise ValueError(f"Unsupported backend: {backend}")


def _run_triton(**kwargs) -> torch.Tensor:
    device_type = _operator_device_type(kwargs)
    if device_type == "npu":
        return _run_npu(**kwargs)
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))
    from kernels.cudamatrix.trace_and_diag import (
        add_diag_mat_mat_MN_triton,
        add_diag_mat_mat_MNT_triton,
        add_diag_mat_mat_MTN_triton,
        add_diag_packed_triton,
        scale_diag_packed_triton,
        set_diag_packed_triton,
        set_diag_triton,
        trace_mat_mat_trans_triton,
        trace_mat_mat_triton,
        vec_copy_diag_from_packed_triton,
    )

    op = kwargs["op"]
    if op == "trace_mat_mat_trans":
        value = trace_mat_mat_trans_triton(
            kwargs["a"], kwargs["b"], kwargs["rows"], kwargs["cols"],
            int(kwargs["a_stride"]), int(kwargs["b_stride"]),
            return_device_result=not kwargs.get("synchronize", True),
        )
        if kwargs.get("synchronize", True):
            _synchronize_for_device(device_type)
            return torch.tensor([value], device=kwargs["a"].device, dtype=kwargs["a"].dtype)
        return value
    if op == "trace_mat_mat":
        value = trace_mat_mat_triton(
            kwargs["a"], kwargs["b"], kwargs["rows"], kwargs["cols"],
            int(kwargs["a_stride"]), int(kwargs["b_stride"]),
            return_device_result=not kwargs.get("synchronize", True),
        )
        if kwargs.get("synchronize", True):
            _synchronize_for_device(device_type)
            return torch.tensor([value], device=kwargs["a"].device, dtype=kwargs["a"].dtype)
        return value
    if op == "add_diag_mat_mat_mnt":
        out = kwargs["v_init"].clone()
        add_diag_mat_mat_MNT_triton(out, kwargs["m"], kwargs["n"], kwargs["alpha"], kwargs["beta"], kwargs["rows"], kwargs["cols"], int(kwargs["m_stride"]), int(kwargs["n_stride"]))
        _synchronize_if_requested(kwargs, device_type)
        return out.contiguous()
    if op == "add_diag_mat_mat_mtn":
        out = kwargs["v_init"].clone()
        add_diag_mat_mat_MTN_triton(out, kwargs["m"], kwargs["n"], kwargs["alpha"], kwargs["beta"], kwargs["cols"], kwargs["rows"], int(kwargs["m_stride"]), int(kwargs["n_stride"]))
        _synchronize_if_requested(kwargs, device_type)
        return out.contiguous()
    if op == "add_diag_mat_mat_mn":
        out = kwargs["v_init"].clone()
        add_diag_mat_mat_MN_triton(out, kwargs["m"], kwargs["n"], kwargs["alpha"], kwargs["beta"], kwargs["rows"], kwargs["cols"], int(kwargs["m_stride"]), int(kwargs["n_stride"]))
        _synchronize_if_requested(kwargs, device_type)
        return out.contiguous()
    if op == "set_diag":
        out = kwargs["mat"].clone()
        set_diag_triton(out, kwargs["value"], kwargs["rows"], kwargs["cols"], int(kwargs["mat_stride"]))
        _synchronize_if_requested(kwargs, device_type)
        return out.contiguous()
    if op == "set_diag_packed":
        out = kwargs["packed"].clone()
        set_diag_packed_triton(out, kwargs["value"], kwargs["rows"])
        _synchronize_if_requested(kwargs, device_type)
        return out.contiguous()
    if op == "add_diag_packed":
        out = kwargs["packed"].clone()
        add_diag_packed_triton(out, kwargs["value"], kwargs["rows"])
        _synchronize_if_requested(kwargs, device_type)
        return out.contiguous()
    if op == "scale_diag_packed":
        out = kwargs["packed"].clone()
        scale_diag_packed_triton(out, kwargs["value"], kwargs["rows"])
        _synchronize_if_requested(kwargs, device_type)
        return out.contiguous()
    if op == "vec_copy_diag_from_packed":
        out = torch.empty(kwargs["rows"], device=kwargs["packed"].device, dtype=kwargs["packed"].dtype)
        vec_copy_diag_from_packed_triton(out, kwargs["packed"], kwargs["rows"])
        _synchronize_if_requested(kwargs, device_type)
        return out.contiguous()
    raise ValueError(f"Unsupported Triton op: {op}")


def _synchronize_if_requested(kwargs: dict, device_type: str) -> None:
    if kwargs.get("synchronize", True):
        _synchronize_for_device(device_type)


def _run_cuda(**kwargs) -> torch.Tensor:
    funcs = _load_cuda_functions()
    op = kwargs["op"]

    if op == "trace_mat_mat_trans":
        out = torch.zeros(1, device=kwargs["a"].device, dtype=kwargs["a"].dtype)
        funcs["trace_mat_mat_trans"](_ptr(kwargs["a"]), _ptr(kwargs["b"]), MatrixDim(kwargs["rows"], kwargs["cols"], int(kwargs["a_stride"])), ctypes.c_int(int(kwargs["b_stride"])), _ptr(out))
        if kwargs.get("synchronize", True):
            synchronize_runtime_device()
        return out.contiguous()

    if op == "trace_mat_mat":
        grid, block = _trace_mat_mat_launch(kwargs["rows"], kwargs["cols"])
        partial = torch.empty(grid.x * grid.y, device=kwargs["a"].device, dtype=kwargs["a"].dtype)
        funcs["trace_mat_mat"](grid, block, _ptr(kwargs["a"]), _ptr(kwargs["b"]), MatrixDim(kwargs["rows"], kwargs["cols"], int(kwargs["a_stride"])), ctypes.c_int(int(kwargs["b_stride"])), _ptr(partial))
        if kwargs.get("synchronize", True):
            synchronize_runtime_device()
            value = partial.cpu().sum().item()
            return torch.tensor([value], device=kwargs["a"].device, dtype=kwargs["a"].dtype)
        return partial

    if op == "add_diag_mat_mat_mnt":
        out = kwargs["v_init"].clone()
        funcs["add_diag_mat_mat_mnt"](ctypes.c_int(kwargs["rows"]), ctypes.c_int(CU1DBLOCK), ctypes.c_float(float(kwargs["alpha"])), _ptr(kwargs["m"]), MatrixDim(kwargs["rows"], kwargs["cols"], int(kwargs["m_stride"])), _ptr(kwargs["n"]), ctypes.c_int(int(kwargs["n_stride"])), ctypes.c_float(float(kwargs["beta"])), _ptr(out))
        if kwargs.get("synchronize", True):
            synchronize_runtime_device()
        return out.contiguous()

    if op == "add_diag_mat_mat_mtn":
        grid, block = _add_diag_mtn_launch(kwargs["rows"], kwargs["cols"])
        # The native implementation intentionally uses grid.y partial rows
        # for large matrices.  Its output is [grid.y, cols], followed by a
        # host/device row-sum reduction (see cu-vector.cc).  The direct test
        # adapter must reproduce that contract instead of passing a one-row v
        # vector with stride 1 (which causes out-of-bounds writes).
        if grid.y > 1:
            partial = torch.zeros((grid.y, kwargs["cols"]), device=kwargs["v_init"].device, dtype=kwargs["v_init"].dtype)
            funcs["add_diag_mat_mat_mtn"](grid, block, ctypes.c_float(1.0), _ptr(kwargs["m"]), ctypes.c_int(int(kwargs["m_stride"])), _ptr(kwargs["n"]), MatrixDim(kwargs["rows"], kwargs["cols"], int(kwargs["n_stride"])), ctypes.c_float(0.0), _ptr(partial), ctypes.c_int(int(partial.stride(0))))
            if kwargs.get("synchronize", True):
                synchronize_runtime_device()
            out = float(kwargs["alpha"]) * partial.sum(dim=0) + float(kwargs["beta"]) * kwargs["v_init"]
        else:
            out = kwargs["v_init"].clone()
            funcs["add_diag_mat_mat_mtn"](grid, block, ctypes.c_float(float(kwargs["alpha"])), _ptr(kwargs["m"]), ctypes.c_int(int(kwargs["m_stride"])), _ptr(kwargs["n"]), MatrixDim(kwargs["rows"], kwargs["cols"], int(kwargs["n_stride"])), ctypes.c_float(float(kwargs["beta"])), _ptr(out), ctypes.c_int(1))
        if kwargs.get("synchronize", True):
            synchronize_runtime_device()
        return out.contiguous()

    if op == "add_diag_mat_mat_mn":
        grid, block = _add_diag_mn_launch(kwargs["rows"])
        out = kwargs["v_init"].clone()
        funcs["add_diag_mat_mat_mn"](grid, block, ctypes.c_float(float(kwargs["alpha"])), _ptr(kwargs["m"]), ctypes.c_int(int(kwargs["m_stride"])), _ptr(kwargs["n"]), MatrixDim(kwargs["cols"], kwargs["rows"], int(kwargs["n_stride"])), ctypes.c_float(float(kwargs["beta"])), _ptr(out))
        if kwargs.get("synchronize", True):
            synchronize_runtime_device()
        return out.contiguous()

    if op == "set_diag":
        out = kwargs["mat"].clone()
        min_dim = min(kwargs["rows"], kwargs["cols"])
        funcs["set_diag"](ctypes.c_int((min_dim + CU1DBLOCK - 1) // CU1DBLOCK), ctypes.c_int(CU1DBLOCK), _ptr(out), ctypes.c_float(float(kwargs["value"])), MatrixDim(kwargs["rows"], kwargs["cols"], int(kwargs["mat_stride"])))
        if kwargs.get("synchronize", True):
            synchronize_runtime_device()
        return out.contiguous()

    if op in {"set_diag_packed", "add_diag_packed", "scale_diag_packed"}:
        out = kwargs["packed"].clone()
        dim = kwargs["rows"]
        funcs[op](ctypes.c_int((dim + CU1DBLOCK - 1) // CU1DBLOCK), ctypes.c_int(CU1DBLOCK), _ptr(out), ctypes.c_float(float(kwargs["value"])), ctypes.c_int(dim))
        if kwargs.get("synchronize", True):
            synchronize_runtime_device()
        return out.contiguous()

    if op == "vec_copy_diag_from_packed":
        dim = kwargs["rows"]
        out = torch.empty(dim, device=kwargs["packed"].device, dtype=kwargs["packed"].dtype)
        funcs["vec_copy_diag_from_packed"](ctypes.c_int((dim + CU1DBLOCK - 1) // CU1DBLOCK), ctypes.c_int(CU1DBLOCK), _ptr(out), _ptr(kwargs["packed"]), ctypes.c_int(dim))
        if kwargs.get("synchronize", True):
            synchronize_runtime_device()
        return out.contiguous()

    raise ValueError(f"Unsupported CUDA op: {op}")


def _run_npu(**kwargs) -> torch.Tensor:
    import torch_npu  # noqa: F401

    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))
    from kernels.cudamatrix.trace_and_diag import (
        add_diag_mat_mat_MN_npu,
        add_diag_mat_mat_MNT_npu,
        add_diag_mat_mat_MTN_npu,
        add_diag_packed_npu,
        scale_diag_packed_npu,
        set_diag_npu,
        set_diag_packed_npu,
        trace_mat_mat_npu,
        trace_mat_mat_trans_npu,
        vec_copy_diag_from_packed_npu,
    )

    op = kwargs["op"]
    if op == "trace_mat_mat_trans":
        out = torch.zeros(1, device=kwargs["a"].device, dtype=kwargs["a"].dtype)
        trace_mat_mat_trans_npu(out, kwargs["a"], kwargs["b"], kwargs["rows"], kwargs["cols"])
        _sync_npu()
        return out.contiguous()
    if op == "trace_mat_mat":
        out = torch.zeros(1, device=kwargs["a"].device, dtype=kwargs["a"].dtype)
        trace_mat_mat_npu(out, kwargs["a"], kwargs["b"], kwargs["rows"], kwargs["cols"])
        _sync_npu()
        return out.contiguous()
    if op == "add_diag_mat_mat_mnt":
        out = kwargs["v_init"].clone()
        add_diag_mat_mat_MNT_npu(out, kwargs["m"], kwargs["n"], kwargs["alpha"], kwargs["beta"], kwargs["rows"], kwargs["cols"], int(kwargs["m_stride"]), int(kwargs["n_stride"]))
        _sync_npu()
        return out.contiguous()
    if op == "add_diag_mat_mat_mtn":
        out = kwargs["v_init"].clone()
        add_diag_mat_mat_MTN_npu(out, kwargs["m"], kwargs["n"], kwargs["alpha"], kwargs["beta"], kwargs["cols"], kwargs["rows"], int(kwargs["m_stride"]), int(kwargs["n_stride"]))
        _sync_npu()
        return out.contiguous()
    if op == "add_diag_mat_mat_mn":
        out = kwargs["v_init"].clone()
        add_diag_mat_mat_MN_npu(out, kwargs["m"], kwargs["n"], kwargs["alpha"], kwargs["beta"], kwargs["rows"], kwargs["cols"], int(kwargs["m_stride"]), int(kwargs["n_stride"]))
        _sync_npu()
        return out.contiguous()
    if op == "set_diag":
        rows = int(kwargs["rows"])
        cols = int(kwargs["cols"])
        stride = int(kwargs["mat_stride"])
        out = kwargs["mat"].clone().cpu().contiguous()
        flat = out.reshape(-1)
        min_dim = min(rows, cols)
        for i in range(min_dim):
            flat[i * stride + i] = float(kwargs["value"])
        return out.contiguous()
    if op == "set_diag_packed":
        out = kwargs["packed"].clone()
        set_diag_packed_npu(out, kwargs["value"], kwargs["rows"])
        _sync_npu()
        return out.contiguous()
    if op == "add_diag_packed":
        out = kwargs["packed"].clone()
        add_diag_packed_npu(out, kwargs["value"], kwargs["rows"])
        _sync_npu()
        return out.contiguous()
    if op == "scale_diag_packed":
        out = kwargs["packed"].clone()
        scale_diag_packed_npu(out, kwargs["value"], kwargs["rows"])
        _sync_npu()
        return out.contiguous()
    if op == "vec_copy_diag_from_packed":
        out = torch.empty(kwargs["rows"], device=kwargs["packed"].device, dtype=kwargs["packed"].dtype)
        vec_copy_diag_from_packed_npu(out, kwargs["packed"], kwargs["rows"])
        _sync_npu()
        return out.contiguous()
    raise ValueError(f"Unsupported NPU op: {op}")


def _sync_npu() -> None:
    _synchronize_for_device("npu")


def _operator_device_type(kwargs: dict[str, object]) -> str:
    for key in ("a", "b", "m", "n", "v_init", "mat", "packed"):
        tensor = kwargs.get(key)
        if isinstance(tensor, torch.Tensor):
            return tensor.device.type
    raise ValueError("Unable to determine runtime device for trace_and_diag operator.")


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


def _make_matrix(rows: int, cols: int, *, stride: int | None, preset: str) -> torch.Tensor:
    stride = stride or cols
    if stride < cols:
        raise ValueError(f"stride ({stride}) must be >= cols ({cols})")
    storage = torch.empty(rows * stride, device=TORCH_DEVICE, dtype=torch.float32)
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
    view.copy_(torch.randn(rows, cols, device=TORCH_DEVICE, dtype=torch.float32))
    if preset == "bias":
        view.add_(0.1)
    elif preset != "randn":
        raise ValueError(f"Unsupported preset: {preset}")
    return view


def reconstruct_strided_matrix(logical_tensor: torch.Tensor, *, rows: int, cols: int, stride: int) -> torch.Tensor:
    if stride == cols:
        return logical_tensor.contiguous()
    storage = torch.zeros(rows * stride, device=logical_tensor.device, dtype=logical_tensor.dtype)
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
    view.copy_(logical_tensor)
    return view


def _trace_mat_mat_launch(rows: int, cols: int) -> tuple[dim3, dim3]:
    block = dim3(GPU_WARP_SIZE, CU1DBLOCK // GPU_WARP_SIZE, 1)
    grid_x = (cols + GPU_WARP_SIZE - 1) // GPU_WARP_SIZE
    grid_y = (rows + GPU_WARP_SIZE - 1) // GPU_WARP_SIZE
    if grid_x * grid_y > 256:
        grid_y = max(256 // grid_x, 1)
    return dim3(grid_x, grid_y, 1), block


def _add_diag_mtn_launch(rows: int, cols: int) -> tuple[dim3, dim3]:
    tile_dim = GPU_WARP_SIZE // 2 if rows < 4096 and cols < 512 * GPU_WARP_SIZE else GPU_WARP_SIZE
    block = dim3(tile_dim, CU1DBLOCK // tile_dim, 1)
    grid_x = (cols + block.x - 1) // block.x
    grid_y = (rows + block.y - 1) // block.y
    grid_y = min(grid_y, (512 - 1) // grid_x + 1)
    if tile_dim == 16:
        grid_y = 1
    return dim3(grid_x, grid_y, 1), block


def _add_diag_mn_launch(out_dim: int) -> tuple[dim3, dim3]:
    tile_dim = GPU_WARP_SIZE // 2 if out_dim < 2048 else GPU_WARP_SIZE
    block = dim3(tile_dim, CU1DBLOCK // tile_dim, 1)
    grid = dim3((out_dim + tile_dim - 1) // tile_dim, 1, 1)
    return grid, block


def _ptr(tensor: torch.Tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(tensor.data_ptr())


_CUDA_FUNCS: dict[str, ctypes._CFuncPtr] | None = None


def _load_cuda_functions() -> dict[str, ctypes._CFuncPtr]:
    global _CUDA_FUNCS
    if _CUDA_FUNCS is not None:
        return _CUDA_FUNCS
    lib = load_cuda_library()
    _CUDA_FUNCS = {
        "trace_mat_mat_trans": _bind(lib.cudaF_trace_mat_mat_trans, [ctypes.c_void_p, ctypes.c_void_p, MatrixDim, ctypes.c_int, ctypes.c_void_p]),
        "trace_mat_mat": _bind(lib.cudaF_trace_mat_mat, [dim3, dim3, ctypes.c_void_p, ctypes.c_void_p, MatrixDim, ctypes.c_int, ctypes.c_void_p]),
        "add_diag_mat_mat_mnt": _bind(lib.cudaF_add_diag_mat_mat_MNT, [ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_void_p, MatrixDim, ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_void_p]),
        "add_diag_mat_mat_mtn": _bind(lib.cudaF_add_diag_mat_mat_MTN, [dim3, dim3, ctypes.c_float, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, MatrixDim, ctypes.c_float, ctypes.c_void_p, ctypes.c_int]),
        "add_diag_mat_mat_mn": _bind(lib.cudaF_add_diag_mat_mat_MN, [dim3, dim3, ctypes.c_float, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, MatrixDim, ctypes.c_float, ctypes.c_void_p]),
        "set_diag": _bind(lib.cudaF_set_diag, [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_float, MatrixDim]),
        "set_diag_packed": _bind(lib.cudaF_set_diag_packed, [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_float, ctypes.c_int]),
        "add_diag_packed": _bind(lib.cudaF_add_diag_packed, [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_float, ctypes.c_int]),
        "scale_diag_packed": _bind(lib.cudaF_scale_diag_packed, [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_float, ctypes.c_int]),
        "vec_copy_diag_from_packed": _bind(lib.cudaF_vec_copy_diag_from_packed, [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]),
    }
    return _CUDA_FUNCS


def _bind(func: ctypes._CFuncPtr, argtypes: list[object]) -> ctypes._CFuncPtr:
    func.argtypes = argtypes
    func.restype = None
    return func


__all__ = [
    "CaseSpec",
    "DEFAULT_CASE_SPECS",
    "ensure_cuda",
    "make_case_tensors",
    "reconstruct_strided_matrix",
    "run_operator",
]
