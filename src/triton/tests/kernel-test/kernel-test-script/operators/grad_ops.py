"""Shared grad_ops logical operators with backend switch."""

from __future__ import annotations

import ctypes
import math
import struct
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
    CaseSpec(
        "diff_group_pnorm_p2_small",
        "diff_group_pnorm",
        "group p-norm power 2",
        {"rows": 4, "cols": 12, "group_size": 4, "power": 2.0, "iv_stride": 16, "ov_stride": 4, "od_stride": 4},
    ),
    CaseSpec(
        "diff_group_pnorm_p1",
        "diff_group_pnorm",
        "group p-norm power 1",
        {"rows": 4, "cols": 12, "group_size": 4, "power": 1.0, "iv_stride": 16, "ov_stride": 4, "od_stride": 4},
    ),
    CaseSpec(
        "diff_group_pnorm_inf",
        "diff_group_pnorm",
        "group p-norm infinite",
        {"rows": 4, "cols": 12, "group_size": 4, "power": float("inf"), "iv_stride": 16, "ov_stride": 4, "od_stride": 4},
    ),
    CaseSpec(
        "diff_group_pnorm_compat",
        "diff_group_pnorm",
        "group p-norm compat large",
        {"rows": 32, "cols": 64, "group_size": 8, "power": 3.0, "iv_stride": 80, "ov_stride": 16, "od_stride": 16},
        atol=2e-4,
        rtol=2e-4,
    ),
    CaseSpec(
        "diff_normalize_per_row_basic",
        "diff_normalize_per_row",
        "normalize per row basic",
        {"rows": 4, "cols": 8, "target_rms": 1.0, "add_log_stddev": False, "in_place": False, "id_stride": 8, "iv_stride": 8, "od_stride": 8},
    ),
    CaseSpec(
        "diff_normalize_per_row_add_log",
        "diff_normalize_per_row",
        "normalize per row with log stddev",
        {"rows": 8, "cols": 16, "target_rms": 0.5, "add_log_stddev": True, "in_place": False, "id_stride": 16, "iv_stride": 16, "od_stride": 20},
        atol=2e-4,
        rtol=2e-4,
    ),
    CaseSpec(
        "diff_normalize_per_row_in_place",
        "diff_normalize_per_row",
        "normalize per row in-place",
        {"rows": 4, "cols": 8, "target_rms": 1.0, "add_log_stddev": False, "in_place": True, "id_stride": 8, "iv_stride": 8, "od_stride": 8},
    ),
    CaseSpec(
        "diff_normalize_per_row_compat",
        "diff_normalize_per_row",
        "normalize per row compat large",
        {"rows": 33, "cols": 33, "target_rms": 1.5, "add_log_stddev": False, "in_place": False, "id_stride": 40, "iv_stride": 40, "od_stride": 40},
        atol=2e-4,
        rtol=2e-4,
    ),
)


def make_case_tensors(spec: CaseSpec) -> dict[str, torch.Tensor]:
    p = spec.params
    if spec.op == "diff_group_pnorm":
        rows = int(p["rows"])
        cols = int(p["cols"])
        group_size = int(p["group_size"])
        power = float(p["power"])
        iv = _make_matrix(rows, cols, int(p.get("iv_stride", cols)))
        ov = _make_matrix(rows, cols // group_size, int(p.get("ov_stride", cols // group_size)))
        od = _make_matrix(rows, cols // group_size, int(p.get("od_stride", cols // group_size)))
        return {"iv": iv, "ov": _group_norms(iv, group_size, power, ov), "od": od, "id_out": torch.zeros_like(iv)}

    if spec.op == "diff_normalize_per_row":
        rows = int(p["rows"])
        cols = int(p["cols"])
        id_init = _make_matrix(rows, cols, int(p.get("id_stride", cols)))
        iv = _make_matrix(rows, cols, int(p.get("iv_stride", cols)))
        od_cols = cols + (1 if bool(p.get("add_log_stddev", False)) else 0)
        od = _make_matrix(rows, od_cols, int(p.get("od_stride", od_cols)))
        if bool(p.get("in_place", False)):
            od.copy_(id_init)
        return {"id_init": id_init, "iv": iv, "od": od}

    raise ValueError(f"Unsupported op: {spec.op}")


def run_operator(
    backend: str,
    *,
    op: str,
    iv: torch.Tensor,
    od: torch.Tensor,
    id_out: torch.Tensor | None = None,
    id_init: torch.Tensor | None = None,
    ov: torch.Tensor | None = None,
    rows: int,
    cols: int,
    group_size: int | None = None,
    power: float = 1.0,
    target_rms: float = 1.0,
    add_log_stddev: bool = False,
    in_place: bool = False,
    iv_stride: int | None = None,
    od_stride: int | None = None,
    id_stride: int | None = None,
    ov_stride: int | None = None,
) -> torch.Tensor:
    if backend == "cuda":
        return _run_cuda(
            op=op,
            iv=iv,
            od=od,
            id_out=id_out,
            id_init=id_init,
            ov=ov,
            rows=rows,
            cols=cols,
            group_size=group_size,
            power=power,
            target_rms=target_rms,
            add_log_stddev=add_log_stddev,
            in_place=in_place,
            iv_stride=iv_stride,
            od_stride=od_stride,
            id_stride=id_stride,
            ov_stride=ov_stride,
        )
    if backend == "triton":
        return _run_triton(
            op=op,
            iv=iv,
            od=od,
            id_out=id_out,
            id_init=id_init,
            ov=ov,
            rows=rows,
            cols=cols,
            group_size=group_size,
            power=power,
            target_rms=target_rms,
            add_log_stddev=add_log_stddev,
            in_place=in_place,
            iv_stride=iv_stride,
            od_stride=od_stride,
            id_stride=id_stride,
            ov_stride=ov_stride,
        )
    raise ValueError(f"Unsupported backend: {backend}")


def _run_triton(**kwargs) -> torch.Tensor:
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))

    from kernels.cudamatrix.grad_ops import (
        diff_group_pnorm_kernel_f32,
        diff_group_pnorm_triton,
        diff_normalize_per_row_kernel_f32,
        diff_normalize_per_row_triton,
    )

    op = kwargs["op"]
    if op == "diff_group_pnorm":
        # Keep the replay path argument contract aligned with the CUDA launcher:
        # use explicit stride args from the case metadata instead of tensor strides.
        id_seed = kwargs["id_out"]
        if id_seed is None:
            id_seed = torch.zeros_like(kwargs["iv"])
        out = id_seed.clone()
        rows = int(kwargs["rows"])
        cols = int(kwargs["cols"])
        block_m = 16
        block_n = 16
        grid = ((cols + block_n - 1) // block_n, (rows + block_m - 1) // block_m)
        diff_group_pnorm_kernel_f32[grid](
            out,
            kwargs["iv"],
            kwargs["ov"],
            kwargs["od"],
            rows,
            cols,
            int(kwargs["id_stride"]),
            int(kwargs["iv_stride"]),
            int(kwargs["ov_stride"]),
            int(kwargs["od_stride"]),
            int(kwargs["group_size"]),
            float(kwargs["power"]),
            BLOCK_M=block_m,
            BLOCK_N=block_n,
        )
        _synchronize_for(out)
        return out.contiguous()

    if op == "diff_normalize_per_row":
        out = kwargs["id_init"].clone()
        rows = int(kwargs["rows"])
        cols = int(kwargs["cols"])
        block_n = 32
        while block_n < cols:
            block_n <<= 1
        diff_normalize_per_row_kernel_f32[(rows,)](
            out,
            kwargs["iv"],
            kwargs["od"],
            rows,
            cols,
            int(kwargs["id_stride"]),
            int(kwargs["iv_stride"]),
            int(kwargs["od_stride"]),
            float(kwargs["target_rms"]),
            int(bool(kwargs["add_log_stddev"])),
            int(bool(kwargs["in_place"])),
            BLOCK_N=block_n,
        )
        _synchronize_for(out)
        return out.contiguous()

    raise ValueError(f"Unsupported Triton op: {op}")


def _run_cuda(**kwargs) -> torch.Tensor:
    funcs = _load_cuda_functions()
    op = kwargs["op"]
    if op == "diff_group_pnorm":
        id_seed = kwargs["id_out"]
        if id_seed is None:
            id_seed = torch.zeros_like(kwargs["iv"])
        out = id_seed.clone()
        funcs["diff_group_pnorm"](
            dim3((int(kwargs["cols"]) + 31) // 32, (int(kwargs["rows"]) + 31) // 32, 1),
            dim3(32, 32, 1),
            _ptr(out),
            _ptr(kwargs["iv"]),
            _ptr(kwargs["ov"]),
            _ptr(kwargs["od"]),
            MatrixDim(int(kwargs["rows"]), int(kwargs["cols"]), int(kwargs["id_stride"])),
            ctypes.c_int(int(kwargs["iv_stride"])),
            ctypes.c_int(int(kwargs["ov_stride"])),
            ctypes.c_int(int(kwargs["od_stride"])),
            ctypes.c_int(int(kwargs["group_size"])),
            ctypes.c_float(float(kwargs["power"])),
        )
        synchronize_runtime_device()
        return out.contiguous()

    if op == "diff_normalize_per_row":
        out = kwargs["id_init"].clone()
        funcs["diff_normalize_per_row"](
            ctypes.c_size_t(int(kwargs["rows"])),
            ctypes.c_size_t(256),
            _ptr(out),
            ctypes.c_int(int(kwargs["id_stride"])),
            _ptr(kwargs["iv"]),
            MatrixDim(int(kwargs["rows"]), int(kwargs["cols"]), int(kwargs["iv_stride"])),
            _ptr(out if bool(kwargs["in_place"]) else kwargs["od"]),
            ctypes.c_int(int(kwargs["od_stride"])),
            ctypes.c_float(float(kwargs["target_rms"])),
            ctypes.c_bool(bool(kwargs["add_log_stddev"])),
        )
        synchronize_runtime_device()
        return out.contiguous()

    raise ValueError(f"Unsupported CUDA op: {op}")


def _load_cuda_functions() -> dict[str, ctypes._CFuncPtr]:
    global _CUDA_FUNCS
    if _CUDA_FUNCS is not None:
        return _CUDA_FUNCS
    lib = load_public_library("public.cudamatrix")
    _CUDA_FUNCS = {
        "diff_group_pnorm": _bind(
            lib.cudaF_diff_group_pnorm,
            [
                dim3,
                dim3,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                MatrixDim,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_float,
            ],
        ),
        "diff_normalize_per_row": _bind(
            lib.cudaF_diff_normalize_per_row,
            [
                ctypes.c_size_t,
                ctypes.c_size_t,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_void_p,
                MatrixDim,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_float,
                ctypes.c_bool,
            ],
        ),
    }
    return _CUDA_FUNCS


def _bind(func: ctypes._CFuncPtr, argtypes: list[object]) -> ctypes._CFuncPtr:
    func.argtypes = argtypes
    func.restype = None
    return func


def _ptr(tensor: torch.Tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(tensor.data_ptr())


def _synchronize_for(tensor: torch.Tensor) -> None:
    device = tensor.device.type
    if device == "cuda":
        synchronize_runtime_device()
        return
    if device == "npu":
        torch.npu.synchronize()
        return
    if device == "mlu":
        torch.mlu.synchronize()
        return
    if device == "musa":
        torch.musa.synchronize()
        return
    raise RuntimeError(f"Unsupported device for synchronization: {device}")


def _make_matrix(rows: int, cols: int, stride: int) -> torch.Tensor:
    if stride < cols:
        raise ValueError(f"stride ({stride}) must be >= cols ({cols})")
    storage = torch.empty(rows * stride, device=TORCH_DEVICE, dtype=torch.float32)
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
    view.copy_(torch.randn(rows, cols, device=TORCH_DEVICE, dtype=torch.float32))
    return view


def _group_norms(iv: torch.Tensor, group_size: int, power: float, out: torch.Tensor) -> torch.Tensor:
    rows, cols = iv.shape
    y_cols = cols // group_size
    src = iv.detach().cpu().float().view(rows, y_cols, group_size)
    if math.isinf(power):
        ref = src.abs().max(dim=2).values
    elif power == 0.0:
        ref = (src != 0.0).float().sum(dim=2)
    elif power == 1.0:
        ref = src.abs().sum(dim=2)
    elif power == 2.0:
        ref = torch.norm(src, p=2, dim=2)
    else:
        ref = torch.norm(src, p=power, dim=2)
    out.copy_(ref.to(device=out.device, dtype=out.dtype))
    return out


_CUDA_FUNCS: dict[str, ctypes._CFuncPtr] | None = None
