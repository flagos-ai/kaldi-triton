"""Shared cmvn logical operators with backend switch."""

from __future__ import annotations

import ctypes
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from operators._shared_cuda import ensure_cuda, synchronize_runtime_device, TORCH_DEVICE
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
        "compute_stats_small",
        "compute_cmvn_stats",
        "compute prefix stats small padded",
        {"num_frames": 8, "feat_dim": 13, "ldd": 16, "lds": 32},
    ),
    CaseSpec(
        "compute_stats_long",
        "compute_cmvn_stats",
        "compute prefix stats long sequence",
        {"num_frames": 200, "feat_dim": 40, "ldd": 48, "lds": 96},
    ),
    CaseSpec(
        "apply_cmvn_small_window",
        "apply_cmvn",
        "apply cmvn with short window",
        {"num_frames": 64, "feat_dim": 40, "ldd": 48, "lds": 96, "ldo": 48, "cmvn_window": 10},
        atol=1e-1,
        rtol=1e-3,
    ),
    CaseSpec(
        "apply_cmvn_default_window",
        "apply_cmvn",
        "apply cmvn with kaldi default window",
        {"num_frames": 700, "feat_dim": 40, "ldd": 48, "lds": 96, "ldo": 48, "cmvn_window": 600},
        atol=1e-1,
        rtol=1e-3,
    ),
    CaseSpec(
        "apply_cmvn_batched_direct",
        "apply_cmvn_batched",
        "apply simplified prefix-stat CMVN to contiguous lanes",
        {"num_lanes": 2, "num_frames": 32, "feat_dim": 13, "ldi": 16, "lds": 32, "ldo": 16, "cmvn_window": 10},
        atol=1e-2,
        rtol=1e-3,
    ),
)


def make_case_tensors(spec: CaseSpec) -> dict[str, torch.Tensor]:
    params = spec.params
    op = spec.op
    if op == "compute_cmvn_stats":
        num_frames = int(params["num_frames"])
        feat_dim = int(params["feat_dim"])
        ldd = int(params.get("ldd", feat_dim))
        lds = int(params.get("lds", feat_dim * 2))
        data = _make_matrix(num_frames, feat_dim, stride=ldd)
        stats = _make_matrix(num_frames, feat_dim * 2, stride=lds, fill_zero=True)
        return {"data": data, "stats": stats}
    if op == "apply_cmvn":
        num_frames = int(params["num_frames"])
        feat_dim = int(params["feat_dim"])
        ldd = int(params.get("ldd", feat_dim))
        lds = int(params.get("lds", feat_dim * 2))
        ldo = int(params.get("ldo", feat_dim))
        feat_in = _make_matrix(num_frames, feat_dim, stride=ldd)
        stats = _make_prefix_stats(feat_in, stride=lds)
        feat_out = _make_matrix(num_frames, feat_dim, stride=ldo, fill_zero=True)
        return {
            "feat_in": feat_in,
            "stats": stats,
            "feat_out": feat_out,
            "global_stats": torch.zeros(1, 1, device=TORCH_DEVICE, dtype=torch.float32),
            "speaker_stats": torch.zeros(1, 1, device=TORCH_DEVICE, dtype=torch.float32),
        }
    if op == "apply_cmvn_batched":
        num_lanes = int(params["num_lanes"])
        num_frames = int(params["num_frames"])
        feat_dim = int(params["feat_dim"])
        ldi, lds, ldo = (int(params[name]) for name in ("ldi", "lds", "ldo"))
        data = _make_batched_matrix(num_lanes, num_frames, feat_dim, ldi)
        stats = torch.zeros(num_lanes * num_frames * lds, device=TORCH_DEVICE, dtype=torch.float32)
        stats_view = torch.as_strided(stats, (num_lanes * num_frames, feat_dim * 2), (lds, 1))
        lanes_view = torch.as_strided(data, (num_lanes, num_frames, feat_dim), (num_frames * ldi, ldi, 1))
        stats_view[:, 0 : feat_dim * 2 : 2].copy_(lanes_view.cumsum(dim=1).reshape(-1, feat_dim))
        squares = (lanes_view * lanes_view).cumsum(dim=1).reshape(-1, feat_dim)
        stats_view[:, 1 : feat_dim * 2 : 2].copy_(squares)
        return {"in_data": data, "stats": stats, "out_data": torch.zeros(num_lanes * num_frames * ldo, device=TORCH_DEVICE, dtype=torch.float32)}
    raise ValueError(f"Unsupported op: {op}")


def run_operator(backend: str, **kwargs) -> torch.Tensor:
    if backend == "cuda":
        return _run_cuda(**kwargs)
    if backend == "triton":
        return _run_triton(**kwargs)
    raise ValueError(f"Unsupported backend: {backend}")


def make_l1_workspace(backend: str, **kwargs) -> dict[str, torch.Tensor]:
    """Preallocate direct-L1 outputs outside the CUDA-event interval."""
    del backend
    op = kwargs["op"]
    if op == "compute_cmvn_stats":
        return {"stats": kwargs["stats"].clone()}
    if op == "apply_cmvn":
        return {"feat_out": kwargs["feat_out"].clone()}
    if op == "apply_cmvn_batched":
        return {"out_data": kwargs["out_data"].clone()}
    return {}


def _run_triton(**kwargs) -> torch.Tensor:
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))
    from kernels.cudafeat.cmvn import apply_cmvn, apply_cmvn_batched, compute_cmvn_stats

    op = kwargs["op"]
    workspace = kwargs.get("_l1_workspace")
    if op == "compute_cmvn_stats":
        out = workspace["stats"] if workspace is not None else kwargs["stats"].clone()
        compute_cmvn_stats(
            kwargs["data"],
            out,
            int(kwargs["num_frames"]),
            int(kwargs["feat_dim"]),
            int(kwargs["ldd"]),
            int(kwargs["lds"]),
        )
        synchronize_runtime_device()
        return out.contiguous()
    if op == "apply_cmvn":
        out = workspace["feat_out"] if workspace is not None else kwargs["feat_out"].clone()
        apply_cmvn(
            kwargs["feat_in"],
            kwargs["stats"],
            out,
            int(kwargs["cmvn_window"]),
            True,
            True,
            int(kwargs["num_frames"]),
            int(kwargs["feat_dim"]),
            global_stats=None,
            speaker_stats=None,
            ldi=int(kwargs["ldd"]),
            lds=int(kwargs["lds"]),
            ldo=int(kwargs["ldo"]),
            BLOCK=64,
        )
        synchronize_runtime_device()
        return out.contiguous()
    if op == "apply_cmvn_batched":
        out = workspace["out_data"] if workspace is not None else kwargs["out_data"].clone()
        apply_cmvn_batched(kwargs["in_data"], kwargs["stats"], out, int(kwargs["cmvn_window"]), True, True, int(kwargs["num_lanes"]), int(kwargs["num_frames"]), int(kwargs["feat_dim"]), int(kwargs["ldi"]), int(kwargs["lds"]), int(kwargs["ldo"]))
        synchronize_runtime_device()
        return out.view(int(kwargs["num_lanes"]), int(kwargs["num_frames"]), int(kwargs["ldo"]))[:, :, : int(kwargs["feat_dim"])].contiguous()
    raise ValueError(f"Unsupported Triton op: {op}")


def _run_cuda(**kwargs) -> torch.Tensor:
    funcs = _load_cuda_functions()
    op = kwargs["op"]
    workspace = kwargs.get("_l1_workspace")
    if op == "compute_cmvn_stats":
        out = workspace["stats"] if workspace is not None else kwargs["stats"].clone()
        funcs["compute_cmvn_stats"](
            _ptr(kwargs["data"]), ctypes.c_int(int(kwargs["ldd"])),
            ctypes.c_int(int(kwargs["num_frames"])), ctypes.c_int(int(kwargs["feat_dim"])),
            _ptr(out), ctypes.c_int(int(kwargs["lds"])),
        )
        synchronize_runtime_device()
        return out.contiguous()
    if op == "apply_cmvn":
        out = workspace["feat_out"] if workspace is not None else kwargs["feat_out"].clone()
        funcs["apply_cmvn"](
            ctypes.c_int(int(kwargs["cmvn_window"])),
            ctypes.c_bool(True), ctypes.c_bool(True), _ptr(kwargs["feat_in"]),
            ctypes.c_int(int(kwargs["ldd"])), ctypes.c_int(int(kwargs["num_frames"])),
            ctypes.c_int(int(kwargs["feat_dim"])), _ptr(kwargs["stats"]),
            ctypes.c_int(int(kwargs["lds"])), _ptr(out), ctypes.c_int(int(kwargs["ldo"])),
        )
        synchronize_runtime_device()
        return out.contiguous()
    if op == "apply_cmvn_batched":
        out = workspace["out_data"] if workspace is not None else kwargs["out_data"].clone()
        funcs["apply_cmvn_batched"](
            _ptr(kwargs["in_data"]), _ptr(kwargs["stats"]), _ptr(out),
            ctypes.c_int(int(kwargs["cmvn_window"])), ctypes.c_int(int(kwargs["num_lanes"])),
            ctypes.c_int(int(kwargs["num_frames"])), ctypes.c_int(int(kwargs["feat_dim"])),
            ctypes.c_int(int(kwargs["ldi"])), ctypes.c_int(int(kwargs["lds"])), ctypes.c_int(int(kwargs["ldo"])),
            ctypes.c_int(int(kwargs["num_frames"]) * int(kwargs["ldi"])),
            ctypes.c_int(int(kwargs["num_frames"]) * int(kwargs["lds"])),
            ctypes.c_int(int(kwargs["num_frames"]) * int(kwargs["ldo"])),
        )
        synchronize_runtime_device()
        return out.view(int(kwargs["num_lanes"]), int(kwargs["num_frames"]), int(kwargs["ldo"]))[:, :, : int(kwargs["feat_dim"])].contiguous()
    raise ValueError(f"Unsupported CUDA op: {op}")


def _make_matrix(rows: int, cols: int, *, stride: int, fill_zero: bool = False) -> torch.Tensor:
    if stride < cols:
        raise ValueError(f"stride ({stride}) must be >= cols ({cols})")
    storage = torch.zeros(rows * stride, device=TORCH_DEVICE, dtype=torch.float32)
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
    if not fill_zero:
        view.copy_(torch.randn(rows, cols, device=TORCH_DEVICE, dtype=torch.float32))
    return view


def _make_batched_matrix(num_lanes: int, num_frames: int, feat_dim: int, stride: int) -> torch.Tensor:
    storage = torch.zeros(num_lanes * num_frames * stride, device=TORCH_DEVICE, dtype=torch.float32)
    view = torch.as_strided(storage, (num_lanes * num_frames, feat_dim), (stride, 1))
    view.copy_(torch.randn_like(view))
    return storage


def _make_prefix_stats(data: torch.Tensor, *, stride: int) -> torch.Tensor:
    num_frames, feat_dim = data.shape
    out = _make_matrix(num_frames, feat_dim * 2, stride=stride, fill_zero=True)
    c1 = data.cumsum(dim=0)
    c2 = (data * data).cumsum(dim=0)
    out[:, 0 : feat_dim * 2 : 2].copy_(c1)
    out[:, 1 : feat_dim * 2 : 2].copy_(c2)
    return out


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
    native = load_public_library("public.cudafeat")
    _CUDA_FUNCS = {
        "compute_cmvn_stats": _bind(
            getattr(native, "kaldi_l1_cuda_compute_cmvn_stats_f32"),
            [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int],
        ),
        "apply_cmvn": _bind(
            getattr(native, "kaldi_l1_cuda_apply_cmvn_f32"),
            [ctypes.c_int, ctypes.c_bool, ctypes.c_bool, ctypes.c_void_p, ctypes.c_int,
             ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int],
        ),
        "apply_cmvn_batched": _bind(
            getattr(native, "kaldi_l1_cuda_apply_cmvn_batched_f32"),
            [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
             ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
             ctypes.c_int, ctypes.c_int, ctypes.c_int],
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
