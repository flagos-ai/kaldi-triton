"""Shared batched_cmvn logical operators with backend switch.

This module corresponds to the LaneDesc + ring-buffer CMVN path implemented in:
  - src/triton/kernels/cudafeat/batched_cmvn.py (Triton JIT implementation)
  - src/cudafeat/feature-online-batched-cmvn-cuda-kernels.cu (CUDA reference)

It is intentionally distinct from operators.cmvn (prefix-sum CMVN).
"""

from __future__ import annotations

import ctypes
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from runtime.artifact_loader import load_public_library, preload_manifest_shared_libraries

from operators._shared_cuda import ensure_cuda, ensure_triton_runtime_symlinks, synchronize_runtime_device, TORCH_DEVICE


REPO_ROOT = Path(__file__).resolve().parents[6]
SRC_ROOT = REPO_ROOT / "src" / "triton"

_CUDA_FUNCS: dict[str, ctypes._CFuncPtr] | None = None


@dataclass(frozen=True)
class CaseSpec:
    case_id: str
    op: str
    description: str
    params: dict[str, Any] = field(default_factory=dict)
    atol: float = 1e-3
    rtol: float = 1e-4


DEFAULT_CASE_SPECS = (
    CaseSpec(
        "compute_cmvn_stats_small_window",
        "compute_cmvn_stats",
        "compute ring-buffer CMVN statistics for one complete lane",
        {
            "feat_dim": 40,
            "chunk_size": 64,
            "num_lanes": 1,
            "num_channels": 1,
            "num_fragments": 9,
            "cmvn_window": 10,
            "stats_coarsening_factor": 8,
            "ldi": 48,
            "ldo": 48,
            "stridei": 64 * 48,
            "strideo": 64 * 48,
            "lds": 40 * 9 * 2,
            "lane_cfgs": [{"channel": 0, "num_chunk_frames": 64, "current_frame": 0, "last": 1}],
        },
        atol=1e-3,
        rtol=1e-4,
    ),
    CaseSpec(
        "apply_cmvn_small_window",
        "apply_cmvn",
        "apply cmvn small window",
        {
            "feat_dim": 40,
            "chunk_size": 64,
            "num_lanes": 1,
            "num_channels": 1,
            "num_fragments": 9,
            "cmvn_window": 10,
            "stats_coarsening_factor": 8,
            "ldi": 48,
            "ldo": 48,
            "stridei": 64 * 48,
            "strideo": 64 * 48,
            "lds": 40 * 9 * 2,
            "lane_cfgs": [{"channel": 0, "num_chunk_frames": 64, "current_frame": 0, "last": 1}],
        },
        atol=1e-1,
        rtol=1e-3,
    ),
)


def make_lanes_tensor(lane_cfgs: list[dict[str, int]]) -> torch.Tensor:
    """Build flat int32 LaneDesc array of shape [num_lanes * 7]."""
    lanes = torch.zeros(len(lane_cfgs) * 7, dtype=torch.int32, device=TORCH_DEVICE)
    for i, cfg in enumerate(lane_cfgs):
        lanes[i * 7 + 0] = int(cfg.get("channel", i))
        lanes[i * 7 + 1] = int(cfg.get("num_chunk_samples", 0))
        lanes[i * 7 + 2] = int(cfg.get("current_sample", 0))
        lanes[i * 7 + 3] = int(cfg.get("num_chunk_frames", 0))
        lanes[i * 7 + 4] = int(cfg.get("current_frame", 0))
        lanes[i * 7 + 5] = int(cfg.get("last", 0))
        lanes[i * 7 + 6] = int(cfg.get("first", 0))
    return lanes


def make_case_tensors(spec: CaseSpec) -> dict[str, torch.Tensor]:
    ensure_cuda()
    p = spec.params
    feat_dim = int(p["feat_dim"])
    chunk_size = int(p["chunk_size"])
    num_lanes = int(p["num_lanes"])
    num_channels = int(p.get("num_channels", num_lanes))
    ldi = int(p.get("ldi", feat_dim))
    ldo = int(p.get("ldo", feat_dim))
    stridei = int(p.get("stridei", chunk_size * ldi))
    num_frags = int(p["num_fragments"])
    lds = int(p.get("lds", feat_dim * num_frags * 2))

    lanes = make_lanes_tensor(list(p["lane_cfgs"]))
    # The native LaneDesc kernels address each frame with ``ldi`` and each
    # lane with ``stridei``.  Keep that padded physical layout in the direct
    # test instead of flattening a compact ``feat_dim`` tensor: the latter
    # makes the CUDA reference read past each lane for ldi > feat_dim.
    if stridei < chunk_size * ldi:
        raise ValueError("stridei must hold chunk_size rows at ldi")
    in_flat = torch.zeros(num_lanes * stridei, device=TORCH_DEVICE, dtype=torch.float32)
    in_view = torch.as_strided(in_flat, (num_lanes * chunk_size, ldi), (ldi, 1))
    in_view[:, :feat_dim].copy_(
        torch.randn(num_lanes * chunk_size, feat_dim, device=TORCH_DEVICE, dtype=torch.float32)
    )

    tensors: dict[str, torch.Tensor] = {
        "lanes": lanes,
        "in_data": in_flat,
    }

    # stats is always modeled as a flat buffer: [num_channels * lds]
    stats = torch.zeros(num_channels * lds, device=TORCH_DEVICE, dtype=torch.float32)
    tensors["stats"] = stats

    out = torch.zeros(num_lanes * chunk_size * ldo, device=TORCH_DEVICE, dtype=torch.float32)
    tensors["out"] = out

    return tensors


def run_operator(backend: str, **kwargs) -> torch.Tensor:
    if backend == "cuda":
        return _run_cuda(**kwargs)
    if backend == "triton":
        return _run_triton(**kwargs)
    raise ValueError(f"Unsupported backend: {backend}")


def _run_triton(**kwargs) -> torch.Tensor:
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))

    from kernels.cudafeat.batched_cmvn import batched_apply_cmvn, batched_compute_cmvn_stats

    op = str(kwargs["op"])
    lanes = kwargs["lanes"]
    in_data = kwargs["in_data"]
    stats = kwargs["stats"]

    feat_dim = int(kwargs["feat_dim"])
    chunk_size = int(kwargs["chunk_size"])
    scf = int(kwargs["stats_coarsening_factor"])
    cmvn_window = int(kwargs["cmvn_window"])
    num_frags = int(kwargs["num_fragments"])
    num_lanes = int(kwargs["num_lanes"])
    ldi = int(kwargs["ldi"])
    ldo = int(kwargs["ldo"])
    stridei = int(kwargs["stridei"])
    strideo = int(kwargs["strideo"])
    lds = int(kwargs["lds"])

    if op == "compute_cmvn_stats":
        out_stats = stats.clone()
        batched_compute_cmvn_stats(
            lanes,
            in_data,
            out_stats,
            feat_dim,
            chunk_size,
            scf,
            cmvn_window,
            num_frags,
            num_lanes,
            ldi,
            stridei,
            lds,
        )
        synchronize_runtime_device()
        return out_stats.contiguous()

    if op == "apply_cmvn":
        out = kwargs["out"].clone()
        batched_apply_cmvn(
            lanes,
            in_data,
            stats,
            out,
            cmvn_window,
            feat_dim,
            chunk_size,
            scf,
            num_frags,
            num_lanes,
            ldi,
            stridei,
            lds,
            ldo,
            strideo,
            var_norm=True,
            mean_norm=True,
            BLOCK_FEAT=64,
        )
        synchronize_runtime_device()
        return out.contiguous()

    if op == "e2e_pipeline":
        out_stats = stats.clone()
        batched_compute_cmvn_stats(
            lanes,
            in_data,
            out_stats,
            feat_dim,
            chunk_size,
            scf,
            cmvn_window,
            num_frags,
            num_lanes,
            ldi,
            stridei,
            lds,
        )
        out = kwargs["out"].clone()
        batched_apply_cmvn(
            lanes,
            in_data,
            out_stats,
            out,
            cmvn_window,
            feat_dim,
            chunk_size,
            scf,
            num_frags,
            num_lanes,
            ldi,
            stridei,
            lds,
            ldo,
            strideo,
            var_norm=True,
            mean_norm=True,
            BLOCK_FEAT=64,
        )
        synchronize_runtime_device()
        return out.contiguous()

    raise ValueError(f"Unsupported Triton op: {op}")


def _run_cuda(**kwargs) -> torch.Tensor:
    funcs = _load_cuda_functions()

    op = str(kwargs["op"])
    lanes = kwargs["lanes"]
    in_data = kwargs["in_data"]
    stats = kwargs["stats"]

    feat_dim = int(kwargs["feat_dim"])
    chunk_size = int(kwargs["chunk_size"])
    scf = int(kwargs["stats_coarsening_factor"])
    cmvn_window = int(kwargs["cmvn_window"])
    num_lanes = int(kwargs["num_lanes"])
    ldi = int(kwargs["ldi"])
    ldo = int(kwargs["ldo"])
    stridei = int(kwargs["stridei"])
    strideo = int(kwargs["strideo"])
    lds = int(kwargs["lds"])

    if op == "compute_cmvn_stats":
        out_stats = stats.clone()
        funcs["compute_cmvn_stats"](
            ctypes.c_int(feat_dim),
            ctypes.c_int(chunk_size),
            ctypes.c_int(scf),
            ctypes.c_int(cmvn_window),
            ctypes.c_void_p(in_data.data_ptr()),
            ctypes.c_int(ldi),
            ctypes.c_int(stridei),
            ctypes.c_void_p(out_stats.data_ptr()),
            ctypes.c_int(lds),
            ctypes.c_void_p(lanes.data_ptr()),
            ctypes.c_int(num_lanes),
        )
        synchronize_runtime_device()
        return out_stats.contiguous()

    if op == "apply_cmvn":
        out = kwargs["out"].clone()
        funcs["apply_cmvn"](
            ctypes.c_int(cmvn_window),
            ctypes.c_bool(True),
            ctypes.c_bool(True),
            ctypes.c_int(feat_dim),
            ctypes.c_int(chunk_size),
            ctypes.c_int(scf),
            ctypes.c_void_p(in_data.data_ptr()),
            ctypes.c_int(ldi),
            ctypes.c_int(stridei),
            ctypes.c_void_p(stats.data_ptr()),
            ctypes.c_int(lds),
            ctypes.c_void_p(0),  # global_stats
            ctypes.c_int(0),     # ldg
            ctypes.c_int(0),     # global_frames
            ctypes.c_void_p(0),  # speaker_stats
            ctypes.c_int(0),     # ldss
            ctypes.c_int(0),     # speaker_frames
            ctypes.c_void_p(out.data_ptr()),
            ctypes.c_int(ldo),
            ctypes.c_int(strideo),
            ctypes.c_void_p(lanes.data_ptr()),
            ctypes.c_int(num_lanes),
        )
        synchronize_runtime_device()
        return out.contiguous()

    if op == "e2e_pipeline":
        out_stats = run_operator(
            "cuda",
            op="compute_cmvn_stats",
            lanes=lanes,
            in_data=in_data,
            stats=stats,
            feat_dim=feat_dim,
            chunk_size=chunk_size,
            stats_coarsening_factor=scf,
            cmvn_window=cmvn_window,
            num_fragments=int(kwargs["num_fragments"]),
            num_lanes=num_lanes,
            ldi=ldi,
            stridei=stridei,
            lds=lds,
            ldo=ldo,
            strideo=strideo,
        )
        out = kwargs["out"].clone()
        return run_operator(
            "cuda",
            op="apply_cmvn",
            lanes=lanes,
            in_data=in_data,
            stats=out_stats,
            out=out,
            feat_dim=feat_dim,
            chunk_size=chunk_size,
            stats_coarsening_factor=scf,
            cmvn_window=cmvn_window,
            num_fragments=int(kwargs["num_fragments"]),
            num_lanes=num_lanes,
            ldi=ldi,
            stridei=stridei,
            lds=lds,
            ldo=ldo,
            strideo=strideo,
        )

    raise ValueError(f"Unsupported CUDA op: {op}")


def _load_cuda_functions() -> dict[str, ctypes._CFuncPtr]:
    global _CUDA_FUNCS
    if _CUDA_FUNCS is not None:
        return _CUDA_FUNCS

    ensure_cuda()
    lib = _load_cudafeat_library()

    compute_sym = "_ZN5kaldi18compute_cmvn_statsEiiiiPKfiiPfiPKNS_8LaneDescEi"
    apply_sym = "_ZN5kaldi10apply_cmvnEibbiiiPKfiiS1_iS1_iiS1_iiPfiiPKNS_8LaneDescEi"

    compute = getattr(lib, compute_sym)
    compute.argtypes = [
        ctypes.c_int,  # feat_dim
        ctypes.c_int,  # chunk_size
        ctypes.c_int,  # stats_coarsening_factor
        ctypes.c_int,  # cmn_window
        ctypes.c_void_p,  # in_data
        ctypes.c_int,  # ldi
        ctypes.c_int,  # stridei
        ctypes.c_void_p,  # stats_data
        ctypes.c_int,  # lds
        ctypes.c_void_p,  # lanes (LaneDesc*)
        ctypes.c_int,  # num_lanes
    ]
    compute.restype = None

    apply = getattr(lib, apply_sym)
    apply.argtypes = [
        ctypes.c_int,   # cmvn_window
        ctypes.c_bool,  # var_norm
        ctypes.c_bool,  # mean_norm
        ctypes.c_int,   # feat_dim
        ctypes.c_int,   # chunk_size
        ctypes.c_int,   # stats_coarsening_factor
        ctypes.c_void_p,  # in_data
        ctypes.c_int,   # ldi
        ctypes.c_int,   # stridei
        ctypes.c_void_p,  # stats_data
        ctypes.c_int,   # lds
        ctypes.c_void_p,  # global_stats
        ctypes.c_int,   # ldg
        ctypes.c_int,   # global_frames
        ctypes.c_void_p,  # speaker_stats
        ctypes.c_int,   # ldss
        ctypes.c_int,   # speaker_frames
        ctypes.c_void_p,  # out_data
        ctypes.c_int,   # ldo
        ctypes.c_int,   # strideo
        ctypes.c_void_p,  # lanes
        ctypes.c_int,   # num_lanes
    ]
    apply.restype = None

    _CUDA_FUNCS = {"compute_cmvn_stats": compute, "apply_cmvn": apply}
    return _CUDA_FUNCS


def _load_cudafeat_library() -> ctypes.CDLL:
    ensure_triton_runtime_symlinks()
    preload_manifest_shared_libraries()
    load_public_library("public.cudamatrix")
    return load_public_library("public.cudafeat")
