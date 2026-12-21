"""Shared batched_ivector logical operator with backend switch."""

from __future__ import annotations

import ctypes
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from operators._shared_cuda import synchronize_runtime_device, TORCH_DEVICE
from runtime.artifact_loader import load_public_library


SRC_ROOT = Path(__file__).resolve().parents[6] / "src" / "triton"


@dataclass(frozen=True)
class CaseSpec:
    case_id: str
    kind: str
    description: str
    seed: int
    params: dict[str, Any]
    atol: float = 1e-4
    rtol: float = 1e-4


DEFAULT_CASE_SPECS = (
    CaseSpec(
        "square_basic",
        "square_matrix",
        "single lane square",
        101,
        {"num_lanes": 1, "chunk_frames": 4, "num_cols": 8, "ldf": 8, "lds": 8, "in_place": False},
    ),
    CaseSpec(
        "square_multi_lane",
        "square_matrix",
        "multi lane square",
        102,
        {"num_lanes": 3, "chunk_frames": 8, "num_cols": 16, "ldf": 16, "lds": 16, "in_place": False},
    ),
    CaseSpec(
        "zero_invalid_basic",
        "zero_invalid_posteriors",
        "basic right-context zeroing",
        201,
        {"num_lanes": 1, "chunk_size": 8, "num_gauss": 10, "right": 2, "num_chunk_frames": 8, "current_frame": 0, "last": 0},
    ),
    CaseSpec(
        "zero_invalid_nonzero_frame",
        "zero_invalid_posteriors",
        "continuing chunk with current_frame > 0",
        203,
        {"num_lanes": 1, "chunk_size": 8, "num_gauss": 8, "right": 2, "num_chunk_frames": 8, "current_frame": 4, "last": 0},
    ),
    CaseSpec(
        "splice_basic_no_context",
        "splice_features",
        "left=0 right=0",
        301,
        {"num_lanes": 1, "chunk_size": 8, "feat_dim": 6, "left": 0, "right": 0, "num_chunk_frames": 8, "current_frame": 0, "last": 1},
    ),
    CaseSpec(
        "splice_with_context",
        "splice_features",
        "left=2 right=2 with stash",
        302,
        {"num_lanes": 1, "chunk_size": 8, "feat_dim": 4, "left": 2, "right": 2, "num_chunk_frames": 8, "current_frame": 0, "last": 1},
    ),
    CaseSpec(
        "stash_full_chunk",
        "stash_feats",
        "shift+stash two-phase, chunk >= ssize",
        401,
        {
            "chunk_size": 10,
            "feat_dim": 6,
            "left": 2,
            "right": 2,
            "lane_cfgs": ({"channel": 0, "num_chunk_frames": 10},),
            "num_lanes": 1,
            "num_channels": 1,
        },
    ),
    CaseSpec(
        "stash_partial_chunk",
        "stash_feats",
        "shift+stash two-phase, chunk < ssize",
        402,
        {
            "chunk_size": 3,
            # The native shift kernel processes one warp of columns without
            # masking lanes beyond feat_dim.  Keep this direct case at a full
            # warp so the native CUDA ABI is exercised without an OOB write.
            "feat_dim": 32,
            "left": 2,
            "right": 3,
            "lane_cfgs": ({"channel": 0, "num_chunk_frames": 3},),
            "num_lanes": 1,
            "num_channels": 1,
            "stash_random_init": True,
        },
    ),
    CaseSpec(
        "stash_multi_lane",
        "stash_feats",
        "shift+stash two-phase, multi-lane channels",
        403,
        {
            "chunk_size": 8,
            "feat_dim": 4,
            "left": 1,
            "right": 2,
            "lane_cfgs": (
                {"channel": 0, "num_chunk_frames": 8},
                {"channel": 1, "num_chunk_frames": 8},
            ),
            "num_lanes": 2,
            "num_channels": 2,
        },
    ),
    CaseSpec(
        "update_linear_quadratic_basic",
        "update_linear_and_quadratic_terms",
        "prior adjustment for quadratic diagonal and linear[0]",
        501,
        {
            "num_lanes": 2,
            "ivector_dim": 8,
            "ldq": 8,
            "prior_offset": 0.7,
            "posterior_scale": 1.0,
            "max_count": 100,
            "lane_cfgs": (
                {"channel": 0, "num_chunk_frames": 6, "current_frame": 0},
                {"channel": 1, "num_chunk_frames": 4, "current_frame": 3},
            ),
        },
    ),
    CaseSpec(
        "compute_linear_term_basic",
        "batched_compute_linear_term",
        "sigma @ X accumulation into linear",
        601,
        {
            "num_lanes": 2,
            "num_gauss": 4,
            "feat_dim": 6,
            "ivector_dim": 8,
            "lds": 8,
            "ldx": 6,
        },
    ),
    CaseSpec(
        "convert_sp_to_dense_basic",
        "batched_convert_sp_to_dense",
        "packed symmetric to dense",
        701,
        {
            "num_lanes": 2,
            "n": 5,
            "lda": 6,
        },
    ),
    CaseSpec(
        "sum_posteriors_basic",
        "batched_sum_posteriors",
        "posterior reduction into gamma",
        801,
        {
            "num_lanes": 2,
            "chunk_size": 5,
            "num_gauss": 7,
            "ldp": 8,
            "post_scale": 0.5,
        },
    ),
    CaseSpec(
        "initialize_channels_basic",
        "batched_initialize_channels",
        "channel stash zeroing on first chunk",
        901,
        {
            "num_lanes": 2,
            "num_gauss": 6,
            "feat_dim": 5,
            "strideg": 6,
            "stridex": 30,
            "lane_cfgs": (
                {"channel": 0, "current_frame": 0},
                {"channel": 1, "current_frame": 0},
            ),
        },
    ),
    CaseSpec(
        "apply_and_update_stash_basic",
        "batched_apply_and_update_stash",
        "apply gamma/X and accumulate into stashes",
        1001,
        {
            "num_lanes": 2,
            "num_gauss": 6,
            "feat_dim": 5,
            "strideg": 6,
            "stridex": 30,
            "lds": 5,
            "strides": 30,
            "lane_cfgs": (
                {"channel": 0, "current_frame": 0},
                {"channel": 1, "current_frame": 0},
            ),
        },
    ),
)


def make_case_tensors(spec: CaseSpec) -> dict[str, torch.Tensor]:
    torch.manual_seed(int(spec.seed))
    p = dict(spec.params)
    kind = spec.kind

    if kind == "square_matrix":
        num_lanes = int(p["num_lanes"])
        chunk_frames = int(p["chunk_frames"])
        num_cols = int(p["num_cols"])
        ldf = int(p["ldf"])
        lds = int(p["lds"])
        feats = torch.randn(num_lanes, chunk_frames, ldf, device=TORCH_DEVICE, dtype=torch.float32)
        feats_sq = torch.zeros(num_lanes, chunk_frames, lds, device=TORCH_DEVICE, dtype=torch.float32)
        tensors = {
            "feats": feats,
            "feats_sq": feats_sq,
            "lanes": _make_lanes(tuple({"channel": i} for i in range(num_lanes))),
        }
        if bool(p.get("in_place", False)):
            tensors["feats_sq"] = feats.clone()
            tensors["in_place"] = torch.tensor([1], dtype=torch.int32, device=TORCH_DEVICE)
        return tensors

    if kind == "zero_invalid_posteriors":
        num_lanes = int(p["num_lanes"])
        chunk_size = int(p["chunk_size"])
        num_gauss = int(p["num_gauss"])
        posteriors = torch.ones(num_lanes, chunk_size, num_gauss, device=TORCH_DEVICE, dtype=torch.float32)
        lanes = _make_lanes(({
            "channel": 0,
            "num_chunk_frames": int(p["num_chunk_frames"]),
            "current_frame": int(p["current_frame"]),
            "last": int(p["last"]),
        },))
        return {"lanes": lanes, "posteriors": posteriors}

    if kind == "splice_features":
        num_lanes = int(p["num_lanes"])
        chunk_size = int(p["chunk_size"])
        feat_dim = int(p["feat_dim"])
        left = int(p["left"])
        right = int(p["right"])
        ssize = max(left + right, 1)
        size = left + right + 1
        ldi = feat_dim
        ldst = feat_dim
        ldo = size * feat_dim
        feats_in = torch.randn(num_lanes, chunk_size, ldi, device=TORCH_DEVICE, dtype=torch.float32)
        feats_stash = (
            torch.randn(num_lanes, ssize, ldst, device=TORCH_DEVICE, dtype=torch.float32)
            if left + right > 0
            else torch.zeros(num_lanes, 1, ldst, device=TORCH_DEVICE, dtype=torch.float32)
        )
        feats_out = torch.zeros(num_lanes, chunk_size, ldo, device=TORCH_DEVICE, dtype=torch.float32)
        lanes = _make_lanes(({
            "channel": 0,
            "num_chunk_frames": int(p["num_chunk_frames"]),
            "current_frame": int(p["current_frame"]),
            "last": int(p["last"]),
        },))
        return {"lanes": lanes, "feats_in": feats_in, "feats_stash": feats_stash, "feats_out": feats_out}

    if kind == "stash_feats":
        chunk_size = int(p["chunk_size"])
        feat_dim = int(p["feat_dim"])
        left = int(p["left"])
        right = int(p["right"])
        ssize = left + right
        num_lanes = int(p["num_lanes"])
        num_channels = int(p["num_channels"])
        lanes = _make_lanes(tuple(p.get("lane_cfgs", ())))
        feats = torch.randn(num_lanes, chunk_size, feat_dim, device=TORCH_DEVICE, dtype=torch.float32)
        if bool(p.get("stash_random_init", False)):
            stash = torch.randn(num_channels, ssize, feat_dim, device=TORCH_DEVICE, dtype=torch.float32)
        else:
            stash = torch.zeros(num_channels, ssize, feat_dim, device=TORCH_DEVICE, dtype=torch.float32)
        return {"lanes": lanes, "feats": feats, "stash": stash}

    if kind == "update_linear_and_quadratic_terms":
        num_lanes = int(p["num_lanes"])
        ivector_dim = int(p["ivector_dim"])
        ldq = int(p["ldq"])
        quadratic = torch.randn(num_lanes, ivector_dim, ldq, device=TORCH_DEVICE, dtype=torch.float32)
        linear = torch.randn(num_lanes, ivector_dim, device=TORCH_DEVICE, dtype=torch.float32)
        lanes = _make_lanes(tuple(p.get("lane_cfgs", ())))
        return {"lanes": lanes, "quadratic": quadratic, "linear": linear}

    if kind == "batched_compute_linear_term":
        num_lanes = int(p["num_lanes"])
        num_gauss = int(p["num_gauss"])
        feat_dim = int(p["feat_dim"])
        ivector_dim = int(p["ivector_dim"])
        lds = int(p["lds"])
        ldx = int(p["ldx"])
        sigma = torch.randn(num_gauss, feat_dim, lds, device=TORCH_DEVICE, dtype=torch.float32)
        X = torch.randn(num_lanes, num_gauss, ldx, device=TORCH_DEVICE, dtype=torch.float32)
        linear = torch.zeros(num_lanes, ivector_dim, device=TORCH_DEVICE, dtype=torch.float32)
        lanes = _make_lanes(tuple({"channel": i} for i in range(num_lanes)))
        return {"sigma": sigma, "X": X, "linear": linear, "lanes": lanes}

    if kind == "batched_convert_sp_to_dense":
        num_lanes = int(p["num_lanes"])
        n = int(p["n"])
        lda = int(p["lda"])
        packed = n * (n + 1) // 2
        lanes = _make_lanes(tuple({"channel": i} for i in range(num_lanes)))
        A_sp = torch.randn(num_lanes, packed, device=TORCH_DEVICE, dtype=torch.float32)
        A = torch.zeros(num_lanes, n, lda, device=TORCH_DEVICE, dtype=torch.float32)
        return {"lanes": lanes, "A_sp": A_sp, "A": A}

    if kind == "batched_sum_posteriors":
        num_lanes = int(p["num_lanes"])
        chunk_size = int(p["chunk_size"])
        num_gauss = int(p["num_gauss"])
        ldp = int(p["ldp"])
        lanes = _make_lanes(tuple({"channel": i} for i in range(num_lanes)))
        posteriors = torch.randn(num_lanes, chunk_size, ldp, device=TORCH_DEVICE, dtype=torch.float32)
        gamma = torch.zeros(num_lanes, num_gauss, device=TORCH_DEVICE, dtype=torch.float32)
        return {"lanes": lanes, "posteriors": posteriors, "gamma": gamma}

    if kind == "batched_initialize_channels":
        num_lanes = int(p["num_lanes"])
        num_gauss = int(p["num_gauss"])
        feat_dim = int(p["feat_dim"])
        lanes = _make_lanes(tuple(p.get("lane_cfgs", ())))
        gamma = torch.randn(num_lanes, num_gauss, device=TORCH_DEVICE, dtype=torch.float32)
        X = torch.randn(num_lanes, num_gauss, feat_dim, device=TORCH_DEVICE, dtype=torch.float32)
        return {"lanes": lanes, "gamma": gamma, "X": X}

    if kind == "batched_apply_and_update_stash":
        num_lanes = int(p["num_lanes"])
        num_gauss = int(p["num_gauss"])
        feat_dim = int(p["feat_dim"])
        lane_cfgs = tuple(p.get("lane_cfgs", ()))
        lanes = _make_lanes(lane_cfgs)
        gamma = torch.randn(num_lanes, num_gauss, device=TORCH_DEVICE, dtype=torch.float32)
        channel_count = max(len(lane_cfgs), 1)
        gamma_stash = torch.randn(channel_count, num_gauss, device=TORCH_DEVICE, dtype=torch.float32)
        X = torch.randn(num_lanes, num_gauss, feat_dim, device=TORCH_DEVICE, dtype=torch.float32)
        X_stash = torch.randn(channel_count, num_gauss, feat_dim, device=TORCH_DEVICE, dtype=torch.float32)
        return {"lanes": lanes, "gamma": gamma, "gamma_stash": gamma_stash, "X": X, "X_stash": X_stash}

    raise ValueError(f"Unsupported kind: {kind}")


def make_l1_workspace(backend: str, **kwargs) -> dict[str, torch.Tensor] | None:
    """Preallocate direct-L1 outputs without changing normal calls."""
    del backend
    if kwargs["kind"] == "batched_compute_linear_term":
        return {"linear": kwargs["linear"].clone()}
    return None


def run_operator(backend: str, *, kind: str, **kwargs) -> torch.Tensor:
    if backend == "cuda":
        return _run_cuda(kind=kind, **kwargs)
    if backend == "triton":
        return _run_triton(kind=kind, **kwargs)
    raise ValueError(f"Unsupported backend: {backend}")


def _run_triton(*, kind: str, **kwargs) -> torch.Tensor:
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))

    from kernels.cudafeat.batched_ivector import (
        batched_apply_and_update_stash,
        batched_compute_linear_term,
        batched_convert_sp_to_dense,
        batched_initialize_channels,
        batched_sum_posteriors,
        batched_update_linear_and_quadratic_terms,
        square_batched_matrix,
        stash_feats,
        splice_features_batched,
        zero_invalid_posteriors,
    )

    if kind == "square_matrix":
        feats = kwargs["feats"].reshape(-1)
        chunk_frames = int(kwargs["chunk_frames"])
        num_cols = int(kwargs["num_cols"])
        num_lanes = int(kwargs["num_lanes"])
        ldf = int(kwargs["ldf"])
        stridef = int(kwargs["stridef"])
        lds = int(kwargs["lds"])
        strides = int(kwargs["strides"])
        in_place = bool(kwargs.get("in_place", False))
        feats_sq = feats.clone() if in_place else kwargs["feats_sq"].clone().reshape(-1)
        square_batched_matrix(
            feats_sq if in_place else feats,
            feats_sq,
            chunk_frames,
            num_cols,
            ldf,
            stridef,
            lds,
            strides,
            num_lanes,
        )
        synchronize_runtime_device()
        return feats_sq.view_as(kwargs["feats_sq"] if not in_place else kwargs["feats"]).contiguous()

    if kind == "zero_invalid_posteriors":
        posteriors = kwargs["posteriors"].clone().reshape(-1)
        zero_invalid_posteriors(
            kwargs["lanes"].reshape(-1),
            posteriors,
            int(kwargs["ldp"]),
            int(kwargs["stridep"]),
            int(kwargs["chunk_size"]),
            int(kwargs["num_gauss"]),
            int(kwargs["right"]),
            int(kwargs["num_lanes"]),
        )
        synchronize_runtime_device()
        return posteriors.view_as(kwargs["posteriors"]).contiguous()

    if kind == "splice_features":
        feats_out = kwargs["feats_out"].clone().reshape(-1)
        splice_features_batched(
            kwargs["lanes"].reshape(-1),
            kwargs["feats_in"].reshape(-1),
            kwargs["feats_stash"].reshape(-1),
            feats_out,
            int(kwargs["chunk_size"]),
            int(kwargs["feat_dim"]),
            int(kwargs["left"]),
            int(kwargs["right"]),
            int(kwargs["ldi"]),
            int(kwargs["stridei"]),
            int(kwargs["ldst"]),
            int(kwargs["stridest"]),
            int(kwargs["ldo"]),
            int(kwargs["strideo"]),
            int(kwargs["num_lanes"]),
        )
        synchronize_runtime_device()
        return feats_out.view_as(kwargs["feats_out"]).contiguous()

    if kind == "stash_feats":
        stash = kwargs["stash"].clone()
        # Two-phase update (shift then stash) is performed inside stash_feats().
        stash_feats(
            kwargs["lanes"].reshape(-1),
            kwargs["feats"],
            stash,
            int(kwargs["chunk_size"]),
            int(kwargs["feat_dim"]),
            int(kwargs["ldf"]),
            int(kwargs["stridef"]),
            int(kwargs["ssize"]),
            int(kwargs["lds"]),
            int(kwargs["strides"]),
            int(kwargs["num_lanes"]),
        )
        synchronize_runtime_device()
        return stash.contiguous()

    if kind == "update_linear_and_quadratic_terms":
        quadratic = kwargs["quadratic"].clone()
        linear = kwargs["linear"].clone()
        batched_update_linear_and_quadratic_terms(
            kwargs["lanes"].reshape(-1),
            quadratic,
            linear,
            int(kwargs["ivector_dim"]),
            float(kwargs["prior_offset"]),
            float(kwargs["posterior_scale"]),
            int(kwargs["max_count"]),
            int(kwargs["ldq"]),
            int(kwargs["strideq"]),
            int(kwargs["stridel"]),
            int(kwargs["num_lanes"]),
        )
        synchronize_runtime_device()
        return _pack_outputs(quadratic, linear)

    if kind == "batched_compute_linear_term":
        workspace = kwargs.get("_l1_workspace")
        linear = workspace["linear"] if workspace is not None else kwargs["linear"].clone()
        batched_compute_linear_term(
            kwargs["sigma"],
            kwargs["X"],
            linear,
            int(kwargs["num_gauss"]),
            int(kwargs["feat_dim"]),
            int(kwargs["ivector_dim"]),
            int(kwargs["lds"]),
            int(kwargs["ldx"]),
            int(kwargs["stridex"]),
            int(kwargs["stridel"]),
            int(kwargs["num_lanes"]),
        )
        synchronize_runtime_device()
        return linear.contiguous()

    if kind == "batched_convert_sp_to_dense":
        A = kwargs["A"].clone()
        batched_convert_sp_to_dense(
            kwargs["lanes"].reshape(-1),
            kwargs["A_sp"],
            A,
            int(kwargs["n"]),
            int(kwargs["strides"]),
            int(kwargs["lda"]),
            int(kwargs["stridea"]),
            int(kwargs["num_lanes"]),
        )
        synchronize_runtime_device()
        return A.contiguous()

    if kind == "batched_sum_posteriors":
        gamma = kwargs["gamma"].clone()
        batched_sum_posteriors(
            kwargs["lanes"].reshape(-1),
            kwargs["posteriors"],
            gamma,
            int(kwargs["chunk_size"]),
            int(kwargs["num_gauss"]),
            int(kwargs["ldp"]),
            int(kwargs["stridep"]),
            int(kwargs["strideg"]),
            float(kwargs["post_scale"]),
            int(kwargs["num_lanes"]),
        )
        synchronize_runtime_device()
        return gamma.contiguous()

    if kind == "batched_initialize_channels":
        gamma = kwargs["gamma"].clone()
        X = kwargs["X"].clone()
        batched_initialize_channels(
            kwargs["lanes"].reshape(-1),
            gamma,
            X,
            int(kwargs["num_gauss"]),
            int(kwargs["feat_dim"]),
            int(kwargs["strideg"]),
            int(kwargs["feat_dim"]),
            int(kwargs["stridex"]),
            int(kwargs["num_lanes"]),
        )
        synchronize_runtime_device()
        return _pack_outputs(gamma, X)

    if kind == "batched_apply_and_update_stash":
        gamma = kwargs["gamma"].clone()
        gamma_stash = kwargs["gamma_stash"].clone()
        X = kwargs["X"].clone()
        X_stash = kwargs["X_stash"].clone()
        batched_apply_and_update_stash(
            kwargs["lanes"].reshape(-1),
            gamma,
            gamma_stash,
            X,
            X_stash,
            int(kwargs["num_gauss"]),
            int(kwargs["feat_dim"]),
            int(kwargs["strideg"]),
            int(kwargs["feat_dim"]),
            int(kwargs["stridex"]),
            int(kwargs["lds"]),
            int(kwargs["strides"]),
            int(kwargs["num_lanes"]),
        )
        synchronize_runtime_device()
        return _pack_outputs(gamma, gamma_stash, X, X_stash)

    raise ValueError(f"Unsupported Triton kind: {kind}")


def _run_cuda(*, kind: str, **kwargs) -> torch.Tensor:
    funcs = _load_cuda_functions()

    if kind == "square_matrix":
        out = kwargs["feats_sq"].clone().reshape(-1)
        funcs["square"](
            ctypes.c_int(int(kwargs["chunk_frames"])),
            ctypes.c_int(int(kwargs["num_cols"])),
            _ptr(kwargs["feats"]), ctypes.c_int(int(kwargs["ldf"])), ctypes.c_int(int(kwargs["stridef"])),
            _ptr(out), ctypes.c_int(int(kwargs["lds"])), ctypes.c_int(int(kwargs["strides"])),
            _ptr(kwargs["lanes"]), ctypes.c_int(int(kwargs["num_lanes"])),
        )
        synchronize_runtime_device()
        return out.view_as(kwargs["feats_sq"]).contiguous()

    if kind == "zero_invalid_posteriors":
        out = kwargs["posteriors"].clone().reshape(-1)
        funcs["zero_invalid"](
            ctypes.c_int(int(kwargs["chunk_size"])), ctypes.c_int(int(kwargs["num_gauss"])), _ptr(out),
            ctypes.c_int(int(kwargs["ldp"])),
            ctypes.c_int(int(kwargs["stridep"])),
            ctypes.c_int(int(kwargs["right"])),
            _ptr(kwargs["lanes"]), ctypes.c_int(int(kwargs["num_lanes"])),
        )
        synchronize_runtime_device()
        return out.view_as(kwargs["posteriors"]).contiguous()

    if kind == "splice_features":
        out = kwargs["feats_out"].clone().reshape(-1)
        funcs["splice"](
            ctypes.c_int(int(kwargs["chunk_size"])), ctypes.c_int(int(kwargs["feat_dim"])),
            ctypes.c_int(int(kwargs["left"])), ctypes.c_int(int(kwargs["right"])),
            _ptr(kwargs["feats_in"]),
            ctypes.c_int(int(kwargs["ldi"])),
            ctypes.c_int(int(kwargs["stridei"])),
            _ptr(kwargs["feats_stash"]),
            ctypes.c_int(int(kwargs["ldst"])),
            ctypes.c_int(int(kwargs["stridest"])),
            _ptr(out),
            ctypes.c_int(int(kwargs["ldo"])),
            ctypes.c_int(int(kwargs["strideo"])),
            _ptr(kwargs["lanes"]), ctypes.c_int(int(kwargs["num_lanes"])),
        )
        synchronize_runtime_device()
        return out.view_as(kwargs["feats_out"]).contiguous()

    if kind == "stash_feats":
        stash = kwargs["stash"].clone()
        # Phase 1: shift
        funcs["stash_feats"](
            ctypes.c_int(int(kwargs["chunk_size"])), _ptr(kwargs["feats"]), ctypes.c_int(int(kwargs["feat_dim"])),
            ctypes.c_int(int(kwargs["ldf"])), ctypes.c_int(int(kwargs["stridef"])), _ptr(stash),
            ctypes.c_int(int(kwargs["ssize"])), ctypes.c_int(int(kwargs["lds"])), ctypes.c_int(int(kwargs["strides"])),
            _ptr(kwargs["lanes"]), ctypes.c_int(int(kwargs["num_lanes"])),
        )
        synchronize_runtime_device()
        return stash.contiguous()

    if kind == "update_linear_and_quadratic_terms":
        quadratic = kwargs["quadratic"].clone()
        linear = kwargs["linear"].clone()
        funcs["update_linear_quadratic"](
            ctypes.c_int(int(kwargs["ivector_dim"])), ctypes.c_float(float(kwargs["prior_offset"])),
            ctypes.c_float(float(kwargs["posterior_scale"])), ctypes.c_int(int(kwargs["max_count"])),
            _ptr(quadratic), ctypes.c_int(int(kwargs["ldq"])), ctypes.c_int(int(kwargs["strideq"])),
            _ptr(linear), ctypes.c_int(int(kwargs["stridel"])), _ptr(kwargs["lanes"]),
            ctypes.c_int(int(kwargs["num_lanes"])),
        )
        synchronize_runtime_device()
        return _pack_outputs(quadratic, linear)

    if kind == "batched_compute_linear_term":
        workspace = kwargs.get("_l1_workspace")
        linear = workspace["linear"] if workspace is not None else kwargs["linear"].clone()
        funcs["compute_linear_term"](
            ctypes.c_int(int(kwargs["num_gauss"])),
            ctypes.c_int(int(kwargs["feat_dim"])),
            ctypes.c_int(int(kwargs["ivector_dim"])),
            _ptr(kwargs["sigma"]), ctypes.c_int(int(kwargs["lds"])), _ptr(kwargs["X"]),
            ctypes.c_int(int(kwargs["ldx"])), ctypes.c_int(int(kwargs["stridex"])), _ptr(linear),
            ctypes.c_int(int(kwargs["stridel"])), _ptr(kwargs["lanes"]), ctypes.c_int(int(kwargs["num_lanes"])),
        )
        synchronize_runtime_device()
        return linear.contiguous()

    if kind == "batched_convert_sp_to_dense":
        A = kwargs["A"].clone()
        funcs["convert_sp_to_dense"](
            ctypes.c_int(int(kwargs["n"])), _ptr(kwargs["A_sp"]), ctypes.c_int(int(kwargs["strides"])), _ptr(A),
            ctypes.c_int(int(kwargs["lda"])), ctypes.c_int(int(kwargs["stridea"])), _ptr(kwargs["lanes"]),
            ctypes.c_int(int(kwargs["num_lanes"])),
        )
        synchronize_runtime_device()
        return A.contiguous()

    if kind == "batched_sum_posteriors":
        gamma = kwargs["gamma"].clone()
        funcs["sum_posteriors"](
            ctypes.c_int(int(kwargs["chunk_size"])),
            ctypes.c_int(int(kwargs["num_gauss"])),
            _ptr(kwargs["posteriors"]), ctypes.c_int(int(kwargs["ldp"])), ctypes.c_int(int(kwargs["stridep"])),
            _ptr(gamma), ctypes.c_int(int(kwargs["strideg"])),
            ctypes.c_float(float(kwargs["post_scale"])),
            _ptr(kwargs["lanes"]), ctypes.c_int(int(kwargs["num_lanes"])),
        )
        synchronize_runtime_device()
        return gamma.contiguous()

    if kind == "batched_initialize_channels":
        gamma = kwargs["gamma"].clone()
        X = kwargs["X"].clone()
        funcs["initialize_channels"](
            ctypes.c_int(int(kwargs["num_gauss"])),
            ctypes.c_int(int(kwargs["feat_dim"])),
            _ptr(gamma), ctypes.c_int(int(kwargs["strideg"])), _ptr(X), ctypes.c_int(int(kwargs["feat_dim"])),
            ctypes.c_int(int(kwargs["stridex"])), _ptr(kwargs["lanes"]), ctypes.c_int(int(kwargs["num_lanes"])),
        )
        synchronize_runtime_device()
        return _pack_outputs(gamma, X)

    if kind == "batched_apply_and_update_stash":
        gamma = kwargs["gamma"].clone()
        gamma_stash = kwargs["gamma_stash"].clone()
        X = kwargs["X"].clone()
        X_stash = kwargs["X_stash"].clone()
        funcs["apply_and_update_stash"](
            ctypes.c_int(int(kwargs["num_gauss"])),
            ctypes.c_int(int(kwargs["feat_dim"])),
            _ptr(gamma), _ptr(gamma_stash), ctypes.c_int(int(kwargs["strideg"])), _ptr(X),
            ctypes.c_int(int(kwargs["feat_dim"])), ctypes.c_int(int(kwargs["stridex"])), _ptr(X_stash),
            ctypes.c_int(int(kwargs["lds"])), ctypes.c_int(int(kwargs["strides"])), _ptr(kwargs["lanes"]),
            ctypes.c_int(int(kwargs["num_lanes"])),
        )
        synchronize_runtime_device()
        return _pack_outputs(gamma, gamma_stash, X, X_stash)

    raise ValueError(f"Unsupported CUDA kind: {kind}")


def _load_cuda_functions() -> dict[str, ctypes._CFuncPtr]:
    global _CUDA_FUNCS
    if _CUDA_FUNCS is not None:
        return _CUDA_FUNCS
    # ``module.batched_ivector`` contains Triton AOT wrappers.  The CUDA
    # baseline must call the native Kaldi device entrypoints directly.
    native = load_public_library("public.cudafeat")
    _CUDA_FUNCS = {
        "square": _bind(
            getattr(native, "_ZN5kaldi21square_batched_matrixEiiPKfiiPfiiPKNS_8LaneDescEi"),
            [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
             ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int],
        ),
        "zero_invalid": _bind(
            getattr(native, "_ZN5kaldi23zero_invalid_posteriorsEiiPfiiiPKNS_8LaneDescEi"),
            [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
             ctypes.c_void_p, ctypes.c_int],
        ),
        "splice": _bind(
            getattr(native, "_ZN5kaldi23splice_features_batchedEiiiiPKfiiS1_iiPfiiPKNS_8LaneDescEi"),
            [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
             ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
             ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int],
        ),
        "stash_feats": _bind(
            getattr(native, "_ZN5kaldi11stash_featsEiPKfiiiPfiiiPKNS_8LaneDescEi"),
            [ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
             ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int],
        ),
        "update_linear_quadratic": _bind(
            getattr(native, "_ZN5kaldi41batched_update_linear_and_quadratic_termsEiffiPfiiS0_iPKNS_8LaneDescEi"),
            [ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_void_p,
             ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int],
        ),
        "compute_linear_term": _bind(
            getattr(native, "_ZN5kaldi27batched_compute_linear_termEiiiPfiS0_iiS0_iPKNS_8LaneDescEi"),
            [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
             ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
             ctypes.c_void_p, ctypes.c_int],
        ),
        "convert_sp_to_dense": _bind(
            getattr(native, "_ZN5kaldi27batched_convert_sp_to_denseEiPfiS0_iiPKNS_8LaneDescEi"),
            [ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
             ctypes.c_int, ctypes.c_void_p, ctypes.c_int],
        ),
        "sum_posteriors": _bind(
            getattr(native, "_ZN5kaldi22batched_sum_posteriorsEiiPfiiS0_ifPKNS_8LaneDescEi"),
            [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
             ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_void_p, ctypes.c_int],
        ),
        "initialize_channels": _bind(
            getattr(native, "_ZN5kaldi19initialize_channelsEiiPfiS0_iiPKNS_8LaneDescEi"),
            [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
             ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int],
        ),
        "apply_and_update_stash": _bind(
            getattr(native, "_ZN5kaldi22apply_and_update_stashEiiPfS0_iS0_iiS0_iiPKNS_8LaneDescEi"),
            [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
             ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
             ctypes.c_int, ctypes.c_void_p, ctypes.c_int],
        ),
    }
    return _CUDA_FUNCS


def _bind(func: ctypes._CFuncPtr, argtypes: list[object]) -> ctypes._CFuncPtr:
    func.argtypes = argtypes
    func.restype = None
    return func


def _ptr(tensor: torch.Tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(tensor.data_ptr())


def _make_lanes(lane_cfgs: tuple[dict[str, int], ...]) -> torch.Tensor:
    lanes = torch.zeros(len(lane_cfgs) * 7, dtype=torch.int32, device=TORCH_DEVICE)
    for i, cfg in enumerate(lane_cfgs):
        lanes[i * 7 + 0] = cfg.get("channel", i)
        lanes[i * 7 + 1] = cfg.get("num_chunk_samples", 0)
        lanes[i * 7 + 2] = cfg.get("current_sample", 0)
        lanes[i * 7 + 3] = cfg.get("num_chunk_frames", 0)
        lanes[i * 7 + 4] = cfg.get("current_frame", 0)
        lanes[i * 7 + 5] = cfg.get("last", 0)
        lanes[i * 7 + 6] = cfg.get("first", 0)
    return lanes


def _pack_outputs(*tensors: torch.Tensor) -> torch.Tensor:
    return torch.cat([tensor.contiguous().reshape(-1) for tensor in tensors])


def ensure_cuda() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required.")


_CUDA_FUNCS: dict[str, ctypes._CFuncPtr] | None = None
