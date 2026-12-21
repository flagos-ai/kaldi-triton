"""CUDA baseline generation and Triton replay for batched_ivector."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from core.baseline_bundle import load_bundle, save_bundle
from baseline_compare._shared import invoke_operator, prepare_replay_context, replay_device
from operators.batched_ivector import (
    DEFAULT_CASE_SPECS,
    ensure_cuda,
    make_case_tensors,
    run_operator,
)


def replay_triton_against_baseline(
    bundle_dir: str | Path,
    backend: str = "triton",
    runtime_device: str | None = None,
) -> dict[str, Any]:
    metadata, tensors = load_bundle(bundle_dir)
    prepare_replay_context(backend, runtime_device)

    case_results = []
    total_passed = 0
    total_failed = 0

    for case in metadata["cases"]:
        prefix = f"case::{case['id']}"
        kwargs = _restore_case_kwargs(case, tensors, prefix)
        expected = torch.from_numpy(tensors[f"{prefix}::expected"])
        got = invoke_operator(run_operator, backend, runtime_device, **kwargs).cpu()

        atol = float(case.get("atol", 1e-4))
        rtol = float(case.get("rtol", 0.0))
        passed = torch.allclose(got.float(), expected.float(), atol=atol, rtol=rtol)
        max_diff = float((got.float() - expected.float()).abs().max().item())

        case_results.append(
            {
                "id": case["id"],
                "kind": case["kind"],
                "description": case["description"],
                "passed": passed,
                "max_diff": max_diff,
                "input_keys": [k for k in kwargs.keys() if k not in ("kind",)],
                "expected_key": "expected",
                "note": f"kind={case['kind']}; atol={atol:.1e}; rtol={rtol:.1e}",
            }
        )
        if passed:
            total_passed += 1
        else:
            total_failed += 1

    return {
        "module": "batched_ivector",
        "baseline_backend": metadata["backend"],
        "case_results": case_results,
        "passed_count": total_passed,
        "failed_count": total_failed,
        "case_count": len(case_results),
        "status": "passed" if total_failed == 0 else "failed",
    }


def _build_operator_kwargs(spec, tensors: dict[str, torch.Tensor]) -> dict[str, Any]:
    p = dict(spec.params)
    kind = spec.kind
    kwargs: dict[str, Any] = {"kind": kind}

    if kind == "square_matrix":
        chunk_frames = int(p["chunk_frames"])
        num_cols = int(p["num_cols"])
        num_lanes = int(p["num_lanes"])
        ldf = int(p.get("ldf", num_cols))
        lds = int(p.get("lds", num_cols))
        kwargs.update(
            {
                "feats": tensors["feats"],
                "feats_sq": tensors["feats_sq"],
                "lanes": tensors["lanes"],
                "chunk_frames": chunk_frames,
                "num_cols": num_cols,
                "num_lanes": num_lanes,
                "ldf": ldf,
                "lds": lds,
                "stridef": chunk_frames * ldf,
                "strides": chunk_frames * lds,
                "in_place": bool(p.get("in_place", False)),
            }
        )
        return kwargs

    if kind == "zero_invalid_posteriors":
        num_lanes = int(p["num_lanes"])
        chunk_size = int(p["chunk_size"])
        num_gauss = int(p["num_gauss"])
        right = int(p["right"])
        ldp = num_gauss
        kwargs.update(
            {
                "lanes": tensors["lanes"],
                "posteriors": tensors["posteriors"],
                "num_lanes": num_lanes,
                "chunk_size": chunk_size,
                "num_gauss": num_gauss,
                "right": right,
                "ldp": ldp,
                "stridep": chunk_size * ldp,
            }
        )
        return kwargs

    if kind == "splice_features":
        num_lanes = int(p["num_lanes"])
        chunk_size = int(p["chunk_size"])
        feat_dim = int(p["feat_dim"])
        left = int(p["left"])
        right = int(p["right"])
        ssize = left + right
        size = ssize + 1
        ldi = feat_dim
        ldst = max(feat_dim, 1)
        ldo = size * feat_dim
        kwargs.update(
            {
                "lanes": tensors["lanes"],
                "feats_in": tensors["feats_in"],
                "feats_stash": tensors["feats_stash"],
                "feats_out": tensors["feats_out"],
                "num_lanes": num_lanes,
                "chunk_size": chunk_size,
                "feat_dim": feat_dim,
                "left": left,
                "right": right,
                "ldi": ldi,
                "stridei": chunk_size * ldi,
                "ldst": ldst,
                "stridest": max(ssize, 1) * ldst,
                "ldo": ldo,
                "strideo": chunk_size * ldo,
            }
        )
        return kwargs

    if kind == "stash_feats":
        chunk_size = int(p["chunk_size"])
        # Older CUDA bundles were generated before the direct-case widened
        # this scenario to a full warp (32 columns).  Replay must honor the
        # restored tensor layout rather than the newer metadata value.
        feat_dim = int(tensors["feats"].shape[-1])
        left = int(p["left"])
        right = int(p["right"])
        ssize = left + right
        num_lanes = int(p["num_lanes"])
        ldf = feat_dim
        lds = feat_dim
        kwargs.update(
            {
                "lanes": tensors["lanes"],
                "feats": tensors["feats"],
                "stash": tensors["stash"],
                "chunk_size": chunk_size,
                "feat_dim": feat_dim,
                "ssize": ssize,
                "num_lanes": num_lanes,
                "ldf": ldf,
                "stridef": chunk_size * ldf,
                "lds": lds,
                "strides": ssize * lds,
            }
        )
        return kwargs

    if kind == "update_linear_and_quadratic_terms":
        num_lanes = int(p["num_lanes"])
        ivector_dim = int(p["ivector_dim"])
        ldq = int(p["ldq"])
        kwargs.update(
            {
                "lanes": tensors["lanes"],
                "quadratic": tensors["quadratic"],
                "linear": tensors["linear"],
                "num_lanes": num_lanes,
                "ivector_dim": ivector_dim,
                "prior_offset": float(p["prior_offset"]),
                "posterior_scale": float(p["posterior_scale"]),
                "max_count": int(p["max_count"]),
                "ldq": ldq,
                "strideq": ivector_dim * ldq,
                "stridel": ivector_dim,
            }
        )
        return kwargs

    if kind == "batched_compute_linear_term":
        num_lanes = int(p["num_lanes"])
        num_gauss = int(p["num_gauss"])
        feat_dim = int(p["feat_dim"])
        ivector_dim = int(p["ivector_dim"])
        kwargs.update(
            {
                "sigma": tensors["sigma"],
                "X": tensors["X"],
                "linear": tensors["linear"],
                "lanes": tensors["lanes"],
                "num_lanes": num_lanes,
                "num_gauss": num_gauss,
                "feat_dim": feat_dim,
                "ivector_dim": ivector_dim,
                "lds": int(p["lds"]),
                "ldx": int(p["ldx"]),
                "stridex": num_gauss * int(p["ldx"]),
                "stridel": ivector_dim,
            }
        )
        return kwargs

    if kind == "batched_convert_sp_to_dense":
        num_lanes = int(p["num_lanes"])
        n = int(p["n"])
        lda = int(p["lda"])
        kwargs.update(
            {
                "lanes": tensors["lanes"],
                "A_sp": tensors["A_sp"],
                "A": tensors["A"],
                "num_lanes": num_lanes,
                "n": n,
                "lda": lda,
                "strides": n * (n + 1) // 2,
                "stridea": n * lda,
            }
        )
        return kwargs

    if kind == "batched_sum_posteriors":
        num_lanes = int(p["num_lanes"])
        chunk_size = int(p["chunk_size"])
        num_gauss = int(p["num_gauss"])
        ldp = int(p["ldp"])
        kwargs.update(
            {
                "lanes": tensors["lanes"],
                "posteriors": tensors["posteriors"],
                "gamma": tensors["gamma"],
                "num_lanes": num_lanes,
                "chunk_size": chunk_size,
                "num_gauss": num_gauss,
                "ldp": ldp,
                "stridep": chunk_size * ldp,
                "strideg": num_gauss,
                "post_scale": float(p["post_scale"]),
            }
        )
        return kwargs

    if kind == "batched_initialize_channels":
        num_lanes = int(p["num_lanes"])
        num_gauss = int(p["num_gauss"])
        feat_dim = int(p["feat_dim"])
        kwargs.update(
            {
                "lanes": tensors["lanes"],
                "gamma": tensors["gamma"],
                "X": tensors["X"],
                "num_lanes": num_lanes,
                "num_gauss": num_gauss,
                "feat_dim": feat_dim,
                "strideg": int(p["strideg"]),
                "stridex": int(p["stridex"]),
            }
        )
        return kwargs

    if kind == "batched_apply_and_update_stash":
        num_lanes = int(p["num_lanes"])
        num_gauss = int(p["num_gauss"])
        feat_dim = int(p["feat_dim"])
        kwargs.update(
            {
                "lanes": tensors["lanes"],
                "gamma": tensors["gamma"],
                "gamma_stash": tensors["gamma_stash"],
                "X": tensors["X"],
                "X_stash": tensors["X_stash"],
                "num_lanes": num_lanes,
                "num_gauss": num_gauss,
                "feat_dim": feat_dim,
                "strideg": int(p["strideg"]),
                "stridex": int(p["stridex"]),
                "lds": int(p["lds"]),
                "strides": int(p["strides"]),
            }
        )
        return kwargs

    raise ValueError(f"Unsupported kind: {kind}")


def _restore_case_kwargs(case: dict[str, Any], tensors: dict[str, np.ndarray], prefix: str) -> dict[str, Any]:
    kind = str(case["kind"])
    p = dict(case.get("params", {}))
    kwargs: dict[str, Any] = {"kind": kind}

    if kind == "square_matrix":
        chunk_frames = int(p["chunk_frames"])
        num_cols = int(p["num_cols"])
        num_lanes = int(p["num_lanes"])
        ldf = num_cols
        lds = num_cols
        kwargs.update(
            {
                "feats": torch.from_numpy(tensors[f"{prefix}::feats"]).to(replay_device()),
                "feats_sq": torch.from_numpy(tensors[f"{prefix}::feats_sq"]).to(replay_device()),
                "chunk_frames": chunk_frames,
                "num_cols": num_cols,
                "num_lanes": num_lanes,
                "ldf": ldf,
                "lds": lds,
                "stridef": chunk_frames * ldf,
                "strides": chunk_frames * lds,
                "in_place": bool(p.get("in_place", False)),
            }
        )
        return kwargs

    if kind == "zero_invalid_posteriors":
        num_lanes = int(p["num_lanes"])
        chunk_size = int(p["chunk_size"])
        num_gauss = int(p["num_gauss"])
        right = int(p["right"])
        ldp = num_gauss
        kwargs.update(
            {
                "lanes": torch.from_numpy(tensors[f"{prefix}::lanes"]).to(replay_device()),
                "posteriors": torch.from_numpy(tensors[f"{prefix}::posteriors"]).to(replay_device()),
                "num_lanes": num_lanes,
                "chunk_size": chunk_size,
                "num_gauss": num_gauss,
                "right": right,
                "ldp": ldp,
                "stridep": chunk_size * ldp,
            }
        )
        return kwargs

    if kind == "splice_features":
        num_lanes = int(p["num_lanes"])
        chunk_size = int(p["chunk_size"])
        feat_dim = int(p["feat_dim"])
        left = int(p["left"])
        right = int(p["right"])
        ssize = left + right
        size = ssize + 1
        ldi = feat_dim
        ldst = max(feat_dim, 1)
        ldo = size * feat_dim
        kwargs.update(
            {
                "lanes": torch.from_numpy(tensors[f"{prefix}::lanes"]).to(replay_device()),
                "feats_in": torch.from_numpy(tensors[f"{prefix}::feats_in"]).to(replay_device()),
                "feats_stash": torch.from_numpy(tensors[f"{prefix}::feats_stash"]).to(replay_device()),
                "feats_out": torch.from_numpy(tensors[f"{prefix}::feats_out"]).to(replay_device()),
                "num_lanes": num_lanes,
                "chunk_size": chunk_size,
                "feat_dim": feat_dim,
                "left": left,
                "right": right,
                "ldi": ldi,
                "stridei": chunk_size * ldi,
                "ldst": ldst,
                "stridest": max(ssize, 1) * ldst,
                "ldo": ldo,
                "strideo": chunk_size * ldo,
            }
        )
        return kwargs

    if kind == "stash_feats":
        chunk_size = int(p["chunk_size"])
        # Use the restored bundle's actual width; historical bundles for this
        # case contain four columns although current metadata uses 32.
        feat_dim = int(tensors[f"{prefix}::feats"].shape[-1])
        left = int(p["left"])
        right = int(p["right"])
        ssize = left + right
        num_lanes = int(p["num_lanes"])
        ldf = feat_dim
        lds = feat_dim
        kwargs.update(
            {
                "lanes": torch.from_numpy(tensors[f"{prefix}::lanes"]).to(replay_device()),
                "feats": torch.from_numpy(tensors[f"{prefix}::feats"]).to(replay_device()),
                "stash": torch.from_numpy(tensors[f"{prefix}::stash"]).to(replay_device()),
                "chunk_size": chunk_size,
                "feat_dim": feat_dim,
                "ssize": ssize,
                "num_lanes": num_lanes,
                "ldf": ldf,
                "stridef": chunk_size * ldf,
                "lds": lds,
                "strides": ssize * lds,
            }
        )
        return kwargs

    if kind == "update_linear_and_quadratic_terms":
        num_lanes = int(p["num_lanes"])
        ivector_dim = int(p["ivector_dim"])
        ldq = int(p["ldq"])
        kwargs.update(
            {
                "lanes": torch.from_numpy(tensors[f"{prefix}::lanes"]).to(replay_device()),
                "quadratic": torch.from_numpy(tensors[f"{prefix}::quadratic"]).to(replay_device()),
                "linear": torch.from_numpy(tensors[f"{prefix}::linear"]).to(replay_device()),
                "num_lanes": num_lanes,
                "ivector_dim": ivector_dim,
                "prior_offset": float(p["prior_offset"]),
                "posterior_scale": float(p["posterior_scale"]),
                "max_count": int(p["max_count"]),
                "ldq": ldq,
                "strideq": ivector_dim * ldq,
                "stridel": ivector_dim,
            }
        )
        return kwargs

    if kind == "batched_compute_linear_term":
        num_lanes = int(p["num_lanes"])
        num_gauss = int(p["num_gauss"])
        feat_dim = int(p["feat_dim"])
        ivector_dim = int(p["ivector_dim"])
        kwargs.update(
            {
                "sigma": torch.from_numpy(tensors[f"{prefix}::sigma"]).to(replay_device()),
                "X": torch.from_numpy(tensors[f"{prefix}::X"]).to(replay_device()),
                "linear": torch.from_numpy(tensors[f"{prefix}::linear"]).to(replay_device()),
                "num_lanes": num_lanes,
                "num_gauss": num_gauss,
                "feat_dim": feat_dim,
                "ivector_dim": ivector_dim,
                "lds": int(p["lds"]),
                "ldx": int(p["ldx"]),
                "stridex": num_gauss * int(p["ldx"]),
                "stridel": ivector_dim,
            }
        )
        return kwargs

    if kind == "batched_convert_sp_to_dense":
        num_lanes = int(p["num_lanes"])
        n = int(p["n"])
        lda = int(p["lda"])
        kwargs.update(
            {
                "lanes": torch.from_numpy(tensors[f"{prefix}::lanes"]).to(replay_device()),
                "A_sp": torch.from_numpy(tensors[f"{prefix}::A_sp"]).to(replay_device()),
                "A": torch.from_numpy(tensors[f"{prefix}::A"]).to(replay_device()),
                "num_lanes": num_lanes,
                "n": n,
                "lda": lda,
                "strides": n * (n + 1) // 2,
                "stridea": n * lda,
            }
        )
        return kwargs

    if kind == "batched_sum_posteriors":
        num_lanes = int(p["num_lanes"])
        chunk_size = int(p["chunk_size"])
        num_gauss = int(p["num_gauss"])
        ldp = int(p["ldp"])
        kwargs.update(
            {
                "lanes": torch.from_numpy(tensors[f"{prefix}::lanes"]).to(replay_device()),
                "posteriors": torch.from_numpy(tensors[f"{prefix}::posteriors"]).to(replay_device()),
                "gamma": torch.from_numpy(tensors[f"{prefix}::gamma"]).to(replay_device()),
                "num_lanes": num_lanes,
                "chunk_size": chunk_size,
                "num_gauss": num_gauss,
                "ldp": ldp,
                "stridep": chunk_size * ldp,
                "strideg": num_gauss,
                "post_scale": float(p["post_scale"]),
            }
        )
        return kwargs

    if kind == "batched_initialize_channels":
        num_lanes = int(p["num_lanes"])
        num_gauss = int(p["num_gauss"])
        feat_dim = int(p["feat_dim"])
        kwargs.update(
            {
                "lanes": torch.from_numpy(tensors[f"{prefix}::lanes"]).to(replay_device()),
                "gamma": torch.from_numpy(tensors[f"{prefix}::gamma"]).to(replay_device()),
                "X": torch.from_numpy(tensors[f"{prefix}::X"]).to(replay_device()),
                "num_lanes": num_lanes,
                "num_gauss": num_gauss,
                "feat_dim": feat_dim,
                "strideg": int(p["strideg"]),
                "stridex": int(p["stridex"]),
            }
        )
        return kwargs

    if kind == "batched_apply_and_update_stash":
        num_lanes = int(p["num_lanes"])
        num_gauss = int(p["num_gauss"])
        feat_dim = int(p["feat_dim"])
        kwargs.update(
            {
                "lanes": torch.from_numpy(tensors[f"{prefix}::lanes"]).to(replay_device()),
                "gamma": torch.from_numpy(tensors[f"{prefix}::gamma"]).to(replay_device()),
                "gamma_stash": torch.from_numpy(tensors[f"{prefix}::gamma_stash"]).to(replay_device()),
                "X": torch.from_numpy(tensors[f"{prefix}::X"]).to(replay_device()),
                "X_stash": torch.from_numpy(tensors[f"{prefix}::X_stash"]).to(replay_device()),
                "num_lanes": num_lanes,
                "num_gauss": num_gauss,
                "feat_dim": feat_dim,
                "strideg": int(p["strideg"]),
                "stridex": int(p["stridex"]),
                "lds": int(p["lds"]),
                "strides": int(p["strides"]),
            }
        )
        return kwargs

    raise ValueError(f"Unsupported kind: {kind}")


def _pack_outputs(*tensors: torch.Tensor) -> torch.Tensor:
    return torch.cat([tensor.contiguous().reshape(-1) for tensor in tensors])
