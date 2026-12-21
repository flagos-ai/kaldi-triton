"""CUDA baseline generation and Triton replay for batched_spectral."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from core.baseline_bundle import load_bundle, save_bundle
from baseline_compare._shared import invoke_operator, prepare_replay_context, replay_device
from operators.batched_spectral import (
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
        rtol = float(case.get("rtol", 1e-3))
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
        "module": "batched_spectral",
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

    if kind == "power_spectrum":
        total_rows = int(p["total_rows"])
        row_length = int(p["row_length"])
        kwargs.update(
            {
                "A_in": tensors["A_in"],
                "A_out": tensors["A_out"],
                "total_rows": total_rows,
                "max_chunk_frames": total_rows,
                "num_lanes": 1,
                "row_length": row_length,
                "ldi": row_length + 2,
                "ldo": row_length // 2 + 1,
            }
        )
        return kwargs

    if kind == "update_stash":
        kwargs.update(
            {
                "lanes": tensors["lanes"],
                "num_lanes": int(p["num_lanes"]),
                "wave": tensors["wave"],
                "ldw": int(p["ldw"]),
                "stash": tensors["stash"],
                "num_stash": int(p["num_stash"]),
                "lds": int(p["num_stash"]),
            }
        )
        return kwargs

    if kind == "dot_log":
        max_chunk_frames = int(p["max_chunk_frames"])
        num_lanes = int(p["num_lanes"])
        frame_length = int(p["frame_length"])
        kwargs.update(
            {
                "signal_frame": tensors["signal_frame"],
                "signal_log_energy": tensors["signal_log_energy"],
                "max_chunk_frames": max_chunk_frames,
                "num_lanes": num_lanes,
                "frame_length": frame_length,
                "lds": frame_length,
                "lde": max_chunk_frames,
            }
        )
        return kwargs

    if kind == "apply_lifter":
        num_lanes = int(p["num_lanes"])
        max_chunk_frames = int(p["max_chunk_frames"])
        num_cols = int(p["num_cols"])
        kwargs.update(
            {
                "lanes": tensors["lanes"],
                "num_lanes": num_lanes,
                "max_chunk_frames": max_chunk_frames,
                "num_cols": num_cols,
                "cepstral_lifter": float(p["cepstral_lifter"]),
                "energy_floor": float(p["energy_floor"]),
                "log_energy": tensors["log_energy"],
                "ldl": max_chunk_frames,
                "lifter_coeffs": tensors["lifter_coeffs"],
                "features": tensors["features"],
                "ldf": int(p["ldf"]),
            }
        )
        return kwargs

    if kind == "mel_banks":
        num_lanes = int(p["num_lanes"])
        max_chunk_frames = int(p["max_chunk_frames"])
        num_bins = int(p["num_bins"])
        kwargs.update(
            {
                "lanes": tensors["lanes"],
                "num_lanes": num_lanes,
                "max_chunk_frames": max_chunk_frames,
                "feats": tensors["feats"],
                "mels": tensors["mels"],
                "offsets": tensors["offsets"],
                "sizes": tensors["sizes"],
                "vecs_flat": tensors["vecs_flat"],
                "vec_offsets": tensors["vec_offsets"],
                "num_bins": num_bins,
                "energy_floor": float(p["energy_floor"]),
                "ldf": int(p["ldf"]),
                "ldm": num_bins,
            }
        )
        return kwargs

    if kind == "process_window":
        num_lanes = int(p["num_lanes"])
        max_chunk_frames = int(p["max_chunk_frames"])
        frame_length = int(p["frame_length"])
        kwargs.update(
            {
                "lanes": tensors["lanes"],
                "num_lanes": num_lanes,
                "max_chunk_frames": max_chunk_frames,
                "frame_length": frame_length,
                "dither": float(p["dither"]),
                "energy_floor": float(p["energy_floor"]),
                "preemph_coeff": float(p["preemph_coeff"]),
                "log_energy": tensors["log_energy"],
                "lde": max_chunk_frames,
                "windowing": tensors["windowing"],
                "tmp_windows": tensors["tmp_windows"],
                "ldt": frame_length + 2,
                "windows": tensors["windows"],
                "ldw": frame_length,
            }
        )
        return kwargs

    if kind == "extract_window":
        max_chunk_frames = int(p["max_chunk_frames"])
        frame_length_padded = int(p["frame_length_padded"])
        wave_length = int(p["wave_length"])
        ssize = int(p["ssize"])
        kwargs.update(
            {
                "lanes": tensors["lanes"],
                "num_lanes": int(p["num_lanes"]),
                "max_chunk_frames": max_chunk_frames,
                "frame_shift": int(p["frame_shift"]),
                "frame_length": int(p["frame_length"]),
                "frame_length_padded": frame_length_padded,
                "window_size": int(p["window_size"]),
                "wave": tensors["wave"],
                "ldw": wave_length,
                "windows": tensors["windows"],
                "wlda": frame_length_padded,
                "stash": tensors["stash"],
                "ssize": ssize,
                "lds": ssize,
            }
        )
        return kwargs

    raise ValueError(f"Unsupported kind: {kind}")


def _restore_case_kwargs(case: dict[str, Any], tensors: dict[str, np.ndarray], prefix: str) -> dict[str, Any]:
    # Re-hydrate tensors and derive stride params from stored shapes + params.
    kind = str(case["kind"])
    params = dict(case["params"])
    spec_like = type("SpecLike", (), {"kind": kind, "params": params})

    restored: dict[str, torch.Tensor] = {}
    for k in tensors:
        if not k.startswith(prefix + "::"):
            continue
        key = k.split("::", 2)[-1]
        if key == "expected":
            continue
        restored[key] = torch.from_numpy(tensors[k]).to(replay_device())

    return _build_operator_kwargs(spec_like, restored)
