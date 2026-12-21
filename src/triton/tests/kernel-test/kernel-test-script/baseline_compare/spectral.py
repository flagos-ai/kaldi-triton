"""CUDA baseline generation and Triton replay for spectral."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from core.baseline_bundle import load_bundle, save_bundle
from baseline_compare._shared import invoke_operator, prepare_replay_context, replay_device
from operators.spectral import (
    DEFAULT_CASE_SPECS,
    ensure_cuda,
    make_case_tensors,
    reconstruct_strided_matrix,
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
        op = str(case["op"])
        params = dict(case.get("params", {}))
        restored = _restore_case_tensors(op, params, tensors, prefix)
        kwargs = _build_operator_kwargs(op, params, restored)
        expected = torch.from_numpy(tensors[f"{prefix}::expected"])
        got = invoke_operator(run_operator, backend, runtime_device, **kwargs).cpu()

        atol = float(case.get("atol", 1e-4))
        rtol = float(case.get("rtol", 1e-4))
        passed = torch.allclose(got.to(expected.dtype), expected, atol=atol, rtol=rtol)
        max_diff = float((got.to(expected.dtype) - expected).abs().max().item())

        case_results.append(
            {
                "id": case["id"],
                "description": case["description"],
                "passed": passed,
                "max_diff": max_diff,
                "input_keys": list(case.get("input_keys", [])),
                "expected_key": "expected",
                "note": f"op={op}; atol={atol:.1e}; rtol={rtol:.1e}",
            }
        )
        if passed:
            total_passed += 1
        else:
            total_failed += 1

    return {
        "module": "spectral",
        "baseline_backend": metadata["backend"],
        "case_results": case_results,
        "passed_count": total_passed,
        "failed_count": total_failed,
        "case_count": len(case_results),
        "status": "passed" if total_failed == 0 else "failed",
    }


def _build_operator_kwargs(op: str, params: dict[str, Any], tensors: dict[str, torch.Tensor]) -> dict[str, Any]:
    kwargs: dict[str, Any] = {"op": op}
    if op == "power_spectrum":
        kwargs.update(
            {
                "A_in": tensors["A_in"],
                "A_out": tensors["A_out"],
                "num_rows": int(params["num_rows"]),
                "row_length": int(params["row_length"]),
                "ldi": int(params["ldi"]),
                "ldo": int(params["ldo"]),
                "use_power": bool(params.get("use_power", True)),
            }
        )
        return kwargs
    if op == "dot_log":
        kwargs.update(
            {
                "signal_frame": tensors["signal_frame"],
                "signal_log_energy": tensors["signal_log_energy"],
                "num_frames": int(params["num_frames"]),
                "frame_length": int(params["frame_length"]),
                "lds": int(params["lds"]),
            }
        )
        return kwargs
    if op == "apply_lifter_and_floor_energy":
        kwargs.update(
            {
                "features": tensors["features"],
                "lifter_coeffs": tensors["lifter_coeffs"],
                "log_energy": tensors["log_energy"],
                "num_frames": int(params["num_frames"]),
                "num_cols": int(params["num_cols"]),
                "ldf": int(params["ldf"]),
                "frame_length": int(params["num_cols"]),
                "cepstral_lifter": float(params["cepstral_lifter"]),
                "use_energy": bool(params["use_energy"]),
                "energy_floor": float(params["energy_floor"]),
            }
        )
        return kwargs
    if op == "process_window":
        kwargs.update(
            {
                "windows": tensors["windows"],
                "tmp_windows": tensors["tmp_windows"],
                "windowing": tensors["windowing"],
                "log_energy": tensors["log_energy"],
                "num_frames": int(params["num_frames"]),
                "frame_length": int(params["frame_length"]),
                "ldw": int(params["ldw"]),
                "ldt": int(params["ldt"]),
                "dither": float(params["dither"]),
                "energy_floor": float(params["energy_floor"]),
                "remove_dc_offset": bool(params["remove_dc_offset"]),
                "preemph_coeff": float(params["preemph_coeff"]),
                "need_raw_log_energy": bool(params["need_raw_log_energy"]),
            }
        )
        return kwargs
    if op == "extract_window":
        kwargs.update(
            {
                "wave": tensors["wave"],
                "wave_batched": tensors["wave_batched"],
                "windows": tensors["windows"],
                "stash": tensors["stash"],
                "num_frames": int(params["num_frames"]),
                "frame_shift": int(params["frame_shift"]),
                "frame_length": int(params["frame_length"]),
                "frame_length_padded": int(params["frame_length_padded"]),
                "window_size": int(params["window_size"]),
                "snip_edges": bool(params["snip_edges"]),
                "sample_offset": int(params["sample_offset"]),
                "wave_dim": int(params["wave_dim"]),
                "ldw": int(params["ldw"]),
                "wlda": int(params["wlda"]),
            }
        )
        return kwargs
    if op == "mel_banks_compute":
        kwargs.update(
            {
                "feats": tensors["feats"], "mels": tensors["mels"],
                "offsets": tensors["offsets"], "sizes": tensors["sizes"],
                "vecs_flat": tensors["vecs_flat"], "vec_offsets": tensors["vec_offsets"],
                "num_frames": int(params["num_frames"]), "num_bins": int(params["num_bins"]),
                "energy_floor": float(params["energy_floor"]), "ldf": int(params["ldf"]),
                "ldm": int(params["ldm"]), "use_log": bool(params["use_log"]),
            }
        )
        return kwargs
    raise ValueError(f"Unsupported op: {op}")


def _restore_case_tensors(op: str, params: dict[str, Any], tensors: dict[str, np.ndarray], prefix: str) -> dict[str, torch.Tensor]:
    restored: dict[str, torch.Tensor] = {}
    if op == "power_spectrum":
        restored["A_in"] = torch.from_numpy(tensors[f"{prefix}::A_in"]).to(replay_device())
        restored["A_out"] = torch.from_numpy(tensors[f"{prefix}::A_out"]).to(replay_device())
        return restored
    if op == "dot_log":
        restored["signal_frame"] = reconstruct_strided_matrix(
            torch.from_numpy(tensors[f"{prefix}::signal_frame"]).to(replay_device()),
            rows=int(params["num_frames"]),
            cols=int(params["frame_length"]),
            stride=int(params["lds"]),
        )
        restored["signal_log_energy"] = torch.from_numpy(tensors[f"{prefix}::signal_log_energy"]).to(replay_device())
        return restored
    if op == "apply_lifter_and_floor_energy":
        restored["features"] = reconstruct_strided_matrix(
            torch.from_numpy(tensors[f"{prefix}::features"]).to(replay_device()),
            rows=int(params["num_frames"]),
            cols=int(params["num_cols"]),
            stride=int(params["ldf"]),
        )
        restored["lifter_coeffs"] = torch.from_numpy(tensors[f"{prefix}::lifter_coeffs"]).to(replay_device())
        restored["log_energy"] = torch.from_numpy(tensors[f"{prefix}::log_energy"]).to(replay_device())
        return restored
    if op == "process_window":
        restored["windows"] = reconstruct_strided_matrix(
            torch.from_numpy(tensors[f"{prefix}::windows"]).to(replay_device()),
            rows=int(params["num_frames"]),
            cols=int(params["frame_length"]),
            stride=int(params["ldw"]),
        )
        restored["tmp_windows"] = torch.from_numpy(tensors[f"{prefix}::tmp_windows"]).to(replay_device())
        restored["windowing"] = torch.from_numpy(tensors[f"{prefix}::windowing"]).to(replay_device())
        restored["log_energy"] = torch.from_numpy(tensors[f"{prefix}::log_energy"]).to(replay_device())
        return restored
    if op == "extract_window":
        restored["wave"] = torch.from_numpy(tensors[f"{prefix}::wave"]).to(replay_device())
        restored["wave_batched"] = torch.from_numpy(tensors[f"{prefix}::wave_batched"]).to(replay_device())
        restored["windows"] = torch.from_numpy(tensors[f"{prefix}::windows"]).to(replay_device())
        restored["stash"] = torch.from_numpy(tensors[f"{prefix}::stash"]).to(replay_device())
        return restored
    if op == "mel_banks_compute":
        for name in ("feats", "mels", "offsets", "sizes", "vecs_flat", "vec_offsets"):
            restored[name] = torch.from_numpy(tensors[f"{prefix}::{name}"]).to(replay_device())
        return restored
    raise ValueError(f"Unsupported op: {op}")


def _output_key(op: str) -> str:
    if op == "power_spectrum":
        return "A_out"
    if op == "dot_log":
        return "signal_log_energy"
    if op == "apply_lifter_and_floor_energy":
        return "features"
    if op == "process_window":
        return "windows+log_energy"
    if op == "extract_window":
        return "windows"
    if op == "mel_banks_compute":
        return "mels"
    raise ValueError(f"Unsupported op: {op}")
