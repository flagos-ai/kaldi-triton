"""Generate a portable tensor bundle for the native CUDA decoder fixtures.

The native C++ harness owns the decoder ABI buffers, so its baseline is not a
PyTorch tensor tree like the regular ``cuda_decoder`` bundle.  We still store
the deterministic fixture contract and canonical output digest as uint8
arrays in ``tensors.npz``.  Replay can therefore validate the exact native
fixture on a platform that has the harness, while the metadata remains a
normal shared-baseline bundle for archiving and transport.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from core.baseline_bundle import save_bundle


def _source_baseline_dir() -> Path:
    # .../kernel-test/cuda-baseline-generate/modules -> .../kernel-test
    return Path(__file__).resolve().parents[2] / "cuda-baseline" / "cuda_decoder_cuda"


def _load_manifest(name: str) -> dict[str, Any]:
    path = _source_baseline_dir() / name
    if not path.exists():
        raise FileNotFoundError(f"native CUDA manifest is missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _tensor(value: str) -> np.ndarray:
    return np.frombuffer(value.encode("ascii"), dtype=np.uint8).copy()


def _graph_tensors(frames: int = 50, pdfs: int = 32) -> dict[str, np.ndarray]:
    """Return the exact portable representation consumed by the API flow.

    This mirrors ``MakeGraph`` in ``cuda-decoder-api-benchmark.cc``.  Keeping
    the graph in the bundle (rather than only in a JSON manifest) lets a
    replay on another platform reconstruct and validate the complete input.
    """
    arcs: list[list[int]] = []
    weights: list[float] = []
    for frame in range(frames):
        label = 1 + frame % (pdfs - 1)
        state = 3 * frame
        arcs.extend(
            [
                [state, 0, 0, state + 1],
                [state, 0, 0, state + 2],
                [state + 1, label, 100 + frame, state + 3],
                [state + 2, label, 100 + frame, state + 3],
            ]
        )
        weights.extend([0.125, 0.5, 0.25, 0.75])
    final_weights = np.full(3 * frames + 1, np.inf, dtype=np.float32)
    final_weights[3 * frames] = 0.125
    return {
        "fst_arcs_i32": np.asarray(arcs, dtype=np.int32),
        "fst_arc_weights_f32": np.asarray(weights, dtype=np.float32),
        "fst_final_weights_f32": final_weights,
    }


def _fnv1a_i32(values: list[int]) -> str:
    digest = 0xCBF29CE484222325
    for value in np.asarray(values, dtype="<i4").tobytes():
        digest ^= value
        digest = (digest * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f"{digest:016x}"


def _case_record(case: dict[str, Any], kind: str, input_key: str, expected_key: str) -> dict[str, Any]:
    return {
        "id": case["case_id"] if kind == "native_kernel" else case["workload"],
        "kind": kind,
        "input_keys": [input_key],
        "expected_key": expected_key,
        "input_checksum_fnv1a64": case.get("input_checksum_fnv1a64"),
        "expected_output_checksum_fnv1a64": case["output_checksum_fnv1a64"],
        "output_checksum_kind": case.get("output_checksum_kind", "canonical_output_checksum"),
        "fixture_version": case.get("fixture_version", "layered_branch_merge_v1"),
        "atol": 0.0,
        "rtol": 0.0,
    }


def generate_cuda_baseline_bundle(
    output_dir: str | Path,
    seed: int = 42,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Build the native decoder bundle from the reviewed CUDA manifests."""

    kernel = _load_manifest("native_cuda_manifest.json")
    api = _load_manifest("native_api_cuda_manifest.json")
    tensors: dict[str, np.ndarray] = {}
    cases: list[dict[str, Any]] = []

    for item in kernel["cases"]:
        case_id = item["case_id"]
        prefix = f"case::{case_id}"
        projection = np.asarray(item["input_projection_i32"], dtype=np.int32)
        expected = np.asarray(item["output_projection_i32"], dtype=np.int32)
        tensors[f"{prefix}::input_projection_i32"] = projection
        tensors[f"{prefix}::input_contract_u8"] = _tensor(
            json.dumps(
                {"case_id": case_id, "fixture_version": item["fixture_version"], "input_checksum_fnv1a64": item["input_checksum_fnv1a64"]},
                sort_keys=True,
                separators=(",", ":"),
            )
        )
        tensors[f"{prefix}::expected_output_projection_i32"] = expected
        record = _case_record(item, "native_kernel", "input_projection_i32", "expected_output_projection_i32")
        record["input_keys"] = ["input_projection_i32", "input_contract_u8"]
        record["expected_output_checksum_fnv1a64"] = _fnv1a_i32(expected.tolist())
        cases.append(record)

    for item in api["workloads"]:
        workload = item["workload"]
        prefix = f"api::{workload}"
        frames, lanes, pdfs = 50, 1, 32
        likes = np.asarray(
            [-((r * 7 + p * 3) % 31) / 16.0 for r in range(frames * lanes) for p in range(pdfs)],
            dtype=np.float32,
        ).reshape(frames * lanes, pdfs)
        graph = _graph_tensors(frames, pdfs)
        tensors[f"{prefix}::likelihoods_f32"] = likes
        for key, value in graph.items():
            tensors[f"{prefix}::{key}"] = value
        tensors[f"{prefix}::input_contract_u8"] = _tensor(
            json.dumps(
                {"workload": workload, "fixture_version": api["fixture_version"], "input_checksum_fnv1a64": api["input_checksum_fnv1a64"]},
                sort_keys=True,
                separators=(",", ":"),
            )
        )
        tensors[f"{prefix}::expected_output_checksum_u8"] = _tensor(item["output_checksum_fnv1a64"])
        tensors[f"{prefix}::expected_canonical_best_path_u8"] = _tensor(item["expected_canonical_best_path"])
        record = _case_record(
            {**item, "input_checksum_fnv1a64": api["input_checksum_fnv1a64"], "fixture_version": api["fixture_version"]},
            "native_api",
            "likelihoods_f32",
            "expected_output_checksum_u8",
        )
        record["input_shape"] = list(likes.shape)
        record["input_keys"] = [
            "likelihoods_f32",
            "input_contract_u8",
            "fst_arcs_i32",
            "fst_arc_weights_f32",
            "fst_final_weights_f32",
        ]
        record["expected_canonical_best_path_key"] = "expected_canonical_best_path_u8"
        cases.append(record)

    metadata = {
        "schema_version": "1.0",
        "module": "cuda_decoder_native",
        "backend": "cuda",
        "format": "metadata.json + tensors.npz",
        "seed": seed,
        "fixture_version": "cuda_decoder_l1_fixture_v1 + layered_branch_merge_v1",
        "source_manifests": ["native_cuda_manifest.json", "native_api_cuda_manifest.json"],
        "cases": cases,
        "replay_contract": "Execute the native C++ harness with the recorded case/workload and compare input and canonical output checksums.",
    }
    save_bundle(output_dir, metadata, tensors)
    return metadata, tensors
