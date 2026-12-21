"""Replay and integrity-check the native decoder tensor baseline bundle."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from core.baseline_bundle import load_bundle


_REPO_ROOT = Path(__file__).resolve().parents[6]


def _digest(value: np.ndarray) -> str:
    return hashlib.sha256(value.astype(np.uint8, copy=False).tobytes()).hexdigest()


def _fnv1a_i32(values: np.ndarray) -> str:
    digest = 0xCBF29CE484222325
    for value in values.astype("<i4", copy=False).tobytes():
        digest ^= value
        digest = (digest * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f"{digest:016x}"


def _expected_api_graph(frames: int = 50, pdfs: int = 32) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    arcs: list[list[int]] = []
    weights: list[float] = []
    for frame in range(frames):
        label = 1 + frame % (pdfs - 1)
        state = 3 * frame
        arcs.extend(
            [[state, 0, 0, state + 1], [state, 0, 0, state + 2],
             [state + 1, label, 100 + frame, state + 3],
             [state + 2, label, 100 + frame, state + 3]]
        )
        weights.extend([0.125, 0.5, 0.25, 0.75])
    finals = np.full(3 * frames + 1, np.inf, dtype=np.float32)
    finals[-1] = 0.125
    return (np.asarray(arcs, dtype=np.int32), np.asarray(weights, dtype=np.float32), finals)


def replay_triton_against_baseline(
    bundle_dir: str | Path,
    backend: str = "triton",
    runtime_device: str | None = None,
) -> dict[str, Any]:
    """Validate every native fixture contract and canonical expected output.

    Native decoder execution is intentionally not emulated by a Python tensor
    operator.  This replay verifies that the transportable ``tensors.npz``
    bundle is complete, deterministic, and internally consistent; the native
    C++ benchmark consumes the same contract on CUDA/Triton-capable hosts.
    """

    del runtime_device
    metadata, tensors = load_bundle(bundle_dir)
    if metadata.get("module") != "cuda_decoder_native":
        raise ValueError("native decoder replay requires module=cuda_decoder_native")
    if backend not in {"cuda", "triton"}:
        raise ValueError(f"unsupported native decoder replay backend: {backend}")

    results = []
    execute_native = os.environ.get("KALDI_NATIVE_BASELINE_REPLAY", "").lower() in {"1", "true", "yes"}
    kernel_binary = _REPO_ROOT / "src" / "cudafeatbin" / "cuda-decoder-kernel-benchmark"
    api_binary = _REPO_ROOT / "src" / "cudafeatbin" / "cuda-decoder-api-benchmark"
    native_outputs: dict[str, dict[str, Any]] = {}
    if execute_native and api_binary.exists():
        with tempfile.TemporaryDirectory(prefix="cuda-decoder-baseline-") as tmp:
            output = Path(tmp) / "api.json"
            env = os.environ.copy()
            env["KALDI_KERNEL_BACKEND"] = backend
            proc = subprocess.run(
                [str(api_binary), "--output", str(output), "--warmup", "0", "--repeat", "1"],
                cwd=str(api_binary.parent), env=env, text=True, capture_output=True, check=False,
            )
            if proc.returncode == 0:
                payload = json.loads(output.read_text(encoding="utf-8"))
                for workload in payload.get("workloads", []):
                    samples = [sample for sample in workload.get("samples", []) if not sample.get("warmup")]
                    if samples:
                        native_outputs[workload["workload"]] = {
                            "input_checksum_fnv1a64": payload.get("input", {}).get("input_checksum_fnv1a64"),
                            "output_checksum_fnv1a64": samples[0].get("output_checksum_fnv1a64"),
                            "canonical_best_path": samples[0].get("canonical_best_path"),
                            "validated": all(sample.get("validated") for sample in samples),
                        }

    for case in metadata.get("cases", []):
        case_id = str(case["id"])
        prefix = "api" if case.get("kind") == "native_api" else "case"
        input_key = f"{prefix}::{case_id}::{case['input_keys'][0]}"
        contract_key = f"{prefix}::{case_id}::input_contract_u8"
        expected_key = f"{prefix}::{case_id}::{case['expected_key']}"
        passed = True
        reason = ""
        input_tensor_keys = [f"{prefix}::{case_id}::{key}" for key in case.get("input_keys", [])]
        canonical_key = f"api::{case_id}::{case.get('expected_canonical_best_path_key', 'expected_canonical_best_path_u8')}"
        required = [*input_tensor_keys, expected_key, contract_key]
        if case.get("kind") == "native_api":
            required.append(canonical_key)
        missing = [key for key in required if key not in tensors]
        if missing:
            passed = False
            reason = f"missing tensor keys: {', '.join(missing)}"
        else:
            if case.get("kind") == "native_kernel":
                expected = tensors[expected_key]
                expected_checksum = case.get("expected_output_checksum_fnv1a64")
                passed = _fnv1a_i32(expected) == expected_checksum and tensors[input_key].dtype == np.dtype("int32")
            else:
                expected = bytes(tensors[expected_key].astype(np.uint8)).decode("ascii")
                expected_checksum = expected
                canonical = bytes(tensors[canonical_key].astype(np.uint8)).decode("ascii")
                # Validate all serialized API inputs, not just the likelihood
                # matrix.  These shapes are the MakeGraph(50, 32) contract.
                likes = tensors[input_key]
                arcs = tensors[f"api::{case_id}::fst_arcs_i32"]
                arc_weights = tensors[f"api::{case_id}::fst_arc_weights_f32"]
                final_weights = tensors[f"api::{case_id}::fst_final_weights_f32"]
                expected_arcs, expected_arc_weights, expected_final_weights = _expected_api_graph()
                expected_likes = np.asarray(
                    [-((row * 7 + pdf * 3) % 31) / 16.0 for row in range(50) for pdf in range(32)],
                    dtype=np.float32,
                ).reshape(50, 32)
                shape_ok = (
                    likes.dtype == np.dtype("float32")
                    and tuple(likes.shape) == tuple(case.get("input_shape", [50, 32]))
                    and arcs.dtype == np.dtype("int32")
                    and tuple(arcs.shape) == (200, 4)
                    and arc_weights.dtype == np.dtype("float32")
                    and tuple(arc_weights.shape) == (200,)
                    and final_weights.dtype == np.dtype("float32")
                    and tuple(final_weights.shape) == (151,)
                    and np.isinf(final_weights[:-1]).all()
                    and np.isclose(final_weights[-1], 0.125)
                )
                graph_ok = (
                    np.array_equal(likes, expected_likes)
                    and
                    np.array_equal(arcs, expected_arcs)
                    and np.array_equal(arc_weights, expected_arc_weights)
                    and np.array_equal(final_weights, expected_final_weights)
                )
                passed = expected == case.get("expected_output_checksum_fnv1a64") and bool(canonical) and shape_ok and graph_ok
            contract = json.loads(bytes(tensors[contract_key].astype(np.uint8)).decode("ascii"))
            passed = passed and contract.get("input_checksum_fnv1a64") == case.get("input_checksum_fnv1a64")
            if not passed:
                reason = "contract or canonical output checksum mismatch"
            if execute_native:
                native = native_outputs.get(case_id)
                if case.get("kind") == "native_kernel" and kernel_binary.exists():
                    with tempfile.TemporaryDirectory(prefix="cuda-decoder-kernel-baseline-") as tmp:
                        output = Path(tmp) / "case.json"
                        env = os.environ.copy()
                        env["KALDI_KERNEL_BACKEND"] = backend
                        proc = subprocess.run(
                            [str(kernel_binary), "--case-id", case_id, "--output", str(output), "--warmup", "0", "--repeat", "1"],
                            cwd=str(kernel_binary.parent), env=env, text=True, capture_output=True, check=False,
                        )
                        if proc.returncode == 0:
                            native = json.loads(output.read_text(encoding="utf-8"))
                if native is None:
                    passed = False
                    reason = "native execution requested but executable/output is unavailable"
                else:
                    canonical_key = f"api::{case_id}::{case.get('expected_canonical_best_path_key', 'expected_canonical_best_path_u8')}"
                    expected_canonical = bytes(tensors[canonical_key].astype(np.uint8)).decode("ascii") if canonical_key in tensors else None
                    projection_ok = True
                    if case.get("kind") == "native_kernel":
                        projection_ok = (
                            native.get("input_projection_i32") == tensors[input_key].astype(np.int32).tolist()
                            and native.get("output_projection_i32") == tensors[expected_key].astype(np.int32).tolist()
                        )
                    passed = passed and native.get("input_checksum_fnv1a64") == case.get("input_checksum_fnv1a64") and native.get("output_checksum_fnv1a64") == expected_checksum and native.get("canonical_best_path") == expected_canonical and projection_ok and bool(native.get("validated", True))
                    if not passed:
                        reason = "native output does not match the committed CUDA tensor baseline"
        results.append({"id": case_id, "passed": passed, "max_diff": 0.0 if passed else 1.0, "reason": reason, "kind": case.get("kind")})

    failed = sum(not item["passed"] for item in results)
    return {
        "module": "cuda_decoder_native",
        "baseline_backend": metadata.get("backend"),
        "backend": backend,
        "case_results": results,
        "passed_count": len(results) - failed,
        "failed_count": failed,
        "case_count": len(results),
        "status": "passed" if failed == 0 else "failed",
        "execution": "integrity-only; native C++ harness required for device execution",
    }
