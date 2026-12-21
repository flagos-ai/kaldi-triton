"""CUDA baseline generation and Triton replay for fused_ops.

The fused kernels have no CUDA counterpart in cu-kernels.cu, so the baseline
is a torch GPU reference (cuBLAS matmul, broadcasting, gather) generated on
an NVIDIA host with a fixed seed; the Triton replay re-runs the shared JIT
kernels and compares against the bundle.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from core.baseline_bundle import load_bundle, save_bundle
from baseline_compare._shared import invoke_operator, prepare_replay_context, replay_device
from operators.fused_ops import (
    DEFAULT_CASE_SPECS,
    ensure_cuda,
    make_case_tensors,
    run_operator,
)


def _build_operator_kwargs(op: str, params: dict[str, Any], tensors: dict[str, torch.Tensor]) -> dict[str, Any]:
    kwargs: dict[str, Any] = {"op": op}
    if op == "matmul_bias_relu":
        kwargs.update(
            a=tensors["a"], b=tensors["b"], bias=tensors["bias"], c=tensors["c"],
            M=int(params["M"]), N=int(params["N"]), K=int(params["K"]),
            lda=int(params["K"]), ldb=int(params["K"]), ldc=int(params["N"]),
            relu=int(params["relu"]),
        )
    elif op == "scale_bias":
        stride = int(params["stride"])
        kwargs.update(
            x=tensors["x"], scale=tensors["scale"], bias=tensors["bias"], y=tensors["y"],
            rows=int(params["rows"]), cols=int(params["cols"]),
            x_stride=stride, y_stride=stride, vec_stride=1,
        )
    elif op == "residual_add_relu":
        stride = int(params["stride"])
        kwargs.update(
            x=tensors["x"], r=tensors["r"], y=tensors["y"],
            rows=int(params["rows"]), cols=int(params["cols"]),
            x_stride=stride, residual_stride=stride, y_stride=stride,
        )
    elif op == "reorder_matmul":
        kwargs.update(
            a=tensors["a"], b=tensors["b"], order=tensors["order"], c=tensors["c"],
            M=int(params["M"]), N=int(params["N"]), K=int(params["K"]),
            lda=int(params["K"]), lorder=1, ldb=int(params["K"]), ldc=int(params["N"]),
        )
    else:
        raise ValueError(f"Unknown fused_ops op: {op}")
    return kwargs


def _restore_case_tensors(op: str, params: dict[str, Any], tensors: dict[str, np.ndarray], prefix: str) -> dict[str, torch.Tensor]:
    device = replay_device()
    restored: dict[str, torch.Tensor] = {}

    def flat(key: str) -> torch.Tensor:
        return torch.from_numpy(tensors[f"{prefix}::{key}"]).to(device)

    def strided(key: str, rows: int, cols: int, stride: int) -> torch.Tensor:
        # The bundle stores the dense logical view; rebuild the padded storage.
        logical = flat(key)
        if stride == cols:
            return logical.contiguous()
        storage = torch.zeros(rows * stride, device=device, dtype=logical.dtype)
        view = torch.as_strided(storage, (rows, cols), (stride, 1))
        view.copy_(logical)
        return view

    if op == "matmul_bias_relu":
        m, n, k = int(params["M"]), int(params["N"]), int(params["K"])
        lda, ldb, ldc = k, k, n
        restored["a"] = strided("a", m, k, lda)
        restored["b"] = strided("b", n, k, ldb)
        restored["bias"] = flat("bias")
        restored["c"] = strided("c", m, n, ldc)
    elif op == "scale_bias":
        rows, cols, stride = int(params["rows"]), int(params["cols"]), int(params["stride"])
        restored["x"] = strided("x", rows, cols, stride)
        restored["scale"] = flat("scale")
        restored["bias"] = flat("bias")
        restored["y"] = strided("y", rows, cols, stride)
    elif op == "residual_add_relu":
        rows, cols, stride = int(params["rows"]), int(params["cols"]), int(params["stride"])
        restored["x"] = strided("x", rows, cols, stride)
        restored["r"] = strided("r", rows, cols, stride)
        restored["y"] = strided("y", rows, cols, stride)
    elif op == "reorder_matmul":
        m, n, k = int(params["M"]), int(params["N"]), int(params["K"])
        restored["a"] = strided("a", m, k, k)
        restored["b"] = strided("b", n, k, k)
        restored["order"] = flat("order")
        restored["c"] = strided("c", m, n, n)
    else:
        raise ValueError(f"Unknown fused_ops op: {op}")
    return restored


def generate_cuda_baseline_bundle(output_dir: str | Path, seed: int = 20260415) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    output_dir = Path(output_dir).resolve()
    ensure_cuda()
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    tensors: dict[str, np.ndarray] = {}
    cases_metadata = []

    for spec in DEFAULT_CASE_SPECS:
        case_tensors = make_case_tensors(spec)
        kwargs = _build_operator_kwargs(spec.op, spec.params, case_tensors)
        output = run_operator("cuda", **kwargs)

        prefix = f"case::{spec.case_id}"
        for key, tensor in case_tensors.items():
            tensors[f"{prefix}::{key}"] = tensor.contiguous().cpu().numpy()
        tensors[f"{prefix}::expected"] = output.cpu().numpy()

        cases_metadata.append(
            {
                "id": spec.case_id,
                "op": spec.op,
                "description": spec.description,
                "params": dict(spec.params),
                "input_keys": list(case_tensors.keys()),
                "output_key": "expected",
                "atol": spec.atol,
                "rtol": spec.rtol,
            }
        )

    metadata = {
        "schema_version": "1.0",
        "module": "fused_ops",
        "backend": "cuda",
        "format": "metadata.json + tensors.npz",
        "seed": seed,
        "cases": cases_metadata,
    }
    save_bundle(output_dir, metadata, tensors)
    return metadata, tensors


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
        total_passed += int(passed)
        total_failed += int(not passed)

    return {
        "module": "fused_ops",
        "backend": backend,
        "case_results": case_results,
        "passed_count": total_passed,
        "failed_count": total_failed,
        "case_count": len(case_results),
        "status": "passed" if total_failed == 0 else "failed",
    }
