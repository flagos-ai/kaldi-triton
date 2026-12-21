"""CUDA baseline generation and Triton replay for ivector."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from core.baseline_bundle import load_bundle, save_bundle
from baseline_compare._shared import invoke_operator, prepare_replay_context, replay_device
from operators.ivector import (
    DEFAULT_CASE_SPECS,
    ensure_cuda,
    make_case_tensors,
    reconstruct_batched_matrix,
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
        "module": "ivector",
        "baseline_backend": metadata["backend"],
        "case_results": case_results,
        "passed_count": total_passed,
        "failed_count": total_failed,
        "case_count": len(case_results),
        "status": "passed" if total_failed == 0 else "failed",
    }


def _build_operator_kwargs(op: str, params: dict[str, Any], tensors: dict[str, torch.Tensor]) -> dict[str, Any]:
    kwargs: dict[str, Any] = {"op": op}
    if op == "square_matrix":
        kwargs.update(
            {
                "feats": tensors["feats"],
                "feats_sq": tensors["feats_sq"],
                "num_rows": int(params["num_rows"]),
                "num_cols": int(params["num_cols"]),
                "ldf": int(params["ldf"]),
                "lds": int(params["lds"]),
            }
        )
        return kwargs
    if op == "splice_features":
        kwargs.update(
            {
                "feats": tensors["feats"],
                "sfeats": tensors["sfeats"],
                "num_frames": int(params["num_frames"]),
                "feat_dim": int(params["feat_dim"]),
                "left": int(params["left"]),
                "size": int(params["size"]),
                "ldf": int(params["ldf"]),
                "lds": int(params["lds"]),
            }
        )
        return kwargs
    if op == "batched_gemv_reduce":
        kwargs.update(
            {
                "A": tensors["A"],
                "X": tensors["X"],
                "C": tensors["C"],
                "batch_size": int(params["batch_size"]),
                "rows": int(params["rows"]),
                "cols": int(params["cols"]),
                "lda": int(params["lda"]),
                "ldx": int(params["ldx"]),
            }
        )
        return kwargs
    if op in {"matmul_nt_t", "matmul_t_nt"}:
        kwargs.update(
            {
                "A": tensors["A"],
                "B": tensors["B"],
                "C": tensors["C"],
                "M": int(params["M"]),
                "N": int(params["N"]),
                "K": int(params["K"]),
                "lda": int(params["lda"]),
                "ldb": int(params["ldb"]),
                "ldc": int(params["ldc"]),
                "alpha": float(params["alpha"]),
                "beta": float(params["beta"]),
            }
        )
        return kwargs
    if op == "matvec_t":
        kwargs.update(
            {
                "A": tensors["A"],
                "x": tensors["x"],
                "y": tensors["y"],
                "rows": int(params["rows"]),
                "cols": int(params["cols"]),
                "lda": int(params["lda"]),
                "alpha": float(params["alpha"]),
                "beta": float(params["beta"]),
            }
        )
        return kwargs
    if op == "get_matrix_sum_double_buffer":
        kwargs.update(
            {
                "A": tensors["A"],
                "retval": tensors["retval"],
                "b": int(params["b"]),
                "num_rows": int(params["num_rows"]),
                "num_cols": int(params["num_cols"]),
                "lda": int(params["lda"]),
                "scale": float(params["scale"]),
            }
        )
        return kwargs
    if op == "update_linear_and_quadratic_terms":
        kwargs.update(
            {
                "cur_tot_weight": tensors["cur_tot_weight"],
                "quadratic": tensors["quadratic"],
                "linear": tensors["linear"],
                "n": int(params["n"]),
                "old_num_frames": float(params["old_num_frames"]),
                "prior_offset": float(params["prior_offset"]),
                "max_count": int(params["max_count"]),
            }
        )
        return kwargs
    raise ValueError(f"Unsupported op: {op}")


def _restore_case_tensors(op: str, params: dict[str, Any], tensors: dict[str, np.ndarray], prefix: str) -> dict[str, torch.Tensor]:
    restored: dict[str, torch.Tensor] = {}
    if op == "square_matrix":
        restored["feats"] = reconstruct_strided_matrix(
            torch.from_numpy(tensors[f"{prefix}::feats"]).to(replay_device()),
            rows=int(params["num_rows"]),
            cols=int(params["num_cols"]),
            stride=int(params["ldf"]),
        )
        restored["feats_sq"] = reconstruct_strided_matrix(
            torch.from_numpy(tensors[f"{prefix}::feats_sq"]).to(replay_device()),
            rows=int(params["num_rows"]),
            cols=int(params["num_cols"]),
            stride=int(params["lds"]),
        )
        return restored
    if op == "splice_features":
        restored["feats"] = reconstruct_strided_matrix(
            torch.from_numpy(tensors[f"{prefix}::feats"]).to(replay_device()),
            rows=int(params["num_frames"]),
            cols=int(params["feat_dim"]),
            stride=int(params["ldf"]),
        )
        restored["sfeats"] = reconstruct_strided_matrix(
            torch.from_numpy(tensors[f"{prefix}::sfeats"]).to(replay_device()),
            rows=int(params["num_frames"]),
            cols=int(params["feat_dim"]) * int(params["size"]),
            stride=int(params["lds"]),
        )
        return restored
    if op == "batched_gemv_reduce":
        restored["A"] = reconstruct_batched_matrix(
            torch.from_numpy(tensors[f"{prefix}::A"]).to(replay_device()),
            batch=int(params["batch_size"]),
            rows=int(params["rows"]),
            cols=int(params["cols"]),
            stride=int(params["lda"]),
        )
        restored["X"] = reconstruct_batched_matrix(
            torch.from_numpy(tensors[f"{prefix}::X"]).to(replay_device()).unsqueeze(1),
            batch=int(params["batch_size"]),
            rows=1,
            cols=int(params["rows"]),
            stride=int(params["ldx"]),
        ).squeeze(1)
        restored["C"] = torch.from_numpy(tensors[f"{prefix}::C"]).to(replay_device())
        return restored
    if op == "matmul_nt_t":
        restored["A"] = reconstruct_strided_matrix(
            torch.from_numpy(tensors[f"{prefix}::A"]).to(replay_device()),
            rows=int(params["M"]),
            cols=int(params["K"]),
            stride=int(params["lda"]),
        )
        restored["B"] = reconstruct_strided_matrix(
            torch.from_numpy(tensors[f"{prefix}::B"]).to(replay_device()),
            rows=int(params["N"]),
            cols=int(params["K"]),
            stride=int(params["ldb"]),
        )
        restored["C"] = reconstruct_strided_matrix(
            torch.from_numpy(tensors[f"{prefix}::C"]).to(replay_device()),
            rows=int(params["M"]),
            cols=int(params["N"]),
            stride=int(params["ldc"]),
        )
        return restored
    if op == "matmul_t_nt":
        restored["A"] = reconstruct_strided_matrix(
            torch.from_numpy(tensors[f"{prefix}::A"]).to(replay_device()),
            rows=int(params["K"]),
            cols=int(params["M"]),
            stride=int(params["lda"]),
        )
        restored["B"] = reconstruct_strided_matrix(
            torch.from_numpy(tensors[f"{prefix}::B"]).to(replay_device()),
            rows=int(params["K"]),
            cols=int(params["N"]),
            stride=int(params["ldb"]),
        )
        restored["C"] = reconstruct_strided_matrix(
            torch.from_numpy(tensors[f"{prefix}::C"]).to(replay_device()),
            rows=int(params["M"]),
            cols=int(params["N"]),
            stride=int(params["ldc"]),
        )
        return restored
    if op == "matvec_t":
        restored["A"] = reconstruct_strided_matrix(
            torch.from_numpy(tensors[f"{prefix}::A"]).to(replay_device()),
            rows=int(params["rows"]),
            cols=int(params["cols"]),
            stride=int(params["lda"]),
        )
        restored["x"] = torch.from_numpy(tensors[f"{prefix}::x"]).to(replay_device())
        restored["y"] = torch.from_numpy(tensors[f"{prefix}::y"]).to(replay_device())
        return restored
    if op == "get_matrix_sum_double_buffer":
        restored["A"] = reconstruct_strided_matrix(
            torch.from_numpy(tensors[f"{prefix}::A"]).to(replay_device()),
            rows=int(params["num_rows"]),
            cols=int(params["num_cols"]),
            stride=int(params["lda"]),
        )
        restored["retval"] = torch.from_numpy(tensors[f"{prefix}::retval"]).to(replay_device())
        return restored
    if op == "update_linear_and_quadratic_terms":
        restored["cur_tot_weight"] = torch.from_numpy(tensors[f"{prefix}::cur_tot_weight"]).to(replay_device())
        restored["quadratic"] = torch.from_numpy(tensors[f"{prefix}::quadratic"]).to(replay_device())
        restored["linear"] = torch.from_numpy(tensors[f"{prefix}::linear"]).to(replay_device())
        return restored
    raise ValueError(f"Unsupported op: {op}")


def _output_key(op: str) -> str:
    if op == "square_matrix":
        return "feats_sq"
    if op == "splice_features":
        return "sfeats"
    if op == "batched_gemv_reduce":
        return "C"
    if op in {"matmul_nt_t", "matmul_t_nt"}:
        return "C"
    if op == "matvec_t":
        return "y"
    if op == "get_matrix_sum_double_buffer":
        return "retval"
    if op == "update_linear_and_quadratic_terms":
        return "quadratic+linear"
    raise ValueError(f"Unsupported op: {op}")
