#!/usr/bin/env python3
"""Cambricon dispatch-test module for cudamatrix/lstm."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch_mlu  # noqa: F401


REPO_ROOT = Path(__file__).resolve().parents[7]
TRITON_ROOT = REPO_ROOT / "src" / "triton"
DEFAULT_PYTHON = Path("python")
GEN_SO = TRITON_ROOT / "generated" / "cudamatrix" / "triton_lstm.so"
BASELINE_DIR = TRITON_ROOT / "tests" / "kernel-test" / "cuda-baseline" / "lstm_cuda"
METADATA_PATH = BASELINE_DIR / "metadata.json"
TENSORS_PATH = BASELINE_DIR / "tensors.npz"
DEVICE = "mlu"


def _env() -> dict[str, str]:
    env = os.environ.copy()
    neuware_home = env.get("NEUWARE_HOME", "/usr/local/neuware")
    env["NEUWARE_HOME"] = neuware_home
    env["PYTHONNOUSERSITE"] = "1"
    env["LD_LIBRARY_PATH"] = f"{neuware_home}/lib64:" + env.get("LD_LIBRARY_PATH", "")
    env["PATH"] = f"{neuware_home}/bin:" + env.get("PATH", "")
    return env


def _load_lib() -> ctypes.CDLL:
    if not GEN_SO.exists():
        raise FileNotFoundError(f"missing shared library: {GEN_SO}")
    lib = ctypes.CDLL(str(GEN_SO), mode=ctypes.RTLD_GLOBAL)
    vp = ctypes.c_void_p
    i = ctypes.c_int
    d = ctypes.c_double
    lib.triton_lstm_nonlinearity_f32.restype = None
    lib.triton_lstm_nonlinearity_f32.argtypes = [vp, i, vp, i, i, i, i, i, vp, vp]
    lib.triton_diff_lstm_nonlinearity_f32.restype = None
    lib.triton_diff_lstm_nonlinearity_f32.argtypes = [
        i, i, i, vp, i, vp, i, vp, i, vp, i, vp, d, vp, i, vp, i, vp, i, vp, i, vp, i, vp
    ]
    return lib


def _ptr(t: torch.Tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(t.data_ptr())


def _make_strided_tensor(array: np.ndarray, *, rows: int, cols: int, stride: int, dtype: str) -> torch.Tensor:
    if dtype != "float32":
        raise ValueError(f"Cambricon direct LSTM dispatch covers f32 only, got {dtype}")
    storage = torch.zeros(rows * stride, device=DEVICE, dtype=torch.float32)
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
    view.copy_(torch.from_numpy(array).to(device=DEVICE, dtype=torch.float32))
    return view


def _check(name: str, ref: torch.Tensor, got: torch.Tensor, *, atol: float, rtol: float) -> dict[str, object]:
    ref_cpu = ref.detach().cpu().float()
    got_cpu = got.detach().cpu().float()
    diff = (ref_cpu - got_cpu).abs()
    passed = torch.allclose(ref_cpu, got_cpu, atol=atol, rtol=rtol)
    return {
        "name": name,
        "passed": bool(passed),
        "max_diff": float(diff.max().item()) if diff.numel() else 0.0,
        "mean_diff": float(diff.mean().item()) if diff.numel() else 0.0,
    }


def _run_forward_case(lib: ctypes.CDLL, tensors: np.lib.npyio.NpzFile, case: dict[str, object]) -> list[dict[str, object]]:
    cid = str(case["id"])
    input_t = _make_strided_tensor(
        tensors[f"case::{cid}::input"],
        rows=int(case["rows"]),
        cols=5 * int(case["cell_dim"]) + int(case["dropout_dim"]),
        stride=int(case["input_stride"]),
        dtype=str(case["dtype"]),
    )
    params_t = _make_strided_tensor(
        tensors[f"case::{cid}::params"],
        rows=3,
        cols=int(case["cell_dim"]),
        stride=int(case["params_stride"]),
        dtype=str(case["dtype"]),
    )
    out_t = torch.as_strided(
        torch.zeros(int(case["rows"]) * int(case["out_stride"]), device=DEVICE, dtype=torch.float32),
        (int(case["rows"]), 2 * int(case["cell_dim"])),
        (int(case["out_stride"]), 1),
    )
    lib.triton_lstm_nonlinearity_f32(
        _ptr(input_t),
        int(case["input_stride"]),
        _ptr(params_t),
        int(case["params_stride"]),
        int(case["out_stride"]),
        int(case["cell_dim"]),
        1 if int(case["dropout_dim"]) else 0,
        int(case["rows"]),
        _ptr(out_t),
        None,
    )
    torch.mlu.synchronize()
    ref = torch.from_numpy(tensors[f"case::{cid}::expected::output"]).to(device=DEVICE, dtype=torch.float32)
    return [_check(cid, ref, out_t[:, : ref.shape[1]], atol=float(case["atol"]), rtol=float(case["rtol"]))]


def _run_backward_case(lib: ctypes.CDLL, tensors: np.lib.npyio.NpzFile, case: dict[str, object]) -> list[dict[str, object]]:
    cid = str(case["id"])
    rows = int(case["rows"])
    cell_dim = int(case["cell_dim"])
    input_cols = 5 * cell_dim + int(case["dropout_dim"])
    input_t = _make_strided_tensor(tensors[f"case::{cid}::input"], rows=rows, cols=input_cols, stride=int(case["input_stride"]), dtype=str(case["dtype"]))
    params_t = _make_strided_tensor(tensors[f"case::{cid}::params"], rows=3, cols=cell_dim, stride=int(case["params_stride"]), dtype=str(case["dtype"]))
    output_deriv_t = _make_strided_tensor(tensors[f"case::{cid}::output_deriv"], rows=rows, cols=2 * cell_dim, stride=int(case["output_deriv_stride"]), dtype=str(case["dtype"]))
    deriv_sum_in_t = torch.as_strided(torch.zeros(5 * int(case["deriv_sum_in_stride"]), device=DEVICE, dtype=torch.float64), (5, cell_dim), (int(case["deriv_sum_in_stride"]), 1))
    deriv_sum_in_t.copy_(torch.from_numpy(tensors[f"case::{cid}::deriv_sum_in"]).to(device=DEVICE, dtype=torch.float64))
    self_repair_t = torch.from_numpy(tensors[f"case::{cid}::self_repair_config"]).to(device=DEVICE, dtype=torch.float32).clone()
    input_deriv_t = _make_strided_tensor(tensors[f"case::{cid}::input_deriv_seed"], rows=rows, cols=input_cols, stride=int(case["input_deriv_stride"]), dtype=str(case["dtype"]))
    params_deriv_t = _make_strided_tensor(tensors[f"case::{cid}::params_deriv_seed"], rows=3, cols=cell_dim, stride=int(case["params_deriv_stride"]), dtype=str(case["dtype"]))
    value_sum_out_t = torch.as_strided(torch.zeros(5 * int(case["value_sum_out_stride"]), device=DEVICE, dtype=torch.float64), (5, cell_dim), (int(case["value_sum_out_stride"]), 1))
    value_sum_out_t.copy_(torch.from_numpy(tensors[f"case::{cid}::value_sum_out_seed"]).to(device=DEVICE, dtype=torch.float64))
    deriv_sum_out_t = torch.as_strided(torch.zeros(5 * int(case["deriv_sum_out_stride"]), device=DEVICE, dtype=torch.float64), (5, cell_dim), (int(case["deriv_sum_out_stride"]), 1))
    deriv_sum_out_t.copy_(torch.from_numpy(tensors[f"case::{cid}::deriv_sum_out_seed"]).to(device=DEVICE, dtype=torch.float64))
    self_repair_sum_out_t = _make_strided_tensor(tensors[f"case::{cid}::self_repair_sum_out_seed"], rows=5, cols=cell_dim, stride=int(case["self_repair_sum_out_stride"]), dtype=str(case["dtype"]))

    lib.triton_diff_lstm_nonlinearity_f32(
        cell_dim,
        1 if int(case["dropout_dim"]) else 0,
        rows,
        _ptr(input_t),
        int(case["input_stride"]),
        _ptr(params_t),
        int(case["params_stride"]),
        _ptr(output_deriv_t),
        int(case["output_deriv_stride"]),
        _ptr(deriv_sum_in_t),
        int(case["deriv_sum_in_stride"]),
        _ptr(self_repair_t),
        float(case["count"]),
        _ptr(input_deriv_t),
        int(case["input_deriv_stride"]),
        _ptr(params_deriv_t),
        int(case["params_deriv_stride"]),
        _ptr(value_sum_out_t),
        int(case["value_sum_out_stride"]),
        _ptr(deriv_sum_out_t),
        int(case["deriv_sum_out_stride"]),
        _ptr(self_repair_sum_out_t),
        int(case["self_repair_sum_out_stride"]),
        None,
    )
    torch.mlu.synchronize()

    got = {
        "input_deriv": input_deriv_t[:, :input_cols],
        "params_deriv": params_deriv_t[:, :cell_dim],
        "value_sum_out": value_sum_out_t[:, :cell_dim],
        "deriv_sum_out": deriv_sum_out_t[:, :cell_dim],
        "self_repair_sum_out": self_repair_sum_out_t[:, :cell_dim],
    }
    results = []
    for key in case["expected_keys"]:
        dtype = torch.float64 if key in {"value_sum_out", "deriv_sum_out"} else torch.float32
        ref = torch.from_numpy(tensors[f"case::{cid}::expected::{key}"]).to(device=DEVICE, dtype=dtype)
        results.append(_check(f"{cid}::{key}", ref, got[key], atol=float(case["atol"]), rtol=float(case["rtol"])))
    return results


def _run_direct_cabi_cases() -> dict[str, object]:
    try:
        lib = _load_lib()
        metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
        tensors = np.load(TENSORS_PATH)
    except Exception as exc:
        return {"status": "skipped", "passed": 0, "failed": 1, "cases": [], "reason": str(exc)}

    results: list[dict[str, object]] = []
    skipped: list[dict[str, object]] = []
    for case in metadata["cases"]:
        if case["dtype"] != "float32" or case["op"] == "backward":
            skipped.append({"name": case["id"], "reason": "Cambricon MLU Triton AOT does not support the fp64 operations required by this LSTM path"})
            continue
        if case["op"] == "forward":
            results.extend(_run_forward_case(lib, tensors, case))
        else:
            results.extend(_run_backward_case(lib, tensors, case))

    failed = [item for item in results if not item["passed"]]
    return {
        "status": "passed" if not failed else "failed",
        "passed": len(results) - len(failed),
        "failed": len(failed),
        "cases": results,
        "skipped": skipped,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--python-executable", type=Path, default=DEFAULT_PYTHON)
    parser.add_argument("--force-rebuild", action="store_true")
    args = parser.parse_args(argv)

    command = [
        str(args.python_executable),
        str(TRITON_ROOT / "tests" / "kernel-test" / "run-kernel-test.py"),
        "--platform",
        "cambricon",
        "--manifest",
        str(TRITON_ROOT / "tests" / "kernel-test" / "kernel-test-case" / "kernel-test.yaml"),
        "--module",
        "lstm",
        "--out-dir",
        str(args.out_dir),
        "--python-executable",
        str(args.python_executable),
    ]
    if args.force_rebuild:
        command.append("--force-rebuild")

    completed = subprocess.run(command, cwd=REPO_ROOT, env=_env(), text=True, capture_output=True, check=False)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "stdout.log").write_text(completed.stdout, encoding="utf-8")
    (args.out_dir / "stderr.log").write_text(completed.stderr, encoding="utf-8")
    print(completed.stdout, end="")
    print(completed.stderr, end="", file=sys.stderr)

    direct_summary = _run_direct_cabi_cases() if completed.returncode == 0 else {
        "status": "skipped",
        "passed": 0,
        "failed": 1,
        "cases": [],
        "reason": "kernel-test failed",
    }
    (args.out_dir / "direct-mlu-summary.json").write_text(
        json.dumps(direct_summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    summary_path = args.out_dir / "kernel-summary.json"
    if not summary_path.exists():
        matches = sorted(args.out_dir.rglob("kernel-summary.json"))
        if matches:
            summary_path = matches[-1]

    status = "failed"
    passed = 0
    failed = 1
    reason = f"kernel-test exited {completed.returncode}"
    if completed.returncode == 0 and summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        run = summary.get("run", {})
        totals = run.get("totals", {})
        status = run.get("overall_status", "unknown")
        passed = int(totals.get("passed_count", 0) or totals.get("case_passed", 0) or (1 if status == "passed" else 0))
        failed = int(totals.get("failed_count", 0) or totals.get("case_failed", 0) or 0)
        reason = "kernel-test summary available"
    if status in {"passed", "passed_with_known_failures"} and direct_summary["status"] != "passed":
        status = "failed"
        reason = "direct MLU lstm C ABI cases failed"
        failed += int(direct_summary.get("failed", 1))

    result = {
        "schema_version": "1.0",
        "platform": "cambricon",
        "module": "lstm",
        "status": status,
        "reason": reason,
        "returncode": completed.returncode,
        "passed": passed,
        "failed": failed,
        "summary": str(summary_path) if summary_path.exists() else "",
        "direct_mlu_summary": str(args.out_dir / "direct-mlu-summary.json"),
        "direct_mlu": direct_summary,
        "command": " ".join(command),
        "stdout": str(args.out_dir / "stdout.log"),
        "stderr": str(args.out_dir / "stderr.log"),
    }
    (args.out_dir / "dispatch-module-summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return 0 if completed.returncode == 0 and status in {"passed", "passed_with_known_failures"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
