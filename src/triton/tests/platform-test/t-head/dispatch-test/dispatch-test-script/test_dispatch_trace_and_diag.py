#!/usr/bin/env python3
"""T-HEAD dispatch-test module for cudamatrix/trace_and_diag."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import torch


REPO_ROOT = Path(__file__).resolve().parents[7]
TRITON_ROOT = REPO_ROOT / "src" / "triton"
DEFAULT_PYTHON = Path(sys.executable)

sys.path.insert(0, str(TRITON_ROOT))
sys.path.insert(0, str(TRITON_ROOT / "tests" / "kernel-test" / "kernel-test-script"))
from operators.trace_and_diag import DEFAULT_CASE_SPECS, make_case_tensors, run_operator  # noqa: E402
from kernels.cudamatrix.trace_and_diag import set_diag_triton  # noqa: E402


def _env() -> dict[str, str]:
    env = os.environ.copy()
    thead_cuda = env.get("T_HEAD_CUDA_PATH", "/usr/local/PPU_SDK/CUDA_SDK")
    env["CUDA_PATH"] = thead_cuda
    if "PPU_SDK" not in env:
        env["PPU_SDK"] = str(Path(thead_cuda).parent)
    ld_path = f"{thead_cuda}/lib64:{thead_cuda}/lib"
    env["LD_LIBRARY_PATH"] = ld_path + ":" + env.get("LD_LIBRARY_PATH", "")
    env["PATH"] = f"{thead_cuda}/bin:" + env.get("PATH", "")
    return env


def _packed_diag_indices(dim: int, device: torch.device) -> torch.Tensor:
    idx = torch.arange(dim, device=device, dtype=torch.long)
    return (idx + 1) * (idx + 2) // 2 - 1


def _expected_for_case(spec, tensors: dict[str, torch.Tensor]) -> torch.Tensor:
    if spec.op == "trace_mat_mat_trans":
        return (tensors["a"] * tensors["b"]).sum().reshape(1)
    if spec.op == "trace_mat_mat":
        return (tensors["a"] * tensors["b"].transpose(0, 1)).sum().reshape(1)
    if spec.op == "add_diag_mat_mat_mnt":
        return spec.alpha * (tensors["m"] * tensors["n"]).sum(dim=1) + spec.beta * tensors["v_init"]
    if spec.op == "add_diag_mat_mat_mtn":
        return spec.alpha * (tensors["m"] * tensors["n"]).sum(dim=0) + spec.beta * tensors["v_init"]
    if spec.op == "add_diag_mat_mat_mn":
        return spec.alpha * (tensors["m"] * tensors["n"].transpose(0, 1)).sum(dim=1) + spec.beta * tensors["v_init"]
    if spec.op == "set_diag":
        out = tensors["mat"].clone()
        diag = torch.arange(min(spec.rows, spec.cols), device=out.device)
        out[diag, diag] = spec.value
        return out
    if spec.op == "set_diag_packed":
        out = tensors["packed"].clone()
        out[_packed_diag_indices(spec.rows, out.device)] = spec.value
        return out
    if spec.op == "add_diag_packed":
        out = tensors["packed"].clone()
        out[_packed_diag_indices(spec.rows, out.device)] += spec.value
        return out
    if spec.op == "scale_diag_packed":
        out = tensors["packed"].clone()
        out[_packed_diag_indices(spec.rows, out.device)] *= spec.value
        return out
    if spec.op == "vec_copy_diag_from_packed":
        return tensors["packed"][_packed_diag_indices(spec.rows, tensors["packed"].device)]
    raise ValueError(f"Unsupported op: {spec.op}")


def _run_thead_case(spec, tensors: dict[str, torch.Tensor], kwargs: dict[str, object]) -> torch.Tensor:
    if spec.op == "set_diag":
        mat = tensors["mat"]
        out = torch.empty_strided(mat.shape, mat.stride(), device=mat.device, dtype=mat.dtype)
        out.copy_(mat)
        set_diag_triton(out, spec.value, spec.rows, spec.cols, int(kwargs["mat_stride"]))
        torch.cuda.synchronize()
        return out.contiguous()
    return run_operator("triton", **kwargs)


def _run_direct_thead_cases() -> dict[str, object]:
    cases = []
    failed = 0
    for spec in DEFAULT_CASE_SPECS:
        tensors = make_case_tensors(spec)
        kwargs = {
            "op": spec.op,
            "rows": spec.rows,
            "cols": spec.cols,
            "alpha": spec.alpha,
            "beta": spec.beta,
            "value": spec.value,
        }
        if "a" in tensors:
            kwargs["a"] = tensors["a"]
            kwargs["a_stride"] = spec.a_stride or spec.cols
        if "b" in tensors:
            kwargs["b"] = tensors["b"]
            kwargs["b_stride"] = spec.b_stride or (spec.rows if spec.op == "trace_mat_mat" else spec.cols)
        if "m" in tensors:
            kwargs["m"] = tensors["m"]
            kwargs["m_stride"] = spec.a_stride or spec.cols
        if "n" in tensors:
            kwargs["n"] = tensors["n"]
            kwargs["n_stride"] = spec.b_stride or (spec.rows if spec.op == "add_diag_mat_mat_mn" else spec.cols)
        if "v_init" in tensors:
            kwargs["v_init"] = tensors["v_init"]
        if "mat" in tensors:
            kwargs["mat"] = tensors["mat"]
            kwargs["mat_stride"] = spec.a_stride or spec.cols
        if "packed" in tensors:
            kwargs["packed"] = tensors["packed"]

        got = _run_thead_case(spec, tensors, kwargs).detach().cpu().float()
        expected = _expected_for_case(spec, tensors).detach().cpu().float()
        diff = (got - expected).abs()
        passed = bool(torch.allclose(got, expected, atol=spec.atol, rtol=spec.rtol))
        failed += 0 if passed else 1
        cases.append({
            "id": spec.case_id,
            "op": spec.op,
            "passed": passed,
            "max_diff": float(diff.max().item()) if diff.numel() else 0.0,
            "atol": spec.atol,
            "rtol": spec.rtol,
        })
    return {
        "status": "passed" if failed == 0 else "failed",
        "passed": len(cases) - failed,
        "failed": failed,
        "cases": cases,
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
        "t-head",
        "--manifest",
        str(TRITON_ROOT / "tests" / "kernel-test" / "kernel-test-case" / "kernel-test.yaml"),
        "--module",
        "trace_diag",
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

    direct_summary = _run_direct_thead_cases() if torch.cuda.is_available() else {
        "status": "skipped",
        "passed": 0,
        "failed": 1,
        "cases": [],
        "reason": "T-HEAD CUDA device not available",
    }
    direct_path = args.out_dir / "direct-thead-summary.json"
    direct_path.write_text(json.dumps(direct_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    kernel_summaries = sorted(args.out_dir.rglob("kernel-summary.json"))
    summary_path = kernel_summaries[-1] if kernel_summaries else (args.out_dir / "kernel-summary.json")
    status = "failed"
    passed = 0
    failed = 1
    reason = f"kernel-test exited {completed.returncode}"
    if completed.returncode == 0 and kernel_summaries:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        run = summary.get("run", {})
        totals = run.get("totals", {})
        status = run.get("overall_status", "unknown")
        passed = int(totals.get("passed", 0) or totals.get("case_passed", 0) or (1 if status == "passed" else 0))
        failed = int(totals.get("failed", 0) or totals.get("case_failed", 0) or 0)
        reason = "kernel-test summary available"
    if status in {"passed", "passed_with_known_failures"} and direct_summary["status"] != "passed":
        status = "failed"
        reason = "direct T-HEAD trace_and_diag cases failed"
        failed += int(direct_summary.get("failed", 1))

    result = {
        "schema_version": "1.0",
        "platform": "t-head",
        "module": "trace_and_diag",
        "status": status,
        "reason": reason,
        "returncode": completed.returncode,
        "passed": passed,
        "failed": failed,
        "summary": str(summary_path) if summary_path.exists() else "",
        "direct_thead_summary": str(direct_path),
        "direct_thead": direct_summary,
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
