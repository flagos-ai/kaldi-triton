#!/usr/bin/env python3
"""Hygon dispatch-test module for cudamatrix/elementwise."""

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
DEFAULT_PYTHON = Path(os.environ.get("KERNEL_TEST_HYGON_PYTHON", sys.executable))

sys.path.insert(0, str(TRITON_ROOT / "tests" / "kernel-test" / "kernel-test-script"))
from operators.elementwise import (  # noqa: E402
    DEFAULT_CASE_SPECS,
    make_case_tensors,
    run_operator,
)


def _env() -> dict[str, str]:
    env = os.environ.copy()
    dtk_root = Path(env.get("DTKROOT", "/opt/dtk-25.04.2"))
    hyhal_path = Path(env.get("HYHAL_PATH", "/opt/dtk-25.04.2/.hyhal"))
    env["DTKROOT"] = str(dtk_root)
    env["ROCM_PATH"] = str(dtk_root)
    env["HIP_PATH"] = str(dtk_root / "hip")
    env["HYHAL_PATH"] = str(hyhal_path)
    env["AMDGPU_TARGETS"] = env.get("AMDGPU_TARGETS", "gfx906;gfx926;gfx928;gfx936")
    env["PATH"] = ":".join(
        str(path)
        for path in [
            dtk_root / "bin",
            dtk_root / "llvm" / "bin",
            dtk_root / "hip" / "bin",
            dtk_root / "hip" / "bin" / "hipify",
            hyhal_path / "bin",
            dtk_root / "opencl" / "bin",
        ]
    ) + ":" + env.get("PATH", "")
    env["LD_LIBRARY_PATH"] = ":".join(
        str(path)
        for path in [
            dtk_root / "dcc" / "gcvm" / "lib",
            dtk_root / "hip" / "lib",
            dtk_root / "llvm" / "lib",
            dtk_root / "lib",
            dtk_root / "lib64",
            hyhal_path / "lib",
            hyhal_path / "lib64",
            dtk_root / "opencl" / "lib",
        ]
    ) + ":" + env.get("LD_LIBRARY_PATH", "")
    return env


def _reference(spec, tensors: dict[str, torch.Tensor]) -> torch.Tensor:
    mat = tensors["mat"]
    if spec.op == "log":
        return torch.log(mat).contiguous()
    if spec.op == "exp":
        return torch.exp(mat).contiguous()
    if spec.op == "sigmoid":
        return torch.sigmoid(mat).contiguous()
    if spec.op == "tanh":
        return torch.tanh(mat).contiguous()
    if spec.op == "pow":
        return torch.pow(mat, float(spec.power)).contiguous()
    if spec.op == "pow_abs":
        base = torch.pow(torch.abs(mat).clamp_min(1e-30), float(spec.power))
        if spec.include_sign:
            base = base * torch.where(mat >= 0.0, 1.0, -1.0)
        return base.contiguous()
    if spec.op == "floor":
        return torch.maximum(mat, torch.tensor(float(spec.scalar), device=mat.device, dtype=mat.dtype)).contiguous()
    if spec.op == "ceiling":
        return torch.minimum(mat, torch.tensor(float(spec.scalar), device=mat.device, dtype=mat.dtype)).contiguous()
    if spec.op == "heaviside":
        return torch.where(mat > 0.0, 1.0, 0.0).contiguous()
    if spec.op == "soft_hinge":
        return torch.log1p(torch.exp(mat)).contiguous()
    if spec.op == "exp_limited":
        clipped = torch.clamp(mat, min=float(spec.lower_limit), max=float(spec.upper_limit))
        return torch.exp(clipped).contiguous()
    if spec.op == "exp_special":
        return torch.where(mat < 0.0, torch.exp(mat), mat + 1.0).contiguous()
    if spec.op == "invert_elements":
        return (1.0 / mat).contiguous()
    if spec.op == "vec_apply_exp":
        return torch.exp(mat).contiguous()
    if spec.op == "vec_apply_log":
        return torch.where(mat < 0.0, mat, torch.log(mat)).contiguous()
    if spec.op == "set_const":
        return torch.full_like(mat, float(spec.scalar)).contiguous()
    if spec.op == "ensure_nonzero":
        eps = float(spec.epsilon)
        return torch.where(mat >= 0.0,
                           torch.maximum(mat, torch.full_like(mat, eps)),
                           torch.minimum(mat, torch.full_like(mat, -eps))).contiguous()
    if spec.op == "add_mat":
        return (mat + float(spec.scalar) * tensors["src"]).contiguous()

    out = mat.clone()
    if spec.op == "add":
        out += float(spec.scalar)
    elif spec.op == "scale":
        out *= float(spec.scalar)
    elif spec.op == "mul":
        out *= tensors["src"]
    elif spec.op == "div":
        out /= tensors["src"]
    elif spec.op == "max":
        out = torch.maximum(out, tensors["src"])
    elif spec.op == "min":
        out = torch.minimum(out, tensors["src"])
    else:
        raise ValueError(f"Unsupported direct reference op: {spec.op}")
    return out.contiguous()


def _candidate(spec, tensors: dict[str, torch.Tensor]) -> torch.Tensor:
    mat = _clone_strided(tensors["mat"])
    src = _clone_strided(tensors["src"]) if "src" in tensors else None
    if spec.op in {"add", "scale", "mul", "div", "max", "min"}:
        from kernels.cudamatrix.elementwise_binary import (
            add_scalar_triton,
            div_elements_triton,
            max_elements_triton,
            min_elements_triton,
            mul_elements_triton,
            scale_triton,
        )

        if spec.op == "add":
            add_scalar_triton(mat, spec.rows, spec.cols, int(mat.stride(0)), float(spec.scalar))
        elif spec.op == "scale":
            scale_triton(mat, spec.rows, spec.cols, int(mat.stride(0)), float(spec.scalar))
        elif spec.op == "mul":
            assert src is not None
            mul_elements_triton(mat, src, spec.rows, spec.cols, int(mat.stride(0)), int(src.stride(0)))
        elif spec.op == "div":
            assert src is not None
            div_elements_triton(mat, src, spec.rows, spec.cols, int(mat.stride(0)), int(src.stride(0)))
        elif spec.op == "max":
            assert src is not None
            max_elements_triton(mat, src, spec.rows, spec.cols, int(mat.stride(0)), int(src.stride(0)))
        elif spec.op == "min":
            assert src is not None
            min_elements_triton(mat, src, spec.rows, spec.cols, int(mat.stride(0)), int(src.stride(0)))
        torch.cuda.synchronize()
        return mat.contiguous()

    return run_operator(
        "triton",
        op=spec.op,
        mat=mat,
        rows=spec.rows,
        cols=spec.cols,
        mat_stride=int(mat.stride(0)),
        src=src,
        src_stride=int(src.stride(0)) if src is not None else None,
        scalar=spec.scalar,
        power=spec.power,
        include_sign=spec.include_sign,
        lower_limit=spec.lower_limit,
        upper_limit=spec.upper_limit,
        flag=tensors.get("flag"),
        epsilon=spec.epsilon,
    )


def _clone_strided(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.ndim == 1:
        return tensor.clone()
    rows, cols = tensor.shape
    stride = int(tensor.stride(0))
    storage = torch.empty(rows * stride, device=tensor.device, dtype=tensor.dtype)
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
    view.copy_(tensor)
    return view


def _run_direct_hygon_cases() -> dict[str, object]:
    cases = []
    for spec in DEFAULT_CASE_SPECS:
        tensors = make_case_tensors(spec)
        expected = _reference(spec, tensors).detach().cpu().float()
        got = _candidate(spec, tensors).detach().cpu().float()
        diff = (expected - got).abs()
        passed = torch.allclose(expected, got, atol=spec.atol, rtol=spec.rtol)
        cases.append(
            {
                "name": spec.case_id,
                "op": spec.op,
                "passed": bool(passed),
                "max_diff": float(diff.max().item()) if diff.numel() else 0.0,
                "mean_diff": float(diff.mean().item()) if diff.numel() else 0.0,
                "atol": spec.atol,
                "rtol": spec.rtol,
            }
        )
    failed = [item for item in cases if not item["passed"]]
    return {"status": "passed" if not failed else "failed", "passed": len(cases) - len(failed), "failed": len(failed), "cases": cases}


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
        "hygon",
        "--manifest",
        str(TRITON_ROOT / "tests" / "kernel-test" / "kernel-test-case" / "kernel-test.yaml"),
        "--module",
        "elementwise",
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

    direct_summary = _run_direct_hygon_cases() if torch.cuda.is_available() else {
        "status": "skipped",
        "passed": 0,
        "failed": 1,
        "cases": [],
        "reason": "Hygon DTK torch.cuda device not available",
    }
    direct_path = args.out_dir / "direct-hygon-summary.json"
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
        reason = "direct Hygon elementwise cases failed"
        failed += int(direct_summary.get("failed", 1))

    result = {
        "schema_version": "1.0",
        "platform": "hygon",
        "module": "elementwise",
        "status": status,
        "reason": reason,
        "returncode": completed.returncode,
        "passed": passed,
        "failed": failed,
        "summary": str(summary_path) if summary_path.exists() else "",
        "direct_hygon_summary": str(direct_path),
        "direct_hygon": direct_summary,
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
