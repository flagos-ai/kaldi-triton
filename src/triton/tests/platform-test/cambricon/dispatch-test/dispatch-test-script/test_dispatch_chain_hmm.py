#!/usr/bin/env python3
"""Cambricon dispatch-test module for chain/chain_hmm."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import torch
import torch_mlu  # noqa: F401


REPO_ROOT = Path(__file__).resolve().parents[7]
TRITON_ROOT = REPO_ROOT / "src" / "triton"
DEFAULT_PYTHON = Path("python")
ATOL = 2e-3
RTOL = 2e-3

sys.path.insert(0, str(TRITON_ROOT))
from kernels.chain.chain_hmm import (  # noqa: E402
    chain_hmm_backward_triton,
    chain_hmm_forward_triton,
    penalize_out_of_range_triton,
)


def _env() -> dict[str, str]:
    env = os.environ.copy()
    neuware_home = env.get("NEUWARE_HOME", "/usr/local/neuware")
    env["NEUWARE_HOME"] = neuware_home
    env["PYTHONNOUSERSITE"] = "1"
    env["LD_LIBRARY_PATH"] = f"{neuware_home}/lib64:" + env.get("LD_LIBRARY_PATH", "")
    env["PATH"] = f"{neuware_home}/bin:" + env.get("PATH", "")
    return env


def _make_matrix(rows: int, cols: int, stride: int, *, positive: bool = False) -> torch.Tensor:
    storage = torch.empty(rows * stride, dtype=torch.float32, device="mlu")
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
    if positive:
        view.copy_(torch.rand(rows, cols, dtype=torch.float32, device="mlu") + 0.2)
    else:
        view.copy_(torch.randn(rows, cols, dtype=torch.float32, device="mlu"))
    return view


def _clone_strided(mat: torch.Tensor, rows: int, cols: int, stride: int) -> torch.Tensor:
    storage = torch.empty(rows * stride, dtype=mat.dtype, device=mat.device)
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
    view.copy_(mat)
    return view


def _make_hmm(num_hmm_states: int, num_pdf: int) -> tuple[torch.Tensor, ...]:
    first = torch.zeros(num_hmm_states, dtype=torch.int32, device="mlu")
    second = torch.zeros(num_hmm_states, dtype=torch.int32, device="mlu")
    hmm_state: list[int] = []
    pdf_id: list[int] = []
    prob: list[float] = []
    for h in range(num_hmm_states):
        first[h] = len(hmm_state)
        for delta, weight in ((0, 0.55), (1, 0.35), (-1, 0.10)):
            hmm_state.append(max(0, min(num_hmm_states - 1, h + delta)))
            pdf_id.append((h + delta) % num_pdf)
            prob.append(weight)
        second[h] = len(hmm_state)
    return (
        first,
        second,
        torch.tensor(hmm_state, dtype=torch.int32, device="mlu"),
        torch.tensor(pdf_id, dtype=torch.int32, device="mlu"),
        torch.tensor(prob, dtype=torch.float32, device="mlu"),
    )


def _check(name: str, ref: torch.Tensor, got: torch.Tensor, *, atol: float = ATOL, rtol: float = RTOL) -> dict[str, object]:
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


def _run_direct_mlu_cases() -> dict[str, object]:
    results: list[dict[str, object]] = []

    for num_sequences, num_hmm_states, num_pdf, prob_stride in [(4, 8, 5, 8), (17, 12, 7, 20)]:
        first, second, hmm_state, pdf_id, trans_prob = _make_hmm(num_hmm_states, num_pdf)
        probs = _make_matrix(num_pdf, num_sequences, prob_stride, positive=True)
        prev_alpha = torch.rand((num_hmm_states + 1) * num_sequences, dtype=torch.float32, device="mlu") + 0.2
        prev_alpha[num_hmm_states * num_sequences:(num_hmm_states + 1) * num_sequences].add_(1.0)
        got = torch.zeros(num_hmm_states * num_sequences, dtype=torch.float32, device="mlu")

        chain_hmm_forward_triton(first, second, hmm_state, pdf_id, trans_prob, num_sequences, num_hmm_states, probs, prob_stride, prev_alpha, got)
        torch.mlu.synchronize()

        ref = torch.zeros_like(got)
        prev = prev_alpha.view(num_hmm_states + 1, num_sequences)
        for h in range(num_hmm_states):
            acc = torch.zeros(num_sequences, dtype=torch.float32, device="mlu")
            for t in range(int(first[h].item()), int(second[h].item())):
                acc += prev[int(hmm_state[t].item())] * trans_prob[t] * probs[int(pdf_id[t].item()), :num_sequences]
            ref[h * num_sequences:(h + 1) * num_sequences] = acc / prev[num_hmm_states]
        results.append(_check(f"chain_hmm_forward_{num_sequences}x{num_hmm_states}", ref, got))

    for num_sequences, num_hmm_states, num_pdf, prob_stride, deriv_stride in [(4, 8, 5, 8, 8), (9, 16, 6, 12, 14)]:
        first, second, hmm_state, pdf_id, trans_prob = _make_hmm(num_hmm_states, num_pdf)
        probs = _make_matrix(num_pdf, num_sequences, prob_stride, positive=True)
        this_alpha = torch.rand((num_hmm_states + 1) * num_sequences, dtype=torch.float32, device="mlu") + 0.2
        this_alpha[num_hmm_states * num_sequences:(num_hmm_states + 1) * num_sequences].add_(1.0)
        next_beta = torch.rand(num_hmm_states * num_sequences, dtype=torch.float32, device="mlu") + 0.2
        got_beta = torch.zeros(num_hmm_states * num_sequences, dtype=torch.float32, device="mlu")
        got_deriv = _make_matrix(num_pdf, num_sequences, deriv_stride)
        ref_deriv = got_deriv.clone()

        chain_hmm_backward_triton(first, second, hmm_state, pdf_id, trans_prob, num_sequences, num_hmm_states, probs, prob_stride, this_alpha, next_beta, got_beta, got_deriv, deriv_stride)
        torch.mlu.synchronize()

        ref_beta = torch.zeros_like(got_beta)
        alpha = this_alpha.view(num_hmm_states + 1, num_sequences)
        beta_next = next_beta.view(num_hmm_states, num_sequences)
        for h in range(num_hmm_states):
            tot = torch.zeros(num_sequences, dtype=torch.float32, device="mlu")
            occupation_factor = alpha[h] / alpha[num_hmm_states]
            for t in range(int(first[h].item()), int(second[h].item())):
                pdf = int(pdf_id[t].item())
                variable = trans_prob[t] * beta_next[int(hmm_state[t].item())] * probs[pdf, :num_sequences]
                tot += variable
                ref_deriv[pdf, :num_sequences] += variable * occupation_factor
            ref_beta[h * num_sequences:(h + 1) * num_sequences] = tot / alpha[num_hmm_states]
        results.append(_check(f"chain_hmm_backward_beta_{num_sequences}x{num_hmm_states}", ref_beta, got_beta))
        results.append(_check(f"chain_hmm_backward_deriv_{num_sequences}x{num_hmm_states}", ref_deriv, got_deriv))

    for rows, cols, in_stride, out_stride, limit, scale in [(8, 16, 20, 20, 1.5, 0.2), (33, 17, 24, 24, 2.0, 0.05)]:
        in_data = _make_matrix(rows, cols, in_stride)
        got = _make_matrix(rows, cols, out_stride) * 0.1
        got = _clone_strided(got, rows, cols, out_stride)
        ref = _clone_strided(got, rows, cols, out_stride)
        penalize_out_of_range_triton(in_data, rows, cols, in_stride, limit, scale, got, out_stride)
        torch.mlu.synchronize()
        ref[:, :cols] += torch.where(in_data[:, :cols] > limit, -scale * (in_data[:, :cols] - limit), torch.zeros_like(in_data[:, :cols]))
        ref[:, :cols] += torch.where(in_data[:, :cols] < -limit, -scale * (in_data[:, :cols] + limit), torch.zeros_like(in_data[:, :cols]))
        results.append(_check(f"penalize_out_of_range_{rows}x{cols}", ref, got))

    failed = [item for item in results if not item["passed"]]
    return {
        "status": "passed" if not failed else "failed",
        "passed": len(results) - len(failed),
        "failed": len(failed),
        "cases": results,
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
        "chain_hmm",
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

    direct_summary = _run_direct_mlu_cases() if completed.returncode == 0 else {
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
        passed = int(totals.get("passed", 0) or totals.get("case_passed", 0) or (1 if status == "passed" else 0))
        failed = int(totals.get("failed", 0) or totals.get("case_failed", 0) or 0)
        reason = "kernel-test summary available"
    if status in {"passed", "passed_with_known_failures"} and direct_summary["status"] != "passed":
        status = "failed"
        reason = "direct MLU chain_hmm cases failed"
        failed += int(direct_summary.get("failed", 1))

    result = {
        "schema_version": "1.0",
        "platform": "cambricon",
        "module": "chain_hmm",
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
