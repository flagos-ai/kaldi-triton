#!/usr/bin/env python3
"""Hygon dispatch-test module for chain/chain_hmm."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import sys
from pathlib import Path

import torch


REPO_ROOT = Path(__file__).resolve().parents[7]
TRITON_ROOT = REPO_ROOT / "src" / "triton"
GENERATED = TRITON_ROOT / "generated" / "chain"
DEFAULT_PYTHON = Path(os.environ.get("KERNEL_TEST_HYGON_PYTHON", sys.executable))
ATOL = 1e-4
RTOL = 1e-3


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


def _gptr(tensor: torch.Tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(tensor.data_ptr())


def _load_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(GENERATED / "triton_chain_hmm.so"), mode=ctypes.RTLD_GLOBAL)
    vp = ctypes.c_void_p
    i32 = ctypes.c_int
    f32 = ctypes.c_float
    lib.triton_chain_hmm_forward_f32.restype = None
    lib.triton_chain_hmm_forward_f32.argtypes = [vp, vp, vp, vp, vp, i32, i32, vp, i32, vp, vp, vp]
    lib.triton_chain_hmm_backward_f32.restype = None
    lib.triton_chain_hmm_backward_f32.argtypes = [vp, vp, vp, vp, vp, i32, i32, vp, i32, vp, vp, vp, vp, i32, vp]
    lib.triton_penalize_out_of_range_f32.restype = None
    lib.triton_penalize_out_of_range_f32.argtypes = [vp, i32, i32, i32, f32, f32, vp, i32, vp]
    return lib


def _make_simple_hmm(num_hmm_states: int, num_pdf: int, device: str):
    bt_list: list[list[tuple[int, int, float]]] = [[] for _ in range(num_hmm_states)]
    ft_list: list[list[tuple[int, int, float]]] = [[] for _ in range(num_hmm_states)]
    for h in range(num_hmm_states):
        pdf_id = h % num_pdf
        ft_list[h].append((h, pdf_id, 0.5))
        dst = h + 1 if h < num_hmm_states - 1 else 0
        ft_list[h].append((dst, pdf_id, 0.5))
        bt_list[h].append((h, pdf_id, 0.5))
        bt_list[dst].append((h, pdf_id, 0.5))

    def flatten(items: list[list[tuple[int, int, float]]]):
        first: list[int] = []
        second: list[int] = []
        states: list[int] = []
        pdfs: list[int] = []
        probs: list[float] = []
        for transitions in items:
            first.append(len(states))
            for state, pdf, prob in transitions:
                states.append(state)
                pdfs.append(pdf)
                probs.append(prob)
            second.append(len(states))
        return (
            torch.tensor(first, dtype=torch.int32, device=device),
            torch.tensor(second, dtype=torch.int32, device=device),
            torch.tensor(states, dtype=torch.int32, device=device),
            torch.tensor(pdfs, dtype=torch.int32, device=device),
            torch.tensor(probs, dtype=torch.float32, device=device),
        )

    return (*flatten(bt_list), *flatten(ft_list))


def _ref_forward(bt_first, bt_second, trans_hmm_state, trans_pdf_id, trans_prob, num_sequences, num_hmm_states, probs, prob_stride, prev_alpha):
    out = torch.zeros(num_hmm_states * num_sequences, dtype=torch.float32)
    inv_scale = 1.0 / prev_alpha[num_hmm_states * num_sequences : (num_hmm_states + 1) * num_sequences]
    for h in range(num_hmm_states):
        total = torch.zeros(num_sequences, dtype=torch.float32)
        for t in range(int(bt_first[h]), int(bt_second[h])):
            prev_h = int(trans_hmm_state[t])
            pdf = int(trans_pdf_id[t])
            total += prev_alpha[prev_h * num_sequences : (prev_h + 1) * num_sequences] * float(trans_prob[t]) * probs[pdf * prob_stride : pdf * prob_stride + num_sequences]
        out[h * num_sequences : (h + 1) * num_sequences] = total * inv_scale
    return out


def _ref_penalize(in_data, rows: int, cols: int, in_stride: int, limit: float, scale: float, out_deriv, out_stride: int):
    out = out_deriv.clone()
    for row in range(rows):
        for col in range(cols):
            val = float(in_data[row * in_stride + col])
            if val > limit:
                out[row * out_stride + col] -= scale * (val - limit)
            elif val < -limit:
                out[row * out_stride + col] -= scale * (val + limit)
    return out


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
        "atol": atol,
        "rtol": rtol,
    }


def _run_direct_hygon_cases() -> dict[str, object]:
    lib = _load_lib()
    results: list[dict[str, object]] = []
    dev = "cuda"

    for num_seq, num_states, num_pdf, tag in ((2, 4, 3, "tiny"), (4, 8, 4, "small"), (17, 12, 7, "padded")):
        (
            bt_first,
            bt_second,
            bt_hmm_state,
            bt_pdf_id,
            bt_prob,
            _ft_first,
            _ft_second,
            _ft_hmm_state,
            _ft_pdf_id,
            _ft_prob,
        ) = _make_simple_hmm(num_states, num_pdf, dev)
        prob_stride = num_seq + (3 if tag == "padded" else 0)
        probs = torch.rand(num_pdf, prob_stride, device=dev) + 0.1
        prev_alpha_2d = torch.rand(num_states, num_seq, device=dev) + 0.1
        scale_row = prev_alpha_2d.sum(dim=0).unsqueeze(0)
        prev_alpha = torch.cat([prev_alpha_2d.reshape(-1), scale_row.reshape(-1)])
        got = torch.zeros(num_states * num_seq, device=dev)
        lib.triton_chain_hmm_forward_f32(
            _gptr(bt_first),
            _gptr(bt_second),
            _gptr(bt_hmm_state),
            _gptr(bt_pdf_id),
            _gptr(bt_prob),
            num_seq,
            num_states,
            _gptr(probs.reshape(-1)),
            prob_stride,
            _gptr(prev_alpha),
            _gptr(got),
            None,
        )
        torch.cuda.synchronize()
        ref = _ref_forward(
            bt_first.cpu(),
            bt_second.cpu(),
            bt_hmm_state.cpu(),
            bt_pdf_id.cpu(),
            bt_prob.cpu(),
            num_seq,
            num_states,
            probs.reshape(-1).cpu(),
            prob_stride,
            prev_alpha.cpu(),
        )
        results.append(_check(f"chain_hmm_forward_{tag}", ref, got))

    for num_seq, num_states, num_pdf, tag in ((4, 6, 4, "small"), (9, 16, 6, "padded")):
        (
            _bt_first,
            _bt_second,
            _bt_hmm_state,
            _bt_pdf_id,
            _bt_prob,
            ft_first,
            ft_second,
            ft_hmm_state,
            ft_pdf_id,
            ft_prob,
        ) = _make_simple_hmm(num_states, num_pdf, dev)
        prob_stride = num_seq + (3 if tag == "padded" else 0)
        deriv_stride = prob_stride
        probs = torch.rand(num_pdf, prob_stride, device=dev) + 0.1
        this_alpha_2d = torch.rand(num_states, num_seq, device=dev) + 0.1
        this_alpha = torch.cat([this_alpha_2d.reshape(-1), torch.ones(num_seq, device=dev)])
        next_beta = torch.rand(num_states * num_seq, device=dev) + 0.1
        this_beta = torch.zeros(num_states * num_seq, device=dev)
        log_prob_deriv = torch.zeros(num_pdf * deriv_stride, device=dev)
        lib.triton_chain_hmm_backward_f32(
            _gptr(ft_first),
            _gptr(ft_second),
            _gptr(ft_hmm_state),
            _gptr(ft_pdf_id),
            _gptr(ft_prob),
            num_seq,
            num_states,
            _gptr(probs.reshape(-1)),
            prob_stride,
            _gptr(this_alpha),
            _gptr(next_beta),
            _gptr(this_beta),
            _gptr(log_prob_deriv),
            deriv_stride,
            None,
        )
        torch.cuda.synchronize()
        results.append(
            {
                "name": f"chain_hmm_backward_nonnegative_{tag}",
                "passed": bool((this_beta >= -1e-5).all().item() and (log_prob_deriv >= -1e-5).all().item()),
            }
        )

    for rows, cols, in_stride, out_stride, limit, scale, tag in (
        (4, 8, 8, 8, 1.0, 10.0, "small"),
        (33, 17, 24, 24, 2.0, 0.05, "padded"),
    ):
        in_data = torch.randn(rows, in_stride, device=dev) * 3.0
        out_orig = torch.randn(rows, out_stride, device=dev)
        got = out_orig.clone()
        lib.triton_penalize_out_of_range_f32(
            _gptr(in_data.reshape(-1)),
            rows,
            cols,
            in_stride,
            ctypes.c_float(limit),
            ctypes.c_float(scale),
            _gptr(got.reshape(-1)),
            out_stride,
            None,
        )
        torch.cuda.synchronize()
        ref = _ref_penalize(in_data.reshape(-1).cpu(), rows, cols, in_stride, limit, scale, out_orig.reshape(-1).cpu(), out_stride)
        results.append(_check(f"penalize_out_of_range_{tag}", ref.reshape(rows, out_stride)[:, :cols], got.detach().cpu().reshape(rows, out_stride)[:, :cols], atol=1e-5))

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
        "hygon",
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

    direct_summary = _run_direct_hygon_cases() if completed.returncode == 0 and torch.cuda.is_available() else {
        "status": "skipped",
        "passed": 0,
        "failed": 1,
        "cases": [],
        "reason": "kernel-test failed or Hygon DTK torch.cuda device not available",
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
        reason = "direct Hygon chain_hmm cases failed"
        failed += int(direct_summary.get("failed", 1))

    result = {
        "schema_version": "1.0",
        "platform": "hygon",
        "module": "chain_hmm",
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
    (args.out_dir / "dispatch-module-summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0 if completed.returncode == 0 and status in {"passed", "passed_with_known_failures"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
