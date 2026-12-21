#!/usr/bin/env python3
"""
Kaldi Triton Dispatch tests main entry for NVIDIA.

This launcher keeps the module scripts in
`src/triton/tests/platform-test/nvidia/dispatch-test/dispatch-test-script/` as the
implementation backend, but the visible entrypoint, result directory, and
terminology now use dispatch-test semantics.

Usage:
  cd "$KALDI_ROOT"
  python src/triton/tests/platform-test/nvidia/dispatch-test/dispatch-test-launch.py \
    [--module <name>] [--no-report]
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[6]
TRITON_ROOT = REPO_ROOT / "src" / "triton"

SCRIPT_DIR = Path(__file__).resolve().parent / "dispatch-test-script"
RESULT_DIR = Path(__file__).parent / "dispatch-test-result"

if str(TRITON_ROOT) not in sys.path:
    sys.path.insert(0, str(TRITON_ROOT))

MODULES = [
    ("elementwise",        "test_dispatch_elementwise.py",
     "elementwise_unary + binary  (24 kernels)",
     "generated/cudamatrix/triton_elementwise.cc"),
    ("vec_rowcol",         "test_dispatch_vec_rowcol.py",
     "vec_rowcol  (10 kernels)",
     "generated/cudamatrix/triton_vec_rowcol.cc"),
    ("add_diag_vec_mat",   "test_dispatch_add_diag_vec_mat.py",
     "add_diag_vec_mat  (1 kernel)",
     "generated/cudamatrix/triton_add_diag_vec_mat.cc"),
    ("reduction",          "test_dispatch_reduction.py",
     "reduction  (8 kernels)",
     "generated/cudamatrix/triton_reduction.cc"),
    ("softmax_norm",       "test_dispatch_softmax_norm.py",
     "softmax_norm  (5 kernels)",
     "generated/cudamatrix/triton_softmax.cc"),
    ("activation_diff",    "test_dispatch_activation_diff.py",
     "activation_diff  (8 kernels dispatched)",
     "generated/cudamatrix/triton_activation_diff.cc"),
    ("trace_and_diag",     "test_dispatch_trace_diag.py",
     "trace_and_diag  (10 kernels)",
     "generated/cudamatrix/triton_trace_diag.cc"),
    ("copy_ops",           "test_dispatch_copy_ops.py",
     "copy_ops  (15/16 kernels dispatched)",
     "generated/cudamatrix/triton_copy_ops.cc"),
    ("training_ops",       "test_dispatch_training_ops.py",
     "training_ops  (3 kernels)",
     "generated/cudamatrix/triton_training_ops.cc"),
    ("chain_hmm",          "test_dispatch_chain_hmm.py",
     "chain/chain_hmm  (3 kernels)",
     "generated/chain/triton_chain_hmm.cc"),
    ("spectral",           "test_dispatch_spectral.py",
     "cudafeat/spectral  (6 kernels)",
     "generated/cudafeat/triton_spectral.cc"),
    ("cmvn",               "test_dispatch_cmvn.py",
     "cudafeat/cmvn  (3 kernels)",
     "generated/cudafeat/triton_cmvn.cc"),
    ("ivector",            "test_dispatch_ivector.py",
     "cudafeat/ivector  (3 kernels)",
     "generated/cudafeat/triton_ivector.cc"),
    ("vec_seq_ops",        "test_dispatch_vec_seq_ops.py",
     "vec_seq_ops  (13/14 kernels dispatched)",
     "generated/cudamatrix/triton_vec_seq_ops.cc"),
    ("mat_copy_ext",       "test_dispatch_mat_copy_ext.py",
     "mat_copy_ext  (7 kernels dispatched)",
     "generated/cudamatrix/triton_mat_copy_ext.cc"),
    ("reduction_ext",      "test_dispatch_reduction_ext.py",
     "reduction_ext  (5 C functions, A8)",
     "generated/cudamatrix/triton_reduction_ext.cc"),
    ("sparse_ops",         "test_dispatch_sparse_ops.py",
     "sparse_ops  (7 kernels dispatched, A1)",
     "generated/cudamatrix/triton_sparse_ops.cc"),
    ("indexed_ops",        "test_dispatch_indexed_ops.py",
     "indexed_ops  (7 kernels dispatched, A7)",
     "generated/cudamatrix/triton_indexed_ops.cc"),
    ("compress",           "test_dispatch_compress.py",
     "compress  (13 C functions, A6 integer compress/uncompress)",
     "generated/cudamatrix/triton_compress.cc"),
    ("grad_ops",           "test_dispatch_grad_ops.py",
     "grad_ops  (2 kernels dispatched, A4)",
     "generated/cudamatrix/triton_grad_ops.cc"),
    ("lstm",               "test_dispatch_lstm.py",
     "lstm  (2 kernels dispatched, A5)",
     "generated/cudamatrix/triton_lstm.cc"),
    ("fused_ops",          "test_dispatch_fused_ops.py",
     "cudamatrix/fused_ops  (4 kernels dispatched, CUDA-compat fused)",
     "generated/cudamatrix/triton_fused_ops.cc"),
    ("batched_spectral",   "test_dispatch_batched_spectral.py",
     "cudafeat/batched_spectral  (7 kernels dispatched, B2)",
     "generated/cudafeat/triton_batched_spectral.cc"),
    ("batched_cmvn",       "test_dispatch_batched_cmvn.py",
     "cudafeat/batched_cmvn  (2 kernels dispatched, B1)",
     "generated/cudafeat/triton_batched_cmvn.cc"),
    ("batched_ivector",    "test_dispatch_batched_ivector.py",
     "cudafeat/batched_ivector  (11 kernels dispatched, B3)",
     "generated/cudafeat/triton_batched_ivector.cc"),
    ("batched_nnet3",      "test_dispatch_batched_nnet3.py",
     "cudadecoder/batched_nnet3  (3 kernels dispatched, C1)",
     "generated/cudadecoder/triton_batched_nnet3.cc"),
    ("cuda_decoder",       "test_dispatch_cuda_decoder.py",
     "cudadecoder/cuda_decoder  (31 direct AOT entry points scripted, C2)",
     "generated/cudadecoder/triton_cuda_decoder.cc"),
]


def check_prerequisites(modules):
    missing = []
    for name, _, _, cc_rel in modules:
        cc = TRITON_ROOT / cc_rel
        if not cc.exists():
            missing.append((name, cc))
    if missing:
        print("⚠️  以下模块的 AOT 生成文件缺失（dispatch-test 将跳过或失败）：")
        for name, cc in missing:
            print(f"   {name}: {cc}")
        print("   请在 GPU 机器上运行对应的 aot/compile_<module>.py 后重试。\n")
    return missing


_CRASH_SIGNALS = {-11: "SIGSEGV", -6: "SIGABRT", -4: "SIGILL", -8: "SIGFPE"}


def _parse_stdout(stdout: str) -> tuple[int, int, list[str]]:
    passed = failed = 0

    m = re.search(
        r"Results:\s*(\d+)(?:/\d+)?\s+passed[,\s]+(\d+)(?:/\d+)?\s+failed",
        stdout,
    )
    if m:
        passed, failed = int(m.group(1)), int(m.group(2))
    else:
        m = re.search(r"Results:\s*(\d+)(?:/\d+)?\s+passed", stdout)
        if m:
            passed = int(m.group(1))
            failed = stdout.count("  FAIL  ")
        else:
            m_p = re.search(r"(\d+)\s+passed", stdout)
            m_f = re.search(r"(\d+)\s+failed", stdout)
            passed = int(m_p.group(1)) if m_p else stdout.count("  PASS  ")
            failed = int(m_f.group(1)) if m_f else stdout.count("  FAIL  ")

    failures = []
    in_failed_section = False
    for line in stdout.splitlines():
        if "  FAIL  " in line:
            failures.append(line.split("  FAIL  ", 1)[1].strip())
            continue
        s = line.strip()
        if re.match(r"FAILED .+::", s):
            failures.append(s.removeprefix("FAILED ").strip())
            continue
        if s == "Failed tests:":
            in_failed_section = not failures
            continue
        if in_failed_section:
            if s and not s.startswith("="):
                failures.append(s)
            else:
                in_failed_section = False

    return passed, failed, failures


def run_module(script_name: str) -> dict:
    script_path = SCRIPT_DIR / script_name
    t0 = time.time()
    try:
        proc = subprocess.run(
            [sys.executable, str(script_path)],
            capture_output=True,
            text=True,
            timeout=180,
            cwd=str(TRITON_ROOT),
        )
        elapsed = time.time() - t0
        stdout = proc.stdout + proc.stderr

        if proc.stdout:
            print(proc.stdout, end="", flush=True)
        if proc.stderr:
            print(proc.stderr, end="", flush=True)

        passed, failed, failures = _parse_stdout(stdout)

        if proc.returncode < 0:
            sig = _CRASH_SIGNALS.get(proc.returncode, f"SIG{-proc.returncode}")
            return {
                "passed": passed,
                "failed": max(failed, 1),
                "failures": failures,
                "elapsed": elapsed,
                "error": f"Killed by {sig} (crash before completion)",
            }

        has_results = bool(re.search(r"Results:\s*\d+", stdout))
        has_traceback = "Traceback (most recent call last):" in stdout
        if proc.returncode == 1 and has_traceback and not has_results:
            return {
                "passed": passed,
                "failed": max(failed, 1),
                "failures": failures,
                "elapsed": elapsed,
                "error": "Python exception (crash before summary)",
            }

        return {
            "passed": passed,
            "failed": failed,
            "failures": failures,
            "elapsed": elapsed,
            "error": None if proc.returncode in (0, 1) else f"exit({proc.returncode})",
        }

    except subprocess.TimeoutExpired:
        elapsed = time.time() - t0
        return {
            "passed": 0,
            "failed": 1,
            "failures": ["TIMEOUT (>180s)"],
            "elapsed": elapsed,
            "error": "TIMEOUT",
        }
    except Exception:
        elapsed = time.time() - t0
        return {
            "passed": 0,
            "failed": 1,
            "failures": [],
            "elapsed": elapsed,
            "error": traceback.format_exc(),
        }


def build_report(results, missing_names, timestamp, total_elapsed) -> str:
    total_pass = sum(r["passed"] for _, _, _, r in results)
    total_fail = sum(r["failed"] for _, _, _, r in results)
    total_cases = total_pass + total_fail
    rate = f"{total_pass / total_cases * 100:.1f}%" if total_cases else "N/A"

    lines = [
        "# Dispatch Test Execution Report",
        "",
        f"**Execution Time**: {timestamp}",
        f"**CUDA Device**: {_cuda_name()}",
        f"**Total Elapsed**: {total_elapsed:.1f}s",
        "",
    ]

    if missing_names:
        lines += [
            "## Warning: Missing generated files",
            "",
        ]
        for n in missing_names:
            lines.append(f"- `{n}`")
        lines.append("")

    lines += [
        "## Summary",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Total Cases | {total_cases} |",
        f"| Passed | {total_pass} |",
        f"| Failed | {total_fail} |",
        f"| Pass Rate | {rate} |",
        "",
        "## Module Details",
        "",
        "| Module | Description | Passed | Failed | Pass Rate | Elapsed(s) | Status |",
        "|---|---|:---:|:---:|:---:|:---:|:---:|",
    ]

    for name, _, desc, r in results:
        p, f_ = r["passed"], r["failed"]
        tot = p + f_
        pct = f"{p / tot * 100:.0f}%" if tot else "—"
        et = f"{r['elapsed']:.1f}"
        if r["error"] and "exit(" not in r["error"] and r["error"] != "TIMEOUT":
            status = "CRASH" if "Killed by" in (r["error"] or "") else "ERROR"
        elif r["error"] == "TIMEOUT":
            status = "TIMEOUT"
        elif f_ == 0 and tot > 0:
            status = "PASS"
        elif f_ > 0:
            status = "FAIL"
        else:
            status = "SKIP"
        lines.append(f"| {name} | {desc} | {p} | {f_} | {pct} | {et} | {status} |")

    failed = [(n, d, r) for n, _, d, r in results if r["failed"] > 0 or r["error"]]
    if failed:
        lines += ["", "## Failure Details", ""]
        for name, _, r in failed:
            lines.append(f"### {name}")
            if r["error"] and "sys.exit" not in r["error"]:
                lines.append(f"```\n{r['error']}\n```")
            for msg in r.get("failures", []):
                lines.append(f"- {msg}")
            lines.append("")
    else:
        lines += ["", "## Failure Details", "", "No failed cases."]

    return "\n".join(lines) + "\n"


def _cuda_name() -> str:
    try:
        import torch
        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A"
    except Exception:
        return "unknown"


def main() -> None:
    parser = argparse.ArgumentParser(description="Kaldi Triton dispatch-test launcher for NVIDIA")
    parser.add_argument("--module", default=None)
    parser.add_argument("--no-report", action="store_true")
    args = parser.parse_args()

    try:
        import torch
        if not torch.cuda.is_available():
            print("ERROR: CUDA not available.")
            sys.exit(1)
    except ImportError:
        print("ERROR: torch not installed.")
        sys.exit(1)

    modules = MODULES
    if args.module:
        modules = [m for m in MODULES if m[0] == args.module]
        if not modules:
            print(f"ERROR: module '{args.module}' not found.")
            sys.exit(1)

    missing = check_prerequisites(modules)
    missing_names = [n for n, _ in missing]

    print("=" * 70)
    print("Kaldi Triton Dispatch Test  (dispatch layer)")
    print(f"CUDA: {_cuda_name()}")
    print("=" * 70)

    results = []
    total_t0 = time.time()

    for name, script, desc, _ in modules:
        print(f"\n{'─' * 60}")
        print(f"[{name}]  {desc}")
        print(f"{'─' * 60}")
        r = run_module(script)
        results.append((name, script, desc, r))
        print(f"\n  → {r['passed']} passed / {r['failed']} failed  ({r['elapsed']:.1f}s)")

    total_elapsed = time.time() - total_t0
    total_pass = sum(r["passed"] for _, _, _, r in results)
    total_fail = sum(r["failed"] for _, _, _, r in results)
    total_cases = total_pass + total_fail

    print("\n" + "=" * 70)
    print(f"Total: {total_pass}/{total_cases} passed  {total_fail} failed  ({total_elapsed:.1f}s)")
    print("=" * 70)

    if not args.no_report:
        ts = datetime.now().strftime("%Y%m%d%H%M")
        RESULT_DIR.mkdir(parents=True, exist_ok=True)
        rp = RESULT_DIR / f"dispatch-test-result-{ts}.md"
        rp.write_text(build_report(
            results, missing_names,
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            total_elapsed))
        print(f"\nReport written to: {rp}")

    sys.exit(0 if total_fail == 0 else 1)


if __name__ == "__main__":
    main()
