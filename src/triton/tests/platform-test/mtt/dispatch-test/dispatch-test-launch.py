#!/usr/bin/env python3
"""MTT (Moore Threads) dispatch-test launcher."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[6]
TRITON_ROOT = REPO_ROOT / "src" / "triton"
SCRIPT_DIR = Path(__file__).resolve().parent / "dispatch-test-script"
RESULT_ROOT = Path(__file__).resolve().parent / "dispatch-test-result"
DEFAULT_PYTHON = Path(sys.executable)

MODULES = [
    ("add_diag_vec_mat", "test_dispatch_add_diag_vec_mat.py", "cudamatrix/add_diag_vec_mat"),
    ("elementwise", "test_dispatch_elementwise.py", "cudamatrix/elementwise_unary + elementwise_binary"),
    ("softmax_norm", "test_dispatch_softmax_norm.py", "cudamatrix/softmax_norm"),
    ("activation_diff", "test_dispatch_activation_diff.py", "cudamatrix/activation_diff"),
    ("reduction", "test_dispatch_reduction.py", "cudamatrix/reduction"),
    ("reduction_ext", "test_dispatch_reduction_ext.py", "cudamatrix/reduction_ext"),
    ("vec_rowcol", "test_dispatch_vec_rowcol.py", "cudamatrix/vec_rowcol"),
    ("trace_and_diag", "test_dispatch_trace_and_diag.py", "cudamatrix/trace_and_diag"),
    ("copy_ops", "test_dispatch_copy_ops.py", "cudamatrix/copy_ops"),
    ("training_ops", "test_dispatch_training_ops.py", "cudamatrix/training_ops"),
    ("chain_hmm", "test_dispatch_chain_hmm.py", "chain/chain_hmm"),
    ("spectral", "test_dispatch_spectral.py", "cudafeat/spectral"),
    ("cmvn", "test_dispatch_cmvn.py", "cudafeat/cmvn"),
    ("batched_spectral", "test_dispatch_batched_spectral.py", "cudafeat/batched_spectral"),
    ("batched_cmvn", "test_dispatch_batched_cmvn.py", "cudafeat/batched_cmvn"),
    ("batched_ivector", "test_dispatch_batched_ivector.py", "cudafeat/batched_ivector"),
    ("batched_nnet3", "test_dispatch_batched_nnet3.py", "cudadecoder/batched_nnet3"),
    ("cuda_decoder", "test_dispatch_cuda_decoder.py", "cudadecoder/cuda_decoder"),
    ("ivector", "test_dispatch_ivector.py", "cudafeat/ivector"),
    ("sparse_ops", "test_dispatch_sparse_ops.py", "cudamatrix/sparse_ops"),
    ("mat_copy_ext", "test_dispatch_mat_copy_ext.py", "cudamatrix/mat_copy_ext"),
    ("vec_seq_ops", "test_dispatch_vec_seq_ops.py", "cudamatrix/vec_seq_ops"),
    ("grad_ops", "test_dispatch_grad_ops.py", "cudamatrix/grad_ops"),
    ("lstm", "test_dispatch_lstm.py", "cudamatrix/lstm"),
    ("compress", "test_dispatch_compress.py", "cudamatrix/compress"),
    ("indexed_ops", "test_dispatch_indexed_ops.py", "cudamatrix/indexed_ops"),
    ("fused_ops", "test_dispatch_fused_ops.py", "cudamatrix/fused_ops"),
]


def _env() -> dict[str, str]:
    env = os.environ.copy()
    musa_home = env.get("MUSA_HOME", "")
    env["MUSA_HOME"] = musa_home
    env["MUSA_PATH"] = musa_home
    env["MUSA_LIBDEVICE_PATH"] = f"{musa_home}/mtgpu/bitcode/libdevice.31.bc"
    env["PYTHONNOUSERSITE"] = "1"
    ld_parts = [
        "/opt/musa-sdk/MCCL_2.1.6/mccl/lib",
        "/opt/musa-sdk/muDNN_3.1.6/mudnn/lib",
        "/opt/mkl/lib",
        "/opt/kaldi-envs/envs-test/lib",
        "/opt/kaldi-envs/envs-test/lib/python3.10/site-packages/triton/_C",
        "/opt/kaldi-envs/triton-musa-s5000/lib/python3.10/site-packages/triton/_C",
        f"{musa_home}/lib",
        "/opt/musa-sdk/driver_lib",
    ]
    ld_path = ":".join(ld_parts)
    env["LD_LIBRARY_PATH"] = ld_path + ":" + env.get("LD_LIBRARY_PATH", "")
    env["PATH"] = f"{musa_home}/bin:" + env.get("PATH", "")
    return env


def _run_aot_compile(args: argparse.Namespace, run_dir: Path, env: dict[str, str]) -> dict:
    if args.no_force_rebuild:
        return {
            "status": "skipped",
            "reason": "--no-force-rebuild requested",
            "command": "",
            "returncode": 0,
            "stdout": "",
            "stderr": "",
            "elapsed_seconds": 0.0,
        }

    command = [
        "bash",
        str(TRITON_ROOT / "compile_all.sh"),
        "--platform",
        "mtt",
    ]
    compile_env = env.copy()
    compile_env["PYTHON"] = str(args.python_executable)
    t0 = time.time()
    completed = subprocess.run(
        command,
        cwd=TRITON_ROOT,
        env=compile_env,
        text=True,
        capture_output=True,
        check=False,
    )
    elapsed = time.time() - t0
    stdout_path = run_dir / "aot-compile-stdout.log"
    stderr_path = run_dir / "aot-compile-stderr.log"
    stdout_path.write_text(completed.stdout, encoding="utf-8")
    stderr_path.write_text(completed.stderr, encoding="utf-8")
    print(completed.stdout, end="")
    print(completed.stderr, end="", file=sys.stderr)
    return {
        "status": "passed" if completed.returncode == 0 else "failed",
        "reason": "compile_all.sh completed" if completed.returncode == 0 else "compile_all.sh failed",
        "command": " ".join(command),
        "returncode": completed.returncode,
        "stdout": str(stdout_path),
        "stderr": str(stderr_path),
        "elapsed_seconds": round(elapsed, 6),
    }


def _run_module(module: tuple[str, str, str], args: argparse.Namespace, run_dir: Path, env: dict[str, str]) -> dict:
    name, script_name, description = module
    module_out_dir = run_dir / name
    command = [
        str(args.python_executable),
        str(SCRIPT_DIR / script_name),
        "--out-dir",
        str(module_out_dir),
        "--python-executable",
        str(args.python_executable),
    ]
    if args.profile_on:
        command.append("--profile-on")
        if args.profile_tool:
            command.extend(["--profile-tool", args.profile_tool])
    t0 = time.time()
    completed = subprocess.run(command, cwd=REPO_ROOT, env=env, text=True, capture_output=True, check=False)
    elapsed = time.time() - t0
    module_out_dir.mkdir(parents=True, exist_ok=True)
    (module_out_dir / "launcher-stdout.log").write_text(completed.stdout, encoding="utf-8")
    (module_out_dir / "launcher-stderr.log").write_text(completed.stderr, encoding="utf-8")
    print(completed.stdout, end="")
    print(completed.stderr, end="", file=sys.stderr)

    module_summary_path = module_out_dir / "dispatch-module-summary.json"
    module_summary = json.loads(module_summary_path.read_text(encoding="utf-8")) if module_summary_path.exists() else {}
    status = module_summary.get("status", "failed")
    return {
        "module": name,
        "description": description,
        "status": status,
        "returncode": completed.returncode,
        "passed": int(module_summary.get("passed", 0)),
        "failed": int(module_summary.get("failed", 1 if completed.returncode else 0)),
        "elapsed_seconds": round(elapsed, 6),
        "command": " ".join(command),
        "output_dir": str(module_out_dir),
        "module_summary": str(module_summary_path) if module_summary_path.exists() else "",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Kaldi Triton dispatch-test launcher for MTT")
    parser.add_argument("--module", default=None)
    parser.add_argument("--python-executable", type=Path, default=DEFAULT_PYTHON)
    parser.add_argument("--no-force-rebuild", action="store_true")
    parser.add_argument("--profile-on", action="store_true")
    parser.add_argument("--profile-tool", default=None)
    args = parser.parse_args(argv)

    modules = MODULES
    if args.module:
        modules = [item for item in MODULES if item[0] == args.module]
        if not modules:
            raise SystemExit(f"Unknown module: {args.module}")

    run_id = f"{args.module or 'all'}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    run_dir = RESULT_ROOT / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    env = _env()

    print("[mtt dispatch-test] compiling all AOT artifacts")
    aot_compile = _run_aot_compile(args, run_dir, env)
    if aot_compile["status"] == "failed":
        summary = {
            "schema_version": "1.0",
            "platform": "mtt",
            "status": "failed",
            "aot_compile": aot_compile,
            "profile": {
                "requested": bool(args.profile_on),
                "tool": args.profile_tool or "",
                "status": "unsupported" if args.profile_on else "not-requested",
                "reason": "MTT command-line kernel profiler wrapper is not registered in this launcher; dependency scan is recorded by module tests.",
            },
            "modules": [],
        }
        summary_path = run_dir / "dispatch-summary.json"
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[mtt dispatch-test] status=failed output={run_dir}")
        return 1

    records = []
    for module in modules:
        print(f"[mtt dispatch-test] running {module[0]}")
        records.append(_run_module(module, args, run_dir, env))

    total_failed = sum(record["failed"] for record in records)
    status = "passed" if total_failed == 0 and all(record["returncode"] == 0 for record in records) else "failed"

    summary = {
        "schema_version": "1.0",
        "platform": "mtt",
        "status": status,
        "aot_compile": aot_compile,
        "profile": {
            "requested": bool(args.profile_on),
            "tool": args.profile_tool or "",
            "status": "unsupported" if args.profile_on else "not-requested",
            "reason": "MTT command-line kernel profiler wrapper is not registered in this launcher; dependency scan is recorded by module tests.",
        },
        "modules": records,
    }
    summary_path = run_dir / "dispatch-summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[mtt dispatch-test] status={status} output={run_dir}")
    return 0 if status == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
