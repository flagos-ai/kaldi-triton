#!/usr/bin/env python3
"""T-HEAD dispatch-test launcher."""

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
SCRIPT_DIR = Path(__file__).resolve().parent / "dispatch-test-script"
RESULT_ROOT = Path(__file__).resolve().parent / "dispatch-test-result"
DEFAULT_PYTHON = Path(sys.executable)

MODULES = [
    ("activation_diff", "test_dispatch_activation_diff.py", "cudamatrix/activation_diff"),
    ("add_diag_vec_mat", "test_dispatch_add_diag_vec_mat.py", "cudamatrix/add_diag_vec_mat"),
    ("batched_cmvn", "test_dispatch_batched_cmvn.py", "cudafeat/batched_cmvn"),
    ("batched_ivector", "test_dispatch_batched_ivector.py", "cudafeat/batched_ivector"),
    ("batched_nnet3", "test_dispatch_batched_nnet3.py", "cudadecoder/batched_nnet3"),
    ("batched_spectral", "test_dispatch_batched_spectral.py", "cudafeat/batched_spectral"),
    ("chain_hmm", "test_dispatch_chain_hmm.py", "chain/chain_hmm"),
    ("cmvn", "test_dispatch_cmvn.py", "cudafeat/cmvn"),
    ("compress", "test_dispatch_compress.py", "cudamatrix/compress"),
    ("copy_ops", "test_dispatch_copy_ops.py", "cudamatrix/copy_ops"),
    ("cuda_decoder", "test_dispatch_cuda_decoder.py", "cudadecoder/cuda_decoder"),
    ("elementwise", "test_dispatch_elementwise.py", "cudamatrix/elementwise_unary + elementwise_binary"),
    ("fused_ops", "test_dispatch_fused_ops.py", "cudamatrix/fused_ops"),
    ("grad_ops", "test_dispatch_grad_ops.py", "cudamatrix/grad_ops"),
    ("ivector", "test_dispatch_ivector.py", "cudafeat/ivector"),
    ("indexed_ops", "test_dispatch_indexed_ops.py", "cudamatrix/indexed_ops"),
    ("lstm", "test_dispatch_lstm.py", "cudamatrix/lstm"),
    ("mat_copy_ext", "test_dispatch_mat_copy_ext.py", "cudamatrix/mat_copy_ext"),
    ("reduction", "test_dispatch_reduction.py", "cudamatrix/reduction"),
    ("reduction_ext", "test_dispatch_reduction_ext.py", "cudamatrix/reduction_ext"),
    ("sparse_ops", "test_dispatch_sparse_ops.py", "cudamatrix/sparse_ops"),
    ("spectral", "test_dispatch_spectral.py", "cudafeat/spectral"),
    ("softmax_norm", "test_dispatch_softmax_norm.py", "cudamatrix/softmax_norm"),
    ("trace_and_diag", "test_dispatch_trace_and_diag.py", "cudamatrix/trace_and_diag"),
    ("training_ops", "test_dispatch_training_ops.py", "cudamatrix/training_ops"),
    ("vec_rowcol", "test_dispatch_vec_rowcol.py", "cudamatrix/vec_rowcol"),
    ("vec_seq_ops", "test_dispatch_vec_seq_ops.py", "cudamatrix/vec_seq_ops"),
]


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
    if not args.no_force_rebuild:
        command.append("--force-rebuild")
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
    parser = argparse.ArgumentParser(description="Kaldi Triton dispatch-test launcher for T-HEAD")
    parser.add_argument("--module", default=None)
    parser.add_argument("--python-executable", type=Path, default=DEFAULT_PYTHON)
    parser.add_argument("--no-force-rebuild", action="store_true")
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

    records = []
    for module in modules:
        print(f"[t-head dispatch-test] running {module[0]}")
        records.append(_run_module(module, args, run_dir, env))

    total_failed = sum(record["failed"] for record in records)
    status = "passed" if total_failed == 0 and all(record["returncode"] == 0 for record in records) else "failed"

    summary = {
        "schema_version": "1.0",
        "platform": "t-head",
        "status": status,
        "modules": records,
    }
    summary_path = run_dir / "dispatch-summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[t-head dispatch-test] status={status} output={run_dir}")
    return 0 if status == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
