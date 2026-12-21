#!/usr/bin/env python3
"""Hygon dispatch-test launcher."""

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
KERNEL_TEST_SCRIPT = REPO_ROOT / "src" / "triton" / "tests" / "kernel-test" / "kernel-test-script"
if str(KERNEL_TEST_SCRIPT) not in sys.path:
    sys.path.insert(0, str(KERNEL_TEST_SCRIPT))

from core.platform_env_record import apply_platform_env, load_platform_env  # noqa: E402

SCRIPT_DIR = Path(__file__).resolve().parent / "dispatch-test-script"
RESULT_ROOT = Path(__file__).resolve().parent / "dispatch-test-result"
_HYGON_ENV = load_platform_env("hygon", "runtime")
DEFAULT_PYTHON = Path(
    os.environ.get("KERNEL_TEST_HYGON_PYTHON")
    or dict(_HYGON_ENV.get("python", {})).get("interpreter")
    or "/opt/python/3.10.16/bin/python"
)

MODULES = [
    ("elementwise", "test_dispatch_elementwise.py", "cudamatrix/elementwise_unary+elementwise_binary"),
    ("vec_rowcol", "test_dispatch_vec_rowcol.py", "cudamatrix/vec_rowcol"),
    ("add_diag_vec_mat", "test_dispatch_add_diag_vec_mat.py", "cudamatrix/add_diag_vec_mat"),
    ("reduction", "test_dispatch_reduction.py", "cudamatrix/reduction"),
    ("reduction_ext", "test_dispatch_reduction_ext.py", "cudamatrix/reduction_ext"),
    ("softmax_norm", "test_dispatch_softmax_norm.py", "cudamatrix/softmax_norm"),
    ("activation_diff", "test_dispatch_activation_diff.py", "cudamatrix/activation_diff"),
    ("trace_and_diag", "test_dispatch_trace_and_diag.py", "cudamatrix/trace_and_diag"),
    ("copy_ops", "test_dispatch_copy_ops.py", "cudamatrix/copy_ops"),
    ("compress", "test_dispatch_compress.py", "cudamatrix/compress"),
    ("fused_ops", "test_dispatch_fused_ops.py", "cudamatrix/fused_ops"),
    ("training_ops", "test_dispatch_training_ops.py", "cudamatrix/training_ops"),
    ("sparse_ops", "test_dispatch_sparse_ops.py", "cudamatrix/sparse_ops"),
    ("chain_hmm", "test_dispatch_chain_hmm.py", "chain/chain_hmm"),
    ("spectral", "test_dispatch_spectral.py", "cudafeat/spectral"),
    ("cmvn", "test_dispatch_cmvn.py", "cudafeat/cmvn"),
    ("ivector", "test_dispatch_ivector.py", "cudafeat/ivector"),
    ("batched_cmvn", "test_dispatch_batched_cmvn.py", "cudafeat/batched_cmvn"),
    ("batched_spectral", "test_dispatch_batched_spectral.py", "cudafeat/batched_spectral"),
    ("batched_ivector", "test_dispatch_batched_ivector.py", "cudafeat/batched_ivector"),
    ("batched_nnet3", "test_dispatch_batched_nnet3.py", "cudadecoder/batched_nnet3"),
    ("cuda_decoder", "test_dispatch_cuda_decoder.py", "cudadecoder/cuda_decoder"),
    ("mat_copy_ext", "test_dispatch_mat_copy_ext.py", "cudamatrix/mat_copy_ext"),
    ("vec_seq_ops", "test_dispatch_vec_seq_ops.py", "cudamatrix/vec_seq_ops"),
    ("grad_ops", "test_dispatch_grad_ops.py", "cudamatrix/grad_ops"),
    ("lstm", "test_dispatch_lstm.py", "cudamatrix/lstm"),
    ("indexed_ops", "test_dispatch_indexed_ops.py", "cudamatrix/indexed_ops"),
]


def _prepend_env_path(env: dict[str, str], key: str, paths: list[Path]) -> None:
    existing = [item for item in env.get(key, "").split(":") if item]
    parts: list[str] = []
    seen: set[str] = set()
    for path in [str(item) for item in paths] + existing:
        if path in seen:
            continue
        seen.add(path)
        parts.append(path)
    if parts:
        env[key] = ":".join(parts)


def _env() -> dict[str, str]:
    env = os.environ.copy()
    payload = apply_platform_env(env, "hygon", "runtime")
    _prepend_env_path(env, "PATH", [Path(item) for item in payload.get("path_entries", [])])
    _prepend_env_path(env, "LD_LIBRARY_PATH", [Path(item) for item in payload.get("library_paths", [])])
    return env


def _with_profile(command: list[str], args: argparse.Namespace, profile_dir: Path) -> list[str]:
    if not args.profile_on:
        return command
    if args.profile_tool != "rocprofv2":
        raise SystemExit(f"Unsupported Hygon profile tool: {args.profile_tool}")
    profile_dir.mkdir(parents=True, exist_ok=True)
    profiler = dict(load_platform_env("hygon", "runtime").get("profiler", {}))
    tool = Path(args.profile_command or profiler.get("path") or "/opt/dtk-25.04.2/rocprofiler/bin/rocprofv2")
    return [
        str(tool),
        "--plugin",
        "file",
        "--kernel-trace",
        "--hip-trace",
        "-d",
        str(profile_dir),
        *command,
    ]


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
    profile_dir = module_out_dir / "profile" / args.profile_tool if args.profile_on else None
    run_command = _with_profile(command, args, profile_dir) if profile_dir else command
    started = time.time()
    completed = subprocess.run(run_command, cwd=REPO_ROOT, env=env, text=True, capture_output=True, check=False)
    elapsed = time.time() - started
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
        "profile": {
            "enabled": bool(args.profile_on),
            "tool": args.profile_tool if args.profile_on else None,
            "dir": str(profile_dir) if profile_dir else None,
            "command": " ".join(run_command) if args.profile_on else "",
        },
        "output_dir": str(module_out_dir),
        "module_summary": str(module_summary_path) if module_summary_path.exists() else "",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Kaldi Triton dispatch-test launcher for Hygon")
    parser.add_argument("--module", default=None)
    parser.add_argument("--python-executable", type=Path, default=DEFAULT_PYTHON)
    parser.add_argument("--no-force-rebuild", action="store_true")
    parser.add_argument("--profile-on", action="store_true")
    parser.add_argument("--profile-tool", default="rocprofv2")
    parser.add_argument("--profile-command", default=None)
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
        print(f"[hygon dispatch-test] running {module[0]}")
        records.append(_run_module(module, args, run_dir, env))

    total_failed = sum(record["failed"] for record in records)
    status = "passed" if total_failed == 0 and all(record["returncode"] == 0 for record in records) else "failed"
    summary = {
        "schema_version": "1.0",
        "platform": "hygon",
        "status": status,
        "profile": {
            "enabled": bool(args.profile_on),
            "tool": args.profile_tool if args.profile_on else None,
        },
        "modules": records,
    }
    summary_path = run_dir / "dispatch-summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[hygon dispatch-test] status={status} output={run_dir}")
    return 0 if status == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
