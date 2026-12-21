#!/usr/bin/env python3
"""Cambricon dispatch-test launcher."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[6]
SCRIPT_DIR = Path(__file__).resolve().parent / "dispatch-test-script"
RESULT_ROOT = Path(__file__).resolve().parent / "dispatch-test-result"
# Resolve the interpreter from the current container/runtime rather than a
# host-specific virtualenv path.  The daily audit launcher supplies the image's
# interpreter via KALDI_AUDIT_PYTHON_EXECUTABLE; sys.executable is the safe
# fallback for direct invocation.
DEFAULT_PYTHON = Path(
    os.environ.get("KALDI_AUDIT_PYTHON_EXECUTABLE", sys.executable)
)
FORBIDDEN_VENDOR_PATTERNS = (
    "cuda",
    "cudart",
    "cublas",
    "cusolver",
    "cusparse",
    "libcuda",
    "nvidia",
)

MODULES = [
    ("add_diag_vec_mat", "test_dispatch_add_diag_vec_mat.py", "cudamatrix/add_diag_vec_mat"),
    ("activation_diff", "test_dispatch_activation_diff.py", "cudamatrix/activation_diff"),
    ("batched_nnet3", "test_dispatch_batched_nnet3.py", "cudadecoder/batched_nnet3"),
    ("chain_hmm", "test_dispatch_chain_hmm.py", "chain/chain_hmm"),
    ("batched_spectral", "test_dispatch_batched_spectral.py", "cudafeat/batched_spectral"),
    ("batched_cmvn", "test_dispatch_batched_cmvn.py", "cudafeat/batched_cmvn"),
    ("batched_ivector", "test_dispatch_batched_ivector.py", "cudafeat/batched_ivector"),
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
    ("softmax_norm", "test_dispatch_softmax_norm.py", "cudamatrix/softmax_norm"),
    ("spectral", "test_dispatch_spectral.py", "cudafeat/spectral"),
    ("training_ops", "test_dispatch_training_ops.py", "cudamatrix/training_ops"),
    ("trace_and_diag", "test_dispatch_trace_and_diag.py", "cudamatrix/trace_and_diag"),
    ("vec_seq_ops", "test_dispatch_vec_seq_ops.py", "cudamatrix/vec_seq_ops"),
    ("vec_rowcol", "test_dispatch_vec_rowcol.py", "cudamatrix/vec_rowcol"),
]


def _env() -> dict[str, str]:
    env = os.environ.copy()
    neuware_home = env.get("NEUWARE_HOME", "/usr/local/neuware")
    env["NEUWARE_HOME"] = neuware_home
    env["PYTHONNOUSERSITE"] = "1"
    env["LD_LIBRARY_PATH"] = f"{neuware_home}/lib64:" + env.get("LD_LIBRARY_PATH", "")
    env["PATH"] = f"{neuware_home}/bin:" + env.get("PATH", "")
    return env


def _scan_forbidden_vendor_refs(profile_dir: Path) -> list[dict[str, str]]:
    compiled_patterns = {
        "cuda": re.compile(r"(?<![a-z0-9_])cuda(?!_decoder|decoder|[a-z0-9_])"),
        "cudart": re.compile(r"(?<![a-z0-9_])cudart(?![a-z0-9_])"),
        "cublas": re.compile(r"(?<![a-z0-9_])cublas(?![a-z0-9_])"),
        "cusolver": re.compile(r"(?<![a-z0-9_])cusolver(?![a-z0-9_])"),
        "cusparse": re.compile(r"(?<![a-z0-9_])cusparse(?![a-z0-9_])"),
        "libcuda": re.compile(r"(?<![a-z0-9_])libcuda(?![a-z0-9_])"),
        "nvidia": re.compile(r"(?<![a-z0-9_])nvidia(?![a-z0-9_])"),
    }
    matches = []
    for path in profile_dir.rglob("*"):
        if not path.is_file() or path.suffix not in {".csv", ".txt"}:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        lower_text = text.lower()
        for pattern in FORBIDDEN_VENDOR_PATTERNS:
            matcher = compiled_patterns.get(pattern)
            if matcher and matcher.search(lower_text):
                matches.append({"path": str(path), "pattern": pattern})
    return matches


def _wrap_profile_command(command: list[str], args: argparse.Namespace, module_out_dir: Path) -> tuple[list[str], dict]:
    if not args.profile_on or args.profile_tool == "none":
        return command, {"enabled": False}
    if args.profile_dir:
        profile_root = (args.profile_dir / module_out_dir.name).resolve()
    else:
        profile_root = (module_out_dir / "profile").resolve()
    profile_root.mkdir(parents=True, exist_ok=True)
    if args.profile_tool == "cnperf":
        report_path = profile_root / "dispatch-test.cnperf-rep"
        cnperf_options = [
            str(args.cnperf_cli),
            "record",
            "-f",
            "-o",
            str(report_path),
            "--device_task=kernel,memcpy,memset,notifier,host_func",
            "--device_task_mode",
            "detail",
            "--cndrv_backtrace",
            "all",
            "--os_runtime_api",
        ]
        if args.cnperf_syscall:
            cnperf_options.extend(["--syscall", "process_tree"])
        return [*cnperf_options, *command], {
            "enabled": True,
            "tool": "cnperf",
            "dir": str(profile_root),
            "report": str(report_path),
            "info": str(profile_root / "cnperf-info.txt"),
            "summary_csv_dir": str(profile_root / "report-csv"),
            "kernel_csv_dir": str(profile_root / "kernel-csv"),
        }
    if args.profile_tool == "generic":
        if not args.profile_command_template:
            raise ValueError("--profile-command-template is required when --profile-tool generic")
        command_text = " ".join(command)
        rendered = args.profile_command_template.format(
            command=command_text,
            profile_output_dir=str(profile_root),
        )
        return ["bash", "-lc", rendered], {
            "enabled": True,
            "tool": "generic",
            "dir": str(profile_root),
            "command_template": args.profile_command_template,
        }
    raise ValueError(f"Unsupported profile tool for cambricon dispatch-test: {args.profile_tool}")


def _finalize_profile(profile: dict, env: dict[str, str], cnperf_cli: Path) -> dict:
    if not profile.get("enabled") or profile.get("tool") != "cnperf":
        return profile
    report_path = Path(profile["report"])
    profile["report_exists"] = report_path.exists()
    if not report_path.exists():
        profile["dependency_verdict"] = "missing-report"
        return profile
    info_proc = subprocess.run(
        [str(cnperf_cli), "info", str(report_path)],
        cwd=REPO_ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    Path(profile["info"]).write_text(info_proc.stdout + info_proc.stderr, encoding="utf-8")
    subprocess.run(
        [str(cnperf_cli), "report", "--csv", "-f", "-o", profile["summary_csv_dir"], str(report_path)],
        cwd=REPO_ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    subprocess.run(
        [str(cnperf_cli), "kernel", "--csv", "-f", "-o", profile["kernel_csv_dir"], str(report_path)],
        cwd=REPO_ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    profile["forbidden_vendor_matches"] = _scan_forbidden_vendor_refs(Path(profile["dir"]))
    profile["dependency_verdict"] = "passed" if not profile["forbidden_vendor_matches"] else "failed"
    return profile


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
    command, profile = _wrap_profile_command(command, args, module_out_dir)
    t0 = time.time()
    completed = subprocess.run(command, cwd=REPO_ROOT, env=env, text=True, capture_output=True, check=False)
    elapsed = time.time() - t0
    module_out_dir.mkdir(parents=True, exist_ok=True)
    (module_out_dir / "launcher-stdout.log").write_text(completed.stdout, encoding="utf-8")
    (module_out_dir / "launcher-stderr.log").write_text(completed.stderr, encoding="utf-8")
    print(completed.stdout, end="")
    print(completed.stderr, end="", file=sys.stderr)
    profile = _finalize_profile(profile, env, args.cnperf_cli)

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
        "profile": profile,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Kaldi Triton dispatch-test launcher for Cambricon")
    parser.add_argument("--module", default=None)
    parser.add_argument("--python-executable", type=Path, default=DEFAULT_PYTHON)
    parser.add_argument("--no-force-rebuild", action="store_true")
    parser.add_argument("--profile-on", action="store_true")
    parser.add_argument("--profile-tool", default="cnperf", choices=("cnperf", "generic", "none"))
    parser.add_argument("--profile-dir", type=Path, default=None)
    parser.add_argument("--profile-command-template", default=None)
    parser.add_argument("--cnperf-syscall", action="store_true", help="Enable syscall trace; may require CAP_SYS_ADMIN")
    parser.add_argument("--cnperf-cli", type=Path, default=Path("/usr/local/neuware/bin/cnperf-cli"))
    args = parser.parse_args(argv)

    modules = MODULES
    if args.module:
        modules = [item for item in MODULES if item[0] == args.module]
        if not modules:
            raise SystemExit(f"Unknown module: {args.module}")

    run_id = f"{args.module or 'all'}-{datetime.now().strftime('%Y%m%d%H%M')}"
    run_dir = RESULT_ROOT / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    env = _env()

    records = []
    for module in modules:
        print(f"[cambricon dispatch-test] running {module[0]}")
        records.append(_run_module(module, args, run_dir, env))

    total_failed = sum(record["failed"] for record in records)
    status = "passed" if total_failed == 0 and all(record["returncode"] == 0 for record in records) else "failed"
    summary = {
        "schema_version": "1.0",
        "platform": "cambricon",
        "status": status,
        "modules": records,
        "profile": {
            "enabled": bool(args.profile_on),
            "tool": args.profile_tool,
            "dir": str(args.profile_dir) if args.profile_dir else None,
        },
    }
    summary_path = run_dir / "dispatch-summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[cambricon dispatch-test] status={status} output={run_dir}")
    return 0 if status == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
