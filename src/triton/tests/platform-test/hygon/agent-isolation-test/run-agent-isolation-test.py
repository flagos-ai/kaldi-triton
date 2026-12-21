#!/usr/bin/env python3
"""Hygon AOT agent isolation smoke test."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[6]
TRITON_ROOT = REPO_ROOT / "src" / "triton"
KERNEL_TEST_SCRIPT = TRITON_ROOT / "tests" / "kernel-test" / "kernel-test-script"
if str(KERNEL_TEST_SCRIPT) not in sys.path:
    sys.path.insert(0, str(KERNEL_TEST_SCRIPT))

from core.platform_env_record import apply_platform_env, load_platform_env  # noqa: E402

RESULT_ROOT = Path(__file__).resolve().parent / "agent-isolation-test-result"
_HYGON_ENV = load_platform_env("hygon", "runtime")
DEFAULT_PYTHON = Path(
    os.environ.get("KERNEL_TEST_HYGON_PYTHON")
    or dict(_HYGON_ENV.get("python", {})).get("interpreter")
    or "/opt/python/3.10.16/bin/python"
)

MODULES = {
    "elementwise": {
        "script": TRITON_ROOT / "aot" / "hygon" / "compile_elementwise.py",
        "kernel": "elementwise",
        "manifest": "hygon_elementwise_manifest.json",
        "shared_library": "hygon_elementwise.so",
    },
    "vec_rowcol": {
        "script": TRITON_ROOT / "aot" / "hygon" / "compile_vec_rowcol.py",
        "kernel": "vec_rowcol",
        "manifest": "hygon_vec_rowcol_manifest.json",
        "shared_library": "hygon_vec_rowcol.so",
    },
    "reduction": {
        "script": TRITON_ROOT / "aot" / "hygon" / "compile_reduction.py",
        "kernel": "reduction",
        "manifest": "hygon_reduction_manifest.json",
        "shared_library": "hygon_reduction.so",
    },
    "reduction_ext": {
        "script": TRITON_ROOT / "aot" / "hygon" / "compile_reduction_ext.py",
        "kernel": "reduction_ext",
        "manifest": "hygon_reduction_ext_manifest.json",
        "shared_library": "hygon_reduction_ext.so",
    },
    "softmax_norm": {
        "script": TRITON_ROOT / "aot" / "hygon" / "compile_softmax.py",
        "kernel": "softmax_norm",
        "manifest": "hygon_softmax_norm_manifest.json",
        "shared_library": "hygon_softmax_norm.so",
    },
    "activation_diff": {
        "script": TRITON_ROOT / "aot" / "hygon" / "compile_activation_diff.py",
        "kernel": "activation_diff",
        "manifest": "hygon_activation_diff_manifest.json",
        "shared_library": "hygon_activation_diff.so",
    },
    "trace_and_diag": {
        "script": TRITON_ROOT / "aot" / "hygon" / "compile_trace_diag.py",
        "kernel": "trace_and_diag",
        "manifest": "hygon_trace_diag_manifest.json",
        "shared_library": "hygon_trace_diag.so",
    },
    "copy_ops": {
        "script": TRITON_ROOT / "aot" / "hygon" / "compile_copy_ops.py",
        "kernel": "copy_ops",
        "manifest": "hygon_copy_ops_manifest.json",
        "shared_library": "hygon_copy_ops.so",
    },
    "compress": {
        "script": TRITON_ROOT / "aot" / "hygon" / "compile_compress.py",
        "kernel": "compress",
        "manifest": "hygon_compress_manifest.json",
        "shared_library": "hygon_compress.so",
    },
    "training_ops": {
        "script": TRITON_ROOT / "aot" / "hygon" / "compile_training_ops.py",
        "kernel": "training_ops",
        "manifest": "hygon_training_ops_manifest.json",
        "shared_library": "hygon_training_ops.so",
    },
    "sparse_ops": {
        "script": TRITON_ROOT / "aot" / "hygon" / "compile_sparse_ops.py",
        "kernel": "sparse_ops",
        "manifest": "hygon_sparse_ops_manifest.json",
        "shared_library": "hygon_sparse_ops.so",
    },
    "chain_hmm": {
        "script": TRITON_ROOT / "aot" / "hygon" / "compile_chain.py",
        "kernel": "chain_hmm",
        "manifest": "hygon_chain_hmm_manifest.json",
        "shared_library": "hygon_chain_hmm.so",
    },
    "add_diag_vec_mat": {
        "script": TRITON_ROOT / "aot" / "hygon" / "compile_add_diag_vec_mat.py",
        "kernel": "add_diag_vec_mat_kernel_f32",
        "manifest": "hygon_add_diag_vec_mat_manifest.json",
        "shared_library": "hygon_add_diag_vec_mat.so",
    },
    "spectral": {
        "script": TRITON_ROOT / "aot" / "hygon" / "compile_spectral.py",
        "kernel": "spectral",
        "manifest": "hygon_spectral_manifest.json",
        "shared_library": "hygon_spectral.so",
    },
    "cmvn": {
        "script": TRITON_ROOT / "aot" / "hygon" / "compile_cmvn.py",
        "kernel": "cmvn",
        "manifest": "hygon_cmvn_manifest.json",
        "shared_library": "hygon_cmvn.so",
    },
    "ivector": {
        "script": TRITON_ROOT / "aot" / "hygon" / "compile_ivector.py",
        "kernel": "ivector",
        "manifest": "hygon_ivector_manifest.json",
        "shared_library": "hygon_ivector.so",
    },
    "batched_cmvn": {
        "script": TRITON_ROOT / "aot" / "hygon" / "compile_batched_cmvn.py",
        "kernel": "batched_cmvn",
        "manifest": "hygon_batched_cmvn_manifest.json",
        "shared_library": "hygon_batched_cmvn.so",
    },
    "batched_spectral": {
        "script": TRITON_ROOT / "aot" / "hygon" / "compile_batched_spectral.py",
        "kernel": "batched_spectral",
        "manifest": "hygon_batched_spectral_manifest.json",
        "shared_library": "hygon_batched_spectral.so",
    },
    "batched_ivector": {
        "script": TRITON_ROOT / "aot" / "hygon" / "compile_batched_ivector.py",
        "kernel": "batched_ivector",
        "manifest": "hygon_batched_ivector_manifest.json",
        "shared_library": "hygon_batched_ivector.so",
    },
    "batched_nnet3": {
        "script": TRITON_ROOT / "aot" / "hygon" / "compile_batched_nnet3.py",
        "kernel": "batched_nnet3",
        "manifest": "hygon_batched_nnet3_manifest.json",
        "shared_library": "hygon_batched_nnet3.so",
    },
    "cuda_decoder": {
        "script": TRITON_ROOT / "aot" / "hygon" / "compile_cuda_decoder.py",
        "kernel": "cuda_decoder",
        "manifest": "hygon_cuda_decoder_manifest.json",
        "shared_library": "hygon_cuda_decoder.so",
    },
    "mat_copy_ext": {
        "script": TRITON_ROOT / "aot" / "hygon" / "compile_mat_copy_ext.py",
        "kernel": "mat_copy_ext",
        "manifest": "hygon_mat_copy_ext_manifest.json",
        "shared_library": "hygon_mat_copy_ext.so",
    },
    "vec_seq_ops": {
        "script": TRITON_ROOT / "aot" / "hygon" / "compile_vec_seq_ops.py",
        "kernel": "vec_seq_ops",
        "manifest": "hygon_vec_seq_ops_manifest.json",
        "shared_library": "hygon_vec_seq_ops.so",
    },
    "grad_ops": {
        "script": TRITON_ROOT / "aot" / "hygon" / "compile_grad_ops.py",
        "kernel": "grad_ops",
        "manifest": "hygon_grad_ops_manifest.json",
        "shared_library": "hygon_grad_ops.so",
    },
    "lstm": {
        "script": TRITON_ROOT / "aot" / "hygon" / "compile_lstm.py",
        "kernel": "lstm",
        "manifest": "hygon_lstm_manifest.json",
        "shared_library": "hygon_lstm.so",
    },
    "indexed_ops": {
        "script": TRITON_ROOT / "aot" / "hygon" / "compile_indexed_ops.py",
        "kernel": "indexed_ops",
        "manifest": "hygon_indexed_ops_manifest.json",
        "shared_library": "hygon_indexed_ops.so",
    },
    "fused_ops": {
        "script": TRITON_ROOT / "aot" / "hygon" / "compile_fused_ops.py",
        "kernel": "matmul_bias_relu_f32",
        "manifest": "hygon_fused_ops_manifest.json",
        "shared_library": "hygon_fused_ops.so",
    },
}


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


def _env(cache_dir: Path, stage_dir: Path, manifest_path: Path) -> dict[str, str]:
    env = os.environ.copy()
    payload = apply_platform_env(env, "hygon", "compile")
    _prepend_env_path(env, "PATH", [Path(item) for item in payload.get("path_entries", [])])
    _prepend_env_path(env, "LD_LIBRARY_PATH", [Path(item) for item in payload.get("library_paths", [])])
    toolchain = payload.get("toolchain", {})
    if isinstance(toolchain, dict) and toolchain.get("hipcc"):
        env["HIPCC"] = str(toolchain["hipcc"])
    env["PYTHONPATH"] = str(TRITON_ROOT) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["TRITON_CACHE_DIR"] = str(cache_dir)
    env["KERNEL_TEST_EXPECTED_ARTIFACT"] = str(manifest_path)
    env["KERNEL_TEST_STAGE_DIR"] = str(stage_dir)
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


def _run_agent(agent_dir: Path, args: argparse.Namespace, module: str, config: dict[str, object]) -> dict:
    manifest_path = agent_dir / "manifest" / str(config["manifest"])
    stage_dir = agent_dir / "stages"
    output_so = agent_dir / "lib" / str(config["shared_library"])
    cache_dir = agent_dir / "triton-cache"
    command = [
        str(args.python_executable),
        str(config["script"]),
        "--arch",
        "gfx936",
        "--manifest",
        str(manifest_path),
        "--stage-dir",
        str(stage_dir),
        "--output-so",
        str(output_so),
    ]
    profile_dir = agent_dir / "profile" / args.profile_tool if args.profile_on else None
    run_command = _with_profile(command, args, profile_dir) if profile_dir else command
    completed = subprocess.run(
        run_command,
        cwd=REPO_ROOT,
        env=_env(cache_dir, stage_dir, manifest_path),
        capture_output=True,
        text=True,
        check=False,
    )
    agent_dir.mkdir(parents=True, exist_ok=True)
    (agent_dir / "stdout.log").write_text(completed.stdout, encoding="utf-8")
    (agent_dir / "stderr.log").write_text(completed.stderr, encoding="utf-8")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    return {
        "module": module,
        "agent_dir": str(agent_dir),
        "command": " ".join(command),
        "returncode": completed.returncode,
        "manifest": str(manifest_path),
        "manifest_exists": manifest_path.exists(),
        "stage_dir": str(stage_dir),
        "cache_dir": str(cache_dir),
        "profile": {
            "enabled": bool(args.profile_on),
            "tool": args.profile_tool if args.profile_on else None,
            "dir": str(profile_dir) if profile_dir else None,
            "command": " ".join(run_command) if args.profile_on else "",
        },
        "shared_library": str(output_so),
        "shared_library_exists": output_so.exists(),
        "status": manifest.get("status", "missing-manifest"),
        "stage_dir_from_manifest": manifest.get("stage_dir", ""),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--module", choices=sorted(MODULES), default=None)
    parser.add_argument("--python-executable", type=Path, default=DEFAULT_PYTHON)
    parser.add_argument("--profile-on", action="store_true")
    parser.add_argument("--profile-tool", default="rocprofv2")
    parser.add_argument("--profile-command", default=None)
    args = parser.parse_args(argv)

    run_dir = RESULT_ROOT / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    selected = [args.module] if args.module else sorted(MODULES)
    records = []
    for module in selected:
        config = MODULES[module]
        first = _run_agent(run_dir / module / "agent-a", args, module, config)
        second = _run_agent(run_dir / module / "agent-b", args, module, config)
        isolated = (
            first["returncode"] == 0
            and second["returncode"] == 0
            and first["manifest_exists"]
            and second["manifest_exists"]
            and first["manifest"] != second["manifest"]
            and first["stage_dir_from_manifest"] != second["stage_dir_from_manifest"]
        )
        records.append({"module": module, "status": "passed" if isolated else "failed", "agents": [first, second]})
    passed = all(record["status"] == "passed" for record in records)
    result = {
        "schema_version": "1.0",
        "platform": "hygon",
        "module": args.module or "all",
        "status": "passed" if passed else "failed",
        "profile": {
            "enabled": bool(args.profile_on),
            "tool": args.profile_tool if args.profile_on else None,
        },
        "modules": records,
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    summary_path = run_dir / "agent-isolation-summary.json"
    summary_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"[hygon agent-isolation-test] output={run_dir}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
