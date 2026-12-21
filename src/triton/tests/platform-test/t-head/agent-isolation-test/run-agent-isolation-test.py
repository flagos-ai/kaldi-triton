#!/usr/bin/env python3
"""T-HEAD AOT agent isolation smoke test."""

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
RESULT_ROOT = Path(__file__).resolve().parent / "agent-isolation-test-result"
DEFAULT_PYTHON = Path(sys.executable)

MODULES = {
    "activation_diff": {
        "script": TRITON_ROOT / "aot" / "t-head" / "compile_activation_diff.py",
        "kernel": "activation_diff",
        "manifest": "thead_activation_diff_manifest.json",
        "shared_library": "thead_activation_diff_stub.so",
    },
    "add_diag_vec_mat": {
        "script": TRITON_ROOT / "aot" / "t-head" / "compile_add_diag_vec_mat.py",
        "kernel": "add_diag_vec_mat_kernel_f32",
        "manifest": "thead_add_diag_vec_mat_manifest.json",
        "shared_library": "thead_add_diag_vec_mat_stub.so",
    },
    "batched_cmvn": {
        "script": TRITON_ROOT / "aot" / "t-head" / "compile_batched_cmvn.py",
        "kernel": "batched_cmvn",
        "manifest": "thead_batched_cmvn_manifest.json",
        "shared_library": "thead_batched_cmvn_stub.so",
    },
    "batched_ivector": {
        "script": TRITON_ROOT / "aot" / "t-head" / "compile_batched_ivector.py",
        "kernel": "batched_ivector",
        "manifest": "thead_batched_ivector_manifest.json",
        "shared_library": "thead_batched_ivector_stub.so",
    },
    "batched_nnet3": {
        "script": TRITON_ROOT / "aot" / "t-head" / "compile_batched_nnet3.py",
        "kernel": "batched_nnet3",
        "manifest": "thead_batched_nnet3_manifest.json",
        "shared_library": "thead_batched_nnet3_stub.so",
    },
    "batched_spectral": {
        "script": TRITON_ROOT / "aot" / "t-head" / "compile_batched_spectral.py",
        "kernel": "batched_spectral",
        "manifest": "thead_batched_spectral_manifest.json",
        "shared_library": "thead_batched_spectral_stub.so",
    },
    "chain_hmm": {
        "script": TRITON_ROOT / "aot" / "t-head" / "compile_chain.py",
        "kernel": "chain_hmm",
        "manifest": "thead_chain_hmm_manifest.json",
        "shared_library": "thead_chain_hmm_stub.so",
    },
    "cmvn": {
        "script": TRITON_ROOT / "aot" / "t-head" / "compile_cmvn.py",
        "kernel": "cmvn",
        "manifest": "thead_cmvn_manifest.json",
        "shared_library": "thead_cmvn_stub.so",
    },
    "compress": {
        "script": TRITON_ROOT / "aot" / "t-head" / "compile_compress.py",
        "kernel": "compress",
        "manifest": "thead_compress_manifest.json",
        "shared_library": "thead_compress_stub.so",
    },
    "copy_ops": {
        "script": TRITON_ROOT / "aot" / "t-head" / "compile_copy_ops.py",
        "kernel": "copy_ops",
        "manifest": "thead_copy_ops_manifest.json",
        "shared_library": "thead_copy_ops_stub.so",
    },
    "cuda_decoder": {
        "script": TRITON_ROOT / "aot" / "t-head" / "compile_cuda_decoder.py",
        "kernel": "cuda_decoder",
        "manifest": "thead_cuda_decoder_manifest.json",
        "shared_library": "thead_cuda_decoder_stub.so",
    },
    "elementwise": {
        "script": TRITON_ROOT / "aot" / "t-head" / "compile_elementwise.py",
        "kernel": "elementwise",
        "manifest": "thead_elementwise_manifest.json",
        "shared_library": "thead_elementwise_stub.so",
    },
    "fused_ops": {
        "script": TRITON_ROOT / "aot" / "t-head" / "compile_fused_ops.py",
        "kernel": "matmul_bias_relu_f32",
        "manifest": "thead_fused_ops_manifest.json",
        "shared_library": "thead_fused_ops_stub.so",
    },
    "grad_ops": {
        "script": TRITON_ROOT / "aot" / "t-head" / "compile_grad_ops.py",
        "kernel": "grad_ops",
        "manifest": "thead_grad_ops_manifest.json",
        "shared_library": "thead_grad_ops_stub.so",
    },
    "ivector": {
        "script": TRITON_ROOT / "aot" / "t-head" / "compile_ivector.py",
        "kernel": "ivector",
        "manifest": "thead_ivector_manifest.json",
        "shared_library": "thead_ivector_stub.so",
    },
    "indexed_ops": {
        "script": TRITON_ROOT / "aot" / "t-head" / "compile_indexed_ops.py",
        "kernel": "indexed_ops",
        "manifest": "thead_indexed_ops_manifest.json",
        "shared_library": "thead_indexed_ops_stub.so",
    },
    "lstm": {
        "script": TRITON_ROOT / "aot" / "t-head" / "compile_lstm.py",
        "kernel": "lstm",
        "manifest": "thead_lstm_manifest.json",
        "shared_library": "thead_lstm_stub.so",
    },
    "mat_copy_ext": {
        "script": TRITON_ROOT / "aot" / "t-head" / "compile_mat_copy_ext.py",
        "kernel": "mat_copy_ext",
        "manifest": "thead_mat_copy_ext_manifest.json",
        "shared_library": "thead_mat_copy_ext_stub.so",
    },
    "reduction": {
        "script": TRITON_ROOT / "aot" / "t-head" / "compile_reduction.py",
        "kernel": "reduction",
        "manifest": "thead_reduction_manifest.json",
        "shared_library": "thead_reduction_stub.so",
    },
    "reduction_ext": {
        "script": TRITON_ROOT / "aot" / "t-head" / "compile_reduction_ext.py",
        "kernel": "reduction_ext",
        "manifest": "thead_reduction_ext_manifest.json",
        "shared_library": "thead_reduction_ext_stub.so",
    },
    "sparse_ops": {
        "script": TRITON_ROOT / "aot" / "t-head" / "compile_sparse_ops.py",
        "kernel": "sparse_ops",
        "manifest": "thead_sparse_ops_manifest.json",
        "shared_library": "thead_sparse_ops_stub.so",
    },
    "spectral": {
        "script": TRITON_ROOT / "aot" / "t-head" / "compile_spectral.py",
        "kernel": "spectral",
        "manifest": "thead_spectral_manifest.json",
        "shared_library": "thead_spectral_stub.so",
    },
    "softmax_norm": {
        "script": TRITON_ROOT / "aot" / "t-head" / "compile_softmax.py",
        "kernel": "softmax_norm",
        "manifest": "thead_softmax_norm_manifest.json",
        "shared_library": "thead_softmax_norm_stub.so",
    },
    "trace_and_diag": {
        "script": TRITON_ROOT / "aot" / "t-head" / "compile_trace_diag.py",
        "kernel": "trace_and_diag",
        "manifest": "thead_trace_and_diag_manifest.json",
        "shared_library": "thead_trace_and_diag_stub.so",
    },
    "training_ops": {
        "script": TRITON_ROOT / "aot" / "t-head" / "compile_training_ops.py",
        "kernel": "training_ops",
        "manifest": "thead_training_ops_manifest.json",
        "shared_library": "thead_training_ops_stub.so",
    },
    "vec_rowcol": {
        "script": TRITON_ROOT / "aot" / "t-head" / "compile_vec_rowcol.py",
        "kernel": "vec_rowcol",
        "manifest": "thead_vec_rowcol_manifest.json",
        "shared_library": "thead_vec_rowcol_stub.so",
    },
    "vec_seq_ops": {
        "script": TRITON_ROOT / "aot" / "t-head" / "compile_vec_seq_ops.py",
        "kernel": "vec_seq_ops",
        "manifest": "thead_vec_seq_ops_manifest.json",
        "shared_library": "thead_vec_seq_ops_stub.so",
    },
}


def _env(cache_dir: Path, stage_dir: Path, manifest_path: Path) -> dict[str, str]:
    env = os.environ.copy()
    thead_cuda = env.get("T_HEAD_CUDA_PATH", "/usr/local/PPU_SDK/CUDA_SDK")
    env["CUDA_PATH"] = thead_cuda
    if "PPU_SDK" not in env:
        env["PPU_SDK"] = str(Path(thead_cuda).parent)
    ld_path = f"{thead_cuda}/lib64:{thead_cuda}/lib"
    env["LD_LIBRARY_PATH"] = ld_path + ":" + env.get("LD_LIBRARY_PATH", "")
    env["PATH"] = f"{thead_cuda}/bin:" + env.get("PATH", "")
    env["PYTHONPATH"] = str(TRITON_ROOT) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["TRITON_CACHE_DIR"] = str(cache_dir)
    env["KERNEL_TEST_EXPECTED_ARTIFACT"] = str(manifest_path)
    env["KERNEL_TEST_STAGE_DIR"] = str(stage_dir)
    return env


def _run_agent(agent_dir: Path, python_executable: Path, module: str, config: dict[str, object]) -> dict:
    manifest_path = agent_dir / "manifest" / str(config["manifest"])
    stage_dir = agent_dir / "stages"
    output_so = agent_dir / "lib" / str(config["shared_library"])
    cache_dir = agent_dir / "triton-cache"
    command = [
        str(python_executable),
        str(config["script"]),
        "--sm", "80",
        "--manifest",
        str(manifest_path),
        "--stage-dir",
        str(stage_dir),
        "--output-so",
        str(output_so),
    ]
    completed = subprocess.run(
        command,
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
        "shared_library": str(output_so),
        "shared_library_exists": output_so.exists(),
        "status": manifest.get("status", "missing-manifest"),
        "stage_dir_from_manifest": manifest.get("stage_dir", ""),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--module", choices=sorted(MODULES), default=None)
    parser.add_argument("--python-executable", type=Path, default=DEFAULT_PYTHON)
    args = parser.parse_args(argv)

    run_dir = RESULT_ROOT / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    selected = [args.module] if args.module else sorted(MODULES)
    records = []
    for module in selected:
        config = MODULES[module]
        first = _run_agent(run_dir / module / "agent-a", args.python_executable, module, config)
        second = _run_agent(run_dir / module / "agent-b", args.python_executable, module, config)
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
        "platform": "t-head",
        "module": args.module or "all",
        "status": "passed" if passed else "failed",
        "modules": records,
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    summary_path = run_dir / "agent-isolation-summary.json"
    summary_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"[t-head agent-isolation-test] output={run_dir}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
