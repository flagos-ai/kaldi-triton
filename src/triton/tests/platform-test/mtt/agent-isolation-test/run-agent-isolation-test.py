#!/usr/bin/env python3
"""MTT AOT agent isolation smoke test.

Verifies that the MTT add_diag_vec_mat AOT script can be invoked twice in
isolated directories (separate Triton cache, stage dir, manifest) without
cross-contamination.
"""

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
    "add_diag_vec_mat": {
        "script": TRITON_ROOT / "aot" / "mtt" / "compile_add_diag_vec_mat.py",
        "kernel": "add_diag_vec_mat_kernel_f32",
        "manifest": "mtt_add_diag_vec_mat_manifest.json",
        "shared_library": "mtt_add_diag_vec_mat_stub.so",
    },
    "elementwise": {
        "script": TRITON_ROOT / "aot" / "mtt" / "compile_elementwise.py",
        "kernel": "elementwise",
        "manifest": "mtt_elementwise_manifest.json",
        "shared_library": "mtt_elementwise_stub.so",
    },
    "softmax_norm": {
        "script": TRITON_ROOT / "aot" / "mtt" / "compile_softmax.py",
        "kernel": "softmax_norm",
        "manifest": "mtt_softmax_norm_manifest.json",
        "shared_library": "mtt_softmax_norm_stub.so",
    },
    "activation_diff": {
        "script": TRITON_ROOT / "aot" / "mtt" / "compile_activation_diff.py",
        "kernel": "activation_diff",
        "manifest": "mtt_activation_diff_manifest.json",
        "shared_library": "mtt_activation_diff_stub.so",
    },
    "reduction": {
        "script": TRITON_ROOT / "aot" / "mtt" / "compile_reduction.py",
        "kernel": "reduction",
        "manifest": "mtt_reduction_manifest.json",
        "shared_library": "mtt_reduction_stub.so",
    },
    "reduction_ext": {
        "script": TRITON_ROOT / "aot" / "mtt" / "compile_reduction_ext.py",
        "kernel": "reduction_ext",
        "manifest": "mtt_reduction_ext_manifest.json",
        "shared_library": "mtt_reduction_ext_stub.so",
    },
    "vec_rowcol": {
        "script": TRITON_ROOT / "aot" / "mtt" / "compile_vec_rowcol.py",
        "kernel": "vec_rowcol",
        "manifest": "mtt_vec_rowcol_manifest.json",
        "shared_library": "mtt_vec_rowcol_stub.so",
    },
    "trace_and_diag": {
        "script": TRITON_ROOT / "aot" / "mtt" / "compile_trace_diag.py",
        "kernel": "trace_and_diag",
        "manifest": "mtt_trace_diag_manifest.json",
        "shared_library": "mtt_trace_diag_stub.so",
    },
    "copy_ops": {
        "script": TRITON_ROOT / "aot" / "mtt" / "compile_copy_ops.py",
        "kernel": "copy_ops",
        "manifest": "mtt_copy_ops_manifest.json",
        "shared_library": "mtt_copy_ops_stub.so",
    },
    "training_ops": {
        "script": TRITON_ROOT / "aot" / "mtt" / "compile_training_ops.py",
        "kernel": "training_ops",
        "manifest": "mtt_training_ops_manifest.json",
        "shared_library": "mtt_training_ops_stub.so",
    },
    "chain_hmm": {
        "script": TRITON_ROOT / "aot" / "mtt" / "compile_chain.py",
        "kernel": "chain_hmm",
        "manifest": "mtt_chain_hmm_manifest.json",
        "shared_library": "mtt_chain_hmm_stub.so",
    },
    "spectral": {
        "script": TRITON_ROOT / "aot" / "mtt" / "compile_spectral.py",
        "kernel": "spectral",
        "manifest": "mtt_spectral_manifest.json",
        "shared_library": "mtt_spectral_stub.so",
    },
    "cmvn": {
        "script": TRITON_ROOT / "aot" / "mtt" / "compile_cmvn.py",
        "kernel": "cmvn",
        "manifest": "mtt_cmvn_manifest.json",
        "shared_library": "mtt_cmvn_stub.so",
    },
    "batched_spectral": {
        "script": TRITON_ROOT / "aot" / "mtt" / "compile_batched_spectral.py",
        "kernel": "batched_spectral",
        "manifest": "mtt_batched_spectral_manifest.json",
        "shared_library": "mtt_batched_spectral_stub.so",
    },
    "batched_cmvn": {
        "script": TRITON_ROOT / "aot" / "mtt" / "compile_batched_cmvn.py",
        "kernel": "batched_cmvn",
        "manifest": "mtt_batched_cmvn_manifest.json",
        "shared_library": "mtt_batched_cmvn_stub.so",
    },
    "batched_ivector": {
        "script": TRITON_ROOT / "aot" / "mtt" / "compile_batched_ivector.py",
        "kernel": "batched_ivector",
        "manifest": "mtt_batched_ivector_manifest.json",
        "shared_library": "mtt_batched_ivector_stub.so",
    },
    "batched_nnet3": {
        "script": TRITON_ROOT / "aot" / "mtt" / "compile_batched_nnet3.py",
        "kernel": "batched_nnet3",
        "manifest": "mtt_batched_nnet3_manifest.json",
        "shared_library": "mtt_batched_nnet3_stub.so",
    },
    "cuda_decoder": {
        "script": TRITON_ROOT / "aot" / "mtt" / "compile_cuda_decoder.py",
        "kernel": "cuda_decoder",
        "manifest": "mtt_cuda_decoder_manifest.json",
        "shared_library": "mtt_cuda_decoder_stub.so",
    },
    "ivector": {
        "script": TRITON_ROOT / "aot" / "mtt" / "compile_ivector.py",
        "kernel": "ivector",
        "manifest": "mtt_ivector_manifest.json",
        "shared_library": "mtt_ivector_stub.so",
    },
    "sparse_ops": {
        "script": TRITON_ROOT / "aot" / "mtt" / "compile_sparse_ops.py",
        "kernel": "sparse_ops",
        "manifest": "mtt_sparse_ops_manifest.json",
        "shared_library": "mtt_sparse_ops_stub.so",
    },
    "mat_copy_ext": {
        "script": TRITON_ROOT / "aot" / "mtt" / "compile_mat_copy_ext.py",
        "kernel": "mat_copy_ext",
        "manifest": "mtt_mat_copy_ext_manifest.json",
        "shared_library": "mtt_mat_copy_ext_stub.so",
    },
    "vec_seq_ops": {
        "script": TRITON_ROOT / "aot" / "mtt" / "compile_vec_seq_ops.py",
        "kernel": "vec_seq_ops",
        "manifest": "mtt_vec_seq_ops_manifest.json",
        "shared_library": "mtt_vec_seq_ops_stub.so",
    },
    "grad_ops": {
        "script": TRITON_ROOT / "aot" / "mtt" / "compile_grad_ops.py",
        "kernel": "grad_ops",
        "manifest": "mtt_grad_ops_manifest.json",
        "shared_library": "mtt_grad_ops_stub.so",
    },
    "lstm": {
        "script": TRITON_ROOT / "aot" / "mtt" / "compile_lstm.py",
        "kernel": "lstm",
        "manifest": "mtt_lstm_manifest.json",
        "shared_library": "mtt_lstm_stub.so",
    },
    "compress": {
        "script": TRITON_ROOT / "aot" / "mtt" / "compile_compress.py",
        "kernel": "compress",
        "manifest": "mtt_compress_manifest.json",
        "shared_library": "mtt_compress_stub.so",
    },
    "indexed_ops": {
        "script": TRITON_ROOT / "aot" / "mtt" / "compile_indexed_ops.py",
        "kernel": "indexed_ops",
        "manifest": "mtt_indexed_ops_manifest.json",
        "shared_library": "mtt_indexed_ops_stub.so",
    },
    "fused_ops": {
        "script": TRITON_ROOT / "aot" / "mtt" / "compile_fused_ops.py",
        "kernel": "fused_ops",
        "manifest": "mtt_fused_ops_manifest.json",
        "shared_library": "mtt_fused_ops_stub.so",
    },
}


def _env(cache_dir: Path, stage_dir: Path, manifest_path: Path) -> dict[str, str]:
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
        "--arch", "31",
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
        "platform": "mtt",
        "module": args.module or "all",
        "status": "passed" if passed else "failed",
        "modules": records,
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    summary_path = run_dir / "agent-isolation-summary.json"
    summary_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"[mtt agent-isolation-test] output={run_dir}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
