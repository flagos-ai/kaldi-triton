#!/usr/bin/env python3
"""Cambricon AOT agent isolation smoke test."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[6]
TRITON_ROOT = REPO_ROOT / "src" / "triton"
RESULT_ROOT = Path(__file__).resolve().parent / "agent-isolation-test-result"
DEFAULT_PYTHON = Path("python")

MODULES = {
    "add_diag_vec_mat": {
        "script": TRITON_ROOT / "aot" / "cambricon" / "compile_add_diag_vec_mat.py",
        "kernel": "add_diag_vec_mat_kernel_f32",
        "manifest": "triton_add_diag_vec_mat_manifest.json",
        "shared_library": "triton_add_diag_vec_mat.so",
        "object": "add_diag_vec_mat_kernel_f32.o",
    },
    "activation_diff": {
        "script": TRITON_ROOT / "aot" / "cambricon" / "compile_activation_diff.py",
        "kernel": "diff_sigmoid_kernel_f32",
        "manifest": "triton_activation_diff_manifest.json",
        "shared_library": "triton_activation_diff.so",
        "object": "diff_sigmoid_kernel_f32.o",
    },
    "batched_nnet3": {
        "script": TRITON_ROOT / "aot" / "cambricon" / "compile_batched_nnet3.py",
        "kernel": "build_batch_with_context_kernel_f32",
        "manifest": "triton_batched_nnet3_manifest.json",
        "shared_library": "triton_batched_nnet3.so",
        "object": "build_batch_with_context_kernel_f32.o",
    },
    "chain_hmm": {
        "script": TRITON_ROOT / "aot" / "cambricon" / "compile_chain.py",
        "kernel": "chain_hmm_forward_kernel",
        "manifest": "triton_chain_hmm_manifest.json",
        "shared_library": "triton_chain_hmm.so",
        "object": "chain_hmm_forward_kernel.o",
    },
    "batched_spectral": {
        "script": TRITON_ROOT / "aot" / "cambricon" / "compile_batched_spectral.py",
        "kernel": "batched_update_stash_kernel_f32",
        "manifest": "triton_batched_spectral_manifest.json",
        "shared_library": "triton_batched_spectral.so",
        "object": "batched_update_stash_kernel_f32.o",
    },
    "batched_cmvn": {
        "script": TRITON_ROOT / "aot" / "cambricon" / "compile_batched_cmvn.py",
        "kernel": "batched_compute_cmvn_stats_kernel_f32",
        "manifest": "triton_batched_cmvn_manifest.json",
        "shared_library": "triton_batched_cmvn.so",
        "object": "batched_compute_cmvn_stats_kernel_f32.o",
    },
    "batched_ivector": {
        "script": TRITON_ROOT / "aot" / "cambricon" / "compile_batched_ivector.py",
        "kernel": "batched_square_matrix_kernel_f32",
        "manifest": "triton_batched_ivector_manifest.json",
        "shared_library": "triton_batched_ivector.so",
        "object": "batched_square_matrix_kernel_f32.o",
    },
    "cmvn": {
        "script": TRITON_ROOT / "aot" / "cambricon" / "compile_cmvn.py",
        "kernel": "compute_cmvn_stats_kernel",
        "manifest": "triton_cmvn_manifest.json",
        "shared_library": "triton_cmvn.so",
        "object": "compute_cmvn_stats_kernel.o",
    },
    "compress": {
        "script": TRITON_ROOT / "aot" / "cambricon" / "compile_compress.py",
        "kernel": "compress_uint8_sign_kernel_uint8",
        "manifest": "triton_compress_manifest.json",
        "shared_library": "triton_compress.so",
        "object": "compress_uint8_sign_kernel_uint8.o",
    },
    "copy_ops": {
        "script": TRITON_ROOT / "aot" / "cambricon" / "compile_copy_ops.py",
        "kernel": "copy_low_upp_kernel_f32",
        "manifest": "triton_copy_ops_manifest.json",
        "shared_library": "triton_copy_ops.so",
        "object": "copy_low_upp_kernel_f32.o",
    },
    "cuda_decoder": {
        "script": TRITON_ROOT / "aot" / "cambricon" / "compile_cuda_decoder.py",
        "kernel": "init_hashmap_kernel",
        "manifest": "triton_cuda_decoder_manifest.json",
        "shared_library": "triton_cuda_decoder.so",
        "object": "init_hashmap_kernel.o",
    },
    "elementwise": {
        "script": TRITON_ROOT / "aot" / "cambricon" / "compile_elementwise.py",
        "kernel": "sigmoid_kernel_f32",
        "manifest": "triton_elementwise_manifest.json",
        "shared_library": "triton_elementwise.so",
        "object": "sigmoid_kernel_f32.o",
    },
    "grad_ops": {
        "script": TRITON_ROOT / "aot" / "cambricon" / "compile_grad_ops.py",
        "kernel": "diff_group_pnorm_kernel_f32",
        "manifest": "triton_grad_ops_manifest.json",
        "shared_library": "triton_grad_ops.so",
        "object": "diff_group_pnorm_kernel_f32.o",
    },
    "ivector": {
        "script": TRITON_ROOT / "aot" / "cambricon" / "compile_ivector.py",
        "kernel": "square_matrix_kernel",
        "manifest": "triton_ivector_manifest.json",
        "shared_library": "triton_ivector.so",
        "object": "square_matrix_kernel.o",
    },
    "indexed_ops": {
        "script": TRITON_ROOT / "aot" / "cambricon" / "compile_indexed_ops.py",
        "kernel": "matrix_lookup_kernel_f32",
        "manifest": "triton_indexed_ops_manifest.json",
        "shared_library": "triton_indexed_ops.so",
        "object": "matrix_lookup_kernel_f32.o",
    },
    "lstm": {
        "script": TRITON_ROOT / "aot" / "cambricon" / "compile_lstm.py",
        "kernel": "lstm_nonlinearity_kernel_f32",
        "manifest": "triton_lstm_manifest.json",
        "shared_library": "triton_lstm.so",
        "object": "lstm_nonlinearity_kernel_f32.o",
    },
    "mat_copy_ext": {
        "script": TRITON_ROOT / "aot" / "cambricon" / "compile_mat_copy_ext.py",
        "kernel": "copy_from_mat_kernel_f32",
        "manifest": "triton_mat_copy_ext_manifest.json",
        "shared_library": "triton_mat_copy_ext.so",
        "object": "copy_from_mat_kernel_f32.o",
    },
    "reduction": {
        "script": TRITON_ROOT / "aot" / "cambricon" / "compile_reduction.py",
        "kernel": "sum_mat_cols_kernel_f32",
        "manifest": "triton_reduction_manifest.json",
        "shared_library": "triton_reduction.so",
        "object": "sum_mat_cols_kernel_f32.o",
    },
    "reduction_ext": {
        "script": TRITON_ROOT / "aot" / "cambricon" / "compile_reduction_ext.py",
        "kernel": "frobenius_norm_kernel_f32",
        "manifest": "triton_reduction_ext_manifest.json",
        "shared_library": "triton_reduction_ext.so",
        "object": "frobenius_norm_kernel_f32.o",
    },
    "softmax_norm": {
        "script": TRITON_ROOT / "aot" / "cambricon" / "compile_softmax.py",
        "kernel": "softmax_kernel_f32",
        "manifest": "triton_softmax_manifest.json",
        "shared_library": "triton_softmax.so",
        "object": "softmax_kernel_f32.o",
    },
    "sparse_ops": {
        "script": TRITON_ROOT / "aot" / "cambricon" / "compile_sparse_ops.py",
        "kernel": "copy_from_smat_kernel_f32",
        "manifest": "triton_sparse_ops_manifest.json",
        "shared_library": "triton_sparse_ops.so",
        "object": "copy_from_smat_kernel_f32.o",
    },
    "spectral": {
        "script": TRITON_ROOT / "aot" / "cambricon" / "compile_spectral.py",
        "kernel": "apply_lifter_and_floor_energy_kernel",
        "manifest": "triton_spectral_manifest.json",
        "shared_library": "triton_spectral.so",
        "object": "apply_lifter_and_floor_energy_kernel.o",
    },
    "training_ops": {
        "script": TRITON_ROOT / "aot" / "cambricon" / "compile_training_ops.py",
        "kernel": "set_bias_params_kernel_f32",
        "manifest": "triton_training_ops_manifest.json",
        "shared_library": "triton_training_ops.so",
        "object": "set_bias_params_kernel_f32.o",
    },
    "trace_and_diag": {
        "script": TRITON_ROOT / "aot" / "cambricon" / "compile_trace_diag.py",
        "kernel": "trace_mat_mat_trans_kernel_f32",
        "manifest": "triton_trace_diag_manifest.json",
        "shared_library": "triton_trace_diag.so",
        "object": "trace_mat_mat_trans_kernel_f32.o",
    },
    "vec_rowcol": {
        "script": TRITON_ROOT / "aot" / "cambricon" / "compile_vec_rowcol.py",
        "kernel": "mul_cols_vec_kernel_f32",
        "manifest": "triton_vec_rowcol_manifest.json",
        "shared_library": "triton_vec_rowcol.so",
        "object": "mul_cols_vec_kernel_f32.o",
    },
    "vec_seq_ops": {
        "script": TRITON_ROOT / "aot" / "cambricon" / "compile_vec_seq_ops.py",
        "kernel": "vec_set_one_kernel_f32",
        "manifest": "triton_vec_seq_ops_manifest.json",
        "shared_library": "triton_vec_seq_ops.so",
        "object": "vec_set_one_kernel_f32.o",
    },
    "fused_ops": {
        "script": TRITON_ROOT / "aot" / "cambricon" / "compile_fused_ops.py",
        "kernel": "matmul_bias_relu_kernel_f32",
        "manifest": "triton_fused_ops_manifest.json",
        "shared_library": "triton_fused_ops.so",
        "object": "matmul_bias_relu_kernel_f32.o",
    },
}


def _env(cache_dir: Path, stage_dir: Path, manifest_path: Path, module_env: str | None = None) -> dict[str, str]:
    env = os.environ.copy()
    neuware_home = env.get("NEUWARE_HOME", "/usr/local/neuware")
    env["NEUWARE_HOME"] = neuware_home
    env["PYTHONNOUSERSITE"] = "1"
    env["LD_LIBRARY_PATH"] = f"{neuware_home}/lib64:" + env.get("LD_LIBRARY_PATH", "")
    env["PATH"] = f"{neuware_home}/bin:" + env.get("PATH", "")
    env["PYTHONPATH"] = str(TRITON_ROOT) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["TRITON_CACHE_DIR"] = str(cache_dir)
    env["KERNEL_TEST_EXPECTED_ARTIFACT"] = str(manifest_path)
    env["KERNEL_TEST_STAGE_DIR"] = str(stage_dir)
    if module_env:
        env["KERNEL_TEST_MODULE"] = module_env
    return env


def _run_agent(agent_dir: Path, python_executable: Path, module: str, config: dict[str, object]) -> dict:
    manifest_path = agent_dir / "manifest" / str(config["manifest"])
    stage_dir = agent_dir / "stages"
    shared_library_name = str(config["shared_library"]) if "shared_library" in config else None
    output_so = (agent_dir / "lib" / shared_library_name) if shared_library_name else None
    cache_dir = agent_dir / "triton-cache"
    command = [
        str(python_executable),
        str(config["script"]),
        "--manifest",
        str(manifest_path),
        "--stage-dir",
        str(stage_dir),
    ]
    if output_so is not None:
        command.extend(["--output-so", str(output_so)])
    completed = subprocess.run(
        command,
        cwd=REPO_ROOT,
        env=_env(cache_dir, stage_dir, manifest_path, str(config.get("module_env") or "")),
        capture_output=True,
        text=True,
        check=False,
    )
    agent_dir.mkdir(parents=True, exist_ok=True)
    (agent_dir / "stdout.log").write_text(completed.stdout, encoding="utf-8")
    (agent_dir / "stderr.log").write_text(completed.stderr, encoding="utf-8")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    object_name = str(config["object"]) if "object" in config else None
    obj = (stage_dir / object_name) if object_name else None
    return {
        "module": module,
        "agent_dir": str(agent_dir),
        "command": " ".join(command),
        "returncode": completed.returncode,
        "manifest": str(manifest_path),
        "manifest_exists": manifest_path.exists(),
        "stage_dir": str(stage_dir),
        "cache_dir": str(cache_dir),
        "object": str(obj) if obj is not None else "",
        "object_exists": obj.exists() if obj is not None else False,
        "shared_library": str(output_so) if output_so is not None else "",
        "shared_library_exists": output_so.exists() if output_so is not None else False,
        "status": manifest.get("status", "missing-manifest"),
        "stage_dir_from_manifest": manifest.get("stage_dir", ""),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--module", choices=sorted(MODULES), default=None)
    parser.add_argument("--python-executable", type=Path, default=DEFAULT_PYTHON)
    args = parser.parse_args(argv)

    run_dir = RESULT_ROOT / datetime.now().strftime("%Y%m%d%H%M")
    selected = [args.module] if args.module else sorted(MODULES)
    records = []
    for module in selected:
        config = MODULES[module]
        first = _run_agent(run_dir / module / "agent-a", args.python_executable, module, config)
        second = _run_agent(run_dir / module / "agent-b", args.python_executable, module, config)
        requires_object = "object" in config
        requires_shared_library = "shared_library" in config
        isolated = (
            first["returncode"] == 0
            and second["returncode"] == 0
            and first["manifest_exists"]
            and second["manifest_exists"]
            and (not requires_object or (first["object_exists"] and second["object_exists"]))
            and (not requires_shared_library or (first["shared_library_exists"] and second["shared_library_exists"]))
            and first["manifest"] != second["manifest"]
            and first["stage_dir_from_manifest"] != second["stage_dir_from_manifest"]
        )
        records.append({"module": module, "status": "passed" if isolated else "failed", "agents": [first, second]})
    passed = all(record["status"] == "passed" for record in records)
    result = {
        "schema_version": "1.0",
        "platform": "cambricon",
        "module": args.module or "all",
        "status": "passed" if passed else "failed",
        "modules": records,
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    summary_path = run_dir / "agent-isolation-summary.json"
    summary_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"[cambricon agent-isolation-test] output={run_dir}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
