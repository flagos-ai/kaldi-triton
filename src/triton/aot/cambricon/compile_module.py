#!/usr/bin/env python3
"""Cambricon MLU runtime manifest generator for shared Kaldi Triton kernels.

This script intentionally does not claim offline AOT compilation. It records
the shared kernel module and MLU runtime environment so kernel-test can replay
through Triton on runtime_device=mlu. Real cnfatbin-style AOT outputs should be
added later as a separate producer and artifact type.
"""

from __future__ import annotations

import importlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path


TRITON_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = TRITON_ROOT.parents[1]
if str(TRITON_ROOT) not in sys.path:
    sys.path.insert(0, str(TRITON_ROOT))


MODULE_IMPORTS = {
    "lstm": "kernels.cudamatrix.lstm",
    "elementwise": "kernels.cudamatrix.elementwise_unary",
    "vec_rowcol": "kernels.cudamatrix.vec_rowcol",
    "add_diag_vec_mat": "kernels.cudamatrix.add_diag_vec_mat",
    "reduction": "kernels.cudamatrix.reduction",
    "softmax_norm": "kernels.cudamatrix.softmax_norm",
    "activation_diff": "kernels.cudamatrix.activation_diff",
    "trace_and_diag": "kernels.cudamatrix.trace_and_diag",
    "copy_ops": "kernels.cudamatrix.copy_ops",
    "training_ops": "kernels.cudamatrix.training_ops",
    "chain_hmm": "kernels.chain.chain_hmm",
    "spectral": "kernels.cudafeat.spectral",
    "cmvn": "kernels.cudafeat.cmvn",
    "ivector": "kernels.cudafeat.ivector",
    "vec_seq_ops": "kernels.cudamatrix.vec_seq_ops",
    "mat_copy_ext": "kernels.cudamatrix.mat_copy_ext",
    "reduction_ext": "kernels.cudamatrix.reduction_ext",
    "sparse_ops": "kernels.cudamatrix.sparse_ops",
    "indexed_ops": "kernels.cudamatrix.indexed_ops",
    "compress": "kernels.cudamatrix.compress",
    "grad_ops": "kernels.cudamatrix.grad_ops",
    "batched_spectral": "kernels.cudafeat.batched_spectral",
    "batched_cmvn": "kernels.cudafeat.batched_cmvn",
    "batched_ivector": "kernels.cudafeat.batched_ivector",
    "batched_nnet3": "kernels.cudadecoder.batched_nnet3",
    "cuda_decoder": "kernels.cudadecoder.cuda_decoder",
}


def main() -> int:
    module = os.environ.get("KERNEL_TEST_MODULE", "").strip()
    expected_artifact = Path(os.environ["KERNEL_TEST_EXPECTED_ARTIFACT"]).resolve()
    expected_artifact.parent.mkdir(parents=True, exist_ok=True)
    import_path = MODULE_IMPORTS.get(module)
    import_error = ""
    triton_version = "unknown"
    torch_version = "unknown"
    torch_mlu_version = "unknown"
    device_count = 0

    try:
        import triton

        triton_version = getattr(triton, "__version__", "unknown")
    except Exception as exc:
        import_error = f"triton import failed: {exc}"

    try:
        import torch

        torch_version = getattr(torch, "__version__", "unknown")
        if hasattr(torch, "mlu"):
            device_count = int(torch.mlu.device_count())
    except Exception as exc:
        import_error = import_error or f"torch import failed: {exc}"

    try:
        import torch_mlu

        torch_mlu_version = getattr(torch_mlu, "__version__", "unknown")
    except Exception as exc:
        import_error = import_error or f"torch_mlu import failed: {exc}"

    kernel_symbols: list[str] = []
    if import_path:
        try:
            imported = importlib.import_module(import_path)
            kernel_symbols = sorted(
                name for name, value in vars(imported).items()
                if callable(value) and (name.endswith("_kernel") or name.endswith("_kernel_f32"))
            )
        except Exception as exc:
            import_error = import_error or f"{import_path} import failed: {exc}"

    payload = {
        "schema_version": "1.0",
        "kind": "cambricon-mlu-runtime-manifest",
        "platform": "cambricon",
        "runtime_device": "mlu",
        "module": module,
        "artifact_key": os.environ.get("KERNEL_TEST_ARTIFACT_KEY", f"module.{module}"),
        "source_import": import_path,
        "source_root": str(TRITON_ROOT / "kernels"),
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(),
        "environment": {
            "NEUWARE_HOME": os.environ.get("NEUWARE_HOME", ""),
            "triton_version": triton_version,
            "torch_version": torch_version,
            "torch_mlu_version": torch_mlu_version,
            "mlu_device_count": device_count,
        },
        "stage_dir": os.environ.get("KERNEL_TEST_STAGE_DIR", ""),
        "triton_cache_dir": os.environ.get("TRITON_CACHE_DIR", ""),
        "kernel_symbols": kernel_symbols,
        "status": "ready" if import_path and not import_error else "import-warning",
        "warning": import_error,
        "note": (
            "This manifest binds the shared src/triton/kernels module into the "
            "kernel-test build graph for Cambricon. It is not an offline AOT "
            "binary; runtime replay uses the Triton MLU backend on "
            "runtime_device=mlu."
        ),
    }
    expected_artifact.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[MLU AOT] wrote manifest: {expected_artifact}")
    if import_error:
        print(f"[MLU AOT] warning: {import_error}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
