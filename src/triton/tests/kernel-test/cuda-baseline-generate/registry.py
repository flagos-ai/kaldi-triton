"""Module registry for CUDA baseline generation."""

from __future__ import annotations

import importlib
from pathlib import Path


BASELINE_GENERATE_MODULES = {
    "lstm": "modules.lstm",
    "add_diag_vec_mat": "modules.add_diag_vec_mat",
    "activation_diff": "modules.activation_diff",
    "chain_hmm": "modules.chain_hmm",
    "cmvn": "modules.cmvn",
    "batched_cmvn": "modules.batched_cmvn",
    "batched_spectral": "modules.batched_spectral",
    "batched_ivector": "modules.batched_ivector",
    "batched_nnet3": "modules.batched_nnet3",
    "cuda_decoder": "modules.cuda_decoder",
    "cuda_decoder_native": "modules.cuda_decoder_native",
    "compress": "modules.compress",
    "grad_ops": "modules.grad_ops",
    "elementwise": "modules.elementwise",
    "elementwise_binary": "modules.elementwise_binary",
    "ivector": "modules.ivector",
    "indexed_ops": "modules.indexed_ops",
    "mat_copy_ext": "modules.mat_copy_ext",
    "sparse_ops": "modules.sparse_ops",
    "vec_seq_ops": "modules.vec_seq_ops",
    "copy_ops": "modules.copy_ops",
    "reduction": "modules.reduction",
    "reduction_ext": "modules.reduction_ext",
    "spectral": "modules.spectral",
    "softmax_norm": "modules.softmax_norm",
    "trace_and_diag": "modules.trace_and_diag",
    "training_ops": "modules.training_ops",
    "vec_rowcol": "modules.vec_rowcol",
    "fused_ops": "modules.fused_ops",
}


def list_modules() -> tuple[str, ...]:
    return tuple(BASELINE_GENERATE_MODULES)


def generate_cuda_baseline_bundle(module: str, output_dir: str | Path, *, seed: int):
    mod = _load_module(module)
    return mod.generate_cuda_baseline_bundle(output_dir, seed=seed)


def _load_module(module: str):
    try:
        module_path = BASELINE_GENERATE_MODULES[module]
    except KeyError as exc:
        available = ", ".join(sorted(BASELINE_GENERATE_MODULES))
        raise ValueError(f"Unsupported module: {module}. Available: {available}") from exc
    return importlib.import_module(module_path)
