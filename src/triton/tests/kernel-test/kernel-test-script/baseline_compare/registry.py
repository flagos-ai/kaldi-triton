"""Module registry for kernel baseline replay."""

from __future__ import annotations

import importlib
import inspect
from pathlib import Path


BASELINE_COMPARE_MODULES = {
    "lstm": "baseline_compare.lstm",
    "add_diag_vec_mat": "baseline_compare.add_diag_vec_mat",
    "activation_diff": "baseline_compare.activation_diff",
    "chain_hmm": "baseline_compare.chain_hmm",
    "cmvn": "baseline_compare.cmvn",
    "batched_cmvn": "baseline_compare.batched_cmvn",
    "batched_spectral": "baseline_compare.batched_spectral",
    "batched_ivector": "baseline_compare.batched_ivector",
    "batched_nnet3": "baseline_compare.batched_nnet3",
    "cuda_decoder": "baseline_compare.cuda_decoder",
    "cuda_decoder_native": "baseline_compare.cuda_decoder_native",
    "compress": "baseline_compare.compress",
    "grad_ops": "baseline_compare.grad_ops",
    "elementwise": "baseline_compare.elementwise",
    "elementwise_binary": "baseline_compare.elementwise_binary",
    "ivector": "baseline_compare.ivector",
    "indexed_ops": "baseline_compare.indexed_ops",
    "mat_copy_ext": "baseline_compare.mat_copy_ext",
    "fused_ops": "baseline_compare.fused_ops",
    "sparse_ops": "baseline_compare.sparse_ops",
    "vec_seq_ops": "baseline_compare.vec_seq_ops",
    "copy_ops": "baseline_compare.copy_ops",
    "reduction": "baseline_compare.reduction",
    "reduction_ext": "baseline_compare.reduction_ext",
    "spectral": "baseline_compare.spectral",
    "softmax_norm": "baseline_compare.softmax_norm",
    "trace_diag": "baseline_compare.trace_and_diag",
    "training_ops": "baseline_compare.training_ops",
    "vec_rowcol": "baseline_compare.vec_rowcol",
}


def list_modules() -> tuple[str, ...]:
    return tuple(BASELINE_COMPARE_MODULES)


def replay_backend_against_baseline(
    module: str,
    bundle_dir: str | Path,
    backend: str = "triton",
    runtime_device: str | None = None,
):
    mod = _load_module(module)
    replay = mod.replay_triton_against_baseline
    parameters = inspect.signature(replay).parameters
    kwargs = {}
    accepts_kwargs = any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()
    )
    if accepts_kwargs or "backend" in parameters:
        kwargs["backend"] = backend
    if runtime_device is not None and (accepts_kwargs or "runtime_device" in parameters):
        kwargs["runtime_device"] = runtime_device
    return replay(bundle_dir, **kwargs)


def replay_triton_against_baseline(
    module: str,
    bundle_dir: str | Path,
    backend: str = "triton",
    runtime_device: str | None = None,
):
    return replay_backend_against_baseline(
        module,
        bundle_dir,
        backend=backend,
        runtime_device=runtime_device,
    )


def _load_module(module: str):
    try:
        module_path = BASELINE_COMPARE_MODULES[module]
    except KeyError as exc:
        available = ", ".join(sorted(BASELINE_COMPARE_MODULES))
        raise ValueError(f"Unsupported module: {module}. Available: {available}") from exc
    return importlib.import_module(module_path)
