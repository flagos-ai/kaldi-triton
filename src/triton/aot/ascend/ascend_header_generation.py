"""Write platform-neutral Triton AOT headers for Ascend builds."""

from __future__ import annotations

from pathlib import Path


KALDI_SRC = Path(__file__).resolve().parents[3]
TRITON_ROOT = KALDI_SRC / "triton"
ASCEND_GENERATED_ROOT = TRITON_ROOT / "generated"
TEMPLATE_ROOT = Path(__file__).resolve().parent / "header_templates"

HEADER_TARGETS = {
    "batch_copy": ("cudamatrix", "triton_batch_copy.h"),
    "activation_diff": ("cudamatrix", "triton_activation_diff.h"),
    "add_diag_vec_mat": ("cudamatrix", "triton_add_diag_vec_mat.h"),
    "batched_cmvn": ("cudafeat", "triton_batched_cmvn.h"),
    "batched_ivector": ("cudafeat", "triton_batched_ivector.h"),
    "batched_nnet3": ("cudadecoder", "triton_batched_nnet3.h"),
    "batched_spectral": ("cudafeat", "triton_batched_spectral.h"),
    "chain_hmm": ("chain", "triton_chain_hmm.h"),
    "cmvn": ("cudafeat", "triton_cmvn.h"),
    "compress": ("cudamatrix", "triton_compress.h"),
    "copy_ops": ("cudamatrix", "triton_copy_ops.h"),
    "cuda_decoder": ("cudadecoder", "triton_cuda_decoder.h"),
    "elementwise": ("cudamatrix", "triton_elementwise.h"),
    "elementwise_binary": ("cudamatrix", "triton_elementwise.h"),
    "fused_ops": ("cudamatrix", "triton_fused_ops.h"),
    "grad_ops": ("cudamatrix", "triton_grad_ops.h"),
    "indexed_ops": ("cudamatrix", "triton_indexed_ops.h"),
    "ivector": ("cudafeat", "triton_ivector.h"),
    "lstm": ("cudamatrix", "triton_lstm.h"),
    "mat_copy_ext": ("cudamatrix", "triton_mat_copy_ext.h"),
    "reduction": ("cudamatrix", "triton_reduction.h"),
    "reduction_ext": ("cudamatrix", "triton_reduction_ext.h"),
    "softmax_norm": ("cudamatrix", "triton_softmax.h"),
    "softmax": ("cudamatrix", "triton_softmax.h"),
    "sparse_ops": ("cudamatrix", "triton_sparse_ops.h"),
    "spectral": ("cudafeat", "triton_spectral.h"),
    "trace_diag": ("cudamatrix", "triton_trace_diag.h"),
    "training_ops": ("cudamatrix", "triton_training_ops.h"),
    "vec_rowcol": ("cudamatrix", "triton_vec_rowcol.h"),
    "vec_seq_ops": ("cudamatrix", "triton_vec_seq_ops.h"),
}


def write_ascend_header(module: str) -> Path:
    """Copy a checked-in platform-neutral header template to generated/."""
    try:
        subdir, header_name = HEADER_TARGETS[module]
    except KeyError as exc:
        raise ValueError(f"unknown Ascend AOT header module: {module}") from exc

    src = TEMPLATE_ROOT / subdir / header_name
    if not src.is_file():
        raise FileNotFoundError(f"missing Ascend AOT header template: {src}")

    out_path = ASCEND_GENERATED_ROOT / subdir / header_name
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(src.read_text())
    print(f"[OK] header written: {out_path}")
    return out_path


def write_all_ascend_headers() -> list[Path]:
    """Write every distinct Ascend AOT header template."""
    written = []
    seen = set()
    for module, target in HEADER_TARGETS.items():
        if target in seen:
            continue
        seen.add(target)
        written.append(write_ascend_header(module))
    return written
