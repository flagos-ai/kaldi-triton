"""Registry for kernel-test AOT scripts and platform artifacts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[6]


@dataclass(frozen=True)
class PublicTargetSpec:
    id: str
    artifact_key: str
    artifact_type: str
    artifact_path: Path
    preload_order: int
    source_roots: tuple[Path, ...] = ()


@dataclass(frozen=True)
class ModuleTargetSpec:
    module: str
    script_path: Path
    source_inputs: tuple[Path, ...]
    generated_artifact_key: str
    generated_artifact_type: str
    generated_artifact_path: Path
    public_deps: tuple[str, ...]
    build_backend: str = "triton-aot"


PUBLIC_TARGETS = {
    "public.cudamatrix": PublicTargetSpec(
        id="public.cudamatrix",
        artifact_key="public.cudamatrix",
        artifact_type="shared-lib",
        artifact_path=REPO_ROOT / "src" / "cudamatrix" / "libkaldi-cudamatrix.so",
        preload_order=50,
        source_roots=(
            REPO_ROOT / "src" / "cudamatrix",
            REPO_ROOT / "src" / "triton" / "generated" / "cudamatrix",
        ),
    ),
    "public.cudafeat": PublicTargetSpec(
        id="public.cudafeat",
        artifact_key="public.cudafeat",
        artifact_type="shared-lib",
        artifact_path=REPO_ROOT / "src" / "cudafeat" / "libkaldi-cudafeat.so",
        preload_order=60,
        source_roots=(
            REPO_ROOT / "src" / "cudafeat",
            REPO_ROOT / "src" / "triton" / "generated" / "cudafeat",
        ),
    ),
    "public.chain": PublicTargetSpec(
        id="public.chain",
        artifact_key="public.chain",
        artifact_type="shared-lib",
        artifact_path=REPO_ROOT / "src" / "chain" / "libkaldi-chain.so",
        preload_order=70,
        source_roots=(
            REPO_ROOT / "src" / "chain",
            REPO_ROOT / "src" / "triton" / "generated" / "chain",
        ),
    ),
    "public.cudadecoder": PublicTargetSpec(
        id="public.cudadecoder",
        artifact_key="public.cudadecoder",
        artifact_type="shared-lib",
        artifact_path=REPO_ROOT / "src" / "cudadecoder" / "libkaldi-cudadecoder.so",
        preload_order=80,
        source_roots=(
            REPO_ROOT / "src" / "cudadecoder",
            REPO_ROOT / "src" / "triton" / "generated" / "cudadecoder",
        ),
    ),
}


def _kernel_source(*parts: str) -> Path:
    return REPO_ROOT / "src" / "triton" / "kernels" / Path(*parts)


def _module_spec(
    *,
    module: str,
    script_name: str,
    kernel_source: Path,
    artifact_relpath: tuple[str, ...],
    public_deps: tuple[str, ...],
    artifact_key: str | None = None,
    artifact_type: str = "shared-lib",
    build_backend: str = "triton-aot",
    platform: str = "nvidia",
) -> ModuleTargetSpec:
    return ModuleTargetSpec(
        module=module,
        script_path=REPO_ROOT / "src" / "triton" / "aot" / platform / script_name,
        source_inputs=(kernel_source,),
        generated_artifact_key=artifact_key or f"module.{module}",
        generated_artifact_type=artifact_type,
        generated_artifact_path=REPO_ROOT / "src" / Path(*artifact_relpath),
        public_deps=public_deps,
        build_backend=build_backend,
    )


NVIDIA_MODULE_TARGETS = {
    "batch_copy": _module_spec(
        module="batch_copy",
        script_name="compile_batch_copy.py",
        kernel_source=_kernel_source("cudamatrix", "batch_copy.py"),
        artifact_relpath=("triton", "generated", "cudamatrix", "triton_batch_copy.so"),
        public_deps=(),
    ),
    "lstm": _module_spec(
        module="lstm",
        script_name="compile_lstm.py",
        kernel_source=_kernel_source("cudamatrix", "lstm.py"),
        artifact_relpath=("triton", "generated", "cudamatrix", "triton_lstm.so"),
        public_deps=("public.cudamatrix",),
    ),
    "elementwise": _module_spec(
        module="elementwise",
        script_name="compile_elementwise.py",
        kernel_source=_kernel_source("cudamatrix", "elementwise_unary.py"),
        artifact_relpath=("triton", "generated", "cudamatrix", "triton_elementwise.so"),
        public_deps=("public.cudamatrix",),
    ),
    "vec_rowcol": _module_spec(
        module="vec_rowcol",
        script_name="compile_vec_rowcol.py",
        kernel_source=_kernel_source("cudamatrix", "vec_rowcol.py"),
        artifact_relpath=("triton", "generated", "cudamatrix", "triton_vec_rowcol.so"),
        public_deps=("public.cudamatrix",),
    ),
    "add_diag_vec_mat": _module_spec(
        module="add_diag_vec_mat",
        script_name="compile_add_diag_vec_mat.py",
        kernel_source=_kernel_source("cudamatrix", "add_diag_vec_mat.py"),
        artifact_relpath=("triton", "generated", "cudamatrix", "triton_add_diag_vec_mat.so"),
        public_deps=("public.cudamatrix",),
    ),
    "reduction": _module_spec(
        module="reduction",
        script_name="compile_reduction.py",
        kernel_source=_kernel_source("cudamatrix", "reduction.py"),
        artifact_relpath=("triton", "generated", "cudamatrix", "triton_reduction.so"),
        public_deps=("public.cudamatrix",),
    ),
    "softmax_norm": _module_spec(
        module="softmax_norm",
        script_name="compile_softmax.py",
        kernel_source=_kernel_source("cudamatrix", "softmax_norm.py"),
        artifact_relpath=("triton", "generated", "cudamatrix", "triton_softmax.so"),
        public_deps=("public.cudamatrix",),
    ),
    "activation_diff": _module_spec(
        module="activation_diff",
        script_name="compile_activation_diff.py",
        kernel_source=_kernel_source("cudamatrix", "activation_diff.py"),
        artifact_relpath=("triton", "generated", "cudamatrix", "triton_activation_diff.so"),
        public_deps=("public.cudamatrix",),
    ),
    "trace_diag": _module_spec(
        module="trace_diag",
        script_name="compile_trace_diag.py",
        kernel_source=_kernel_source("cudamatrix", "trace_and_diag.py"),
        artifact_relpath=("triton", "generated", "cudamatrix", "triton_trace_diag.so"),
        public_deps=("public.cudamatrix",),
    ),
    "copy_ops": _module_spec(
        module="copy_ops",
        script_name="compile_copy_ops.py",
        kernel_source=_kernel_source("cudamatrix", "copy_ops.py"),
        artifact_relpath=("triton", "generated", "cudamatrix", "triton_copy_ops.so"),
        public_deps=("public.cudamatrix",),
    ),
    "training_ops": _module_spec(
        module="training_ops",
        script_name="compile_training_ops.py",
        kernel_source=_kernel_source("cudamatrix", "training_ops.py"),
        artifact_relpath=("triton", "generated", "cudamatrix", "triton_training_ops.so"),
        public_deps=("public.cudamatrix",),
    ),
    "chain_hmm": _module_spec(
        module="chain_hmm",
        script_name="compile_chain.py",
        kernel_source=_kernel_source("chain", "chain_hmm.py"),
        artifact_relpath=("triton", "generated", "chain", "triton_chain_hmm.so"),
        public_deps=("public.chain",),
    ),
    "spectral": _module_spec(
        module="spectral",
        script_name="compile_spectral.py",
        kernel_source=_kernel_source("cudafeat", "spectral.py"),
        artifact_relpath=("triton", "generated", "cudafeat", "triton_spectral.so"),
        public_deps=("public.cudamatrix", "public.cudafeat"),
    ),
    "cmvn": _module_spec(
        module="cmvn",
        script_name="compile_cmvn.py",
        kernel_source=_kernel_source("cudafeat", "cmvn.py"),
        artifact_relpath=("triton", "generated", "cudafeat", "triton_cmvn.so"),
        public_deps=("public.cudamatrix", "public.cudafeat"),
    ),
    "ivector": _module_spec(
        module="ivector",
        script_name="compile_ivector.py",
        kernel_source=_kernel_source("cudafeat", "ivector.py"),
        artifact_relpath=("triton", "generated", "cudafeat", "triton_ivector.so"),
        public_deps=("public.cudamatrix", "public.cudafeat"),
    ),
    "vec_seq_ops": _module_spec(
        module="vec_seq_ops",
        script_name="compile_vec_seq_ops.py",
        kernel_source=_kernel_source("cudamatrix", "vec_seq_ops.py"),
        artifact_relpath=("triton", "generated", "cudamatrix", "triton_vec_seq_ops.so"),
        public_deps=("public.cudamatrix",),
    ),
    "mat_copy_ext": _module_spec(
        module="mat_copy_ext",
        script_name="compile_mat_copy_ext.py",
        kernel_source=_kernel_source("cudamatrix", "mat_copy_ext.py"),
        artifact_relpath=("triton", "generated", "cudamatrix", "triton_mat_copy_ext.so"),
        public_deps=("public.cudamatrix",),
    ),
    "reduction_ext": _module_spec(
        module="reduction_ext",
        script_name="compile_reduction_ext.py",
        kernel_source=_kernel_source("cudamatrix", "reduction_ext.py"),
        artifact_relpath=("triton", "generated", "cudamatrix", "triton_reduction_ext.so"),
        public_deps=("public.cudamatrix",),
    ),
    "sparse_ops": _module_spec(
        module="sparse_ops",
        script_name="compile_sparse_ops.py",
        kernel_source=_kernel_source("cudamatrix", "sparse_ops.py"),
        artifact_relpath=("triton", "generated", "cudamatrix", "triton_sparse_ops.so"),
        public_deps=("public.cudamatrix",),
    ),
    "indexed_ops": _module_spec(
        module="indexed_ops",
        script_name="compile_indexed_ops.py",
        kernel_source=_kernel_source("cudamatrix", "indexed_ops.py"),
        artifact_relpath=("triton", "generated", "cudamatrix", "triton_indexed_ops.so"),
        public_deps=("public.cudamatrix",),
    ),
    "compress": _module_spec(
        module="compress",
        script_name="compile_compress.py",
        kernel_source=_kernel_source("cudamatrix", "compress.py"),
        artifact_relpath=("triton", "generated", "cudamatrix", "triton_compress.so"),
        public_deps=("public.cudamatrix",),
    ),
    "grad_ops": _module_spec(
        module="grad_ops",
        script_name="compile_grad_ops.py",
        kernel_source=_kernel_source("cudamatrix", "grad_ops.py"),
        artifact_relpath=("triton", "generated", "cudamatrix", "triton_grad_ops.so"),
        public_deps=("public.cudamatrix",),
    ),
    "batched_spectral": _module_spec(
        module="batched_spectral",
        script_name="compile_batched_spectral.py",
        kernel_source=_kernel_source("cudafeat", "batched_spectral.py"),
        artifact_relpath=("triton", "generated", "cudafeat", "triton_batched_spectral.so"),
        public_deps=("public.cudamatrix", "public.cudafeat"),
    ),
    "batched_cmvn": _module_spec(
        module="batched_cmvn",
        script_name="compile_batched_cmvn.py",
        kernel_source=_kernel_source("cudafeat", "batched_cmvn.py"),
        artifact_relpath=("triton", "generated", "cudafeat", "triton_batched_cmvn.so"),
        public_deps=("public.cudamatrix", "public.cudafeat"),
    ),
    "batched_ivector": _module_spec(
        module="batched_ivector",
        script_name="compile_batched_ivector.py",
        kernel_source=_kernel_source("cudafeat", "batched_ivector.py"),
        artifact_relpath=("triton", "generated", "cudafeat", "triton_batched_ivector.so"),
        public_deps=("public.cudamatrix", "public.cudafeat"),
    ),
    "batched_nnet3": _module_spec(
        module="batched_nnet3",
        script_name="compile_batched_nnet3.py",
        kernel_source=_kernel_source("cudadecoder", "batched_nnet3.py"),
        artifact_relpath=("triton", "generated", "cudadecoder", "triton_batched_nnet3.so"),
        public_deps=("public.cudadecoder",),
    ),
    "cuda_decoder": _module_spec(
        module="cuda_decoder",
        script_name="compile_cuda_decoder.py",
        kernel_source=_kernel_source("cudadecoder", "cuda_decoder.py"),
        artifact_relpath=("triton", "generated", "cudadecoder", "triton_cuda_decoder.so"),
        public_deps=("public.cudadecoder",),
    ),
    # Native NVIDIA also supports the fused CUDA-compatible dispatch. Keep
    # fused_ops in the NVIDIA registry so kernel-test and its post-build
    # adapter create the same required shared object as the other platforms.
    "fused_ops": _module_spec(
        module="fused_ops",
        script_name="compile_fused_ops.py",
        kernel_source=_kernel_source("cudamatrix", "fused_ops.py"),
        artifact_relpath=("triton", "generated", "cudamatrix", "triton_fused_ops.so"),
        public_deps=("public.cudamatrix",),
    ),
}


# Ascend uses a single 3-layer AOT entrypoint (compile_npu_rt.py) for every
# module; the former 4-layer bridge compile_*.py scripts have been removed.
# Per-module builds select the module with `--only <module>`.
_ASCEND_SCRIPT_NAME = "compile_npu_rt.py"

# Registry module name -> npu_rt BATCH_MODULES module name (the sidecar
# manifest is triton_<npu_rt_module>_npu_rt.json).
_ASCEND_MODULE_NAME_OVERRIDES = {
    "softmax_norm": "softmax",
}


def _ascend_manifest_path(module: str, spec: ModuleTargetSpec) -> Path:
    generated_dir = spec.generated_artifact_path.parent
    npu_rt_module = _ASCEND_MODULE_NAME_OVERRIDES.get(module, module)
    return generated_dir / f"triton_{npu_rt_module}_npu_rt.json"


def _ascend_spec_from_nvidia(module: str, spec: ModuleTargetSpec) -> ModuleTargetSpec:
    artifact_path = _ascend_manifest_path(module, spec)
    artifact_type = "aot-manifest"
    return ModuleTargetSpec(
        module=spec.module,
        script_path=REPO_ROOT / "src" / "triton" / "aot" / "ascend" / _ASCEND_SCRIPT_NAME,
        source_inputs=((_kernel_source("cudamatrix", "batch_copy_npu.py"),)
                       if module == "batch_copy" else spec.source_inputs),
        generated_artifact_key=spec.generated_artifact_key,
        generated_artifact_type=artifact_type,
        generated_artifact_path=artifact_path,
        public_deps=spec.public_deps,
        build_backend=spec.build_backend,
    )


ASCEND_MODULE_TARGETS = {
    module: _ascend_spec_from_nvidia(module, spec)
    for module, spec in NVIDIA_MODULE_TARGETS.items()
}


_CAMBRICON_MANIFEST_NAMES = {
    "add_diag_vec_mat": "triton_add_diag_vec_mat_manifest.json",
    "activation_diff": "triton_activation_diff_manifest.json",
    "batched_nnet3": "triton_batched_nnet3_manifest.json",
    "chain_hmm": "triton_chain_hmm_manifest.json",
    "cmvn": "triton_cmvn_manifest.json",
    "batched_spectral": "triton_batched_spectral_manifest.json",
    "batched_cmvn": "triton_batched_cmvn_manifest.json",
    "batched_ivector": "triton_batched_ivector_manifest.json",
    "compress": "triton_compress_manifest.json",
    "copy_ops": "triton_copy_ops_manifest.json",
    "elementwise": "triton_elementwise_manifest.json",
    "grad_ops": "triton_grad_ops_manifest.json",
    "ivector": "triton_ivector_manifest.json",
    "lstm": "triton_lstm_manifest.json",
    "mat_copy_ext": "triton_mat_copy_ext_manifest.json",
    "reduction_ext": "triton_reduction_ext_manifest.json",
    "vec_rowcol": "triton_vec_rowcol_manifest.json",
    "softmax_norm": "triton_softmax_manifest.json",
    "spectral": "triton_spectral_manifest.json",
    "training_ops": "triton_training_ops_manifest.json",
    "trace_diag": "triton_trace_diag_manifest.json",
}


_CAMBRICON_SCRIPT_OVERRIDES = {
    "batch_copy": "compile_batch_copy.py",
    "add_diag_vec_mat": "compile_add_diag_vec_mat.py",
    "activation_diff": "compile_activation_diff.py",
    "batched_nnet3": "compile_batched_nnet3.py",
    "chain_hmm": "compile_chain.py",
    "cmvn": "compile_cmvn.py",
    "batched_spectral": "compile_batched_spectral.py",
    "batched_cmvn": "compile_batched_cmvn.py",
    "batched_ivector": "compile_batched_ivector.py",
    "compress": "compile_compress.py",
    "copy_ops": "compile_copy_ops.py",
    "cuda_decoder": "compile_cuda_decoder.py",
    "elementwise": "compile_elementwise.py",
    "grad_ops": "compile_grad_ops.py",
    "ivector": "compile_ivector.py",
    "indexed_ops": "compile_indexed_ops.py",
    "lstm": "compile_lstm.py",
    "mat_copy_ext": "compile_mat_copy_ext.py",
    "reduction_ext": "compile_reduction_ext.py",
    "reduction": "compile_reduction.py",
    "sparse_ops": "compile_sparse_ops.py",
    "softmax_norm": "compile_softmax.py",
    "spectral": "compile_spectral.py",
    "training_ops": "compile_training_ops.py",
    "trace_diag": "compile_trace_diag.py",
    "vec_seq_ops": "compile_vec_seq_ops.py",
    "vec_rowcol": "compile_vec_rowcol.py",
    "fused_ops": "compile_fused_ops.py",
}


def _cambricon_manifest_path(module: str, spec: ModuleTargetSpec) -> Path:
    generated_dir = spec.generated_artifact_path.parent
    manifest_name = _CAMBRICON_MANIFEST_NAMES.get(module, f"mlu_{module}_manifest.json")
    return generated_dir / manifest_name


def _cambricon_spec_from_nvidia(module: str, spec: ModuleTargetSpec) -> ModuleTargetSpec:
    script_name = _CAMBRICON_SCRIPT_OVERRIDES.get(module, "compile_module.py")
    source_inputs = spec.source_inputs
    if module == "elementwise":
        source_inputs = (
            _kernel_source("cudamatrix", "elementwise_unary.py"),
            _kernel_source("cudamatrix", "elementwise_binary.py"),
        )
    build_backend = "triton-mlu-aot" if module in _CAMBRICON_SCRIPT_OVERRIDES else "triton-mlu-runtime"
    artifact_type = "shared-lib" if module in _CAMBRICON_SCRIPT_OVERRIDES else "runtime-manifest"
    artifact_path = spec.generated_artifact_path
    if module == "batched_nnet3":
        artifact_path = REPO_ROOT / "src" / "triton" / "generated" / "cudadecoder" / "triton_batched_nnet3.so"
    artifact_path = (
        artifact_path
        if module in _CAMBRICON_SCRIPT_OVERRIDES
        else _cambricon_manifest_path(module, spec)
    )
    return ModuleTargetSpec(
        module=spec.module,
        script_path=REPO_ROOT / "src" / "triton" / "aot" / "cambricon" / script_name,
        source_inputs=source_inputs,
        generated_artifact_key=spec.generated_artifact_key,
        generated_artifact_type=artifact_type,
        generated_artifact_path=artifact_path,
        public_deps=(),
        build_backend=build_backend,
    )


CAMBRICON_MODULE_TARGETS = {
    module: _cambricon_spec_from_nvidia(module, spec)
    for module, spec in NVIDIA_MODULE_TARGETS.items()
}
# fused_ops is an accel-only module (the dispatch layer in cu-matrix.cc only
# compiles when HAVE_CUDA != 1), so it has no NVIDIA counterpart to derive
# from; build the Cambricon target directly.
CAMBRICON_MODULE_TARGETS["fused_ops"] = _module_spec(
    module="fused_ops",
    script_name="compile_fused_ops.py",
    kernel_source=_kernel_source("cudamatrix", "fused_ops.py"),
    artifact_relpath=("triton", "generated", "cudamatrix", "triton_fused_ops.so"),
    public_deps=("public.cudamatrix",),
    platform="cambricon",
    build_backend="triton-mlu-aot",
)


# ---------------------------------------------------------------------------
# T-HEAD platform targets
# T-HEAD is CUDA-compatible (sm_80), sharing the same triton-aot build backend as NVIDIA.
# AOT scripts live in aot/t-head/ and generate standard CUDA-compatible artifacts.
# ---------------------------------------------------------------------------

_THEAD_SCRIPT_OVERRIDES = {
    "activation_diff": "compile_activation_diff.py",
    "add_diag_vec_mat": "compile_add_diag_vec_mat.py",
    "batched_cmvn": "compile_batched_cmvn.py",
    "batched_ivector": "compile_batched_ivector.py",
    "batched_nnet3": "compile_batched_nnet3.py",
    "batched_spectral": "compile_batched_spectral.py",
    "chain_hmm": "compile_chain.py",
    "cmvn": "compile_cmvn.py",
    "compress": "compile_compress.py",
    "copy_ops": "compile_copy_ops.py",
    "cuda_decoder": "compile_cuda_decoder.py",
    "elementwise": "compile_elementwise.py",
    "grad_ops": "compile_grad_ops.py",
    "indexed_ops": "compile_indexed_ops.py",
    "ivector": "compile_ivector.py",
    "mat_copy_ext": "compile_mat_copy_ext.py",
    "reduction": "compile_reduction.py",
    "reduction_ext": "compile_reduction_ext.py",
    "sparse_ops": "compile_sparse_ops.py",
    "softmax_norm": "compile_softmax.py",
    "trace_diag": "compile_trace_diag.py",
    "training_ops": "compile_training_ops.py",
    "vec_rowcol": "compile_vec_rowcol.py",
    "vec_seq_ops": "compile_vec_seq_ops.py",
}


def _thead_spec_from_nvidia(module: str, spec: ModuleTargetSpec) -> ModuleTargetSpec:
    script_name = _THEAD_SCRIPT_OVERRIDES.get(module, spec.script_path.name)
    source_inputs = spec.source_inputs
    artifact_path = spec.generated_artifact_path
    if module == "elementwise":
        source_inputs = (
            _kernel_source("cudamatrix", "elementwise_unary.py"),
            _kernel_source("cudamatrix", "elementwise_binary.py"),
        )
    if module == "batched_nnet3":
        artifact_path = REPO_ROOT / "src" / "triton" / "generated" / "cudadecoder" / "triton_batched_nnet3.so"
    return ModuleTargetSpec(
        module=spec.module,
        script_path=REPO_ROOT / "src" / "triton" / "aot" / "t-head" / script_name,
        source_inputs=source_inputs,
        generated_artifact_key=spec.generated_artifact_key,
        generated_artifact_type="shared-lib",
        generated_artifact_path=artifact_path,
        public_deps=spec.public_deps,
        build_backend="triton-aot",
    )


THEAD_MODULE_TARGETS = {
    module: _thead_spec_from_nvidia(module, spec)
    for module, spec in NVIDIA_MODULE_TARGETS.items()
}
# fused_ops is an accelerator-only module with no NVIDIA target to derive
# from (same rationale as the Cambricon/Hygon/MTT entries).  Register the
# T-Head CUDA-compatible AOT launcher so t-head kernel-test, artifact
# validation and dispatch-test exercise the same generated C ABI.
THEAD_MODULE_TARGETS["fused_ops"] = _module_spec(
    module="fused_ops",
    script_name="compile_fused_ops.py",
    kernel_source=_kernel_source("cudamatrix", "fused_ops.py"),
    artifact_relpath=("triton", "generated", "cudamatrix", "triton_fused_ops.so"),
    public_deps=("public.cudamatrix",),
    platform="t-head",
    build_backend="triton-aot",
)


# ---------------------------------------------------------------------------
# Hygon platform targets
# Hygon DTK exposes tensors through torch.cuda but the Triton AOT target is
# AMD/HIP gfx936 and emits hsaco, wrapped by a HIP shared library launcher.
# ---------------------------------------------------------------------------

_HYGON_SCRIPT_OVERRIDES = {
    "activation_diff": "compile_activation_diff.py",
    "add_diag_vec_mat": "compile_add_diag_vec_mat.py",
    "batched_nnet3": "compile_batched_nnet3.py",
    "chain_hmm": "compile_chain.py",
    "copy_ops": "compile_copy_ops.py",
    "elementwise": "compile_elementwise.py",
    "grad_ops": "compile_grad_ops.py",
    "reduction": "compile_reduction.py",
    "softmax_norm": "compile_softmax.py",
    "trace_diag": "compile_trace_diag.py",
    "training_ops": "compile_training_ops.py",
    "vec_rowcol": "compile_vec_rowcol.py",
}


def _hygon_spec_from_nvidia(module: str, spec: ModuleTargetSpec) -> ModuleTargetSpec:
    script_name = _HYGON_SCRIPT_OVERRIDES.get(module, spec.script_path.name)
    artifact_path = spec.generated_artifact_path
    if module == "batched_nnet3":
        artifact_path = REPO_ROOT / "src" / "triton" / "generated" / "cudadecoder" / "triton_batched_nnet3.so"
    return ModuleTargetSpec(
        module=spec.module,
        script_path=REPO_ROOT / "src" / "triton" / "aot" / "hygon" / script_name,
        source_inputs=spec.source_inputs,
        generated_artifact_key=spec.generated_artifact_key,
        generated_artifact_type="shared-lib",
        generated_artifact_path=artifact_path,
        public_deps=(),
        build_backend="triton-aot",
    )


HYGON_MODULE_TARGETS = {
    module: _hygon_spec_from_nvidia(module, spec)
    for module, spec in NVIDIA_MODULE_TARGETS.items()
}
# fused_ops is an accelerator-only module with no NVIDIA target to derive
# from.  Register its HIP AOT launcher explicitly so Hygon kernel-test and
# native artifact validation use the same generated C ABI as dispatch-test.
HYGON_MODULE_TARGETS["fused_ops"] = _module_spec(
    module="fused_ops",
    script_name="compile_fused_ops.py",
    kernel_source=_kernel_source("cudamatrix", "fused_ops.py"),
    artifact_relpath=("triton", "generated", "cudamatrix", "triton_fused_ops.so"),
    public_deps=("public.cudamatrix",),
    platform="hygon",
    build_backend="triton-aot",
)


def list_public_target_ids() -> tuple[str, ...]:
    return tuple(sorted(PUBLIC_TARGETS))


def list_nvidia_modules() -> tuple[str, ...]:
    return tuple(sorted(NVIDIA_MODULE_TARGETS))


def list_ascend_modules() -> tuple[str, ...]:
    return tuple(sorted(ASCEND_MODULE_TARGETS))


def list_cambricon_modules() -> tuple[str, ...]:
    return tuple(sorted(CAMBRICON_MODULE_TARGETS))


def list_thead_modules() -> tuple[str, ...]:
    return tuple(sorted(THEAD_MODULE_TARGETS))


def list_hygon_modules() -> tuple[str, ...]:
    return tuple(sorted(HYGON_MODULE_TARGETS))


# ---------------------------------------------------------------------------
# MTT (Moore Threads) platform targets
# MTT uses the mtgpu Triton backend producing mubin artifacts.
# AOT scripts live in aot/mtt/ and generate MUSA Driver API launchers.
# ---------------------------------------------------------------------------

_MTT_SCRIPT_OVERRIDES = {
    "add_diag_vec_mat": "compile_add_diag_vec_mat.py",
    "elementwise": "compile_elementwise.py",
    "softmax_norm": "compile_softmax.py",
    "activation_diff": "compile_activation_diff.py",
    "reduction": "compile_reduction.py",
    "reduction_ext": "compile_reduction_ext.py",
    "vec_rowcol": "compile_vec_rowcol.py",
    "trace_diag": "compile_trace_diag.py",
    "copy_ops": "compile_copy_ops.py",
    "training_ops": "compile_training_ops.py",
    "chain_hmm": "compile_chain.py",
    "spectral": "compile_spectral.py",
    "cmvn": "compile_cmvn.py",
    "batched_spectral": "compile_batched_spectral.py",
    "batched_cmvn": "compile_batched_cmvn.py",
    "batched_ivector": "compile_batched_ivector.py",
    "batched_nnet3": "compile_batched_nnet3.py",
    "cuda_decoder": "compile_cuda_decoder.py",
    "ivector": "compile_ivector.py",
    "sparse_ops": "compile_sparse_ops.py",
    "mat_copy_ext": "compile_mat_copy_ext.py",
    "vec_seq_ops": "compile_vec_seq_ops.py",
    "grad_ops": "compile_grad_ops.py",
    "lstm": "compile_lstm.py",
    "compress": "compile_compress.py",
    "indexed_ops": "compile_indexed_ops.py",
}


def _mtt_spec_from_nvidia(module: str, spec: ModuleTargetSpec) -> ModuleTargetSpec:
    script_name = _MTT_SCRIPT_OVERRIDES.get(module, spec.script_path.name)
    artifact_path = spec.generated_artifact_path
    if module == "batched_nnet3":
        artifact_path = REPO_ROOT / "src" / "triton" / "generated" / "cudadecoder" / "triton_batched_nnet3.so"
    return ModuleTargetSpec(
        module=spec.module,
        script_path=REPO_ROOT / "src" / "triton" / "aot" / "mtt" / script_name,
        source_inputs=spec.source_inputs,
        generated_artifact_key=spec.generated_artifact_key,
        generated_artifact_type="shared-lib",
        generated_artifact_path=artifact_path,
        public_deps=(),
        build_backend="triton-aot",
    )


MTT_MODULE_TARGETS = {
    "batch_copy": _mtt_spec_from_nvidia("batch_copy", NVIDIA_MODULE_TARGETS["batch_copy"]),
    "add_diag_vec_mat": _mtt_spec_from_nvidia("add_diag_vec_mat", NVIDIA_MODULE_TARGETS["add_diag_vec_mat"]),
    "elementwise": _mtt_spec_from_nvidia("elementwise", NVIDIA_MODULE_TARGETS["elementwise"]),
    "softmax_norm": _mtt_spec_from_nvidia("softmax_norm", NVIDIA_MODULE_TARGETS["softmax_norm"]),
    "activation_diff": _mtt_spec_from_nvidia("activation_diff", NVIDIA_MODULE_TARGETS["activation_diff"]),
    "reduction": _mtt_spec_from_nvidia("reduction", NVIDIA_MODULE_TARGETS["reduction"]),
    "reduction_ext": _mtt_spec_from_nvidia("reduction_ext", NVIDIA_MODULE_TARGETS["reduction_ext"]),
    "vec_rowcol": _mtt_spec_from_nvidia("vec_rowcol", NVIDIA_MODULE_TARGETS["vec_rowcol"]),
    "trace_diag": _mtt_spec_from_nvidia("trace_diag", NVIDIA_MODULE_TARGETS["trace_diag"]),
    "copy_ops": _mtt_spec_from_nvidia("copy_ops", NVIDIA_MODULE_TARGETS["copy_ops"]),
    "training_ops": _mtt_spec_from_nvidia("training_ops", NVIDIA_MODULE_TARGETS["training_ops"]),
    "chain_hmm": _mtt_spec_from_nvidia("chain_hmm", NVIDIA_MODULE_TARGETS["chain_hmm"]),
    "spectral": _mtt_spec_from_nvidia("spectral", NVIDIA_MODULE_TARGETS["spectral"]),
    "cmvn": _mtt_spec_from_nvidia("cmvn", NVIDIA_MODULE_TARGETS["cmvn"]),
    "batched_spectral": _mtt_spec_from_nvidia("batched_spectral", NVIDIA_MODULE_TARGETS["batched_spectral"]),
    "batched_cmvn": _mtt_spec_from_nvidia("batched_cmvn", NVIDIA_MODULE_TARGETS["batched_cmvn"]),
    "batched_ivector": _mtt_spec_from_nvidia("batched_ivector", NVIDIA_MODULE_TARGETS["batched_ivector"]),
    "batched_nnet3": _mtt_spec_from_nvidia("batched_nnet3", NVIDIA_MODULE_TARGETS["batched_nnet3"]),
    "cuda_decoder": _mtt_spec_from_nvidia("cuda_decoder", NVIDIA_MODULE_TARGETS["cuda_decoder"]),
    "ivector": _mtt_spec_from_nvidia("ivector", NVIDIA_MODULE_TARGETS["ivector"]),
    "sparse_ops": _mtt_spec_from_nvidia("sparse_ops", NVIDIA_MODULE_TARGETS["sparse_ops"]),
    "mat_copy_ext": _mtt_spec_from_nvidia("mat_copy_ext", NVIDIA_MODULE_TARGETS["mat_copy_ext"]),
    "vec_seq_ops": _mtt_spec_from_nvidia("vec_seq_ops", NVIDIA_MODULE_TARGETS["vec_seq_ops"]),
    "grad_ops": _mtt_spec_from_nvidia("grad_ops", NVIDIA_MODULE_TARGETS["grad_ops"]),
    "lstm": _mtt_spec_from_nvidia("lstm", NVIDIA_MODULE_TARGETS["lstm"]),
    "compress": _mtt_spec_from_nvidia("compress", NVIDIA_MODULE_TARGETS["compress"]),
    "indexed_ops": _mtt_spec_from_nvidia("indexed_ops", NVIDIA_MODULE_TARGETS["indexed_ops"]),
}


# fused_ops is an accel-only module (same rationale as the Cambricon entry:
# the dispatch layer in cu-matrix.cc only compiles when HAVE_CUDA != 1), so
# there is no NVIDIA counterpart to derive from; build the MTT target
# directly from the shared kernel source.
MTT_MODULE_TARGETS["fused_ops"] = _module_spec(
    module="fused_ops",
    script_name="compile_fused_ops.py",
    kernel_source=_kernel_source("cudamatrix", "fused_ops.py"),
    artifact_relpath=("triton", "generated", "cudamatrix", "triton_fused_ops.so"),
    public_deps=("public.cudamatrix",),
    platform="mtt",
    build_backend="triton-aot",
)


def list_mtt_modules() -> tuple[str, ...]:
    return tuple(sorted(MTT_MODULE_TARGETS))


def get_mtt_module_target(module: str) -> ModuleTargetSpec:
    return MTT_MODULE_TARGETS[module]


def get_public_target(target_id: str) -> PublicTargetSpec:
    return PUBLIC_TARGETS[target_id]


def get_nvidia_module_target(module: str) -> ModuleTargetSpec:
    return NVIDIA_MODULE_TARGETS[module]


def get_ascend_module_target(module: str) -> ModuleTargetSpec:
    return ASCEND_MODULE_TARGETS[module]


def get_cambricon_module_target(module: str) -> ModuleTargetSpec:
    return CAMBRICON_MODULE_TARGETS[module]


def get_thead_module_target(module: str) -> ModuleTargetSpec:
    return THEAD_MODULE_TARGETS[module]


def get_hygon_module_target(module: str) -> ModuleTargetSpec:
    return HYGON_MODULE_TARGETS[module]


def get_module_target(platform: str, module: str) -> ModuleTargetSpec:
    if platform == "ascend":
        return get_ascend_module_target(module)
    if platform == "cambricon":
        return get_cambricon_module_target(module)
    if platform in {"t-head", "thead"}:
        return get_thead_module_target(module)
    if platform == "hygon":
        return get_hygon_module_target(module)
    if platform in {"mtt"}:
        return get_mtt_module_target(module)
    return get_nvidia_module_target(module)
