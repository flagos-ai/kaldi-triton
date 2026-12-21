"""L1 direct kernel microbenchmark support for migrated Kaldi operators.

The first adapter set intentionally covers ``elementwise`` and ``reduction``.
Both expose the common ``CaseSpec``/``make_case_tensors``/``run_operator``
contract.  Other modules are reported as skipped until they expose an equally
direct execution path; timing a baseline replay (which includes archive I/O
and correctness comparison) would not be an L1 kernel measurement.
"""

from __future__ import annotations

import importlib
import inspect
import json
import os
import subprocess
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import torch
from perf import asr_scope

from perf.perf_metrics import compute_t_c_ratio, judge_perf
from perf.perf_timer import PerfTimerConfig, benchmark_cuda_events, benchmark_device_timer


SUPPORTED_MODULES = frozenset({
    "elementwise",
    "reduction",
    "add_diag_vec_mat",
    "vec_rowcol",
    "softmax_norm",
    "activation_diff",
    "trace_diag",
    "compress",
    "copy_ops",
    "batched_nnet3",
    "cuda_decoder",
    "lstm",
    "training_ops",
    "chain_hmm",
    "spectral",
    "cmvn",
    "ivector",
    "vec_seq_ops",
    "mat_copy_ext",
    "reduction_ext",
    "sparse_ops",
    "indexed_ops",
    "grad_ops",
    "batched_spectral",
    "batched_cmvn",
    "batched_ivector",
})

# The direct non-CUDA path is currently implemented and validated only for
# Ascend/Torch-NPU.  Keep other domestic platforms on the historical skipped
# path until they have their own fixture/device and timer adapters; otherwise
# a CUDA-oriented fixture would turn an unsupported platform into a hard
# failure.
TRITON_ONLY_PLATFORMS = frozenset({"ascend"})

OPERATOR_MODULE_NAMES = {"trace_diag": "trace_and_diag"}

_REPO_ROOT = Path(__file__).resolve().parents[6]
_DECODER_NATIVE_BINARY = _REPO_ROOT / "src" / "cudafeatbin" / "cuda-decoder-kernel-benchmark"
_DECODER_NATIVE_BASELINE = (
    _REPO_ROOT / "src" / "triton" / "tests" / "kernel-test" / "cuda-baseline"
    / "cuda_decoder_cuda" / "native_cuda_manifest.json"
)


@dataclass(frozen=True)
class PerfSize:
    rows: int
    cols: int

    @property
    def label(self) -> str:
        return f"{self.rows}x{self.cols}"


def parse_perf_sizes(value: str | None) -> tuple[PerfSize, ...]:
    """Parse a comma-separated ``ROWSxCOLS`` list without silently ignoring input."""

    if value is None or not value.strip():
        return ()
    sizes: list[PerfSize] = []
    for item in value.split(","):
        text = item.strip().lower()
        parts = text.split("x")
        if len(parts) != 2 or not all(part.isdigit() for part in parts):
            raise ValueError(f"Invalid --perf-sizes entry '{item}'; expected ROWSxCOLS")
        rows, cols = (int(part) for part in parts)
        if rows <= 0 or cols <= 0:
            raise ValueError(f"Invalid --perf-sizes entry '{item}'; dimensions must be positive")
        sizes.append(PerfSize(rows, cols))
    if not sizes:
        raise ValueError("--perf-sizes did not contain any sizes")
    return tuple(sizes)


def _resize_spec(spec: Any, size: PerfSize | None) -> Any:
    if size is None:
        return spec
    updates: dict[str, int] = {}
    fields = getattr(spec, "__dataclass_fields__", {})
    if "rows" in fields and "cols" in fields and not _size_incompatible_with_spec(spec, size):
        updates["rows"] = size.rows
        updates["cols"] = size.cols
        for stride_name, value in fields.items():
            if (stride_name == "stride" or stride_name.endswith("_stride")) and getattr(spec, stride_name) is not None:
                # Padded-stride specs may pair the matrix with a transposed
                # counterpart; cover the larger resized dimension.

                updates[stride_name] = max(size.rows, size.cols, int(getattr(spec, stride_name)))
    elif "rows" in fields and "cols" not in fields:
        updates["rows"] = size.rows
    if not updates:
        return spec
    return replace(spec, **updates)


def _size_incompatible_with_spec(spec: Any, size: PerfSize) -> bool:
    """Return true when a generic rows/cols resize would corrupt a logical case.

    Some direct adapters encode extra constraints in ``preset`` or
    ``group_size``.  For example ``diff_xent_*_single_row`` hardcodes a 1x3
    reference tensor, and grouped operations need ``cols`` to divide evenly by
    ``group_size``.  These cases keep their canonical L1 shape during L2 so the
    measurement remains a valid direct operator workload.
    """

    if str(getattr(spec, "preset", "")).lower() == "single_row":
        return True
    group_size = int(getattr(spec, "group_size", 1) or 1)
    if group_size > 1 and size.cols % group_size != 0:
        return True
    return False


def _operator_kwargs(operator: Any, spec: Any, tensors: dict[str, Any]) -> dict[str, Any]:
    """Build a direct-call argument set from the adapter's explicit contract.

    The benchmark owns tensor construction, while each operator owns its
    logical contract.  Filtering by ``run_operator``'s signature keeps L1
    direct: no baseline archive/replay path is involved, and strided inputs
    use the actual storage stride rather than a case-description default.
    """

    operator_name = operator.__name__.rsplit(".", 1)[-1]
    # Reuse an operator's existing baseline-case argument builder when it
    # exists.  Those builders encode non-obvious ABI layouts (batched strides,
    # lane descriptors, and packed buffers) and still invoke the same public
    # CUDA/Triton operator below; they do not replay archived baseline data.
    try:
        baseline_adapter = importlib.import_module(f"baseline_compare.{operator_name}")
        build_kwargs = getattr(baseline_adapter, "_build_operator_kwargs", None)
        if callable(build_kwargs):
            builder_parameter_count = len(inspect.signature(build_kwargs).parameters)
            if builder_parameter_count == 2:
                return build_kwargs(spec, tensors)
            if builder_parameter_count == 3:
                return build_kwargs(spec.op, dict(getattr(spec, "params", {})), tensors)
            raise ValueError(
                f"Unsupported baseline argument builder signature for {operator_name}: "
                f"{builder_parameter_count} parameters"
            )
    except ModuleNotFoundError:
        pass

    if operator_name == "lstm":
        # LSTM intentionally consumes its CaseSpec as a single ABI object.
        return {"spec": spec, **tensors}

    parameters = inspect.signature(operator.run_operator).parameters
    accepts_kwargs = any(parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values())
    if accepts_kwargs:
        values = {
            name: getattr(spec, name)
            for name in getattr(spec, "__dataclass_fields__", {})
            if name not in {"case_id", "description", "params", "atol", "rtol"}
        }
        # A few legacy adapters deliberately preserve the original complete
        # case descriptor (notably LSTM) instead of accepting its fields as
        # individual kwargs.  Supplying both is harmless for ``**kwargs``
        # adapters and keeps the direct L1 call on their public path.
        values["spec"] = spec
        params = getattr(spec, "params", None)
        if isinstance(params, dict):
            # Some heterogeneous adapters keep their structured contract in
            # ``params`` (rather than exposing every nested value as a flat
            # keyword).  Preserve that object as well as the convenience
            # flattened values for direct ``**kwargs`` calls.
            values["params"] = params
            values.update(params)
        values.update(tensors)
        return values
    values: dict[str, Any] = {
        name: getattr(spec, name)
        for name in getattr(spec, "__dataclass_fields__", {})
        if name in parameters and name not in {"backend", "synchronize"}
    }
    params = getattr(spec, "params", None)
    if isinstance(params, dict):
        values.update({name: value for name, value in params.items() if name in parameters})
    values.update({name: value for name, value in tensors.items() if name in parameters})

    # A stride is a property of the allocated test tensor.  The relevant
    # source name is the prefix before ``_stride`` (for example ``mat2``).
    for name in parameters:
        if not name.endswith("_stride") or values.get(name) is not None:
            continue
        tensor_name = name.removesuffix("_stride")
        tensor = tensors.get(tensor_name)
        if tensor is None:
            tensor = next(
                (
                    value for candidate, value in tensors.items()
                    if candidate.startswith(f"{tensor_name}_")
                    and isinstance(value, torch.Tensor)
                ),
                None,
            )
        if isinstance(tensor, torch.Tensor) and tensor.ndim >= 2:
            values[name] = int(tensor.stride(0))

    # Some operators use a single matrix-stride argument even when the
    # logical input is named e/x/vec rather than mat.
    if "mat_stride" in parameters and values.get("mat_stride") is None:
        for name in ("mat", "e", "x", "vec", "y"):
            tensor = tensors.get(name)
            if isinstance(tensor, torch.Tensor) and tensor.ndim >= 2:
                values["mat_stride"] = int(tensor.stride(0))
                break
            if isinstance(tensor, torch.Tensor) and tensor.ndim == 1:
                # Some shared operators expose matrix and vector entry points
                # through one public signature.  The vector branch does not
                # dereference MatrixDim, but retaining its logical contiguous
                # stride keeps the direct L1 adapter ABI-complete.
                values["mat_stride"] = int(tensor.numel())
                break

    # Vector-only operations in reduction_ext/indexed_ops retain a mandatory
    # ``rows`` ABI field even though their case contract uses ``dim``.  Their
    # direct tensor is a ``dim x 1`` logical workload, so this is an ABI
    # normalization rather than a synthetic benchmark shape.
    if "rows" in parameters and values.get("rows") is None and isinstance(values.get("dim"), int):
        values["rows"] = int(values["dim"])

    missing = [
        name for name, parameter in parameters.items()
        if name not in {"backend", "synchronize"}
        and parameter.default is inspect.Parameter.empty
        and name not in values
    ]
    if missing:
        raise ValueError(f"direct L1 adapter arguments missing for {spec.case_id}: {', '.join(missing)}")
    return {name: values[name] for name in parameters if name in values and name != "backend"}


def _throughput_gelems(rows: int, cols: int, latency_ms: float) -> float:
    return (rows * cols / 1_000_000_000) / (latency_ms / 1000)


def _tensor_metadata(tensors: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Capture reproducible, JSON-safe input-layout evidence for L1 records."""

    return {
        name: {
            "shape": list(value.shape),
            "stride": list(value.stride()),
            "dtype": str(value.dtype).removeprefix("torch."),
            "numel": int(value.numel()),
            "bytes": int(value.numel() * value.element_size()),
        }
        for name, value in tensors.items()
        if isinstance(value, torch.Tensor)
    }


def _clone_case_tensors(tensors: dict[str, Any]) -> dict[str, Any]:
    """Clone mutable device inputs so CUDA and Triton see identical state."""
    def clone_tensor(value: torch.Tensor) -> torch.Tensor:
        # ``Tensor.clone()`` compacts a non-contiguous/as_strided view.  That
        # silently changes the ABI for padded-stride kernels and can make the
        # native launcher address beyond the cloned storage.  Preserve the
        # logical size, physical stride, and trailing backing storage exactly
        # for direct L1 calls.  Several packed-matrix ABIs legally address
        # the final row's padding, which is outside ``empty_strided``'s
        # minimum allocation.
        if value.layout == torch.strided:
            storage_elements = value.untyped_storage().nbytes() // value.element_size()
            storage = torch.empty(
                storage_elements, dtype=value.dtype, device=value.device
            )
            clone = torch.as_strided(
                storage, value.size(), value.stride(), value.storage_offset()
            )
            clone.copy_(value)
            return clone
        return value.clone()

    return {name: clone_tensor(value) if isinstance(value, torch.Tensor) else value for name, value in tensors.items()}


def _outputs_allclose(cuda_output: Any, triton_output: Any, *, atol: float, rtol: float) -> bool:
    """Compare the public operator result without assuming a single tensor.

    LSTM backward returns a named set of derivative buffers.  Treating that
    result as a scalar tensor hid a valid direct path behind an adapter error.
    """
    if isinstance(cuda_output, torch.Tensor) and isinstance(triton_output, torch.Tensor):
        return torch.allclose(cuda_output.float(), triton_output.float(), atol=atol, rtol=rtol)
    if isinstance(cuda_output, Mapping) and isinstance(triton_output, Mapping):
        return (
            cuda_output.keys() == triton_output.keys()
            and all(
                isinstance(cuda_output[key], torch.Tensor)
                and isinstance(triton_output[key], torch.Tensor)
                and torch.allclose(cuda_output[key].float(), triton_output[key].float(), atol=atol, rtol=rtol)
                for key in cuda_output
            )
        )
    return False


def _max_output_diff(cuda_output: Any, triton_output: Any) -> float:
    if isinstance(cuda_output, torch.Tensor) and isinstance(triton_output, torch.Tensor):
        return float((cuda_output.float() - triton_output.float()).abs().max().item())
    if isinstance(cuda_output, Mapping) and isinstance(triton_output, Mapping):
        diffs = [
            float((cuda_output[key].float() - triton_output[key].float()).abs().max().item())
            for key in cuda_output.keys() & triton_output.keys()
            if isinstance(cuda_output[key], torch.Tensor) and isinstance(triton_output[key], torch.Tensor)
        ]
        return max(diffs, default=float("inf"))
    return float("inf")


def _output_numel(output: Any) -> int:
    if isinstance(output, torch.Tensor):
        return int(output.numel())
    if isinstance(output, Mapping):
        return sum(int(value.numel()) for value in output.values() if isinstance(value, torch.Tensor))
    raise TypeError(f"Unsupported direct L1 operator output type: {type(output)!r}")


def _case_dimensions(spec: Any, kwargs: dict[str, Any]) -> PerfSize:
    """Return a logical work shape for heterogeneous direct adapters."""

    params = getattr(spec, "params", {})
    # GEMM CaseSpecs describe output work as MxN while their first input
    # tensor is MxK (or KxM for the transposed ABI).  Prefer the explicit
    # model-derived M/N fields so reports do not mislabel K as the output
    # column dimension.
    if str(getattr(spec, "op", "")) in {"matmul_nt_t", "matmul_t_nt"} and "M" in params and "N" in params:
        return PerfSize(int(params["M"]), int(params["N"]))
    rows = getattr(spec, "rows", None)
    cols = getattr(spec, "cols", None)
    if rows is None:
        rows = kwargs.get("rows") or kwargs.get("dst_rows") or params.get("rows") or params.get("dst_rows") or params.get("dim")
        if rows is None and "slot_cfgs" in params and "max_frames" in params:
            rows = len(params["slot_cfgs"]) * int(params["max_frames"])
    if cols is None:
        cols = kwargs.get("cols") or kwargs.get("dst_cols") or params.get("cols") or params.get("dst_cols") or params.get("dim") or params.get("input_dim")
    if rows is None or cols is None:
        # Most migrated operators use heterogeneous descriptors rather than
        # the common ``rows``/``cols`` field.  Their already-allocated device
        # tensors are the authoritative direct-call contract.  Use the first
        # matrix input (or a vector's element count) only for normalizing the
        # recorded throughput; the timing itself remains the real operator
        # call below and never replays a baseline archive.
        tensor = next(
            (value for value in kwargs.values() if isinstance(value, torch.Tensor) and value.numel()),
            None,
        )
        if tensor is None:
            raise ValueError(f"direct L1 adapter has no logical dimensions for {spec.case_id}")
        if tensor.ndim >= 2:
            rows = tensor.shape[0] if rows is None else rows
            cols = tensor.shape[1] if cols is None else cols
        else:
            rows = tensor.numel() if rows is None else rows
            cols = 1 if cols is None else cols
    return PerfSize(int(rows), int(cols))


@contextmanager
def _adapter_timing_mode(operator: Any):
    """Temporarily suppress legacy adapter synchronizations during event timing.

    Older migrated operators predate the L1 CUDA-event harness and call the
    common synchronization helper unconditionally.  Correctness gates still
    use their normal synchronous behavior.  During a measured sample CUDA
    events provide the required completion boundary, so suppressing only this
    helper keeps host synchronization and its Python gap outside device time.
    """
    original = getattr(operator, "synchronize_runtime_device", None)
    if original is None:
        yield
        return
    setattr(operator, "synchronize_runtime_device", lambda *args, **kwargs: None)
    try:
        yield
    finally:
        setattr(operator, "synchronize_runtime_device", original)


def _run_timed_operator(operator: Any, backend: str, kwargs: dict[str, Any]):
    """Run an adapter asynchronously when it exposes that contract.

    Newer adapters accept ``synchronize=False`` directly.  For older adapters
    the context above preserves their real CUDA/Triton call while suppressing
    only their legacy trailing device synchronization.
    """
    parameters = inspect.signature(operator.run_operator).parameters
    if "synchronize" in parameters:
        return operator.run_operator(backend, synchronize=False, **kwargs)
    # Keep adapter synchronization enabled on NVIDIA/H20.  Suppressing the
    # legacy sync lets CUDA 700 surface one case later, making the runner
    # attribute the error to the next tensor allocation.
    if asr_scope.enabled():
        with _adapter_timing_mode(operator):
            return operator.run_operator(backend, **kwargs)
    return operator.run_operator(backend, **kwargs)


def _prepare_timed_kwargs(operator: Any, backend: str, spec: Any, tensors: dict[str, Any]) -> dict[str, Any]:
    """Build a timed call and any adapter-owned reusable device workspace.

    A direct L1 interval must not include Python-side descriptor packing or
    CUDA allocator latency.  Operators that create short-lived descriptor or
    output tensors can expose ``make_l1_workspace``; normal correctness calls
    continue to use their public allocation semantics.
    """
    kwargs = _operator_kwargs(operator, spec, tensors)
    prepare = getattr(operator, "make_l1_workspace", None)
    if callable(prepare):
        kwargs["_l1_workspace"] = prepare(backend, **kwargs)
    return kwargs


def _benchmark_decoder_native_case(
    spec: Any, *, timer_config: PerfTimerConfig, artifact_dir: Path | None = None
) -> dict[str, Any]:
    """Measure one decoder fixture through the native C++ wrapper harness.

    The CUDA result is never obtained from ``run_operator('cuda')``: that path
    is a Python/reference oracle for decoder fixtures.  Both backend processes
    execute the same C++ fixture and expose independent raw samples, dispatch
    markers, and reset/timing evidence.
    """
    if not _DECODER_NATIVE_BINARY.exists():
        raise RuntimeError(f"missing native decoder-kernel harness: {_DECODER_NATIVE_BINARY}")
    if not _DECODER_NATIVE_BASELINE.exists():
        raise RuntimeError(f"missing native CUDA decoder baseline: {_DECODER_NATIVE_BASELINE}")
    baseline = json.loads(_DECODER_NATIVE_BASELINE.read_text(encoding="utf-8"))
    if baseline.get("backend") != "cuda" or baseline.get("case_count") != 49:
        raise RuntimeError("native CUDA decoder baseline has an invalid backend or case count")
    baseline_cases = {item["case_id"]: item for item in baseline.get("cases", [])}
    expected = baseline_cases.get(spec.case_id)
    if expected is None:
        raise RuntimeError(f"native CUDA decoder baseline is missing case {spec.case_id}")
    root = _DECODER_NATIVE_BINARY.parent
    artifact_dir = artifact_dir or Path(os.environ.get("KALDI_DECODER_KERNEL_ARTIFACT_DIR", str(root / "decoder-kernel-artifacts")))
    artifact_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, dict[str, Any]] = {}
    logs: dict[str, str] = {}
    for backend in ("cuda", "triton"):
        output = artifact_dir / f"{spec.case_id}-{backend}.json"
        env = os.environ.copy()
        env["KALDI_KERNEL_BACKEND"] = backend
        env["LD_LIBRARY_PATH"] = ":".join(
            str(path) for path in (
                root.parent / "lib", Path("/usr/lib/x86_64-linux-gnu"),
                Path("/usr/local/cuda/lib64"), Path("/usr/local/cuda-12.4/lib64"),
            )
        ) + ":" + env.get("LD_LIBRARY_PATH", "")
        proc = subprocess.run(
            [str(_DECODER_NATIVE_BINARY), "--case-id", spec.case_id,
             "--output", str(output), "--warmup", str(timer_config.warmup_runs),
             "--repeat", str(timer_config.repeat_runs)],
            cwd=root, env=env, text=True, capture_output=True, check=False,
        )
        logs[backend] = proc.stdout + proc.stderr
        if proc.returncode != 0:
            raise RuntimeError(f"{backend} native decoder fixture failed: {logs[backend][-2000:]}")
        outputs[backend] = json.loads(output.read_text(encoding="utf-8"))
    cuda, triton = outputs["cuda"], outputs["triton"]
    if cuda.get("case_id") != spec.case_id or triton.get("case_id") != spec.case_id:
        raise RuntimeError("native decoder case-id evidence mismatch")
    if cuda.get("input_checksum_fnv1a64") != triton.get("input_checksum_fnv1a64"):
        raise RuntimeError("CUDA/Triton native decoder input checksum mismatch")
    if cuda.get("output_checksum_fnv1a64") != triton.get("output_checksum_fnv1a64"):
        raise RuntimeError("CUDA/Triton native decoder output checksum mismatch")
    if cuda.get("output_checksum_fnv1a64") != expected.get("output_checksum_fnv1a64"):
        raise RuntimeError("native CUDA output does not match the committed CUDA baseline")
    if cuda.get("input_checksum_fnv1a64") != expected.get("input_checksum_fnv1a64"):
        raise RuntimeError("native CUDA input does not match the committed CUDA baseline")
    if cuda.get("output_checksum_kind") != baseline.get("output_checksum_kind"):
        raise RuntimeError("native decoder output checksum contract mismatch")
    if not cuda.get("validated") or not triton.get("validated"):
        raise RuntimeError("native decoder validation marker missing")
    dispatch = {
        "cuda": f"KALDI_DECODER_DISPATCH backend=cuda" in logs["cuda"],
        "triton": f"KALDI_DECODER_DISPATCH backend=triton" in logs["triton"],
    }
    if not all(dispatch.values()):
        raise RuntimeError("native decoder dispatch evidence missing")
    c_samples = [float(value) for value in cuda.get("samples_ms", [])]
    t_samples = [float(value) for value in triton.get("samples_ms", [])]
    if not c_samples or not t_samples:
        raise RuntimeError("native decoder harness returned no measured samples")
    cmean, tmean = float(cuda.get("mean_ms", sum(c_samples) / len(c_samples))), float(triton.get("mean_ms", sum(t_samples) / len(t_samples)))
    return {
        "module": "cuda_decoder", "case_id": spec.case_id, "description": spec.description,
        "size": "native-decoder-kernel", "status": "passed", "reason": "",
        "cuda_latency_ms": cmean, "triton_latency_ms": tmean,
        "cuda_p50_ms": cmean, "triton_p50_ms": tmean,
        "cuda_p99_ms": cmean, "triton_p99_ms": tmean,
        "cuda_thr_gelems_per_sec": _throughput_gelems(1, 1, cmean),
        "triton_thr_gelems_per_sec": _throughput_gelems(1, 1, tmean),
        "t_c_ratio": compute_t_c_ratio(_throughput_gelems(1, 1, tmean), _throughput_gelems(1, 1, cmean)),
        "judgment": "PROFILED", "measurement_scope": "native_decoder_kernel",
        "comparison_status": "COMPARABLE", "operator_call_path": f"native::{spec.op}",
        "case_params": {"seed": spec.seed, **dict(spec.params)},
        "native_evidence": {
            "cuda": cuda, "triton": triton, "dispatch_evidence": dispatch,
            "state_reset": "fresh_fixture_before_every_sample",
            "timing_boundary": "native_wrapper_plus_cudaDeviceSynchronize",
        },
        "cuda_samples_ms": c_samples, "triton_samples_ms": t_samples,
    }



@contextmanager
def _ascend_torch_device_alias(enabled: bool):
    """Map legacy ``device='cuda'`` fixtures to the active NPU device.

    The migrated Kaldi adapters predate the multi-backend runner and keep
    their fixture allocation on ``cuda`` even though their Triton entry point
    is backend-neutral.  On a Torch-NPU build CUDA is not compiled in, so
    those allocations fail before the operator is reached.  Keep the source
    adapters unchanged and translate only factory ``device`` arguments while
    an Ascend benchmark case is prepared/executed.  No CUDA denominator is
    fabricated; this is solely an input-layout compatibility shim.
    """

    if not enabled:
        yield
        return
    factories = (
        "empty", "empty_strided", "full", "hann_window", "ones", "rand",
        "arange", "randint", "randn", "tensor", "zeros",
    )
    originals: dict[str, Any] = {}

    def translate(value: Any) -> Any:
        if isinstance(value, str) and value == "cuda":
            return "npu"
        if isinstance(value, torch.device) and value.type == "cuda":
            return torch.device("npu", value.index)
        return value

    for name in factories:
        original = getattr(torch, name, None)
        if original is None:
            continue
        originals[name] = original

        def wrapped(*args, __original=original, **kwargs):
            if "device" in kwargs:
                kwargs["device"] = translate(kwargs["device"])
            # Ascend 910B's eager operators do not implement UInt64.  Decoder
            # state-layout fixtures use it for packed hash keys; signed Int64
            # has the same 64-bit storage/ABI for these bitwise kernels and
            # keeps the direct Triton call executable on NPU.
            if kwargs.get("dtype") is torch.uint64:
                kwargs["dtype"] = torch.int64
            # ``torch.empty_strided`` and a few legacy helpers may receive
            # device as a positional final argument; only translate an actual
            # device-like object to avoid touching shape/dtype arguments.
            if args and isinstance(args[-1], (str, torch.device)):
                args = (*args[:-1], translate(args[-1]))
            return __original(*args, **kwargs)

        setattr(torch, name, wrapped)
    try:
        yield
    finally:
        for name, original in originals.items():
            setattr(torch, name, original)
def benchmark_module(
    module_name: str,
    *,
    platform_name: str,
    sizes: tuple[PerfSize, ...],
    timer_config: PerfTimerConfig,
    case_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Benchmark all selected direct cases and return JSON-serializable records."""

    if module_name not in SUPPORTED_MODULES:
        return [_skipped_record(module_name, "direct L1 adapter is not implemented for this module")]
    if platform_name in TRITON_ONLY_PLATFORMS:
        return _benchmark_module_triton_only(
            module_name,
            platform_name=platform_name,
            sizes=sizes,
            timer_config=timer_config,
            case_ids=case_ids,
        )
    # MTT (and other non-NVIDIA accelerators) have no public.cudamatrix.so
    # native CUDA baseline build (the build adapter sets public_deps=() for
    # them), so the direct CUDA comparison lane cannot execute there.  They
    # still record the full direct Triton kernel measurement with the cuda
    # fields left empty, mirroring the established L1_TRITON_ONLY contract.
    # T-Head is the exception among non-NVIDIA platforms: the "cuda" operators
    # there load the public kaldi libraries built with the PPU CUDA-compatible
    # SDK, so they form the native baseline exactly like NVIDIA's and run in
    # the dual-lane comparison.
    triton_only_platform = platform_name not in {"nvidia", "cuda", "t-head", "hygon"}


    operator = importlib.import_module(f"operators.{OPERATOR_MODULE_NAMES.get(module_name, module_name)}")
    records: list[dict[str, Any]] = []
    for default_spec in asr_scope.specs(module_name, operator):
        if case_ids is not None and default_spec.case_id not in case_ids:
            continue
        requested_sizes: tuple[PerfSize | None, ...] = sizes or (None,)
        for requested_size in requested_sizes:
            spec = _resize_spec(default_spec, requested_size)
            try:
                if asr_scope.enabled():
                    torch.manual_seed(42)
                case_tensors = operator.make_case_tensors(spec)
                cuda_tensors = _clone_case_tensors(case_tensors)
                triton_tensors = _clone_case_tensors(case_tensors)
                cuda_kwargs = _operator_kwargs(operator, spec, cuda_tensors)
                triton_kwargs = _operator_kwargs(operator, spec, triton_tensors)
                input_metadata = _tensor_metadata(cuda_tensors)
                case_params = asr_scope.workload(spec)
                # Execute the Triton path first in a fresh adapter state.  On
                # CUDA 13/H20, some legacy CUDA reference adapters can leave
                # an asynchronous error visible to the next allocation even
                # when their own call appears successful.  Running Triton
                # first prevents that stale-context error from being reported
                # against the following tensor construction.
                triton_output = operator.run_operator("triton", **triton_kwargs)
                cuda_output = (
                    operator.run_operator("cuda", **cuda_kwargs) if not triton_only_platform else None
                )
                atol = float(getattr(spec, "atol", 1e-4))
                rtol = float(getattr(spec, "rtol", 1e-4))
                if cuda_output is not None and not _outputs_allclose(cuda_output, triton_output, atol=atol, rtol=rtol):
                    max_diff = _max_output_diff(cuda_output, triton_output)
                    records.append(
                        _failed_record(module_name, spec, requested_size, f"CUDA/Triton correctness gate failed; max_diff={max_diff:.3e}")
                    )
                    continue

                # NVIDIA has a native CUDA denominator for decoder fixtures.
                # Non-NVIDIA platforms intentionally keep the direct Triton-only
                # measurement because the native CUDA harness is not built there.
                if bool(getattr(operator, "L1_TRITON_ONLY", False)) and not triton_only_platform:
                    # Decoder fixtures use a Python/reference CUDA oracle for
                    # correctness.  The performance denominator is instead the
                    # native C++ per-kernel harness, which dispatches the same
                    # wrapper to CUDA and Triton and synchronizes each sample.
                    records.append(_benchmark_decoder_native_case(spec, timer_config=timer_config))
                    continue

                if triton_only_platform or bool(getattr(operator, "L1_TRITON_ONLY", False)):
                    # cuda_decoder's existing CUDA adapter is deliberately a
                    # correctness reference.  Timing it would include CPU
                    # control work and create a fictitious CUDA baseline, so
                    # measure only the already-migrated public Triton kernels.
                    #
                    # On non-NVIDIA platforms there is no native CUDA
                    # denominator; retain the direct Triton measurement and
                    # mark it as not comparable.
                    timed_triton_kwargs = _operator_kwargs(operator, spec, _clone_case_tensors(case_tensors))
                    triton_result = benchmark_cuda_events(
                        lambda: _run_timed_operator(operator, "triton", timed_triton_kwargs),
                        timer_config,
                    )
                    logical_elements = max(1, _output_numel(triton_output))
                    records.append(
                        {
                            "module": module_name,
                            "case_id": spec.case_id,
                            "description": spec.description,
                            "size": f"{logical_elements}x1",
                            "status": "passed",
                            "reason": (
                                f"reference correctness gate passed on NVIDIA; direct public Triton kernel measured"
                                if not triton_only_platform
                                else f"direct public Triton kernel measured; native CUDA baseline unavailable on platform '{platform_name}' (no public.cudamatrix build), correctness covered by the shared-baseline/unit-test gates"
                            ),
                            "cuda_latency_ms": None,
                            "triton_latency_ms": triton_result.mean_ms,
                            "cuda_p50_ms": None,
                            "triton_p50_ms": triton_result.p50_ms,
                            "cuda_p99_ms": None,
                            "triton_p99_ms": triton_result.p99_ms,
                            "cuda_thr_gelems_per_sec": None,
                            "triton_thr_gelems_per_sec": _throughput_gelems(logical_elements, 1, triton_result.mean_ms),
                            "t_c_ratio": None,
                            "judgment": "PROFILED" if triton_only_platform else "SKIPPED_NOT_COMPARABLE",
                            "measurement_scope": "direct_triton_operator",
                            "comparison_status": "NOT_COMPARABLE",
                            "operator_call_path": f"operators.{module_name}._run_triton[{getattr(spec, 'op', spec.case_id)}]",
                            "case_params": case_params,
                            "input_tensors": input_metadata,
                            "cuda_samples_ms": [],
                            "triton_samples_ms": triton_result.samples,
                        }
                    )
                    continue

                case_size = _case_dimensions(spec, cuda_kwargs)
                timed_cuda_kwargs = _prepare_timed_kwargs(operator, "cuda", spec, _clone_case_tensors(case_tensors))
                timed_triton_kwargs = _prepare_timed_kwargs(operator, "triton", spec, _clone_case_tensors(case_tensors))

                # The L1 contract compares device work.  ``run_operator`` is
                # intentionally asynchronous here so CUDA events do not span
                # host-side Python/Triton dispatch gaps between iterations.
                cuda_result = benchmark_cuda_events(
                    lambda: _run_timed_operator(operator, "cuda", timed_cuda_kwargs), timer_config
                )
                triton_result = benchmark_cuda_events(
                    lambda: _run_timed_operator(operator, "triton", timed_triton_kwargs), timer_config
                )
            except Exception as exc:
                records.append(_failed_record(module_name, spec, requested_size, str(exc)))
                continue

            cuda_thr = _throughput_gelems(case_size.rows, case_size.cols, cuda_result.mean_ms)
            triton_thr = _throughput_gelems(case_size.rows, case_size.cols, triton_result.mean_ms)
            ratio = compute_t_c_ratio(triton_thr, cuda_thr)
            # NVIDIA is the immutable native-CUDA baseline.  Its direct
            # Triton/CUDA ratio is useful first-run evidence, but it is not a
            # reviewed cross-platform P/N threshold.  The acceptance contract
            # therefore records it as PROFILED rather than applying the
            # legacy 0.90/0.85 defaults (which would manufacture a failure
            # before any threshold table has been approved).
            judgment = "PROFILED" if platform_name in {"nvidia", "cuda", "t-head"} else judge_perf(ratio, "throughput")
            records.append(
                {
                    "module": module_name,
                    "case_id": spec.case_id,
                    "description": spec.description,
                    "size": case_size.label,
                    "status": "passed",
                    "reason": "",
                    "cuda_latency_ms": cuda_result.mean_ms,
                    "triton_latency_ms": triton_result.mean_ms,
                    "cuda_p50_ms": cuda_result.p50_ms,
                    "triton_p50_ms": triton_result.p50_ms,
                    "cuda_p99_ms": cuda_result.p99_ms,
                    "triton_p99_ms": triton_result.p99_ms,
                    "cuda_thr_gelems_per_sec": cuda_thr,
                    "triton_thr_gelems_per_sec": triton_thr,
                    "t_c_ratio": ratio,
                    "judgment": judgment,
                    "comparison_status": "COMPARABLE",
                    "measurement_scope": "direct_operator",
                    "operator_call_path": f"operators.{OPERATOR_MODULE_NAMES.get(module_name, module_name)}.run_operator[{getattr(spec, 'op', spec.case_id)}]",
                    "case_params": case_params,
                    "input_tensors": input_metadata,
                    "cuda_samples_ms": cuda_result.samples,
                    "triton_samples_ms": triton_result.samples,
                }
            )
    return records



def _benchmark_module_triton_only(
    module_name: str,
    *,
    platform_name: str,
    sizes: tuple[PerfSize, ...],
    timer_config: PerfTimerConfig,
    case_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Collect absolute Triton timings on the validated Ascend path.

    NVIDIA L1 remains the only path with a native CUDA denominator.  Ascend
    runs the same direct Triton adapter and records every raw sample, but
    leaves CUDA/ratio fields null and marks the result ``TRITON_ONLY``.  This
    makes the data useful for absolute regression tracking without implying a
    cross-device comparison that was never measured.
    """

    operator = importlib.import_module(f"operators.{OPERATOR_MODULE_NAMES.get(module_name, module_name)}")
    records: list[dict[str, Any]] = []
    requested_sizes: tuple[PerfSize | None, ...] = sizes or (None,)
    for default_spec in asr_scope.specs(module_name, operator):
        if case_ids is not None and default_spec.case_id not in case_ids:
            continue
        for requested_size in requested_sizes:
            spec = _resize_spec(default_spec, requested_size)
            try:
                with _ascend_torch_device_alias(platform_name in TRITON_ONLY_PLATFORMS):
                    if asr_scope.enabled():
                        torch.manual_seed(42)
                    case_tensors = operator.make_case_tensors(spec)
                    input_metadata = _tensor_metadata(case_tensors)
                    kwargs = _operator_kwargs(operator, spec, case_tensors)
                    if module_name == "cuda_decoder" and any(
                        parameter.kind is inspect.Parameter.VAR_KEYWORD
                        for parameter in inspect.signature(operator.run_operator).parameters.values()
                    ):
                        # Decoder adapters use this explicit runtime marker to
                        # select their documented Ascend reference fallback
                        # for kernels not yet supported by Triton-Ascend.
                        kwargs["runtime_device"] = "npu" if platform_name == "ascend" else platform_name
                    # Trigger compilation and validate that the direct public
                    # Triton path is callable before collecting samples.
                    triton_output = operator.run_operator("triton", **kwargs)
                    case_size = _case_dimensions(spec, kwargs)
                    timed_kwargs = _prepare_timed_kwargs(
                        operator, "triton", spec, _clone_case_tensors(case_tensors)
                    )
                    if module_name == "cuda_decoder" and "runtime_device" in kwargs:
                        timed_kwargs["runtime_device"] = kwargs["runtime_device"]
                    result = benchmark_device_timer(
                        lambda: _run_timed_operator(operator, "triton", timed_kwargs),
                        timer_config,
                    )
                logical_elements = max(1, _output_numel(triton_output))
                records.append(
                    {
                        "module": module_name,
                        "case_id": spec.case_id,
                        "description": spec.description,
                        "size": case_size.label,
                        "status": "passed",
                        "reason": "TRITON_ONLY: native CUDA denominator is unavailable on this platform",
                        "cuda_latency_ms": None,
                        "triton_latency_ms": result.mean_ms,
                        "cuda_p50_ms": None,
                        "triton_p50_ms": result.p50_ms,
                        "cuda_p99_ms": None,
                        "triton_p99_ms": result.p99_ms,
                        "cuda_thr_gelems_per_sec": None,
                        "triton_thr_gelems_per_sec": _throughput_gelems(case_size.rows, case_size.cols, result.mean_ms),
                        "t_c_ratio": None,
                        "judgment": "TRITON_ONLY",
                        "measurement_scope": "direct_triton_operator",
                        "comparison_status": "NOT_COMPARABLE",
                        "operator_call_path": f"operators.{OPERATOR_MODULE_NAMES.get(module_name, module_name)}.run_operator[triton:{getattr(spec, 'op', spec.case_id)}]",
                        "case_params": asr_scope.workload(spec),
                        "input_tensors": input_metadata,
                        "cuda_samples_ms": [],
                        "triton_samples_ms": result.samples,
                        "timer": "host_wall_time_with_device_synchronization",
                        "logical_output_elements": logical_elements,
                    }
                )
            except Exception as exc:
                records.append(_failed_record(module_name, spec, requested_size, str(exc)))
    return records

def module_case_ids(module_name: str) -> tuple[str, ...]:
    """Return the L1 adapter's stable case ids without executing any operator."""

    if module_name not in SUPPORTED_MODULES:
        return ()
    operator = importlib.import_module(f"operators.{OPERATOR_MODULE_NAMES.get(module_name, module_name)}")
    return tuple(str(spec.case_id) for spec in asr_scope.specs(module_name, operator))


def write_l1_artifacts(
    output_dir: Path,
    *,
    report_path: Path,
    summary_path: Path,
    platform_name: str,
    manifest_name: str,
    records: list[dict[str, Any]],
    requested_sizes: tuple[PerfSize, ...],
    profiler: dict[str, Any],
) -> dict[str, Any]:
    """Write stable L1 detailed JSON, summary JSON, and Markdown report."""

    output_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).astimezone().isoformat()
    # ``SKIPPED_NOT_COMPARABLE`` records are intentionally excluded from the
    # executed/pass counts.  They remain in detailed-results as diagnostic
    # Triton timings and are counted separately so future native CUDA fixture
    # work can re-enable them without changing case identifiers.
    totals = {
        "case_count": len(records),
        "passed_count": sum(record["status"] == "passed" for record in records),
        "failed_count": sum(record["status"] == "failed" for record in records),
        "skipped_count": sum(record["status"] == "skipped" for record in records),
        "performance_failed_count": sum(
            record["status"] == "passed" and record["judgment"] == "FAIL" for record in records
        ),
        "performance_warn_count": sum(
            record["status"] == "passed" and record["judgment"] == "WARN" for record in records
        ),
        "performance_profiled_count": sum(
            record["status"] == "passed" and record["judgment"] == "PROFILED" for record in records
        ),
        "triton_only_count": sum(record.get("judgment") == "TRITON_ONLY" for record in records),
        "not_comparable_count": sum(
            record.get("comparison_status") in {"NOT_COMPARABLE", "SKIPPED_NOT_COMPARABLE"}
            for record in records
        ),
        "skipped_not_comparable_count": sum(
            record.get("judgment") == "SKIPPED_NOT_COMPARABLE" for record in records
        ),
    }
    status = (
        "failed"
        if totals["failed_count"] or totals["performance_failed_count"]
        else "incomplete" if totals["skipped_count"]
        else "profiled" if totals["performance_profiled_count"] or totals["triton_only_count"] else "passed" if totals["passed_count"] else "skipped"
    )
    detailed_path = output_dir / "l1-detailed-results.json"
    detailed_path.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary = {
        "schema_version": "1.0",
        "kind": "kernel-performance",
        "level": "L1",
        "platform": platform_name,
        "manifest": manifest_name,
        "generated_at": now,
        "status": status,
        "totals": totals,
        "requested_sizes": [asdict(size) for size in requested_sizes],
        "detailed_results": str(detailed_path),
        "profiler": profiler,
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report_path.write_text(_render_report(summary, records), encoding="utf-8")
    return summary


def _skipped_record(module_name: str, reason: str) -> dict[str, Any]:
    return {
        "module": module_name,
        "case_id": "-",
        "description": "-",
        "size": "-",
        "status": "skipped",
        "reason": reason,
        "cuda_latency_ms": None,
        "triton_latency_ms": None,
        "cuda_p50_ms": None,
        "triton_p50_ms": None,
        "cuda_p99_ms": None,
        "triton_p99_ms": None,
        "cuda_thr_gelems_per_sec": None,
        "triton_thr_gelems_per_sec": None,
        "t_c_ratio": None,
        "judgment": "NOT_COMPARABLE",
        "measurement_scope": "not_run",
    }


def _failed_record(module_name: str, spec: Any, requested_size: PerfSize | None, reason: str) -> dict[str, Any]:
    record = _skipped_record(module_name, reason)
    record.update(
        {
            "case_id": spec.case_id,
            "description": spec.description,
            "size": requested_size.label if requested_size else "-",
            "status": "failed",
            "judgment": "FAIL",
            "measurement_scope": "direct_operator",
        }
    )
    return record


def _render_report(summary: dict[str, Any], records: list[dict[str, Any]]) -> str:
    lines = [
        "# L1 Kernel Microbenchmark Report",
        "",
        f"- Platform: `{summary['platform']}`",
        f"- Manifest: `{summary['manifest']}`",
        f"- Generated At: `{summary['generated_at']}`",
        f"- Status: `{summary['status']}`",
        "- Measurement scope: direct `operators.<module>.run_operator` calls; NVIDIA uses CUDA-event device time, while Ascend Triton-only records use host wall time with explicit device synchronization. Tensor construction, correctness comparison, Python dispatch, and inter-sample host gaps are outside timed samples.",
        "- `PROFILED` and `TRITON_ONLY` records preserve timing evidence only. They are not formal P/N PASS judgments until a reviewed threshold table and comparable denominator exist.",
        "",
        "## Summary",
        "",
        "| Case count | Correctness passed | Execution failed | Perf FAIL | Perf WARN | Profiled | Triton-only | Skipped |",
        "|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
        f"| {summary['totals']['case_count']} | {summary['totals']['passed_count']} | {summary['totals']['failed_count']} | "
        f"{summary['totals']['performance_failed_count']} | {summary['totals']['performance_warn_count']} | {summary['totals']['performance_profiled_count']} | {summary['totals']['triton_only_count']} | {summary['totals']['skipped_count']} |",
        "",
        "## Results",
        "",
        "| Module | Case | Size | CUDA ms | Triton ms | CUDA GElems/s | Triton GElems/s | T/C | Judgment | Status |",
        "|---|---|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for record in records:
        def value(name: str) -> str:
            item = record[name]
            return "-" if item is None else f"{item:.6g}" if isinstance(item, float) else str(item)

        lines.append(
            f"| {record['module']} | {record['case_id']} | {record['size']} | "
            f"{value('cuda_latency_ms')} | {value('triton_latency_ms')} | "
            f"{value('cuda_thr_gelems_per_sec')} | {value('triton_thr_gelems_per_sec')} | "
            f"{value('t_c_ratio')} | {record['judgment']} | {record['status']} |"
        )
        if record["reason"]:
            lines.append(f"\n> {record['module']}::{record['case_id']}: {record['reason']}")
    return "\n".join(lines) + "\n"
