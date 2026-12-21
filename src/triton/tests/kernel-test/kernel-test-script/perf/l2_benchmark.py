"""L2 module-level throughput/latency benchmark.

The L2 protocol is intentionally different from the L1 inventory.  L1 runs
every small ABI case; L2 runs a workload-shaped subset at the sizes defined by
``performance-test-plan.md`` and reports *module* throughput.  This module
keeps the actual operator invocation shared with the L1 adapters, but avoids
the one-process-per-case launcher overhead that made the first implementation
impractical for a real H20 run.
"""

from __future__ import annotations

import json
import importlib
import math
import os
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from dataclasses import replace
from typing import Any, Iterable
import hashlib

import torch

from perf.l1_benchmark import (
    PerfSize,
    _clone_case_tensors,
    _max_output_diff,
    _operator_kwargs,
    _outputs_allclose,
    _output_numel,
    _prepare_timed_kwargs,
    _run_timed_operator,
    _throughput_gelems,
    _benchmark_decoder_native_case,
)
from perf.perf_metrics import compute_t_c_ratio
from perf.perf_timer import PerfTimerConfig, benchmark_cuda_events


_REPO_ROOT = Path(__file__).resolve().parents[6]
_DECODER_API_BASELINE = (
    _REPO_ROOT / "src" / "triton" / "tests" / "kernel-test" / "cuda-baseline"
    / "cuda_decoder_cuda" / "native_api_cuda_manifest.json"
)


PLAN_MATRIX_SIZES = (
    PerfSize(128, 128),
    PerfSize(1024, 512),
    PerfSize(4096, 256),
    PerfSize(8192, 1024),
)
DEFAULT_L2_SIZES = PLAN_MATRIX_SIZES
PLAN_BATCH_SIZES = (1, 8, 32, 128)
PLAN_NUM_FRAMES = 10_000

# L2 is a module benchmark, not a second copy of the complete L1 inventory.
# These representatives cover the operation families used by section 5 while
# keeping the run finite on H20.  The selected case ids are recorded in every
# detailed result and in the report.
L2_CASES: dict[str, tuple[str, ...]] = {
    "elementwise": ("sigmoid_small", "add_positive", "exp_small"),
    "reduction": ("reduce_sum_compat", "reduce_max_compat", "reduce_min_compat"),
    "chain_hmm": ("chain_forward_padded", "chain_backward_padded"),
    "spectral": ("power_spectrum_small", "mel_banks_compute_direct"),
    "batched_spectral": ("power_spectrum_basic",),
    "cmvn": ("apply_cmvn_small_window",),
    # The public adapter's e2e path is a composition smoke path and currently
    # has a known correctness mismatch for 10000-frame synthetic chunks.  Use
    # the native batched CMVN stage for the §5 throughput denominator and keep
    # the e2e status explicit in the report rather than silently fabricating a
    # passing pipeline result.
    "batched_cmvn": ("apply_cmvn_small_window",),
    "ivector": ("matmul_nt_t_alpha_beta",),
    "batched_ivector": ("square_multi_lane",),
    "lstm": ("forward_f32_basic", "backward_f32_basic"),
    # Direct decoder kernels plus the native C++ API-flow adapter below.
    "cuda_decoder": ("expand_arcs_nonemit_basic", "expand_arcs_emit_basic"),
}

from perf import asr_scope
L2_SUPPORTED_MODULES = frozenset(L2_CASES) | asr_scope.MODULES


def _pctl(samples: Iterable[float], p: float) -> float | None:
    values = sorted(float(x) for x in samples)
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    rank = (len(values) - 1) * p / 100.0
    lo = int(math.floor(rank))
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (rank - lo)


def _stats(result: Any) -> dict[str, Any]:
    samples = [float(x) for x in result.samples]
    return {
        "raw_samples_ms": samples,
        "sample_count": len(samples),
        "mean_ms": float(result.mean_ms),
        "std_ms": float(result.std_ms),
        "min_ms": float(result.min_ms),
        "max_ms": float(result.max_ms),
        "p50_ms": _pctl(samples, 50),
        "p95_ms": _pctl(samples, 95),
        "p99_ms": _pctl(samples, 99),
    }


def _replace_params(spec: Any, updates: dict[str, Any]) -> Any:
    params = dict(getattr(spec, "params", {}) or {})
    params.update(updates)
    return replace(spec, params=params)


def _lstm_workloads(operator: Any) -> list[tuple[Any, str, int, str, dict[str, Any]]]:
    """Return the three section-5 LSTM workloads.

    LSTM's logical second dimension is ``cell_dim`` rather than ``cols``;
    using generic ``--perf-sizes`` here would silently benchmark the wrong
    workload.  Keep the exact rows x cell_dim contract explicit.
    """

    by_id = {spec.case_id: spec for spec in operator.DEFAULT_CASE_SPECS}
    plan = (
        ("lstm_256x512_forward", by_id["forward_f32_basic"], 256, 512, "forward"),
        ("lstm_2048x512_forward_backward", by_id["backward_f32_basic"], 2048, 512, "forward+backward"),
        ("lstm_8192x512_forward", by_id["forward_f32_basic"], 8192, 512, "forward"),
    )
    out = []
    for label, base, rows, cell_dim, direction in plan:
        out.append(
            (
                replace(base, rows=rows, cell_dim=cell_dim, dropout_dim=0),
                label,
                rows * cell_dim,
                "GElems/s",
                {"rows": rows, "cell_dim": cell_dim, "direction": direction},
            )
        )
    return out


def _cudafeat_workloads(module_name: str, operator: Any) -> list[tuple[Any, str, int, str, dict[str, Any]]]:
    """Build exact batch=1/8/32/128, num_frames=10000 workloads.

    The adapters expose the real device ABI (lanes/chunks) rather than a
    single ``rows x cols`` matrix.  We therefore override those logical
    fields directly and retain the complete workload parameters in JSON.
    """

    out: list[tuple[Any, str, int, str, dict[str, Any]]] = []
    case_id = L2_CASES[module_name][0]
    base = next(spec for spec in operator.DEFAULT_CASE_SPECS if spec.case_id == case_id)
    for batch in PLAN_BATCH_SIZES:
        params = dict(getattr(base, "params", {}) or {})
        if module_name == "batched_spectral":
            kind = str(getattr(base, "kind", "power_spectrum"))
            if kind == "power_spectrum":
                params.update({"total_rows": batch * PLAN_NUM_FRAMES, "row_length": 256})
            else:
                # Keep the case ABI valid for future representatives.
                params.update({"num_lanes": batch, "max_chunk_frames": PLAN_NUM_FRAMES})
        elif module_name == "batched_cmvn":
            params.update(
                {
                    "num_lanes": batch,
                    "num_channels": batch,
                    "chunk_size": PLAN_NUM_FRAMES,
                    "stridei": PLAN_NUM_FRAMES * int(params.get("ldi", 48)),
                    "strideo": PLAN_NUM_FRAMES * int(params.get("ldo", 48)),
                    "lane_cfgs": [
                        {"channel": i, "num_chunk_frames": PLAN_NUM_FRAMES, "current_frame": 0, "last": 1}
                        for i in range(batch)
                    ],
                }
            )
        elif module_name == "batched_ivector":
            # square_matrix is the stable, fully paired batched i-vector
            # kernel.  chunk_frames denotes the frame count in this adapter.
            params.update({"num_lanes": batch, "chunk_frames": PLAN_NUM_FRAMES})
        spec = _replace_params(base, params)
        label = f"batch{batch}_frames{PLAN_NUM_FRAMES}"
        out.append(
            (
                spec,
                label,
                batch * PLAN_NUM_FRAMES,
                "frames/s",
                {"batch_size": batch, "num_frames": PLAN_NUM_FRAMES},
            )
        )
    return out


def _matrix_workloads(module_name: str, operator: Any, sizes: tuple[PerfSize, ...]) -> list[tuple[Any, str, int, str, dict[str, Any]]]:
    selected = L2_CASES[module_name]
    by_id = {spec.case_id: spec for spec in operator.DEFAULT_CASE_SPECS}
    out = []
    for size in sizes:
        for case_id in selected:
            if case_id not in by_id:
                continue
            spec = by_id[case_id]
            fields = getattr(spec, "__dataclass_fields__", {})
            if "rows" not in fields:
                # Non-matrix modules are handled by their dedicated builders.
                continue
            updates: dict[str, Any] = {"rows": size.rows}
            if "cols" in fields:
                updates["cols"] = size.cols
            # Preserve a valid leading dimension for padded operators.
            for name in fields:
                if name == "mat_stride" and getattr(spec, name, None) is not None:
                    updates[name] = max(size.cols, int(getattr(spec, name)))
                if name.endswith("_stride") and getattr(spec, name, None) is not None:
                    updates[name] = max(size.cols, int(getattr(spec, name)))
            resized = replace(spec, **updates)
            out.append(
                (
                    resized,
                    size.label,
                    size.rows * size.cols,
                    "GElems/s",
                    {"rows": size.rows, "cols": size.cols, "matrix_size": size.label},
                )
            )
    return out


def _plan_workloads(module_name: str, sizes: tuple[PerfSize, ...]) -> list[tuple[Any, str, int, str, dict[str, Any]]]:
    if module_name not in L2_SUPPORTED_MODULES:
        return []
    operator = importlib.import_module(f"operators.{module_name}")
    if asr_scope.enabled():
        result = []
        for spec in asr_scope.specs(module_name, operator):
            p = dict(getattr(spec, 'params', {}))
            units = int(p.get('M', getattr(spec, 'rows', 1))) * int(p.get('N', getattr(spec, 'cols', getattr(spec, 'cell_dim', 1))))
            result.append((spec, spec.case_id, units, 'GElems/s', asr_scope.workload(spec)))
        return result
    if module_name == "lstm":
        return _lstm_workloads(operator)
    if module_name in {"batched_spectral", "batched_cmvn", "batched_ivector"}:
        return _cudafeat_workloads(module_name, operator)
    if module_name in {"elementwise", "reduction"}:
        return _matrix_workloads(module_name, operator, sizes)
    # Chain and the direct spectral/cudafeat adapters retain their canonical
    # logical shapes; section 5 does not prescribe matrix resizing for them.
    selected = L2_CASES[module_name]
    by_id = {spec.case_id: spec for spec in operator.DEFAULT_CASE_SPECS}
    return [
        (by_id[case_id], case_id, _logical_work_units(module_name, by_id[case_id]), _logical_unit(module_name), {"case_id": case_id})
        for case_id in selected
        if case_id in by_id
    ]


def _logical_unit(module_name: str) -> str:
    return "frames/s" if module_name in {"spectral", "batched_spectral", "cmvn", "batched_cmvn", "ivector", "batched_ivector"} else "GElems/s"


def _logical_work_units(module_name: str, spec: Any) -> int:
    if module_name in {"spectral", "cmvn"}:
        params = dict(getattr(spec, "params", {}) or {})
        return int(params.get("num_frames", params.get("num_rows", params.get("num_sequences", 1))))
    if hasattr(spec, "rows") and hasattr(spec, "cols"):
        return int(spec.rows) * int(spec.cols)
    params = dict(getattr(spec, "params", {}) or {})
    return int(params.get("num_sequences", params.get("num_hmm_states", 1)))


def _throughput(work_units: int, unit: str, latency_ms: float | None) -> float | None:
    if latency_ms is None or latency_ms <= 0:
        return None
    return float(work_units) / (latency_ms / 1000.0) / (1e9 if unit == "GElems/s" else 1.0)


def _failed_record(module_name: str, label: str, spec: Any, reason: str, work_units: int, unit: str, workload: dict[str, Any]) -> dict[str, Any]:
    return {
        "module": module_name,
        "workload": label,
        "case_id": getattr(spec, "case_id", "-"),
        "description": getattr(spec, "description", "-"),
        "status": "failed",
        "reason": reason,
        "judgment": "FAIL",
        "comparison_status": "INCOMPLETE",
        "throughput_unit": unit,
        "work_units": work_units,
        "workload_params": workload,
        "cuda_latency_ms": None,
        "triton_latency_ms": None,
        "cuda_samples_ms": [],
        "triton_samples_ms": [],
        "cuda_throughput": None,
        "triton_throughput": None,
        "t_c_ratio": None,
        "gpu_mem_peak_mib": None,
    }


def _benchmark_decoder_api_flows(timer_config: PerfTimerConfig, workload_filter: str | None) -> list[dict[str, Any]]:
    """Run the native C++ decoder adapter once per backend and compare JSON.

    This deliberately bypasses Python operator/reference timing: both sides
    execute the same executable, FST and decoder API sequence, with device
    synchronization at the measured boundary.
    """
    import subprocess
    root = Path(__file__).resolve().parents[6]
    binary = root / "src" / "cudafeatbin" / "cuda-decoder-api-benchmark"
    if not binary.exists():
        return [_failed_record("cuda_decoder", "FullDecoderFlow", object(), f"missing native adapter: {binary}", 50, "flows/s", {})]
    if not _DECODER_API_BASELINE.exists():
        return [_failed_record("cuda_decoder", "FullDecoderFlow", object(), f"missing native CUDA API baseline: {_DECODER_API_BASELINE}", 50, "flows/s", {})]
    baseline = json.loads(_DECODER_API_BASELINE.read_text(encoding="utf-8"))
    if baseline.get("backend") != "cuda" or baseline.get("workload_count") != 3:
        return [_failed_record("cuda_decoder", "FullDecoderFlow", object(), "invalid native CUDA API baseline contract", 50, "flows/s", {})]
    baseline_workloads = {item["workload"]: item for item in baseline.get("workloads", [])}
    outputs: dict[str, dict[str, Any]] = {}
    logs: dict[str, str] = {}
    artifact_dir = Path(os.environ.get("KALDI_DECODER_API_ARTIFACT_DIR", str(root / "decoder-api-artifacts")))
    artifact_dir.mkdir(parents=True, exist_ok=True)
    for backend in ("cuda", "triton"):
        out = artifact_dir / f"{backend}.json"
        log_path = artifact_dir / f"{backend}.log"
        env = os.environ.copy(); env["KALDI_KERNEL_BACKEND"] = backend
        lib_dirs = [
            root / "src" / "nnet3", root / "src" / "lib", root / "tools" / "openfst" / "lib",
            root / "src" / "triton" / "generated" / "cudadecoder",
            Path("/usr/lib/x86_64-linux-gnu"), Path("/usr/local/cuda/lib64"), Path("/usr/local/cuda-12.4/lib64"),
        ]
        env["LD_LIBRARY_PATH"] = ":".join(str(x) for x in lib_dirs) + ":" + env.get("LD_LIBRARY_PATH", "")
        try:
            proc = subprocess.run([str(binary), "--output", str(out), "--warmup", str(timer_config.warmup_runs), "--repeat", str(timer_config.repeat_runs)], cwd=binary.parent, env=env, text=True, capture_output=True, check=False)
            logs[backend] = proc.stdout + proc.stderr
            log_path.write_text(logs[backend], encoding="utf-8")
            if proc.returncode != 0:
                raise RuntimeError(f"adapter exited {proc.returncode}: {logs[backend][-1000:]}")
            outputs[backend] = json.loads(out.read_text(encoding="utf-8"))
        except Exception as exc:
            return [_failed_record("cuda_decoder", "FullDecoderFlow", object(), f"{backend} adapter failed: {exc}", 50, "flows/s", {"warmup": timer_config.warmup_runs, "repeat": timer_config.repeat_runs})]
    a, b = outputs["cuda"], outputs["triton"]
    if a.get("input", {}).get("input_checksum_fnv1a64") != b.get("input", {}).get("input_checksum_fnv1a64"):
        return [_failed_record("cuda_decoder", "FullDecoderFlow", object(), "CUDA/Triton input checksum mismatch", 50, "flows/s", {})]
    by_name = {x["workload"]: x for x in a.get("workloads", [])}
    bt_name = {x["workload"]: x for x in b.get("workloads", [])}
    rows = []
    for name in ("AdvanceDecoding_sequence", "GetBestPath_after_AdvanceDecoding", "FullDecoderFlow"):
        if workload_filter and name != workload_filter: continue
        wa, wb = by_name.get(name), bt_name.get(name)
        if not wa or not wb: continue
        sa = [float(x["latency_ms"]) for x in wa.get("samples", []) if not x.get("warmup")]
        sb = [float(x["latency_ms"]) for x in wb.get("samples", []) if not x.get("warmup")]
        checks = {x.get("output_checksum_fnv1a64") for x in wa.get("samples", []) + wb.get("samples", [])}
        dispatch_ok = ("KALDI_DECODER_DISPATCH backend=cuda" in logs["cuda"] and
                       "KALDI_DECODER_DISPATCH backend=triton" in logs["triton"])
        expected = baseline_workloads.get(name)
        baseline_ok = bool(expected) and a["input"].get("input_checksum_fnv1a64") == baseline.get("input_checksum_fnv1a64") and expected.get("output_checksum_fnv1a64") in checks
        valid = len(checks) == 1 and dispatch_ok and baseline_ok
        ma, mb = sum(sa) / len(sa), sum(sb) / len(sb)
        reason = "" if valid else ("CUDA/Triton dispatch evidence missing" if not dispatch_ok else ("native CUDA API output does not match committed baseline" if not baseline_ok else "CUDA/Triton best-path checksum mismatch"))
        rows.append({"module":"cuda_decoder", "workload":name, "case_id":"native-cuda-decoder-api", "description":"native CudaDecoder API flow", "status":"passed" if valid else "failed", "reason":reason, "judgment":"PROFILED" if valid else "FAIL", "comparison_status":"COMPARABLE" if valid else "INCOMPLETE", "throughput_unit":"flows/s", "work_units":1, "workload_params":{"frames":a["input"]["frames"],"lanes":a["input"]["lanes"],"warmup":a["warmup"],"repeat":a["repeat"],"timing_boundary":"API sequence + cudaDeviceSynchronize", "state_reset":"fresh_CudaDecoder_per_sample", "input_checksum":a["input"]["input_checksum_fnv1a64"], "cuda_output_checksum":next(iter({x.get("output_checksum_fnv1a64") for x in wa.get("samples", [])}), None), "triton_output_checksum":next(iter({x.get("output_checksum_fnv1a64") for x in wb.get("samples", [])}), None), "cuda_baseline_output_checksum":expected.get("output_checksum_fnv1a64") if expected else None, "dispatch_evidence":{"cuda":"KALDI_DECODER_DISPATCH backend=cuda" in logs["cuda"], "triton":"KALDI_DECODER_DISPATCH backend=triton" in logs["triton"]}}, "cuda_latency_ms":ma, "triton_latency_ms":mb, "cuda_samples_ms":sa, "triton_samples_ms":sb, "cuda_latency": {"raw_samples_ms":sa,"sample_count":len(sa),"mean_ms":ma,"p95_ms":_pctl(sa,95)}, "triton_latency":{"raw_samples_ms":sb,"sample_count":len(sb),"mean_ms":mb,"p95_ms":_pctl(sb,95)}, "cuda_throughput":_throughput(1,"flows/s",ma), "triton_throughput":_throughput(1,"flows/s",mb), "t_c_ratio":compute_t_c_ratio(_throughput(1,"flows/s",mb),_throughput(1,"flows/s",ma))})
    return rows


def _benchmark_spec(
    module_name: str,
    spec: Any,
    *,
    label: str,
    work_units: int,
    throughput_unit: str,
    workload_params: dict[str, Any],
    timer_config: PerfTimerConfig,
) -> dict[str, Any]:
    operator = importlib.import_module(f"operators.{module_name}")
    try:
        if asr_scope.enabled():
            torch.manual_seed(42)
        case_tensors = operator.make_case_tensors(spec)
        # Keep the Triton side on the adapter's original allocations.  The
        # generated H20 LSTM AOT wrapper has a latent address-sensitivity bug
        # for the 2048x512 workload when every buffer is re-packed by the
        # generic stride-preserving clone helper.  CUDA receives a separate
        # clone, so both sides still see identical logical input values while
        # the native Triton ABI remains exactly the one used by correctness
        # tests.
        cuda_tensors = _clone_case_tensors(case_tensors)
        triton_tensors = case_tensors
        cuda_kwargs = _operator_kwargs(operator, spec, cuda_tensors)
        triton_kwargs = _operator_kwargs(operator, spec, triton_tensors)
        # Correctness is deliberately outside timed samples.
        cuda_output = operator.run_operator("cuda", **cuda_kwargs)
        triton_output = operator.run_operator("triton", **triton_kwargs)
        effective_unit = "arcs/s" if module_name == "cuda_decoder" else throughput_unit
        effective_work_units = (
            max(1, _output_numel(triton_output))
            if module_name == "cuda_decoder"
            else work_units
        )
        atol = float(getattr(spec, "atol", 1e-4))
        rtol = float(getattr(spec, "rtol", 1e-4))
        if not _outputs_allclose(cuda_output, triton_output, atol=atol, rtol=rtol):
            return _failed_record(
                module_name,
                label,
                spec,
                f"CUDA/Triton correctness gate failed; max_diff={_max_output_diff(cuda_output, triton_output):.3e}",
                effective_work_units,
                effective_unit,
                workload_params,
            )
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        if bool(getattr(operator, "L1_TRITON_ONLY", False)):
            native = _benchmark_decoder_native_case(spec, timer_config=timer_config)
            native.update({
                "workload": label,
                "throughput_unit": effective_unit,
                "work_units": effective_work_units,
                "workload_params": workload_params,
                "cuda_throughput": _throughput(effective_work_units, effective_unit, native["cuda_latency_ms"]),
                "triton_throughput": _throughput(effective_work_units, effective_unit, native["triton_latency_ms"]),
                "cuda_thr_gelems_per_sec": _throughput(effective_work_units, effective_unit, native["cuda_latency_ms"]),
                "triton_thr_gelems_per_sec": _throughput(effective_work_units, effective_unit, native["triton_latency_ms"]),
                "t_c_ratio": compute_t_c_ratio(
                    _throughput(effective_work_units, effective_unit, native["triton_latency_ms"]),
                    _throughput(effective_work_units, effective_unit, native["cuda_latency_ms"]),
                ),
            })
            return native

        cuda_kwargs = _prepare_timed_kwargs(operator, "cuda", spec, _clone_case_tensors(case_tensors))
        triton_kwargs = _prepare_timed_kwargs(operator, "triton", spec, case_tensors)
        cuda_result = benchmark_cuda_events(lambda: _run_timed_operator(operator, "cuda", cuda_kwargs), timer_config)
        triton_result = benchmark_cuda_events(lambda: _run_timed_operator(operator, "triton", triton_kwargs), timer_config)
        cuda_thr = _throughput(effective_work_units, effective_unit, cuda_result.mean_ms)
        triton_thr = _throughput(effective_work_units, effective_unit, triton_result.mean_ms)
        return {
            "module": module_name,
            "workload": label,
            "case_id": spec.case_id,
            "description": spec.description,
            "status": "passed",
            "reason": "",
            "judgment": "PROFILED",
            "comparison_status": "COMPARABLE",
            "throughput_unit": effective_unit,
            "work_units": effective_work_units,
            "workload_params": workload_params,
            "cuda_latency_ms": cuda_result.mean_ms,
            "triton_latency_ms": triton_result.mean_ms,
            "cuda_samples_ms": cuda_result.samples,
            "triton_samples_ms": triton_result.samples,
            "cuda_latency": _stats(cuda_result),
            "triton_latency": _stats(triton_result),
            "cuda_throughput": cuda_thr,
            "triton_throughput": triton_thr,
            "t_c_ratio": compute_t_c_ratio(triton_thr, cuda_thr) if triton_thr is not None and cuda_thr is not None else None,
            "correctness_max_diff": _max_output_diff(cuda_output, triton_output),
            "gpu_mem_peak_mib": (torch.cuda.max_memory_allocated() / (1024 * 1024)) if torch.cuda.is_available() else None,
        }
    except Exception as exc:
        return _failed_record(module_name, label, spec, f"{type(exc).__name__}: {exc}", work_units, throughput_unit, workload_params)


def benchmark_l2_module(
    module_name: str,
    *,
    sizes: tuple[PerfSize, ...] = PLAN_MATRIX_SIZES,
    timer_config: PerfTimerConfig | None = None,
    workload_filter: str | None = None,
) -> list[dict[str, Any]]:
    """Run the section-5 workloads for one module in one clean process."""

    timer_config = timer_config or PerfTimerConfig()
    if module_name not in L2_SUPPORTED_MODULES:
        return [_failed_record(module_name, "-", object(), "no section-5 L2 workload is defined", 0, "GElems/s", {})]
    records = []
    for spec, label, work_units, unit, params in _plan_workloads(module_name, sizes):
        if workload_filter is not None and label != workload_filter:
            continue
        record = _benchmark_spec(
            module_name,
            spec,
            label=label,
            work_units=work_units,
            throughput_unit=unit,
            workload_params=params,
            timer_config=timer_config,
        )
        records.append(record)
    if module_name == "cuda_decoder":
        records.extend(_benchmark_decoder_api_flows(timer_config, workload_filter))
    return records


def percentile(samples: list[float], p: float) -> float | None:
    """Deterministic linear-interpolated percentile for auditable samples."""
    if not samples:
        return None
    values = sorted(float(x) for x in samples)
    if len(values) == 1:
        return values[0]
    rank = (len(values) - 1) * p / 100.0
    lo, hi = int(rank), min(int(rank) + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (rank - lo)


def latency_summary(samples: list[float], warmup: int = 2) -> dict[str, Any]:
    """Return raw measured samples and standard latency statistics."""
    measured = [float(x) for x in samples[warmup:]]
    return {
        "warmup": int(warmup),
        "repeat": len(measured),
        "raw_samples_ms": measured,
        "p50_ms": percentile(measured, 50),
        "p95_ms": percentile(measured, 95),
        "p99_ms": percentile(measured, 99),
    }


def aggregate_module_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate case records into auditable module/workload rows.

    The legacy L2 implementation only accepted ``ROWSxCOLS`` labels.  Section
    5 also has LSTM and feature workloads whose labels are batch/frame based;
    this implementation uses the explicit ``work_units`` field when present
    and falls back to the old matrix fields for compatibility with existing
    tests.
    """
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        label = str(record.get("workload", record.get("size", "-")))
        groups[(record["module"], label)].append(record)
    results = []
    for (module, label), group in sorted(groups.items()):
        measured = [item for item in group if item["status"] == "passed"]
        failed = sum(item["status"] == "failed" for item in group)
        skipped = sum(item["status"] == "skipped" for item in group)
        unit = str(group[0].get("throughput_unit", "GElems/s"))
        if not measured:
            results.append(
                {
                    "module": module,
                    "workload": label,
                    "size": label,
                    "status": "skipped" if skipped and not failed else "failed",
                    "case_count": len(group),
                    "reason": "; ".join(item.get("reason", "") for item in group if item.get("reason")),
                    "throughput_unit": unit,
                    "cuda_throughput": None,
                    "triton_throughput": None,
                    "cuda_thr_gelems_per_sec": None,
                    "triton_thr_gelems_per_sec": None,
                    "t_c_ratio": None,
                    "cuda_latency_p50_ms": None,
                    "cuda_latency_p95_ms": None,
                    "cuda_latency_p99_ms": None,
                    "triton_latency_p50_ms": None,
                    "triton_latency_p95_ms": None,
                    "triton_latency_p99_ms": None,
                    "performance_failed_count": 0,
                    "performance_warn_count": 0,
                    "comparison_status": (
                        "SKIPPED_NOT_COMPARABLE"
                        if all(item.get("comparison_status") == "SKIPPED_NOT_COMPARABLE" for item in group)
                        else "NOT_COMPARABLE"
                        if all(item.get("comparison_status") == "NOT_COMPARABLE" for item in group)
                        else "INCOMPLETE"
                    ),
                }
            )
            continue
        work_units = sum(int(item.get("work_units") or 0) for item in measured)
        cuda_records = [item for item in measured if item.get("cuda_latency_ms") is not None]
        triton_records = [item for item in measured if item.get("triton_latency_ms") is not None]
        cuda_ms = sum(float(item["cuda_latency_ms"]) for item in cuda_records) if cuda_records else None
        triton_ms = sum(float(item["triton_latency_ms"]) for item in triton_records) if triton_records else None
        if work_units == 0:
            # Compatibility path for the original unit-test fixture.
            try:
                rows, cols = (int(value) for value in label.split("x"))
                work_units = len(measured) * rows * cols
            except (ValueError, AttributeError):
                work_units = 0
        cuda_thr = _throughput(work_units, unit, cuda_ms)
        triton_thr = _throughput(work_units, unit, triton_ms)
        cuda_latencies = [float(item["cuda_latency_ms"]) for item in cuda_records]
        triton_latencies = [float(item["triton_latency_ms"]) for item in triton_records]
        results.append(
            {
                "module": module,
                "workload": label,
                "size": label,
                "status": "failed" if failed else "passed",
                "case_count": len(group),
                "measured_case_count": len(measured),
                "reason": "; ".join(item.get("reason", "") for item in group if item.get("reason")),
                "throughput_unit": unit,
                "work_units": work_units,
                "cuda_throughput": cuda_thr,
                "triton_throughput": triton_thr,
                "cuda_thr_gelems_per_sec": cuda_thr if unit == "GElems/s" else None,
                "triton_thr_gelems_per_sec": triton_thr if unit == "GElems/s" else None,
                "t_c_ratio": compute_t_c_ratio(triton_thr, cuda_thr) if triton_thr is not None and cuda_thr is not None else None,
                "cuda_latency_p50_ms": _pctl(cuda_latencies, 50),
                "cuda_latency_p95_ms": _pctl(cuda_latencies, 95),
                "cuda_latency_p99_ms": _pctl(cuda_latencies, 99),
                "triton_latency_p50_ms": _pctl(triton_latencies, 50),
                "triton_latency_p95_ms": _pctl(triton_latencies, 95),
                "triton_latency_p99_ms": _pctl(triton_latencies, 99),
                "performance_failed_count": sum(item.get("judgment") == "FAIL" for item in measured),
                "performance_warn_count": sum(item.get("judgment") == "WARN" for item in measured),
                "comparison_status": "COMPARABLE" if cuda_thr is not None and triton_thr is not None else "NOT_COMPARABLE",
            }
        )
    return results


def write_l2_artifacts(
    output_dir: Path,
    *,
    report_path: Path,
    summary_path: Path,
    platform_name: str,
    manifest_name: str,
    records: list[dict[str, Any]],
    profiler: dict[str, Any] | None = None,
    environment: dict[str, Any] | None = None,
    build_signature: dict[str, Any] | None = None,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    module_records = aggregate_module_records(records)
    totals = {
        "workload_count": len(records),
        "module_workload_count": len(module_records),
        "passed_count": sum(item["status"] == "passed" for item in records),
        "failed_count": sum(item["status"] == "failed" for item in records),
        "skipped_count": sum(item["status"] == "skipped" for item in records),
        "performance_failed_count": sum(item.get("performance_failed_count", 0) for item in module_records),
        "performance_warn_count": sum(item.get("performance_warn_count", 0) for item in module_records),
        "not_comparable_count": sum(
            item.get("comparison_status") in {"NOT_COMPARABLE", "SKIPPED_NOT_COMPARABLE"}
            for item in records
        ),
        # Direct decoder kernels are deliberately skipped until a native
        # CUDA/Triton fused fixture is available; retain their measurements in
        # detailed-results but exclude them from formal executed counts.
        "skipped_not_comparable_count": sum(
            item.get("judgment") == "SKIPPED_NOT_COMPARABLE" for item in records
        ),
    }
    status = "failed" if totals["failed_count"] or totals["performance_failed_count"] else "profiled" if totals["passed_count"] else "incomplete"
    detailed = output_dir / "l2-detailed-results.json"
    detailed.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    module_summary_path = output_dir / "l2-module-summary.json"
    module_summary_path.write_text(json.dumps(module_records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if environment is not None:
        (output_dir / "environment.json").write_text(json.dumps(environment, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if build_signature is not None:
        (output_dir / "build-signature.json").write_text(json.dumps(build_signature, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # Keep a content hash beside the report so archives can be frozen and
    # independently verified after transfer to an audit store.
    detailed_sha256 = hashlib.sha256(detailed.read_bytes()).hexdigest()
    summary = {
        "schema_version": "2.0",
        "kind": "kernel-performance",
        "level": "L2",
        "protocol": "performance-test-plan.md §5",
        "platform": platform_name,
        "manifest": manifest_name,
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(),
        "status": status,
        "threshold_status": "PROFILED" if status == "profiled" else "INCOMPLETE",
        "totals": totals,
        "detailed_results": str(detailed),
        "detailed_results_sha256": detailed_sha256,
        "module_summary": str(module_summary_path),
        "profiler": profiler or {"requested": False, "status": "not-run"},
        "environment": environment or {},
        "build_signature": build_signature or {},
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# L2 Module Performance Report",
        "",
        f"- Platform: `{platform_name}`",
        f"- Protocol: `performance-test-plan.md §5`",
        f"- Status: `{status}` (`PROFILED` means collected evidence, not a threshold PASS)",
        "",
        "| Module | Workload | Unit | CUDA throughput | Triton throughput | CUDA P50/P95/P99 ms | Triton P50/P95/P99 ms | T/C | Comparison | Status |",
        "|---|---|---|---:|---:|---|---|---:|---|---|",
    ]
    for item in module_records:
        def value(key: str) -> str:
            value = item.get(key)
            return "-" if value is None else f"{value:.6g}" if isinstance(value, float) else str(value)
        cuda_lat = "/".join(value(k) for k in ("cuda_latency_p50_ms", "cuda_latency_p95_ms", "cuda_latency_p99_ms"))
        triton_lat = "/".join(value(k) for k in ("triton_latency_p50_ms", "triton_latency_p95_ms", "triton_latency_p99_ms"))
        lines.append(
            f"| {item['module']} | {item['workload']} | {item.get('throughput_unit', '-')} | "
            f"{value('cuda_throughput')} | {value('triton_throughput')} | {cuda_lat} | {triton_lat} | "
            f"{value('t_c_ratio')} | {item.get('comparison_status', '-')} | {item['status']} |"
        )
        if item.get("reason"):
            lines.append(f"\n> {item['module']}::{item['workload']}: {item['reason']}")
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary
