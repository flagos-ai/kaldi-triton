"""Archive auditable evidence for a completed direct L1 benchmark run.

This intentionally preserves the distinction between executable manifest
cases and the project-wide 179-kernel traceability contract.  It never turns
a case count into a claim of formal 179-kernel coverage.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


FORMAL_KERNEL_COUNT = 179

# ``PROGRESS_NVIDIA.md`` has a historical aggregate of ``179/179``.  The
# authoritative rows are the JIT tables in sections 2.1--2.2.3: they contain
# 180 rows, of which ``mul_rows_group_mat_kernel_f32`` is intentionally shared
# by two modules.  De-duplicating by JIT symbol yields the stated 179 IDs.
# Keep that derivation executable; do not make the number depend on manifest
# case variants.
_FORMAL_INVENTORY_STOP_HEADING = "#### 2.2.4"
_SOURCE_TO_OPERATOR = {
    "cudamatrix/elementwise_unary.py": "elementwise",
    "cudamatrix/elementwise_binary.py": "elementwise",
    "cudamatrix/vec_rowcol.py": "vec_rowcol",
    "cudamatrix/add_diag_vec_mat.py": "add_diag_vec_mat",
    "cudamatrix/reduction.py": "reduction",
    "cudamatrix/softmax_norm.py": "softmax_norm",
    "cudamatrix/activation_diff.py": "activation_diff",
    "cudamatrix/trace_and_diag.py": "trace_diag",
    "cudamatrix/copy_ops.py": "copy_ops",
    "cudamatrix/training_ops.py": "training_ops",
    "chain/chain_hmm.py": "chain_hmm",
    "cudafeat/spectral.py": "spectral",
    "cudafeat/cmvn.py": "cmvn",
    "cudafeat/ivector.py": "ivector",
    "cudamatrix/sparse_ops.py": "sparse_ops",
    "cudamatrix/mat_copy_ext.py": "mat_copy_ext",
    "cudamatrix/vec_seq_ops.py": "vec_seq_ops",
    "cudamatrix/grad_ops.py": "grad_ops",
    "cudamatrix/lstm.py": "lstm",
    "cudamatrix/compress.py": "compress",
    "cudamatrix/indexed_ops.py": "indexed_ops",
    "cudamatrix/reduction_ext.py": "reduction_ext",
    "cudafeat/batched_cmvn.py": "batched_cmvn",
    "cudafeat/batched_spectral.py": "batched_spectral",
    "cudafeat/batched_ivector.py": "batched_ivector",
    "cudadecoder/batched_nnet3.py": "batched_nnet3",
}

# A case prefix names a public ``operators.<module>.run_operator`` path.  A
# missing prefix is deliberately retained as a coverage gap; it must not be
# satisfied by a similarly named kernel from a different implementation.
_CASE_PREFIX_OVERRIDES = {
    "add_scalar_kernel_f32": ("elementwise", "add"),
    "mul_elements_kernel_f32": ("elementwise", "mul"),
    "div_elements_kernel_f32": ("elementwise", "div"),
    "max_elements_kernel_f32": ("elementwise", "max"),
    "min_elements_kernel_f32": ("elementwise", "min"),
    "sum_mat_cols_kernel_f32": ("reduction", "reduce_sum"),
    "max_mat_cols_kernel_f32": ("reduction", "reduce_max"),
    "min_mat_cols_kernel_f32": ("reduction", "reduce_min"),
    "calc_group_max_deriv_kernel_f32": ("activation_diff", "group_max_deriv"),
    "mul_rows_group_mat_kernel_f32": ("activation_diff", "mul_rows_group_mat"),
    "normalize_per_row_kernel_f32": ("softmax_norm", "normalize"),
    "trace_mat_mat_trans_kernel_f32": ("trace_diag", "trace_trans"),
    "trace_mat_mat_kernel_f32": ("trace_diag", "trace"),
    "add_diag_mat_mat_MNT_kernel_f32": ("trace_diag", "add_diag_mnt"),
    "add_diag_mat_mat_MTN_kernel_f32": ("trace_diag", "add_diag_mtn"),
    "add_diag_mat_mat_MN_kernel_f32": ("trace_diag", "add_diag_mn"),
    "chain_hmm_forward_kernel": ("chain_hmm", "chain_forward"),
    "chain_hmm_backward_kernel": ("chain_hmm", "chain_backward"),
    "penalize_out_of_range_kernel": ("chain_hmm", "penalize"),
    "apply_lifter_and_floor_energy_kernel": ("spectral", "apply_lifter_energy"),
    "compute_cmvn_stats_kernel": ("cmvn", "compute_stats"),
    "get_matrix_sum_double_buffer_kernel": ("ivector", "matrix_sum_double_buffer"),
    "batched_gemv_reduce_kernel": ("ivector", "batched_gemv_reduce"),
    "update_linear_and_quadratic_terms_kernel": ("ivector", "update_linear_quadratic"),
    "frobenius_norm_kernel_f32": ("reduction_ext", "frobenius"),
    "transform_reduce_mat_cols_kernel_f32": ("reduction_ext", "transform_cols"),
    "transform_reduce_mat_rows_kernel_f32": ("reduction_ext", "transform_rows"),
    "group_transform_reduce_kernel_f32": ("reduction_ext", "group_reduce"),
    "vec_transform_reduce_kernel_f32": ("reduction_ext", "vec_reduce"),
    "add_diag_vec_mat_kernel_f32": ("add_diag_vec_mat", "small_square"),
    "find_row_max_id_kernel_f32": ("training_ops", "find_row_max"),
    "copy_from_mat_trans_kernel_f32": ("mat_copy_ext", "copy_from_mat_transposed"),
    "lstm_nonlinearity_kernel_f32": ("lstm", "forward_f32"),
    "lstm_nonlinearity_kernel_f64": ("lstm", "forward_f64"),
    "diff_lstm_nonlinearity_kernel_f32": ("lstm", "backward_f32"),
    "diff_lstm_nonlinearity_kernel_f64": ("lstm", "backward_f64"),
    "batched_compute_cmvn_stats_kernel_f32": ("batched_cmvn", "compute_cmvn"),
    "batched_apply_cmvn_kernel_f32": ("batched_cmvn", "apply_cmvn"),
    "batched_mel_banks_compute_kernel_f32": ("batched_spectral", "mel_banks"),
    "batched_apply_lifter_and_floor_energy_kernel_f32": ("batched_spectral", "apply_lifter"),
    "batched_process_window_kernel_f32": ("batched_spectral", "process_window"),
    "batched_extract_window_kernel_f32": ("batched_spectral", "extract_window"),
    "batched_dot_log_kernel_f32": ("batched_spectral", "dot_log"),
    "batched_update_stash_kernel_f32": ("batched_spectral", "update_stash"),
    "batched_power_spectrum_kernel_f32": ("batched_spectral", "power_spectrum"),
    "batched_square_matrix_kernel_f32": ("batched_ivector", "square"),
    "batched_zero_invalid_posteriors_kernel_f32": ("batched_ivector", "zero_invalid"),
    "batched_splice_features_kernel_f32": ("batched_ivector", "splice"),
    "batched_shift_feats_kernel_f32": ("batched_ivector", "stash"),
    "batched_stash_feats_kernel_f32": ("batched_ivector", "stash"),
    "batched_update_linear_quadratic_kernel_f32": ("batched_ivector", "update_linear_quadratic"),
    "batched_compute_linear_term_kernel_f32": ("batched_ivector", "compute_linear_term"),
    "batched_convert_sp_to_dense_kernel_f32": ("batched_ivector", "convert_sp_to_dense"),
    "batched_sum_posteriors_kernel_f32": ("batched_ivector", "sum_posteriors"),
    "batched_initialize_channels_kernel_f32": ("batched_ivector", "initialize_channels"),
    "batched_apply_and_update_stash_kernel_f32": ("batched_ivector", "apply_and_update_stash"),
    "build_batch_with_context_kernel_f32": ("batched_nnet3", "build"),
    "build_batch_with_context_context_flush_kernel_f32": ("batched_nnet3", "flush"),
    "save_context_from_batch_kernel_f32": ("batched_nnet3", "save"),
}

# Keep this list conservative: a CUDA adapter that loads ``module.*`` is an
# AOT Triton library, even though its functions are called from a CUDA-side
# test path.  Such a sample is useful for profiling the public Triton kernel,
# but it is not a native-CUDA denominator and must not be promoted to a formal
# T/C comparison.  Mixed modules list only the case families still backed by
# AOT; their native families remain eligible for the matrix.
_NON_NATIVE_CUDA_KERNELS = frozenset({
})


def _command_output(command: list[str]) -> str:
    try:
        return subprocess.run(command, text=True, capture_output=True, check=False).stdout.strip()
    except FileNotFoundError:
        return "not-available"


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _repository_root() -> Path:
    return Path(__file__).resolve().parents[6]


def _formal_inventory() -> list[dict[str, str]]:
    """Extract the canonical formal inventory from the source progress table.

    The table is deliberately parsed instead of copied into this script so a
    future progress-table edit that changes the claimed 179 IDs immediately
    becomes an auditable coverage mismatch.
    """

    progress = _repository_root() / "src/triton/PROGRESS_NVIDIA.md"
    source: str | None = None
    raw_rows: list[dict[str, str]] = []
    for line_number, line in enumerate(progress.read_text(encoding="utf-8").splitlines(), start=1):
        if line.startswith(_FORMAL_INVENTORY_STOP_HEADING):
            break
        if line.startswith("##### `src/kernels/") or line.startswith("###### `src/kernels/"):
            source = line.split("`src/kernels/", 1)[1].split("`", 1)[0]
            continue
        if source is None or not line.startswith("| `"):
            continue
        columns = [column.strip() for column in line.strip().strip("|").split("|")]
        if len(columns) < 6 or not columns[0].startswith("`"):
            continue
        raw_rows.append({
            "kernel_id": columns[0].strip("`"),
            "cuda_function": columns[1].strip("`"),
            "aot_function": columns[2].strip("`"),
            "source": source,
            "source_line": str(line_number),
        })

    # The same JIT symbol is intentionally documented by vec_rowcol and
    # activation_diff.  Its first documented owner is canonical; retain the
    # second source as provenance rather than creating a fictitious kernel.
    inventory: dict[str, dict[str, str]] = {}
    for row in raw_rows:
        previous = inventory.get(row["kernel_id"])
        if previous is None:
            inventory[row["kernel_id"]] = row
        else:
            previous["duplicate_sources"] = ",".join(
                filter(None, (previous.get("duplicate_sources"), row["source"]))
            )
    result = list(inventory.values())
    if len(result) != FORMAL_KERNEL_COUNT:
        raise RuntimeError(
            "PROGRESS_NVIDIA formal inventory drift: "
            f"expected {FORMAL_KERNEL_COUNT} unique JIT IDs, found {len(result)} "
            f"({len(raw_rows)} table rows)"
        )
    return result


def _default_case_prefix(kernel_id: str) -> str:
    prefix = kernel_id.removesuffix("_kernel_f32").removesuffix("_kernel_f64").removesuffix("_kernel")
    return prefix.removeprefix("batched_")


def _case_locator(kernel_id: str, source: str) -> tuple[str, str]:
    override = _CASE_PREFIX_OVERRIDES.get(kernel_id)
    if override is not None:
        return override
    module = _SOURCE_TO_OPERATOR[source]
    return module, _default_case_prefix(kernel_id)


def _matching_cases(records: list[dict[str, Any]], module: str, prefix: str) -> list[dict[str, Any]]:
    return [
        record for record in records
        if record.get("module") == module
        and (record.get("case_id") == prefix or str(record.get("case_id", "")).startswith(f"{prefix}_"))
    ]


def _formal_matrix(
    detailed: list[dict[str, Any]],
    *,
    baseline_run_id: str,
    profiler_index: dict[str, dict[str, str]],
) -> dict[str, Any]:
    """Build the 179-row formal matrix without treating an unmatched row as PASS."""

    matrix_records: list[dict[str, Any]] = []
    measured = 0
    native_comparable = 0
    non_native = 0
    missing = 0
    for item in _formal_inventory():
        kernel_id = item["kernel_id"]
        operator_module, case_prefix = _case_locator(kernel_id, item["source"])
        candidates = _matching_cases(detailed, operator_module, case_prefix)
        representative = candidates[0] if candidates else None
        is_native = kernel_id not in _NON_NATIVE_CUDA_KERNELS
        if representative is None:
            coverage_status = "MISSING_EXECUTABLE_L1_CASE"
            missing += 1
        elif not is_native:
            coverage_status = "NOT_COMPARABLE_CUDA_REFERENCE"
            measured += 1
            non_native += 1
        else:
            coverage_status = "PROFILED_A40_NATIVE_CUDA"
            measured += 1
            native_comparable += 1

        tensors = representative.get("input_tensors", {}) if representative else {}
        profiler = profiler_index.get(operator_module, {})
        dtypes = sorted({str(value.get("dtype")) for value in tensors.values() if value.get("dtype")})
        matrix_records.append({
            "kernel_id": kernel_id,
            "module": item["source"].removesuffix(".py"),
            "source_function": f"src/kernels/{item['source']}::{kernel_id}",
            "source_progress_line": int(item["source_line"]),
            "duplicate_sources": item.get("duplicate_sources", ""),
            "cuda_function": item["cuda_function"],
            "aot_function": item["aot_function"],
            "call_path": (
                f"{representative.get('operator_call_path')} -> src/kernels/{item['source']}::{kernel_id}"
                if representative else f"not-executed -> src/kernels/{item['source']}::{kernel_id}"
            ),
            "executable_module": operator_module,
            "executable_case_ids": [record["case_id"] for record in candidates],
            "representative_case_id": representative.get("case_id") if representative else None,
            "shape": {name: value["shape"] for name, value in tensors.items()},
            "stride": {name: value["stride"] for name, value in tensors.items()},
            "dtype": ",".join(dtypes) if dtypes else "not-measured",
            "batch": 1,
            "bytes": sum(int(value["bytes"]) for value in tensors.values()),
            "flops": 0,
            "flops_status": "NOT_MODELED",
            "profiler_evidence": profiler.get(
                "cuda_gpu_kern_sum_csv", profiler.get("nsys_rep", "not-collected")
            ),
            "a40": {
                "status": coverage_status,
                "cuda_baseline_kind": "NATIVE_CUDA_DEVICE" if is_native else "TRITON_AOT_NOT_NATIVE_CUDA",
                "cuda_latency_ms": representative.get("cuda_latency_ms") if representative and is_native else None,
                "triton_latency_ms": representative.get("triton_latency_ms") if representative else None,
                "t_c_ratio": representative.get("t_c_ratio") if representative and is_native else None,
                "raw_samples": "samples/device-event-latency.jsonl" if representative else None,
            },
            "platforms": {},
        })

    status = "PROFILED" if missing == 0 and non_native == 0 else "INCOMPLETE"
    return {
        "schema_version": "1.0",
        "baseline_run_id": baseline_run_id,
        "expected_kernel_count": FORMAL_KERNEL_COUNT,
        "inventory_source": "src/triton/PROGRESS_NVIDIA.md sections 2.1--2.2.3",
        "inventory_audit": {
            "documented_table_rows": FORMAL_KERNEL_COUNT + 1,
            "deduplicated_kernel_ids": FORMAL_KERNEL_COUNT,
            "deduplicated_symbol": "mul_rows_group_mat_kernel_f32",
            "historical_aggregate": "179/179",
        },
        "status": status,
        "coverage": {
            "profiled_native_cuda": native_comparable,
            "not_comparable_cuda_reference": non_native,
            "missing_executable_l1_case": missing,
            "mapped_to_executable_case": measured,
        },
        "records": matrix_records,
    }


def _archive_profiler_evidence(profiler_dir: Path | None, output_dir: Path) -> dict[str, dict[str, str]]:
    """Index per-module Nsight reports and copy their kernel summaries.

    The L1 runner collects its timing samples separately with CUDA events.
    Nsight reports therefore serve as traceability evidence, not as a
    replacement for the raw-sample statistics.  A full-manifest report can
    exceed the event-order tolerance of some Nsight versions, so the caller
    intentionally supplies one report per executable L1 module.
    """
    if profiler_dir is None:
        return {}

    archive_dir = output_dir / "profiler"
    archive_dir.mkdir()
    index: dict[str, dict[str, str]] = {}
    # A later trace re-export may retain the portable kernel-summary CSVs but
    # not the multi-GB ``.nsys-rep`` payloads.  Preserve that provenance when
    # producing a new matrix from the same immutable raw L1 run instead of
    # pretending profiler evidence was never collected.
    inherited_index = profiler_dir / "index.json"
    if inherited_index.exists() and not list(profiler_dir.glob("*-direct.nsys-rep")):
        inherited = json.loads(inherited_index.read_text(encoding="utf-8"))
        for module, entry in inherited.items():
            copied = dict(entry)
            csv_path = Path(str(entry.get("cuda_gpu_kern_sum_csv", "")))
            if csv_path.exists():
                destination = archive_dir / csv_path.name
                shutil.copy2(csv_path, destination)
                copied["cuda_gpu_kern_sum_csv"] = str(destination)
            copied["provenance"] = "inherited-summary-from-immutable-evidence-archive"
            index[module] = copied
        _write_json(archive_dir / "index.json", index)
        return index

    for report in sorted(profiler_dir.glob("*-direct.nsys-rep")):
        module = report.name.removesuffix("-direct.nsys-rep")
        source_sqlite = report.with_suffix(".sqlite")
        summary_base = archive_dir / f"{module}-cuda_gpu_kern_sum"
        command = [
            "nsys", "stats", "--quiet", "--report", "cuda_gpu_kern_sum", "--format", "csv",
            "--output", str(summary_base),
        ]
        if source_sqlite.exists():
            command.append(str(source_sqlite))
        else:
            command.append(str(report))
        result = subprocess.run(command, text=True, capture_output=True, check=False)
        summary_csv = summary_base.with_name(summary_base.name + "_cuda_gpu_kern_sum.csv")
        entry = {
            "nsys_rep": str(report),
            "sqlite": str(source_sqlite) if source_sqlite.exists() else "not-exported",
            "cuda_gpu_kern_sum_csv": str(summary_csv) if summary_csv.exists() else "not-generated",
            "stats_returncode": str(result.returncode),
        }
        if result.returncode != 0:
            entry["stats_stderr"] = result.stderr.strip()
        index[module] = entry

    _write_json(archive_dir / "index.json", index)
    return index


def archive_l1_evidence(run_dir: Path, output_dir: Path, *, baseline_run_id: str, profiler_dir: Path | None) -> dict[str, Any]:
    detailed = json.loads((run_dir / "l1-detailed-results.json").read_text(encoding="utf-8"))
    summary = json.loads((run_dir / "l1-summary.json").read_text(encoding="utf-8"))
    manifest_name = str(summary.get("manifest", "unknown"))
    output_dir.mkdir(parents=True, exist_ok=False)
    samples_dir = output_dir / "samples"
    samples_dir.mkdir()
    profiler_index = _archive_profiler_evidence(profiler_dir, output_dir)

    environment = {
        "captured_at": datetime.now(timezone.utc).astimezone().isoformat(),
        "nvidia_smi": _command_output(["nvidia-smi", "-q"]),
        "gpu_inventory": _command_output([
            "nvidia-smi", "--query-gpu=index,name,uuid,driver_version,pstate,clocks.sm,temperature.gpu,power.draw,power.limit",
            "--format=csv,noheader",
        ]),
        "python": _command_output(["python", "--version"]),
        "pip_torch": _command_output(["python", "-c", "import torch; print(torch.__version__); print(torch.version.cuda)"]),
        "git_head": _command_output(["git", "rev-parse", "HEAD"]),
        "git_status": _command_output(["git", "status", "--short"]),
    }
    _write_json(output_dir / "environment.json", environment)
    _write_json(
        output_dir / "baseline-manifest.json",
        {
            "schema_version": "1.0",
            "run_id": baseline_run_id,
            "platform": "nvidia",
            "scope": f"L1 direct kernel benchmark ({manifest_name})",
            "source_run_dir": str(run_dir),
            "summary": summary,
            "environment": str(output_dir / "environment.json"),
            "profiler_dir": str(profiler_dir) if profiler_dir else None,
            "immutability": "New evidence run; do not overwrite after downstream comparison references it.",
        },
    )

    sample_count = 0
    with (samples_dir / "device-event-latency.jsonl").open("w", encoding="utf-8") as stream:
        for record in detailed:
            for backend in ("cuda", "triton"):
                for index, latency_ms in enumerate(record.get(f"{backend}_samples_ms", [])):
                    stream.write(json.dumps({
                        "case_id": record["case_id"], "module": record["module"], "backend": backend,
                        "sample_index": index, "latency_ms": latency_ms,
                        "measurement_scope": record["measurement_scope"],
                    }, ensure_ascii=False) + "\n")
                    sample_count += 1

    matrix_records = []
    for record in detailed:
        tensors = record.get("input_tensors", {})
        module_profile = profiler_index.get(record["module"], {})
        profiler_evidence = module_profile.get("nsys_rep", "not-collected")
        matrix_records.append({
            "case_id": record["case_id"],
            "module": record["module"],
            "call_path": record.get("operator_call_path", "not-recorded"),
            "shape": {name: value["shape"] for name, value in tensors.items()},
            "stride": {name: value["stride"] for name, value in tensors.items()},
            "dtype": {name: value["dtype"] for name, value in tensors.items()},
            "estimated_input_bytes": sum(value["bytes"] for value in tensors.values()),
            "flops": "not-modeled",
            "profiler_evidence": profiler_evidence,
            "cuda_latency_ms": record.get("cuda_latency_ms"),
            "triton_latency_ms": record.get("triton_latency_ms"),
            "t_c_ratio": record.get("t_c_ratio"),
            "judgment": record.get("judgment"),
        })
    coverage = {
        "schema_version": "1.0",
        "kind": "l1-executable-case-traceability",
        "status": "INCOMPLETE_FORMAL_179_MAPPING",
        "baseline_run_id": baseline_run_id,
        "formal_expected_kernel_count": FORMAL_KERNEL_COUNT,
        "manifest": manifest_name,
        "observed_executable_case_count": len(matrix_records),
        "reason": "Executable manifest case variants are not a one-to-one authoritative inventory of the 179 migrated kernel IDs.",
        "records": matrix_records,
    }
    traceability_json = output_dir / "kernel-traceability-executable-cases.json"
    traceability_csv = output_dir / "kernel-traceability-executable-cases.csv"
    _write_json(traceability_json, coverage)
    with traceability_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["case_id", "module", "call_path", "estimated_input_bytes", "flops", "profiler_evidence", "cuda_latency_ms", "triton_latency_ms", "t_c_ratio", "judgment"])
        writer.writeheader()
        for record in matrix_records:
            writer.writerow({key: record[key] for key in writer.fieldnames})

    formal_matrix = _formal_matrix(
        detailed,
        baseline_run_id=baseline_run_id,
        profiler_index=profiler_index,
    )
    formal_matrix_json = output_dir / "kernel-traceability-matrix.json"
    formal_matrix_csv = output_dir / "kernel-traceability-matrix.csv"
    _write_json(formal_matrix_json, formal_matrix)
    with formal_matrix_csv.open("w", newline="", encoding="utf-8") as stream:
        fieldnames = [
            "kernel_id", "module", "source_function", "source_progress_line",
            "executable_module", "representative_case_id", "executable_case_ids",
            "call_path", "dtype", "bytes", "flops", "flops_status",
            "profiler_evidence", "coverage_status", "cuda_baseline_kind",
            "cuda_latency_ms", "triton_latency_ms", "t_c_ratio",
        ]
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for record in formal_matrix["records"]:
            a40 = record["a40"]
            writer.writerow({
                "kernel_id": record["kernel_id"],
                "module": record["module"],
                "source_function": record["source_function"],
                "source_progress_line": record["source_progress_line"],
                "executable_module": record["executable_module"],
                "representative_case_id": record["representative_case_id"],
                "executable_case_ids": ";".join(record["executable_case_ids"]),
                "call_path": record["call_path"],
                "dtype": record["dtype"],
                "bytes": record["bytes"],
                "flops": record["flops"],
                "flops_status": record["flops_status"],
                "profiler_evidence": record["profiler_evidence"],
                "coverage_status": a40["status"],
                "cuda_baseline_kind": a40["cuda_baseline_kind"],
                "cuda_latency_ms": a40["cuda_latency_ms"],
                "triton_latency_ms": a40["triton_latency_ms"],
                "t_c_ratio": a40["t_c_ratio"],
            })

    archived_summary = {
        "schema_version": "1.0",
        "kind": "l1-evidence",
        "status": formal_matrix["status"],
        "source_summary": summary,
        "raw_sample_count": sample_count,
        "environment": str(output_dir / "environment.json"),
        "samples": str(samples_dir / "device-event-latency.jsonl"),
        "traceability": str(traceability_json),
        "formal_traceability": str(formal_matrix_json),
        "formal_coverage": formal_matrix["coverage"],
        "profiler": {
            "directory": str(profiler_dir) if profiler_dir else "not-collected",
            "module_report_count": len(profiler_index),
            "index": str(output_dir / "profiler" / "index.json") if profiler_index else "not-collected",
        },
    }
    _write_json(output_dir / "summary.json", archived_summary)
    (output_dir / "report.md").write_text(
        "# L1 Evidence Archive\n\n"
        f"- Source run: `{run_dir}`\n"
        f"- Raw device-event samples: `{sample_count}`\n"
        f"- Manifest: `{manifest_name}`\n"
        f"- Executable cases: `{len(matrix_records)}`\n"
        f"- Per-module Nsight reports: `{len(profiler_index)}`\n"
        f"- Formal 179-kernel matrix: `{formal_matrix['status']}`\n"
        f"- Native CUDA-profiled rows: `{formal_matrix['coverage']['profiled_native_cuda']}`\n"
        f"- Non-native CUDA baseline rows (including Triton AOT): `{formal_matrix['coverage']['not_comparable_cuda_reference']}`\n"
        f"- Missing executable L1 cases: `{formal_matrix['coverage']['missing_executable_l1_case']}`\n"
        "\nThe formal matrix is emitted even while incomplete, so missing cases and non-native CUDA baselines remain explicit blockers rather than being silently excluded.\n",
        encoding="utf-8",
    )
    return archived_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Archive L1 benchmark raw samples and traceability evidence")
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--baseline-run-id", required=True)
    parser.add_argument("--profiler-dir", type=Path)
    args = parser.parse_args()
    archive_l1_evidence(args.run_dir, args.output_dir, baseline_run_id=args.baseline_run_id, profiler_dir=args.profiler_dir)


if __name__ == "__main__":
    main()
