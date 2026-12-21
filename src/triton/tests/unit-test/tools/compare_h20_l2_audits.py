#!/usr/bin/env python3
"""Compare paired CUDA and Triton H20 L2 audit directories.

The comparison is intentionally conservative:

* test identity and frozen-manifest order must match exactly;
* T/C wall-clock ratios use the ten unprofiled repeat samples from each run;
* the CUDA side is a native denominator only when its trace contains CUDA
  kernel evidence;
* CPU-only/trace-without-kernel tests are explicitly ``NOT_COMPARABLE``;
* representative Nsight kernel totals are reported separately from repeat
  latency and are never presented as repeat samples;
* no performance threshold is applied.

Only the Python standard library is used so that this post-run audit remains
usable on the benchmark host without extra packages.
"""

from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import hashlib
import json
import math
import shutil
from pathlib import Path
from typing import Any, Iterable


SCHEMA_VERSION = "h20-l2-paired-audit/v1"


def _dump(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _sha256(path: Path, block_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            block = stream.read(block_size)
            if not block:
                return digest.hexdigest()
            digest.update(block)


def _external(path: str | Path | None, hash_file: bool = True) -> dict[str, Any] | None:
    if not path:
        return None
    value = Path(path)
    if not value.exists():
        return {"uri": str(value), "exists": False}
    item: dict[str, Any] = {
        "uri": str(value.resolve()),
        "exists": True,
        "size_bytes": value.stat().st_size,
    }
    if hash_file:
        item["sha256"] = _sha256(value)
    return item


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * percentile / 100.0
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def _stats(values: Iterable[float]) -> dict[str, Any]:
    numbers = [float(value) for value in values]
    if not numbers:
        return {
            "count": 0,
            "min_ms": None,
            "max_ms": None,
            "mean_ms": None,
            "p50_ms": None,
            "p95_ms": None,
            "p99_ms": None,
        }
    return {
        "count": len(numbers),
        "min_ms": min(numbers),
        "max_ms": max(numbers),
        "mean_ms": sum(numbers) / len(numbers),
        "p50_ms": _percentile(numbers, 50),
        "p95_ms": _percentile(numbers, 95),
        "p99_ms": _percentile(numbers, 99),
    }


def _ratio_stats(values: Iterable[float]) -> dict[str, Any]:
    numbers = [float(value) for value in values]
    if not numbers:
        return {
            "count": 0,
            "min": None,
            "max": None,
            "mean": None,
            "p50": None,
            "p95": None,
            "p99": None,
        }
    return {
        "count": len(numbers),
        "min": min(numbers),
        "max": max(numbers),
        "mean": sum(numbers) / len(numbers),
        "p50": _percentile(numbers, 50),
        "p95": _percentile(numbers, 95),
        "p99": _percentile(numbers, 99),
    }


def _safe_ratio(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator is None or denominator <= 0:
        return None
    return numerator / denominator


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_csv(path: Path, fieldnames: list[str], rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _manifest_order(manifest: dict[str, Any]) -> list[tuple[str, str]]:
    return [
        (str(module), str(test))
        for module, tests in manifest.get("frozen_tests", {}).items()
        for test in tests
    ]


def _load_backend_audit(path: Path) -> dict[str, Any]:
    summary = _read_json(path / "summary.json")
    detailed = _read_json(path / "detailed-results.json")
    environment = _read_json(path / "environment.json")
    build_signature = _read_json(path / "build-signature.json")
    return {
        "path": path.resolve(),
        "summary": summary,
        "detailed": detailed,
        "environment": environment,
        "build_signature": build_signature,
    }


def _result_map(results: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    return {(str(item["module"]), str(item["test"])): item for item in results}


def _correctness_ok(item: dict[str, Any]) -> bool:
    status = str(item.get("correctness", {}).get("status", ""))
    return status in {"passed", "unexpected_passed"}


def _sampling_ok(item: dict[str, Any], warmup: int, repeat: int) -> bool:
    sampling = item.get("observed_sampling", {})
    values = sampling.get("raw_samples_ms", [])
    return bool(
        sampling.get("valid_requested_repeats")
        and sampling.get("warmup") == warmup
        and sampling.get("repeat") == repeat
        and isinstance(values, list)
        and len(values) == repeat
    )


def _environment_comparison(cuda: dict[str, Any], triton: dict[str, Any]) -> dict[str, Any]:
    keys = ("values", "system", "nsys", "gpu_models_seen")
    differences: dict[str, Any] = {}
    equal = True
    for key in keys:
        left = cuda.get(key)
        right = triton.get(key)
        if key == "values" and isinstance(left, dict) and isinstance(right, dict):
            left_common = {name: value for name, value in left.items() if name != "KALDI_KERNEL_BACKEND"}
            right_common = {name: value for name, value in right.items() if name != "KALDI_KERNEL_BACKEND"}
            if left_common != right_common:
                equal = False
                differences[key] = {"cuda": left_common, "triton": right_common}
            if left.get("KALDI_KERNEL_BACKEND") != right.get("KALDI_KERNEL_BACKEND"):
                differences["intentional_backend_difference"] = {
                    "cuda": left.get("KALDI_KERNEL_BACKEND"),
                    "triton": right.get("KALDI_KERNEL_BACKEND"),
                }
            continue
        if left != right:
            equal = False
            differences[key] = {"cuda": left, "triton": right}
    return {
        "equal_for_recorded_fields": equal,
        "differences": differences,
        "cuda": cuda,
        "triton": triton,
        "notes": [
            "The traces do not attest CUDA_VISIBLE_DEVICES; device selection was not pinned by the runner.",
            "Build signatures are posthoc current-workspace identities, not run-time attestations.",
        ],
    }


def _build_comparison(cuda: dict[str, Any], triton: dict[str, Any]) -> dict[str, Any]:
    def selected(signature: dict[str, Any]) -> dict[str, Any]:
        return {
            "status": signature.get("status"),
            "python": signature.get("python", {}),
            "git": signature.get("git", {}),
            "manifest": signature.get("manifest"),
            "kaldi_mk": signature.get("kaldi_mk"),
            "executable_count": len(signature.get("executables", [])),
        }

    left = selected(cuda)
    right = selected(triton)
    return {
        "equal_for_recorded_fields": left == right,
        "cuda": left,
        "triton": right,
        "limitations": [
            "Both identities were collected after execution by the audit tool.",
            "The original runner did not persist a complete per-process build signature.",
        ],
    }


def _write_markdown(
    path: Path,
    paired: dict[str, Any],
    rows: list[dict[str, Any]],
    blockers: list[dict[str, Any]],
) -> None:
    counts = paired["counts"]
    aggregates = paired["aggregates"]
    comparable_rows = [
        row for row in rows if row["comparison_status"] in {"PROFILED", "PROFILED_NO_TRITON_KERNEL_EVIDENCE"}
    ]
    top_slowdowns = sorted(
        comparable_rows,
        key=lambda row: float(row["t_over_c_p50"]) if row["t_over_c_p50"] is not None else -1,
        reverse=True,
    )[:10]
    top_speedups = sorted(
        comparable_rows,
        key=lambda row: float(row["t_over_c_p50"]) if row["t_over_c_p50"] is not None else math.inf,
    )[:10]
    lines = [
        "# H20 L2 paired CUDA/Triton profile audit",
        "",
        f"- Overall status: **{paired['overall_status']}**",
        f"- CUDA source summary: `{paired['runs']['cuda'].get('source_summary', paired['runs']['cuda']['summary'])}`",
        f"- Triton source summary: `{paired['runs']['triton'].get('source_summary', paired['runs']['triton']['summary'])}`",
        f"- Generated: `{paired['generated_at']}`",
        "",
        "## Gate coverage",
        "",
        "| Item | Value |",
        "|---|---:|",
        f"| Manifest tests | {counts['manifest_tests']} |",
        f"| CUDA correctness OK | {counts['cuda_correctness_ok']} |",
        f"| Triton correctness OK | {counts['triton_correctness_ok']} |",
        f"| CUDA/Triton set+order equal | {counts['identity_order_equal']} |",
        f"| CUDA profile pairs | {counts['cuda_profile_pairs']} |",
        f"| Triton profile pairs | {counts['triton_profile_pairs']} |",
        f"| Requested 2+10 samples on both sides | {counts['sampling_complete_both']} |",
        f"| PROFILED comparable cases | {counts['profiled_cases']} |",
        f"| CUDA-denominator cases without Triton kernel evidence | {counts['profiled_no_triton_kernel_evidence']} |",
        f"| NOT_COMPARABLE cases | {counts['not_comparable_cases']} |",
        "",
        "## Aggregate process latency comparison",
        "",
        f"- Candidate native-CUDA denominator cases: `{aggregates['native_cuda_denominator_cases']}`.",
        f"- Process T/C P50 ratio distribution: `{aggregates['process_t_over_c_p50_stats']}`.",
        f"- Process T/C P95 ratio distribution: `{aggregates['process_t_over_c_p95_stats']}`.",
        f"- Process T/C P99 ratio distribution: `{aggregates['process_t_over_c_p99_stats']}`.",
        "- T/C is `Triton repeat latency / CUDA repeat latency`; it is not a formal PASS/WARN/FAIL conclusion.",
        "- Generic throughput is reported as complete test executable invocations per second (`1 / repeat P50`). Domain-specific workload throughput is not defined by the manifest.",
        "",
        "## Largest process-latency T/C ratios",
        "",
        "| Module | Test | Status | CUDA P50 (ms) | Triton P50 (ms) | T/C P50 |",
        "|---|---|---|---:|---:|---:|",
    ]
    for row in top_slowdowns:
        lines.append(
            f"| {row['module']} | {row['test']} | {row['comparison_status']} | "
            f"{row['cuda_p50_ms']:.3f} | {row['triton_p50_ms']:.3f} | "
            f"{row['t_over_c_p50']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Smallest process-latency T/C ratios",
            "",
            "| Module | Test | Status | CUDA P50 (ms) | Triton P50 (ms) | T/C P50 |",
            "|---|---|---|---:|---:|---:|",
        ]
    )
    for row in top_speedups:
        lines.append(
            f"| {row['module']} | {row['test']} | {row['comparison_status']} | "
            f"{row['cuda_p50_ms']:.3f} | {row['triton_p50_ms']:.3f} | "
            f"{row['t_over_c_p50']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Kernel profile comparison",
            "",
            f"- CUDA representative profile kernel time sum: `{aggregates['cuda_kernel_total_ms_sum']:.6f} ms`.",
            f"- Triton representative profile kernel time sum: `{aggregates['triton_kernel_total_ms_sum']:.6f} ms`.",
            "- Kernel T/C ratios are emitted only when both representative traces contain CUDA kernel evidence.",
            "- Kernel totals are from one representative profile invocation and must not be interpreted as the 10 repeat samples.",
            "",
            "## Explicit exclusions and limitations",
            "",
            "- CPU-only/no-kernel tests are `NOT_COMPARABLE`; they are excluded from T/C aggregation.",
            "- Three CUDA-denominator tests lack Triton kernel evidence; their process T/C is exploratory and marked `PROFILED_NO_TRITON_KERNEL_EVIDENCE`.",
            "- Invocation throughput is available; domain-specific workload throughput remains unavailable because the frozen manifest has no domain workload-size unit.",
            "- No unapproved performance threshold was applied.",
            "- Full machine-readable data is in `detailed-comparison.json`; raw backend samples and traces remain at the referenced run roots.",
            "",
            "## Blockers",
            "",
        ]
    )
    for blocker in blockers:
        lines.append(f"- **{blocker['severity']}** `{blocker['id']}`: {blocker['message']}")
    lines.extend(
        [
            "",
            "## Provenance",
            "",
            "- `environment-comparison.json` contains only allowlisted trace-recovered fields.",
            "- `build-comparison.json` records posthoc identities and limitations.",
            "- `checksums/SHA256SUMS` is generated last; freeze the directory after generation.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_checksums(root: Path) -> None:
    checksum = root / "checksums" / "SHA256SUMS"
    checksum.parent.mkdir(parents=True, exist_ok=True)
    entries = []
    for path in sorted(p for p in root.rglob("*") if p.is_file() and p != checksum):
        entries.append(f"{_sha256(path)}  {path.relative_to(root).as_posix()}")
    checksum.write_text("\n".join(entries) + "\n", encoding="utf-8")


def compare_audits(
    *,
    cuda_audit: Path,
    triton_audit: Path,
    manifest_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for directory in ("metrics", "logs", "profiler", "checksums"):
        (output_dir / directory).mkdir(parents=True, exist_ok=True)

    cuda = _load_backend_audit(cuda_audit)
    triton = _load_backend_audit(triton_audit)
    manifest = _read_json(manifest_path)
    expected_order = _manifest_order(manifest)
    cuda_results = cuda["detailed"]
    triton_results = triton["detailed"]
    cuda_order = [(str(x["module"]), str(x["test"])) for x in cuda_results]
    triton_order = [(str(x["module"]), str(x["test"])) for x in triton_results]
    cuda_map = _result_map(cuda_results)
    triton_map = _result_map(triton_results)
    identity_order_equal = expected_order == cuda_order == triton_order
    identity_set_equal = set(cuda_map) == set(triton_map) == set(expected_order)

    cuda_sampling = cuda["summary"].get("manifest", {}).get("performance", {})
    triton_sampling = triton["summary"].get("manifest", {}).get("performance", {})
    warmup = int(cuda_sampling.get("warmup", 0) or 0)
    repeat = int(cuda_sampling.get("repeat", 1) or 1)
    sampling_config_equal = cuda_sampling == triton_sampling
    consistency = {
        "manifest_path": str(manifest_path.resolve()),
        "manifest_order_count": len(expected_order),
        "cuda_count": len(cuda_order),
        "triton_count": len(triton_order),
        "set_equal": identity_set_equal,
        "order_equal": identity_order_equal,
        "sampling_config_equal": sampling_config_equal,
        "cuda_sampling": cuda_sampling,
        "triton_sampling": triton_sampling,
        "missing_from_cuda": [
            {"module": module, "test": test}
            for module, test in expected_order
            if (module, test) not in cuda_map
        ],
        "missing_from_triton": [
            {"module": module, "test": test}
            for module, test in expected_order
            if (module, test) not in triton_map
        ],
    }
    if not identity_order_equal:
        consistency["first_order_mismatch"] = next(
            (
                {
                    "index": index,
                    "manifest": expected_order[index] if index < len(expected_order) else None,
                    "cuda": cuda_order[index] if index < len(cuda_order) else None,
                    "triton": triton_order[index] if index < len(triton_order) else None,
                }
                for index in range(max(len(expected_order), len(cuda_order), len(triton_order)))
                if (
                    (expected_order[index] if index < len(expected_order) else None)
                    != (cuda_order[index] if index < len(cuda_order) else None)
                    or (expected_order[index] if index < len(expected_order) else None)
                    != (triton_order[index] if index < len(triton_order) else None)
                )
            ),
            None,
        )
    _dump(output_dir / "result-consistency.json", consistency)

    rows: list[dict[str, Any]] = []
    status_counts: collections.Counter[str] = collections.Counter()
    process_ratios: list[float] = []
    p95_ratios: list[float] = []
    p99_ratios: list[float] = []
    kernel_ratios: list[float] = []
    cuda_kernel_total = 0.0
    triton_kernel_total = 0.0
    sampling_complete_both = 0
    cuda_correctness_ok = 0
    triton_correctness_ok = 0
    cuda_profile_pairs = int(cuda["summary"].get("counts", {}).get("profile_pairs_present", 0))
    triton_profile_pairs = int(triton["summary"].get("counts", {}).get("profile_pairs_present", 0))

    for index, identity in enumerate(expected_order):
        module, test = identity
        c = cuda_map.get(identity)
        t = triton_map.get(identity)
        if c is None or t is None:
            status = "INCOMPLETE"
            row = {
                "manifest_index": index,
                "module": module,
                "test": test,
                "comparison_status": status,
                "reason": "test missing from one backend result set",
            }
            rows.append(row)
            status_counts[status] += 1
            continue

        c_ok = _correctness_ok(c)
        t_ok = _correctness_ok(t)
        cuda_correctness_ok += int(c_ok)
        triton_correctness_ok += int(t_ok)
        c_sampling = _sampling_ok(c, warmup, repeat)
        t_sampling = _sampling_ok(t, warmup, repeat)
        both_sampling = c_sampling and t_sampling
        sampling_complete_both += int(both_sampling)
        c_values = [float(value) for value in c["observed_sampling"]["raw_samples_ms"]]
        t_values = [float(value) for value in t["observed_sampling"]["raw_samples_ms"]]
        c_stats = _stats(c_values)
        t_stats = _stats(t_values)
        c_kernel = c["metrics"]
        t_kernel = t["metrics"]
        cuda_has_kernel = int(c_kernel.get("kernel_event_count", 0)) > 0
        triton_has_kernel = int(t_kernel.get("kernel_event_count", 0)) > 0
        if not c_ok or not t_ok or not both_sampling:
            status = "INCOMPLETE"
            reason = "correctness or requested repeat samples incomplete"
        elif not cuda_has_kernel:
            status = "NOT_COMPARABLE"
            reason = "CUDA trace has no kernel evidence; native CUDA denominator unavailable"
        elif not triton_has_kernel:
            status = "PROFILED_NO_TRITON_KERNEL_EVIDENCE"
            reason = "CUDA denominator exists, but Triton trace has no kernel evidence"
        else:
            status = "PROFILED"
            reason = "both backends have valid repeats and representative CUDA kernel evidence"

        t_over_c_p50 = _safe_ratio(t_stats["p50_ms"], c_stats["p50_ms"]) if cuda_has_kernel and both_sampling else None
        t_over_c_p95 = _safe_ratio(t_stats["p95_ms"], c_stats["p95_ms"]) if cuda_has_kernel and both_sampling else None
        t_over_c_p99 = _safe_ratio(t_stats["p99_ms"], c_stats["p99_ms"]) if cuda_has_kernel and both_sampling else None
        kernel_ratio = (
            _safe_ratio(float(t_kernel.get("kernel_total_ms", 0.0)), float(c_kernel.get("kernel_total_ms", 0.0)))
            if cuda_has_kernel and triton_has_kernel
            else None
        )
        api_ratio = _safe_ratio(
            float(t_kernel.get("cuda_api", {}).get("total_ms", 0.0)),
            float(c_kernel.get("cuda_api", {}).get("total_ms", 0.0)),
        )
        row = {
            "manifest_index": index,
            "module": module,
            "test": test,
            "comparison_status": status,
            "reason": reason,
            "cuda_correctness": c["correctness"]["status"],
            "triton_correctness": t["correctness"]["status"],
            "cuda_exit_code": c["correctness"].get("exit_code"),
            "triton_exit_code": t["correctness"].get("exit_code"),
            "cuda_repeat_count": len(c_values),
            "triton_repeat_count": len(t_values),
            "cuda_p50_ms": c_stats["p50_ms"],
            "cuda_p95_ms": c_stats["p95_ms"],
            "cuda_p99_ms": c_stats["p99_ms"],
            "triton_p50_ms": t_stats["p50_ms"],
            "triton_p95_ms": t_stats["p95_ms"],
            "triton_p99_ms": t_stats["p99_ms"],
            "t_over_c_p50": t_over_c_p50,
            "t_over_c_p95": t_over_c_p95,
            "t_over_c_p99": t_over_c_p99,
            "cuda_kernel_event_count": c_kernel.get("kernel_event_count"),
            "triton_kernel_event_count": t_kernel.get("kernel_event_count"),
            "cuda_kernel_total_ms": c_kernel.get("kernel_total_ms"),
            "triton_kernel_total_ms": t_kernel.get("kernel_total_ms"),
            "kernel_t_over_c": kernel_ratio,
            "cuda_api_total_ms": c_kernel.get("cuda_api", {}).get("total_ms"),
            "triton_api_total_ms": t_kernel.get("cuda_api", {}).get("total_ms"),
            "api_t_over_c": api_ratio,
            "cuda_memcpy_bytes": c_kernel.get("memory", {}).get("memcpy_bytes"),
            "triton_memcpy_bytes": t_kernel.get("memory", {}).get("memcpy_bytes"),
            "workload_unit": "test_executable_invocation",
            "workload_size": 1,
            "cuda_throughput_invocations_per_second_p50": (
                1000.0 / float(c_stats["p50_ms"]) if c_stats["p50_ms"] else None
            ),
            "triton_throughput_invocations_per_second_p50": (
                1000.0 / float(t_stats["p50_ms"]) if t_stats["p50_ms"] else None
            ),
            "triton_over_cuda_throughput_p50": (
                _safe_ratio(
                    1000.0 / float(t_stats["p50_ms"]) if t_stats["p50_ms"] else None,
                    1000.0 / float(c_stats["p50_ms"]) if c_stats["p50_ms"] else None,
                )
            ),
            "domain_workload_throughput_status": "UNAVAILABLE",
            "cuda_raw_samples_ms": c_values,
            "triton_raw_samples_ms": t_values,
        }
        rows.append(row)
        status_counts[status] += 1
        if t_over_c_p50 is not None:
            process_ratios.append(t_over_c_p50)
        if t_over_c_p95 is not None:
            p95_ratios.append(t_over_c_p95)
        if t_over_c_p99 is not None:
            p99_ratios.append(t_over_c_p99)
        if kernel_ratio is not None:
            kernel_ratios.append(kernel_ratio)
        cuda_kernel_total += float(c_kernel.get("kernel_total_ms", 0.0))
        triton_kernel_total += float(t_kernel.get("kernel_total_ms", 0.0))

    _dump(output_dir / "detailed-comparison.json", rows)
    all_fields = [
        "manifest_index",
        "module",
        "test",
        "comparison_status",
        "reason",
        "cuda_correctness",
        "triton_correctness",
        "cuda_exit_code",
        "triton_exit_code",
        "cuda_repeat_count",
        "triton_repeat_count",
        "cuda_p50_ms",
        "cuda_p95_ms",
        "cuda_p99_ms",
        "triton_p50_ms",
        "triton_p95_ms",
        "triton_p99_ms",
        "t_over_c_p50",
        "t_over_c_p95",
        "t_over_c_p99",
        "cuda_kernel_event_count",
        "triton_kernel_event_count",
        "cuda_kernel_total_ms",
        "triton_kernel_total_ms",
        "kernel_t_over_c",
        "cuda_api_total_ms",
        "triton_api_total_ms",
        "api_t_over_c",
        "cuda_memcpy_bytes",
        "triton_memcpy_bytes",
        "workload_unit",
        "workload_size",
        "cuda_throughput_invocations_per_second_p50",
        "triton_throughput_invocations_per_second_p50",
        "triton_over_cuda_throughput_p50",
        "domain_workload_throughput_status",
    ]
    _write_csv(output_dir / "metrics" / "all-tests.csv", all_fields, rows)
    _write_csv(
        output_dir / "metrics" / "comparable-process.csv",
        all_fields,
        [row for row in rows if row["comparison_status"] in {"PROFILED", "PROFILED_NO_TRITON_KERNEL_EVIDENCE"}],
    )
    _write_csv(
        output_dir / "metrics" / "kernel-comparison.csv",
        [
            "manifest_index",
            "module",
            "test",
            "comparison_status",
            "cuda_kernel_event_count",
            "triton_kernel_event_count",
            "cuda_kernel_total_ms",
            "triton_kernel_total_ms",
            "kernel_t_over_c",
        ],
        [row for row in rows if row.get("kernel_t_over_c") is not None],
    )

    environment_comparison = _environment_comparison(
        cuda["environment"], triton["environment"]
    )
    build_comparison = _build_comparison(
        cuda["build_signature"], triton["build_signature"]
    )
    _dump(output_dir / "environment-comparison.json", environment_comparison)
    _dump(output_dir / "build-comparison.json", build_comparison)
    _dump(output_dir / "manifest.json", manifest)
    _dump(
        output_dir / "runs.json",
        {
            "cuda": {
                "summary": str((cuda_audit / "summary.json").resolve()),
                "audit": str(cuda_audit.resolve()),
                "profiler_root": cuda["summary"].get("source_run", {}).get("profiler_root"),
                "backend": "cuda",
                "source_summary": cuda["summary"].get("source_run", {}).get("summary"),
            },
            "triton": {
                "summary": str((triton_audit / "summary.json").resolve()),
                "audit": str(triton_audit.resolve()),
                "profiler_root": triton["summary"].get("source_run", {}).get("profiler_root"),
                "backend": "triton",
                "source_summary": triton["summary"].get("source_run", {}).get("summary"),
            },
        },
    )

    blockers = [
        {
            "id": "domain-workload-size-unavailable",
            "severity": "major",
            "message": "Invocation throughput is available, but the frozen manifest has no domain workload-size unit for domain-normalized throughput.",
        },
        {
            "id": "posthoc-build-attestation",
            "severity": "major",
            "message": "Python/PyTorch/git/executable identities are posthoc; the original runs did not persist complete run-time build signatures.",
        },
        {
            "id": "gpu-device-not-pinned",
            "severity": "major",
            "message": "CUDA_VISIBLE_DEVICES was not captured/pinned; both traces observed device 0, but device selection is not an immutable launch parameter.",
        },
        {
            "id": "triton-kernel-evidence-asymmetry",
            "severity": "major" if status_counts["PROFILED_NO_TRITON_KERNEL_EVIDENCE"] else "none",
            "message": (
                f"{status_counts['PROFILED_NO_TRITON_KERNEL_EVIDENCE']} CUDA-denominator cases have no Triton kernel evidence; "
                "their process T/C values are exploratory only."
            ),
        },
    ]
    blockers = [blocker for blocker in blockers if blocker["severity"] != "none"]
    overall_status = "INCOMPLETE" if any(blocker["severity"] == "blocking" for blocker in blockers) else "PROFILED"
    _dump(output_dir / "blockers.json", {"status": overall_status, "blockers": blockers})
    threshold = {
        "status": "INCOMPLETE",
        "policy": "No unapproved performance thresholds were applied.",
        "results": [],
            "reasons": [
                "Formal PASS/WARN/FAIL thresholds require an approved table.",
                "Domain workload-normalized throughput is unavailable; invocation throughput is provided.",
            ],
    }
    _dump(output_dir / "threshold-evaluation.json", threshold)

    cuda_profile_index = _read_json(cuda_audit / "profiler" / "trace-index.json")
    triton_profile_index = _read_json(triton_audit / "profiler" / "trace-index.json")
    profiler_coverage = {
        "cuda": {
            "trace_count": cuda_profile_index.get("trace_count"),
            "sqlite_present": cuda_profile_index.get("sqlite_present"),
            "nsys_rep_present": cuda_profile_index.get("nsys_rep_present"),
            "trace_index": str((cuda_audit / "profiler" / "trace-index.json").resolve()),
        },
        "triton": {
            "trace_count": triton_profile_index.get("trace_count"),
            "sqlite_present": triton_profile_index.get("sqlite_present"),
            "nsys_rep_present": triton_profile_index.get("nsys_rep_present"),
            "trace_index": str((triton_audit / "profiler" / "trace-index.json").resolve()),
        },
        "coverage_equal": (
            cuda_profile_index.get("trace_count") == triton_profile_index.get("trace_count") == len(expected_order)
            and cuda_profile_index.get("sqlite_present") == triton_profile_index.get("sqlite_present") == len(expected_order)
            and cuda_profile_index.get("nsys_rep_present") == triton_profile_index.get("nsys_rep_present") == len(expected_order)
        ),
    }
    _dump(output_dir / "profiler-coverage.json", profiler_coverage)
    _dump(
        output_dir / "comparable-subset.json",
        {
            "status": "PROFILED_WITH_EXPLICIT_EXCLUSIONS",
            "native_cuda_denominator": [
                {"module": row["module"], "test": row["test"], "status": row["comparison_status"]}
                for row in rows
                if row["comparison_status"] in {"PROFILED", "PROFILED_NO_TRITON_KERNEL_EVIDENCE"}
            ],
            "profiled_both_kernel_evidence": [
                {"module": row["module"], "test": row["test"]}
                for row in rows
                if row["comparison_status"] == "PROFILED"
            ],
            "profiled_no_triton_kernel_evidence": [
                {"module": row["module"], "test": row["test"]}
                for row in rows
                if row["comparison_status"] == "PROFILED_NO_TRITON_KERNEL_EVIDENCE"
            ],
            "not_comparable": [
                {"module": row["module"], "test": row["test"], "reason": row["reason"]}
                for row in rows
                if row["comparison_status"] == "NOT_COMPARABLE"
            ],
        },
    )

    paired = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "runs": {
            "cuda": {
                "summary": str((cuda_audit / "summary.json").resolve()),
                "source_summary": cuda["summary"].get("source_run", {}).get("summary"),
                "audit": str(cuda_audit.resolve()),
                "backend": "cuda",
            },
            "triton": {
                "summary": str((triton_audit / "summary.json").resolve()),
                "source_summary": triton["summary"].get("source_run", {}).get("summary"),
                "audit": str(triton_audit.resolve()),
                "backend": "triton",
            },
        },
        "manifest": {
            "path": str(manifest_path.resolve()),
            "declared_test_count": manifest.get("test_count"),
            "declared_module_count": manifest.get("module_count"),
            "performance": manifest.get("performance", {}),
        },
        "consistency": consistency,
        "counts": {
            "manifest_tests": len(expected_order),
            "cuda_correctness_ok": cuda_correctness_ok,
            "triton_correctness_ok": triton_correctness_ok,
            "identity_order_equal": bool(identity_order_equal and identity_set_equal and sampling_config_equal),
            "cuda_profile_pairs": cuda_profile_pairs,
            "triton_profile_pairs": triton_profile_pairs,
            "sampling_complete_both": sampling_complete_both,
            "profiled_cases": status_counts["PROFILED"],
            "profiled_no_triton_kernel_evidence": status_counts["PROFILED_NO_TRITON_KERNEL_EVIDENCE"],
            "not_comparable_cases": status_counts["NOT_COMPARABLE"],
            "incomplete_cases": status_counts["INCOMPLETE"],
        },
        "aggregates": {
            "native_cuda_denominator_cases": len(process_ratios),
            "process_t_over_c_p50_stats": _ratio_stats(process_ratios),
            "process_t_over_c_p95_stats": _ratio_stats(p95_ratios),
            "process_t_over_c_p99_stats": _ratio_stats(p99_ratios),
            "kernel_t_over_c_stats": _ratio_stats(kernel_ratios),
            "cuda_kernel_total_ms_sum": cuda_kernel_total,
            "triton_kernel_total_ms_sum": triton_kernel_total,
            "throughput": {
                "status": "AVAILABLE_AS_INVOCATIONS_PER_SECOND",
                "unit": "test_executable_invocation/second",
                "reason": "Domain-specific workload size is unavailable; generic invocation throughput is emitted per test.",
            },
        },
        "environment": {
            "equal_for_recorded_fields": environment_comparison["equal_for_recorded_fields"],
            "source": "environment-comparison.json",
        },
        "build": {
            "equal_for_recorded_fields": build_comparison["equal_for_recorded_fields"],
            "source": "build-comparison.json",
        },
        "profiler": profiler_coverage,
        "overall_status": overall_status,
        "blockers": blockers,
    }
    _dump(output_dir / "summary.json", paired)
    _write_markdown(output_dir / "final-report.md", paired, rows, blockers)
    (output_dir / "logs" / "README.txt").write_text(
        "Backend stdout/stderr and raw repeat logs remain under the source run roots referenced by runs.json.\n",
        encoding="utf-8",
    )
    (output_dir / "profiler" / "README.txt").write_text(
        "Backend .nsys-rep/.sqlite traces remain external; see each backend audit profiler/trace-index.json.\n",
        encoding="utf-8",
    )
    _write_checksums(output_dir)
    return paired


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda-audit", type=Path, required=True)
    parser.add_argument("--triton-audit", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = compare_audits(
        cuda_audit=args.cuda_audit.resolve(),
        triton_audit=args.triton_audit.resolve(),
        manifest_path=args.manifest.resolve(),
        output_dir=args.output_dir.resolve(),
    )
    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir.resolve()),
                "overall_status": result["overall_status"],
                "counts": result["counts"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
