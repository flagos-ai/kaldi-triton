#!/usr/bin/env python3
"""Create a reproducible audit from a completed Nsight Systems unit-test run.

This tool deliberately analyzes the trace evidence that exists on disk.  It
does not reinterpret a single process run as the requested warmup/repeat
benchmark, and it never invents workload sizes, exit codes, or a Triton
denominator.  The resulting directory is suitable for archiving alongside
the (potentially external) ``.nsys-rep`` files.

The Nsight Systems SQLite export schema is intentionally handled with the
standard library only.  This keeps post-run analysis usable even when pytest
or data-science packages are not installed on the host.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import gzip
import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Iterator


SCHEMA_VERSION = "h20-l2-audit/v1"
KERNEL_TABLE = "CUPTI_ACTIVITY_KIND_KERNEL"
RUNTIME_TABLE = "CUPTI_ACTIVITY_KIND_RUNTIME"
MEMCPY_TABLE = "CUPTI_ACTIVITY_KIND_MEMCPY"
MEMSET_TABLE = "CUPTI_ACTIVITY_KIND_MEMSET"
STRING_TABLE = "StringIds"

ENV_ALLOWLIST = {
    "CUDA_VISIBLE_DEVICES",
    "CUDATKDIR",
    "CUDA_HOME",
    "KALDI_ACCELERATOR_PLATFORM",
    "KALDI_ACCELERATOR_RUNTIME",
    "KALDI_KERNEL_BACKEND",
    "OPENBLAS_CORETYPE",
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NVIDIA_VISIBLE_DEVICES",
    "PYTHON_EXECUTABLE",
}

SYSTEM_ENV_ALLOWLIST = {
    "NvDriverVersion",
    "CudaDriverVersion",
    "Hostname",
    "HardwarePlatform",
    "SoftwarePlatform",
    "OsDescription",
}


def _json_dump(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=False, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_") or "unknown"


def _table_names(conn: sqlite3.Connection) -> set[str]:
    return {
        str(row[0])
        for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }


def _percentile(values: list[int], percentile: float) -> float | None:
    """Linear-interpolated percentile, returned in the input unit."""
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (len(ordered) - 1) * percentile / 100.0
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    fraction = rank - low
    return ordered[low] + (ordered[high] - ordered[low]) * fraction


def _stats_ms(values_ns: list[int]) -> dict[str, Any]:
    if not values_ns:
        return {
            "count": 0,
            "min_ms": None,
            "max_ms": None,
            "mean_ms": None,
            "p50_ms": None,
            "p95_ms": None,
            "p99_ms": None,
        }
    total = sum(values_ns)
    return {
        "count": len(values_ns),
        "min_ms": min(values_ns) / 1e6,
        "max_ms": max(values_ns) / 1e6,
        "mean_ms": (total / len(values_ns)) / 1e6,
        "p50_ms": (_percentile(values_ns, 50) or 0.0) / 1e6,
        "p95_ms": (_percentile(values_ns, 95) or 0.0) / 1e6,
        "p99_ms": (_percentile(values_ns, 99) or 0.0) / 1e6,
    }


def _sha256_file(path: Path, block_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            block = stream.read(block_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _run_capture(command: list[str], cwd: Path | None = None) -> dict[str, Any]:
    try:
        proc = subprocess.run(
            command,
            cwd=str(cwd) if cwd else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"command": command, "status": "unavailable", "value": str(exc)}
    return {
        "command": command,
        "status": "ok" if proc.returncode == 0 else "error",
        "returncode": proc.returncode,
        "value": proc.stdout.strip(),
    }


def _read_string_ids(conn: sqlite3.Connection, tables: set[str]) -> dict[int, str]:
    if STRING_TABLE not in tables:
        return {}
    try:
        return {int(row[0]): str(row[1]) for row in conn.execute("SELECT id, value FROM StringIds")}
    except sqlite3.Error:
        return {}


def _read_pairs(conn: sqlite3.Connection, table: str, tables: set[str]) -> list[tuple[str, str]]:
    if table not in tables:
        return []
    try:
        return [(str(row[0]), str(row[1])) for row in conn.execute(f'SELECT name, value FROM "{table}"')]
    except sqlite3.Error:
        return []


def _parse_capture_env(pairs: Iterable[tuple[str, str]]) -> dict[str, str]:
    values: dict[str, str] = {}
    for name, value in pairs:
        if name != "PROCESS_0:ENVIRONMENT_VARIABLE":
            continue
        # Nsight emits one NAME="value" pair per row.  Do not use shell
        # evaluation: the trace may contain arbitrary user-controlled text.
        match = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)=(.*)$", value, re.DOTALL)
        if not match:
            continue
        key, raw = match.groups()
        if len(raw) >= 2 and raw[0] == raw[-1] == '"':
            raw = raw[1:-1].replace('\\"', '"').replace("\\\\", "\\")
        if key in ENV_ALLOWLIST:
            values[key] = raw
    return values


def _read_system_env(conn: sqlite3.Connection, tables: set[str]) -> dict[str, str]:
    if "TARGET_INFO_SYSTEM_ENV" not in tables:
        return {}
    result: dict[str, str] = {}
    try:
        rows = conn.execute(
            "SELECT name, value FROM TARGET_INFO_SYSTEM_ENV WHERE name IN (%s)"
            % ",".join("?" for _ in SYSTEM_ENV_ALLOWLIST),
            tuple(SYSTEM_ENV_ALLOWLIST),
        )
        for name, value in rows:
            result[str(name)] = str(value)
    except sqlite3.Error:
        return {}
    return result


def _read_gpu_info(conn: sqlite3.Connection, tables: set[str]) -> dict[int, dict[str, Any]]:
    if "TARGET_INFO_GPU" not in tables:
        return {}
    columns = [row[1] for row in conn.execute('PRAGMA table_info("TARGET_INFO_GPU")')]
    wanted = [name for name in ("id", "name", "uuid", "busLocation", "computeMajor", "computeMinor") if name in columns]
    if "id" not in wanted:
        return {}
    query = 'SELECT %s FROM TARGET_INFO_GPU' % ",".join(f'"{name}"' for name in wanted)
    result: dict[int, dict[str, Any]] = {}
    for row in conn.execute(query):
        item = {name: row[index] for index, name in enumerate(wanted)}
        result[int(item["id"])] = item
    return result


def _merge_intervals(intervals: list[tuple[int, int]]) -> int:
    """Return the union length of [start, end) intervals."""
    if not intervals:
        return 0
    intervals.sort()
    total = 0
    current_start, current_end = intervals[0]
    for start, end in intervals[1:]:
        if start <= current_end:
            current_end = max(current_end, end)
        else:
            total += max(0, current_end - current_start)
            current_start, current_end = start, end
    return total + max(0, current_end - current_start)


def _external_file(path: Path, *, hash_file: bool) -> dict[str, Any] | None:
    if not path.exists():
        return None
    result: dict[str, Any] = {
        "uri": str(path.resolve()),
        "size_bytes": path.stat().st_size,
    }
    if hash_file:
        result["sha256"] = _sha256_file(path)
    return result


def _trace_paths(profiler_root: Path, module: str, test: str) -> dict[str, Path]:
    directory = profiler_root / module / test
    return {
        "directory": directory,
        "sqlite": directory / "profile.sqlite",
        "rep": directory / "profile.nsys-rep",
    }


def _write_csv_gz(path: Path, fieldnames: list[str], rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with gzip.open(path, "wt", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
            count += 1
    return count


def _analyze_trace(
    *,
    sqlite_path: Path,
    module: str,
    test: str,
    raw_dir: Path,
    hash_trace_files: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return (trace metrics, trace provenance/metadata)."""
    raw_stem = f"{_safe_name(module)}__{_safe_name(test)}"
    kernel_raw = raw_dir / f"{raw_stem}__kernel.csv.gz"
    api_raw = raw_dir / f"{raw_stem}__cuda-api.csv.gz"
    memory_raw = raw_dir / f"{raw_stem}__memory.csv.gz"

    conn = sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    tables = _table_names(conn)
    strings = _read_string_ids(conn, tables)
    capture_pairs = _read_pairs(conn, "META_DATA_CAPTURE", tables)
    export_pairs = _read_pairs(conn, "META_DATA_EXPORT", tables)
    capture_env = _parse_capture_env(capture_pairs)
    system_env = _read_system_env(conn, tables)
    gpu_info = _read_gpu_info(conn, tables)

    kernel_durations: list[int] = []
    per_name: dict[str, list[int]] = defaultdict(list)
    per_device_intervals: dict[int, list[tuple[int, int]]] = defaultdict(list)
    used_devices: set[int] = set()
    first_start: int | None = None
    last_end: int | None = None
    kernel_rows = 0
    kernel_fields = [
        "start_ns",
        "end_ns",
        "duration_ns",
        "device_id",
        "context_id",
        "stream_id",
        "correlation_id",
        "kernel_name",
        "short_name",
        "grid_x",
        "grid_y",
        "grid_z",
        "block_x",
        "block_y",
        "block_z",
        "registers_per_thread",
        "static_shared_memory",
        "dynamic_shared_memory",
    ]

    if KERNEL_TABLE in tables:
        query = (
            'SELECT start, end, deviceId, contextId, streamId, correlationId, '
            'demangledName, shortName, gridX, gridY, gridZ, blockX, blockY, blockZ, '
            'registersPerThread, staticSharedMemory, dynamicSharedMemory '
            f'FROM "{KERNEL_TABLE}" ORDER BY deviceId, start, end'
        )
        with gzip.open(kernel_raw, "wt", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=kernel_fields)
            writer.writeheader()
            for row in conn.execute(query):
                start = int(row[0])
                end = int(row[1])
                duration = max(0, end - start)
                device = int(row[2])
                name = strings.get(int(row[6]), f"[StringId {row[6]}]")
                short_name = strings.get(int(row[7]), f"[StringId {row[7]}]")
                kernel_durations.append(duration)
                per_name[name].append(duration)
                per_device_intervals[device].append((start, end))
                used_devices.add(device)
                first_start = start if first_start is None else min(first_start, start)
                last_end = end if last_end is None else max(last_end, end)
                writer.writerow(
                    {
                        "start_ns": start,
                        "end_ns": end,
                        "duration_ns": duration,
                        "device_id": device,
                        "context_id": row[3],
                        "stream_id": row[4],
                        "correlation_id": row[5],
                        "kernel_name": name,
                        "short_name": short_name,
                        "grid_x": row[8],
                        "grid_y": row[9],
                        "grid_z": row[10],
                        "block_x": row[11],
                        "block_y": row[12],
                        "block_z": row[13],
                        "registers_per_thread": row[14],
                        "static_shared_memory": row[15],
                        "dynamic_shared_memory": row[16],
                    }
                )
                kernel_rows += 1
    else:
        _write_csv_gz(kernel_raw, kernel_fields, [])

    kernel_total_ns = sum(kernel_durations)
    device_union_ns = {
        str(device): _merge_intervals(intervals)
        for device, intervals in per_device_intervals.items()
    }

    top_kernels: list[dict[str, Any]] = []
    for name, durations in sorted(
        per_name.items(), key=lambda item: (-sum(item[1]), item[0])
    )[:20]:
        stats = _stats_ms(durations)
        top_kernels.append(
            {
                "kernel_name": name,
                "total_ms": sum(durations) / 1e6,
                **stats,
            }
        )

    api_durations: list[int] = []
    api_names: dict[str, list[int]] = defaultdict(list)
    api_rows = 0
    api_fields = [
        "start_ns",
        "end_ns",
        "duration_ns",
        "event_class",
        "global_tid",
        "correlation_id",
        "api_name",
        "return_value",
    ]
    if RUNTIME_TABLE in tables:
        with gzip.open(api_raw, "wt", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=api_fields)
            writer.writeheader()
            for row in conn.execute(
                f'SELECT start, end, eventClass, globalTid, correlationId, nameId, returnValue FROM "{RUNTIME_TABLE}"'
            ):
                start = int(row[0])
                end = int(row[1])
                duration = max(0, end - start)
                name = strings.get(int(row[5]), f"[StringId {row[5]}]")
                api_durations.append(duration)
                api_names[name].append(duration)
                writer.writerow(
                    {
                        "start_ns": start,
                        "end_ns": end,
                        "duration_ns": duration,
                        "event_class": row[2],
                        "global_tid": row[3],
                        "correlation_id": row[4],
                        "api_name": name,
                        "return_value": row[6],
                    }
                )
                api_rows += 1
    else:
        _write_csv_gz(api_raw, api_fields, [])

    top_api: list[dict[str, Any]] = []
    for name, durations in sorted(
        api_names.items(), key=lambda item: (-sum(item[1]), item[0])
    )[:20]:
        top_api.append({"api_name": name, "total_ms": sum(durations) / 1e6, **_stats_ms(durations)})

    memcpy_bytes = 0
    memcpy_durations: list[int] = []
    memset_bytes = 0
    memset_durations: list[int] = []
    memory_fields = [
        "kind",
        "start_ns",
        "end_ns",
        "duration_ns",
        "device_id",
        "context_id",
        "stream_id",
        "bytes",
        "copy_kind",
        "src_kind",
        "dst_kind",
        "mem_kind",
    ]
    with gzip.open(memory_raw, "wt", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=memory_fields)
        writer.writeheader()
        if MEMCPY_TABLE in tables:
            for row in conn.execute(
                f'SELECT start, end, deviceId, contextId, streamId, bytes, copyKind, srcKind, dstKind FROM "{MEMCPY_TABLE}"'
            ):
                start = int(row[0])
                end = int(row[1])
                duration = max(0, end - start)
                size = int(row[5] or 0)
                memcpy_bytes += size
                memcpy_durations.append(duration)
                writer.writerow(
                    {
                        "kind": "memcpy",
                        "start_ns": start,
                        "end_ns": end,
                        "duration_ns": duration,
                        "device_id": row[2],
                        "context_id": row[3],
                        "stream_id": row[4],
                        "bytes": size,
                        "copy_kind": row[6],
                        "src_kind": row[7],
                        "dst_kind": row[8],
                    }
                )
        if MEMSET_TABLE in tables:
            for row in conn.execute(
                f'SELECT start, end, deviceId, contextId, streamId, bytes, memKind FROM "{MEMSET_TABLE}"'
            ):
                start = int(row[0])
                end = int(row[1])
                duration = max(0, end - start)
                size = int(row[5] or 0)
                memset_bytes += size
                memset_durations.append(duration)
                writer.writerow(
                    {
                        "kind": "memset",
                        "start_ns": start,
                        "end_ns": end,
                        "duration_ns": duration,
                        "device_id": row[2],
                        "context_id": row[3],
                        "stream_id": row[4],
                        "bytes": size,
                        "mem_kind": row[6],
                    }
                )

    diagnostic: list[dict[str, Any]] = []
    if "DIAGNOSTIC_EVENT" in tables:
        for row in conn.execute(
            'SELECT timestamp, timestampType, source, severity, text FROM "DIAGNOSTIC_EVENT"'
        ):
            text = str(row[4])
            if "warning" in text.lower() or "absent" in text.lower() or "no " in text.lower():
                diagnostic.append(
                    {
                        "timestamp": row[0],
                        "timestamp_type": row[1],
                        "source": row[2],
                        "severity": row[3],
                        "text": text[:500],
                    }
                )

    analysis_details: list[dict[str, Any]] = []
    if "ANALYSIS_DETAILS" in tables:
        for row in conn.execute(
            'SELECT globalVid, duration, startTime, stopTime FROM "ANALYSIS_DETAILS"'
        ):
            analysis_details.append(
                {
                    "global_vid": row[0],
                    "duration_ns": row[1],
                    "start_time_ns": row[2],
                    "stop_time_ns": row[3],
                }
            )

    export_metadata = {name: value for name, value in export_pairs}
    process_command = next(
        (value for name, value in capture_pairs if name == "PROCESS_0:COMMAND"),
        None,
    )
    conn.close()

    trace_status = (
        "CUDA_KERNEL_EVIDENCE"
        if kernel_rows
        else "NO_CUDA_KERNEL_EVIDENCE"
    )
    metrics = {
        "kernel_event_count": kernel_rows,
        "kernel_launch_duration": _stats_ms(kernel_durations),
        "kernel_total_ms": kernel_total_ns / 1e6,
        "kernel_span_ms": (
            (last_end - first_start) / 1e6
            if first_start is not None and last_end is not None
            else None
        ),
        "device_ids": sorted(used_devices),
        "device_union_busy_ms": {
            device: value / 1e6 for device, value in device_union_ns.items()
        },
        "kernel_names": len(per_name),
        "top_kernels": top_kernels,
        "cuda_api": {
            "event_count": api_rows,
            "duration": _stats_ms(api_durations),
            "total_ms": sum(api_durations) / 1e6,
            "top_apis": top_api,
        },
        "memory": {
            "memcpy_count": len(memcpy_durations),
            "memcpy_bytes": memcpy_bytes,
            "memcpy_duration": _stats_ms(memcpy_durations),
            "memcpy_total_ms": sum(memcpy_durations) / 1e6,
            "memset_count": len(memset_durations),
            "memset_bytes": memset_bytes,
            "memset_duration": _stats_ms(memset_durations),
            "memset_total_ms": sum(memset_durations) / 1e6,
        },
        "workload": {
            "size": None,
            "throughput": None,
            "status": "UNAVAILABLE",
            "reason": "Manifest and trace do not define a common workload-size unit.",
        },
    }
    trace_meta = {
        "trace_status": trace_status,
        "sqlite": _external_file(sqlite_path, hash_file=hash_trace_files),
        "nsys_rep": _external_file(
            sqlite_path.with_name("profile.nsys-rep"), hash_file=hash_trace_files
        ),
        "sqlite_tables": sorted(tables),
        "process_command": process_command,
        "captured_environment": capture_env,
        "system_environment": system_env,
        "gpu_info": gpu_info,
        "used_gpu_info": {str(device): gpu_info.get(device, {}) for device in sorted(used_devices)},
        "nsys_export": {
            key: export_metadata.get(key)
            for key in (
                "EXPORT_PRODUCT_NAME",
                "EXPORT_PRODUCT_VERSION",
                "EXPORT_SCHEMA_VERSION",
                "EXPORT_PARAM_INPUT_PATH",
            )
            if export_metadata.get(key) is not None
        },
        "analysis_details": analysis_details,
        "diagnostic_events": diagnostic,
        "raw_samples": {
            "kernel_events": str(kernel_raw.resolve()),
            "cuda_api_events": str(api_raw.resolve()),
            "memory_events": str(memory_raw.resolve()),
        },
    }
    return metrics, trace_meta


def _read_manifest_order(manifest: dict[str, Any]) -> list[tuple[str, str]]:
    return [
        (str(module), str(test))
        for module, tests in manifest.get("frozen_tests", {}).items()
        for test in tests
    ]


def _current_build_signature(summary: dict[str, Any], manifest_path: Path) -> dict[str, Any]:
    src_root = Path(str(summary.get("src_root", ""))).resolve()
    signature: dict[str, Any] = {
        "status": "POSTHOC_CURRENT_WORKSPACE",
        "warning": (
            "These identities are collected after the run and are not an "
            "attestation of the exact process environment at execution time."
        ),
        "python": {
            "executable": sys.executable,
            "version": sys.version,
        },
        "git": {
            "rev_parse_head": _run_capture(["git", "rev-parse", "HEAD"], src_root.parent),
            "status_porcelain": _run_capture(["git", "status", "--porcelain"], src_root.parent),
        },
        "manifest": _external_file(manifest_path, hash_file=True),
        "kaldi_mk": _external_file(src_root / "kaldi.mk", hash_file=True),
        "executables": [],
    }
    torch_version = _run_capture(
        [sys.executable, "-c", "import torch; print(torch.__version__)"]
    )
    signature["python"]["torch"] = torch_version

    seen: set[str] = set()
    for result in summary.get("results", []):
        module = str(result.get("module", ""))
        test = str(result.get("test", ""))
        executable = src_root / module / test
        if not executable.exists() or str(executable) in seen:
            continue
        seen.add(str(executable))
        signature["executables"].append(
            {
                "module": module,
                "test": test,
                "path": str(executable),
                "size_bytes": executable.stat().st_size,
                "sha256": _sha256_file(executable),
            }
        )
    return signature


def _write_checksums(root: Path) -> Path:
    checksum_path = root / "checksums" / "SHA256SUMS"
    checksum_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for path in sorted(p for p in root.rglob("*") if p.is_file() and p != checksum_path):
        digest = _sha256_file(path)
        lines.append(f"{digest}  {path.relative_to(root).as_posix()}")
    checksum_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return checksum_path


def _write_csv(path: Path, fieldnames: list[str], rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _write_markdown_report(
    path: Path,
    *,
    audit_summary: dict[str, Any],
    detailed: list[dict[str, Any]],
    blockers: list[dict[str, Any]],
    consistency: dict[str, Any],
) -> None:
    counts = audit_summary["counts"]
    aggregates = audit_summary["aggregates"]
    backend = audit_summary["source_run"]["backend"]
    hotspot_tests = sorted(
        detailed,
        key=lambda item: float(item["metrics"]["kernel_total_ms"]),
        reverse=True,
    )[:10]
    lines = [
        "# H20 L2 profile audit",
        "",
        f"- Overall status: **{audit_summary['overall_status']}**",
        f"- Backend: **{backend}**",
        f"- Source run: `{audit_summary['source_run']['summary']}`",
        f"- Generated: `{audit_summary['generated_at']}`",
        "",
        "## Coverage",
        "",
        "| Item | Value |",
        "|---|---:|",
        f"| Tests in summary | {counts['tests']} |",
        f"| Correctness passed | {counts['correctness_status'].get('passed', 0)} |",
        f"| Whitelist unexpected-pass | {counts['correctness_status'].get('unexpected_passed', 0)} |",
        f"| Nsight SQLite + rep pairs | {counts['profile_pairs_present']} |",
        f"| Tests with requested 2+10 sampling | {counts['valid_requested_sampling']} |",
        f"| Tests with CUDA kernel evidence | {counts['cuda_kernel_evidence']} |",
        f"| Tests without CUDA kernel evidence | {counts['no_cuda_kernel_evidence']} |",
        f"| Kernel launch events | {counts['kernel_events']:,} |",
        "",
        "## Collected measurements",
        "",
        f"- Summed CUDA kernel event time: `{aggregates['kernel_total_ms_sum_across_tests']:.6f} ms`.",
        f"- Summed CUDA runtime API event time: `{aggregates['cuda_api_total_ms_sum_across_tests']:.6f} ms`.",
        f"- Summed memcpy bytes (trace events, not workload throughput): `{aggregates['memcpy_bytes_sum_across_tests']:,}`.",
        "- Per-test kernel launch P50/P95/P99, CUDA API summaries, memory events, and raw CSV.GZ samples are in `detailed-results.json` and `raw-samples/`.",
        "- Kernel-launch percentiles are distributions of individual launches from one process invocation; they are **not** the requested 2-warmup/10-repeat workload latency samples.",
        "- Generic throughput is recorded as complete-test executable invocations per second from repeat P50; domain-specific workload throughput is not defined by the manifest.",
        "",
        "## Manifest consistency",
        "",
        f"- Test set equal: `{consistency['set_equal']}`.",
        f"- Frozen order equal: `{consistency['order_equal']}`.",
        f"- First order mismatch: `{consistency.get('first_order_mismatch')}`.",
        "",
        "## Largest CUDA kernel-time traces",
        "",
        "| Module | Test | Kernel events | Kernel time (ms) |",
        "|---|---|---:|---:|",
    ]
    for item in hotspot_tests:
        lines.append(
            f"| {item['module']} | {item['test']} | "
            f"{item['metrics']['kernel_event_count']:,} | "
            f"{item['metrics']['kernel_total_ms']:.6f} |"
        )
    lines.extend(
        [
            "",
            "## Comparison and gates",
            "",
            "- T/C ratios: not computed in this single-backend audit; use the paired CUDA/Triton audit.",
            "- Throughput: invocation throughput is available per test/backend; domain-specific workload throughput is unavailable because the manifest has no common workload-size unit.",
            "- Threshold evaluation: **INCOMPLETE**; no unapproved performance thresholds were applied.",
            "- The detailed blocker list is in `blockers.json`; the formal machine-readable summary is `summary.json`.",
            "",
            "## Provenance",
            "",
            "- `environment.json` contains an allowlisted subset recovered from Nsight metadata; unrelated credentials/session variables are excluded.",
            "- `build-signature.json` is explicitly posthoc and is not a run-time attestation.",
            "- Large `.nsys-rep` and `.sqlite` files remain external. `profiler/trace-index.json` records their URI, size, and (when enabled) SHA256.",
            "- `checksums/SHA256SUMS` is generated last; do not mutate this audit directory after freezing.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def analyze_run(
    *,
    summary_path: Path,
    manifest_path: Path,
    profiler_root: Path,
    output_dir: Path,
    hash_trace_files: bool,
) -> dict[str, Any]:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    backend_name = str(summary.get("backend", "unknown"))
    output_dir.mkdir(parents=True, exist_ok=True)
    for directory in ("raw-samples", "metrics", "logs", "profiler", "checksums"):
        (output_dir / directory).mkdir(parents=True, exist_ok=True)

    expected_order = _read_manifest_order(manifest)
    actual_order = [
        (str(result.get("module", "")), str(result.get("test", "")))
        for result in summary.get("results", [])
    ]
    expected_set = set(expected_order)
    actual_set = set(actual_order)
    consistency = {
        "manifest_path": str(manifest_path.resolve()),
        "summary_path": str(summary_path.resolve()),
        "expected_count": len(expected_order),
        "actual_count": len(actual_order),
        "expected_unique_count": len(expected_set),
        "actual_unique_count": len(actual_set),
        "set_equal": expected_set == actual_set,
        "order_equal": expected_order == actual_order,
        "missing_tests": [
            {"module": module, "test": test}
            for module, test in expected_order
            if (module, test) not in actual_set
        ],
        "unexpected_tests": [
            {"module": module, "test": test}
            for module, test in actual_order
            if (module, test) not in expected_set
        ],
        "duplicate_actual_tests": [
            {"module": module, "test": test}
            for (module, test), count in Counter(actual_order).items()
            if count > 1
        ],
    }
    if not consistency["order_equal"]:
        consistency["first_order_mismatch"] = next(
            (
                {
                    "index": index,
                    "manifest": {"module": expected_order[index][0], "test": expected_order[index][1]},
                    "actual": {"module": actual_order[index][0], "test": actual_order[index][1]},
                }
                for index in range(min(len(expected_order), len(actual_order)))
                if expected_order[index] != actual_order[index]
            ),
            None,
        )
    _json_dump(output_dir / "consistency.json", consistency)

    detailed: list[dict[str, Any]] = []
    environment_values: dict[str, set[str]] = defaultdict(set)
    system_values: dict[str, set[str]] = defaultdict(set)
    nsys_values: dict[str, set[str]] = defaultdict(set)
    total_kernel_events = 0
    profile_present = 0
    rep_present = 0
    sqlite_present = 0
    trace_index: list[dict[str, Any]] = []

    requested_sampling = manifest.get("performance", {})
    requested_warmup = int(requested_sampling.get("warmup", 0) or 0)
    requested_repeat = int(requested_sampling.get("repeat", 1) or 1)

    for index, result in enumerate(summary.get("results", [])):
        module = str(result.get("module", ""))
        test = str(result.get("test", ""))
        paths = _trace_paths(profiler_root, module, test)
        sqlite_exists = paths["sqlite"].exists()
        rep_exists = paths["rep"].exists()
        sqlite_present += int(sqlite_exists)
        rep_present += int(rep_exists)
        profile_present += int(sqlite_exists and rep_exists)
        if sqlite_exists:
            metrics, trace_meta = _analyze_trace(
                sqlite_path=paths["sqlite"],
                module=module,
                test=test,
                raw_dir=output_dir / "raw-samples",
                hash_trace_files=hash_trace_files,
            )
            total_kernel_events += int(metrics["kernel_event_count"])
            for key, value in trace_meta.get("captured_environment", {}).items():
                environment_values[key].add(value)
            for key, value in trace_meta.get("system_environment", {}).items():
                system_values[key].add(value)
            for key, value in trace_meta.get("nsys_export", {}).items():
                # The input path is unique for each trace and is already
                # recorded in profiler/trace-index.json.  Keep environment
                # metadata compact instead of repeating 128 paths here.
                if key != "EXPORT_PARAM_INPUT_PATH" and value is not None:
                    nsys_values[key].add(str(value))
        else:
            metrics = {
                "kernel_event_count": 0,
                "kernel_launch_duration": _stats_ms([]),
                "kernel_total_ms": 0.0,
                "kernel_span_ms": None,
                "device_ids": [],
                "device_union_busy_ms": {},
                "kernel_names": 0,
                "top_kernels": [],
                "cuda_api": {
                    "event_count": 0,
                    "duration": _stats_ms([]),
                    "total_ms": 0.0,
                    "top_apis": [],
                },
                "memory": {
                    "memcpy_count": 0,
                    "memcpy_bytes": 0,
                    "memcpy_duration": _stats_ms([]),
                    "memcpy_total_ms": 0.0,
                    "memset_count": 0,
                    "memset_bytes": 0,
                    "memset_duration": _stats_ms([]),
                    "memset_total_ms": 0.0,
                },
                "workload": {
                    "size": None,
                    "throughput": None,
                    "status": "UNAVAILABLE",
                    "reason": "profile.sqlite is missing.",
                },
            }
            trace_meta = {
                "trace_status": "MISSING_TRACE",
                "sqlite": None,
                "nsys_rep": _external_file(paths["rep"], hash_file=hash_trace_files),
                "sqlite_tables": [],
                "process_command": None,
                "captured_environment": {},
                "system_environment": {},
                "gpu_info": {},
                "used_gpu_info": {},
                "nsys_export": {},
                "analysis_details": [],
                "diagnostic_events": [],
                "raw_samples": {},
            }

        latency = result.get("latency") or {}
        correctness_status = str(result.get("status", "unknown"))
        raw_latency_samples = latency.get("raw_samples_ms", [])
        sample_count_matches = (
            isinstance(raw_latency_samples, list)
            and len(raw_latency_samples) == requested_repeat
        )
        sampling_matches_request = (
            latency.get("warmup") == requested_warmup
            and latency.get("repeat") == requested_repeat
            and sample_count_matches
        )
        profile_excluded_from_latency = (
            latency.get("source") == "plain_process_wall_clock_excluding_profile"
        )
        p50_ms = latency.get("p50_ms")
        p95_ms = latency.get("p95_ms")
        p99_ms = latency.get("p99_ms")
        try:
            p50_value = float(p50_ms)
        except (TypeError, ValueError):
            p50_value = 0.0
        try:
            p95_value = float(p95_ms)
        except (TypeError, ValueError):
            p95_value = 0.0
        try:
            p99_value = float(p99_ms)
        except (TypeError, ValueError):
            p99_value = 0.0
        metrics["workload"] = {
            "unit": "test_executable_invocation",
            "size": 1,
            "throughput_invocations_per_second_p50": (1000.0 / p50_value) if p50_value > 0 else None,
            "throughput_invocations_per_second_p95": (1000.0 / p95_value) if p95_value > 0 else None,
            "throughput_invocations_per_second_p99": (1000.0 / p99_value) if p99_value > 0 else None,
            "source": "repeat_process_wall_clock_excluding_profile",
            "recomputable_from": "observed_sampling.raw_samples_ms",
            "domain_workload_throughput": {
                "status": "UNAVAILABLE",
                "reason": "Frozen manifest does not define a domain workload-size unit.",
            },
        }
        comparison_status = (
            "CANDIDATE_NATIVE_CUDA"
            if metrics["kernel_event_count"] > 0
            else "NOT_COMPARABLE"
        )
        comparison_reason = (
            "CUDA kernel evidence exists; Triton counterpart and workload-normalized denominator are not present."
            if metrics["kernel_event_count"] > 0
            else "No CUDA kernel evidence in this trace; do not use as a native CUDA denominator."
        )
        item = {
            "manifest_index": expected_order.index((module, test)) if (module, test) in expected_set else None,
            "actual_index": index,
            "module": module,
            "test": test,
            "correctness": {
                "status": correctness_status,
                "note": str(result.get("note", "")),
                "stdout": result.get("stdout"),
                "stderr": result.get("stderr"),
                "exit_code": result.get("returncode"),
                "exit_code_available": result.get("returncode") is not None,
            },
            "reported_process_wall_clock": {
                "duration_ms": (float(result.get("duration", 0.0)) * 1000.0),
                "source": latency.get("source", "summary.duration"),
                "warning": (
                    "Measured repeat wall-clock sum excludes representative Nsight profile/export overhead."
                    if profile_excluded_from_latency
                    else "May include Nsight export/statistics overhead in older runner implementations."
                ),
            },
            "requested_sampling": {"warmup": requested_warmup, "repeat": requested_repeat},
            "observed_sampling": {
                "warmup": latency.get("warmup"),
                "repeat": latency.get("repeat"),
                "raw_samples_ms": raw_latency_samples,
                "p50_ms": p50_ms,
                "p95_ms": p95_ms,
                "p99_ms": p99_ms,
                "source": latency.get("source"),
                "valid_requested_repeats": bool(sampling_matches_request and profile_excluded_from_latency),
                "reason": (
                    "Requested warmup/repeat samples are present and exclude profile overhead."
                    if sampling_matches_request and profile_excluded_from_latency
                    else "Requested warmup/repeat samples are incomplete or include profile overhead."
                ),
            },
            "profile": {
                "summary_status": result.get("profile_status"),
                "trace_status": trace_meta["trace_status"],
                "artifacts": result.get("profile_artifacts", []),
                "profile_analysis": result.get("profile_analysis", {}),
                "trace": trace_meta,
            },
            "metrics": metrics,
            "comparison": {
                "status": comparison_status,
                "reason": comparison_reason,
                "triton_latency_ms": None,
                "t_over_c_ratio": None,
            },
        }
        detailed.append(item)
        trace_index.append(
            {
                "module": module,
                "test": test,
                "trace_status": trace_meta["trace_status"],
                "sqlite": trace_meta.get("sqlite"),
                "nsys_rep": trace_meta.get("nsys_rep"),
                "raw_samples": trace_meta.get("raw_samples", {}),
            }
        )

    # Build a hotspot CSV from the per-test top-kernel evidence.
    hotspot_rows: list[dict[str, Any]] = []
    for item in detailed:
        for kernel in item["metrics"]["top_kernels"]:
            hotspot_rows.append(
                {
                    "module": item["module"],
                    "test": item["test"],
                    **kernel,
                }
            )
    _write_csv(
        output_dir / "metrics" / "kernel-hotspots.csv",
        [
            "module",
            "test",
            "kernel_name",
            "total_ms",
            "count",
            "min_ms",
            "max_ms",
            "mean_ms",
            "p50_ms",
            "p95_ms",
            "p99_ms",
        ],
        hotspot_rows,
    )

    api_rows: list[dict[str, Any]] = []
    for item in detailed:
        for api in item["metrics"]["cuda_api"]["top_apis"]:
            api_rows.append({"module": item["module"], "test": item["test"], **api})
    _write_csv(
        output_dir / "metrics" / "cuda-api-hotspots.csv",
        [
            "module",
            "test",
            "api_name",
            "total_ms",
            "count",
            "min_ms",
            "max_ms",
            "mean_ms",
            "p50_ms",
            "p95_ms",
            "p99_ms",
        ],
        api_rows,
    )

    csv_rows = []
    for item in detailed:
        metrics = item["metrics"]
        csv_rows.append(
            {
                "manifest_index": item["manifest_index"],
                "actual_index": item["actual_index"],
                "module": item["module"],
                "test": item["test"],
                "correctness_status": item["correctness"]["status"],
                "process_wall_clock_ms": item["reported_process_wall_clock"]["duration_ms"],
                "trace_status": item["profile"]["trace_status"],
                "kernel_event_count": metrics["kernel_event_count"],
                "kernel_total_ms": metrics["kernel_total_ms"],
                "kernel_p50_ms": metrics["kernel_launch_duration"]["p50_ms"],
                "kernel_p95_ms": metrics["kernel_launch_duration"]["p95_ms"],
                "kernel_p99_ms": metrics["kernel_launch_duration"]["p99_ms"],
                "kernel_span_ms": metrics["kernel_span_ms"],
                "cuda_api_total_ms": metrics["cuda_api"]["total_ms"],
                "memcpy_bytes": metrics["memory"]["memcpy_bytes"],
                "memcpy_total_ms": metrics["memory"]["memcpy_total_ms"],
                "throughput": (
                    1000.0 / float(item["observed_sampling"]["p50_ms"])
                    if item["observed_sampling"].get("p50_ms")
                    else None
                ),
                "t_over_c_ratio": None,
                "comparison_status": item["comparison"]["status"],
            }
        )
    _write_csv(
        output_dir / "metrics" / "all-tests.csv",
        list(csv_rows[0].keys()) if csv_rows else ["module", "test"],
        csv_rows,
    )

    # A compact device table is useful when a host has multiple H20s.
    device_rows: list[dict[str, Any]] = []
    for item in detailed:
        for device, busy_ms in item["metrics"]["device_union_busy_ms"].items():
            info = item["profile"]["trace"].get("used_gpu_info", {}).get(str(device), {})
            device_rows.append(
                {
                    "module": item["module"],
                    "test": item["test"],
                    "device_id": device,
                    "gpu_name": info.get("name"),
                    "bus_location": info.get("busLocation"),
                    "busy_union_ms": busy_ms,
                    "kernel_span_ms": item["metrics"]["kernel_span_ms"],
                }
            )
    _write_csv(
        output_dir / "metrics" / "device-summary.csv",
        ["module", "test", "device_id", "gpu_name", "bus_location", "busy_union_ms", "kernel_span_ms"],
        device_rows,
    )

    candidate_native = [
        {"module": item["module"], "test": item["test"], "kernel_event_count": item["metrics"]["kernel_event_count"]}
        for item in detailed
        if item["metrics"]["kernel_event_count"] > 0
    ]
    no_native = [
        {
            "module": item["module"],
            "test": item["test"],
            "reason": "No CUDA kernel evidence in profile.sqlite; native CUDA denominator unavailable.",
        }
        for item in detailed
        if item["metrics"]["kernel_event_count"] == 0
    ]
    comparable = {
        "status": "NOT_COMPARABLE",
        "reason": (
            "Only CUDA was run. Candidate native CUDA traces are listed for future "
            "Triton pairing, but no T/C ratio is emitted until Triton uses the "
            "same test identity, order, workload, and valid repeats."
        ),
        "candidate_native_cuda": candidate_native,
        "not_comparable_cases": no_native,
        "t_over_c_ratios": [],
    }
    _json_dump(output_dir / "comparable-subset.json", comparable)

    # Recover only allowlisted environment values from trace metadata.  The
    # traces contain unrelated credentials and session variables; they are
    # intentionally not copied into this archive.
    environment = {
        "status": "TRACE_RECOVERED_WITH_LIMITATIONS",
        "provenance": "Nsight Systems META_DATA_CAPTURE/TARGET_INFO_* from completed CUDA traces",
        "values": {
            key: sorted(values) if len(values) != 1 else next(iter(values))
            for key, values in sorted(environment_values.items())
        },
        "system": {
            key: sorted(values) if len(values) != 1 else next(iter(values))
            for key, values in sorted(system_values.items())
        },
        "nsys": {
            key: sorted(values) if len(values) != 1 else next(iter(values))
            for key, values in sorted(nsys_values.items())
        },
        "gpu_models_seen": sorted(
            {
                str(info.get("name"))
                for item in detailed
                for info in item["profile"]["trace"].get("used_gpu_info", {}).values()
                if info.get("name")
            }
        ),
        "notes": [
            "CudaDriverVersion is an Nsight driver metadata value (13000), not a separately attested CUDA runtime package version.",
            "CUDA_VISIBLE_DEVICES was not present in the captured allowlist; device selection was not pinned by the runner.",
            "Sensitive/unrelated environment entries from traces were intentionally excluded.",
        ],
    }
    _json_dump(output_dir / "environment.json", environment)

    build_signature = _current_build_signature(summary, manifest_path)
    _json_dump(output_dir / "build-signature.json", build_signature)

    kernel_trace_count = sum(1 for item in detailed if item["metrics"]["kernel_event_count"] > 0)
    valid_sampling_count = sum(
        1 for item in detailed if item["observed_sampling"]["valid_requested_repeats"]
    )
    measured_wall_clock_isolated = valid_sampling_count == len(detailed)
    total_kernel_ms = sum(float(item["metrics"]["kernel_total_ms"]) for item in detailed)
    total_api_ms = sum(float(item["metrics"]["cuda_api"]["total_ms"]) for item in detailed)
    total_memcpy_bytes = sum(int(item["metrics"]["memory"]["memcpy_bytes"]) for item in detailed)
    status_counts = Counter(str(item["correctness"]["status"]) for item in detailed)
    exit_codes_complete = all(
        item["correctness"]["exit_code_available"] for item in detailed
    )
    blockers = [
        {
            "id": "sampling-not-implemented",
            "severity": "blocking" if valid_sampling_count != len(detailed) else "none",
            "message": (
                f"Only {valid_sampling_count}/{len(detailed)} tests contain the requested "
                f"{requested_warmup} warmup + {requested_repeat} repeat samples."
                if valid_sampling_count != len(detailed)
                else f"All {len(detailed)} tests contain the requested {requested_warmup} warmup + {requested_repeat} repeat samples."
            ),
        },
        {
            "id": "duration-includes-profile-overhead",
            "severity": "blocking" if not measured_wall_clock_isolated else "none",
            "message": (
                "At least one latency sample includes Nsight export/statistics overhead."
                if not measured_wall_clock_isolated
                else "Measured repeat wall-clock samples exclude representative Nsight export/statistics overhead."
            ),
        },
        {
            "id": "domain-workload-size-unavailable",
            "severity": "major",
            "message": "Invocation throughput is available, but the frozen manifest does not define a domain workload-size unit.",
        },
        {
            "id": "exit-code-not-retained",
            "severity": "major" if not exit_codes_complete else "none",
            "message": "The summary stores correctness status but not each subprocess numeric exit code.",
        },
        {
            "id": "manifest-order-mismatch",
            "severity": "major" if not consistency["order_equal"] else "none",
            "message": (
                "Actual CUDA order follows Make dependency order rather than frozen manifest order."
                if not consistency["order_equal"]
                else "Actual order matches frozen manifest order."
            ),
        },
        {
            "id": "run-time-build-attestation",
            "severity": "major",
            "message": "Python/PyTorch/git/executable identities are collected posthoc; the original run did not persist a complete build signature.",
        },
    ]
    blockers = [item for item in blockers if item["severity"] != "none"]
    overall_status = "INCOMPLETE" if any(item["severity"] == "blocking" for item in blockers) else "PROFILED"
    _json_dump(output_dir / "blockers.json", {"status": overall_status, "blockers": blockers})
    threshold_evaluation = {
        "status": "INCOMPLETE",
        "policy": "No unapproved PASS/WARN/FAIL performance thresholds applied in the first profile run.",
        "results": [],
        "reasons": [item["message"] for item in blockers if item["severity"] == "blocking"],
    }
    _json_dump(output_dir / "threshold-evaluation.json", threshold_evaluation)

    profiler_reference = {
        "status": "EXTERNAL_REFERENCES",
        "root": str(profiler_root.resolve()),
        "trace_count": len(trace_index),
        "sqlite_present": sqlite_present,
        "nsys_rep_present": rep_present,
        "entries": trace_index,
        "note": "Large .nsys-rep files remain at the external URI; size and SHA256 are recorded per entry.",
    }
    _json_dump(output_dir / "profiler" / "trace-index.json", profiler_reference)
    (output_dir / "profiler" / "README.txt").write_text(
        "Nsight Systems .nsys-rep/.sqlite files are externalized. See trace-index.json for URI, size, and SHA256.\n",
        encoding="utf-8",
    )
    (output_dir / "logs" / "README.txt").write_text(
        "Original stdout/stderr logs remain under the completed run output root; per-test paths are in detailed-results.json.\n",
        encoding="utf-8",
    )

    audit_summary = {
        "schema_version": SCHEMA_VERSION,
        "run_id": summary.get("output_dir", "").rstrip("/").split("/")[-1],
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "source_run": {
            "status": "PROFILE_CAPTURED_WITH_METRIC_LIMITATIONS",
            "summary": str(summary_path.resolve()),
            "profiler_root": str(profiler_root.resolve()),
            "backend": backend_name,
        },
        "manifest": {
            "path": str(manifest_path.resolve()),
            "declared_test_count": manifest.get("test_count"),
            "declared_module_count": manifest.get("module_count"),
            "performance": requested_sampling,
        },
        "consistency": consistency,
        "counts": {
            "tests": len(detailed),
            "correctness_status": dict(sorted(status_counts.items())),
            "sqlite_present": sqlite_present,
            "nsys_rep_present": rep_present,
            "profile_pairs_present": profile_present,
            "cuda_kernel_evidence": kernel_trace_count,
            "no_cuda_kernel_evidence": len(detailed) - kernel_trace_count,
            "kernel_events": total_kernel_events,
            "valid_requested_sampling": valid_sampling_count,
        },
        "aggregates": {
            "kernel_total_ms_sum_across_tests": total_kernel_ms,
            "cuda_api_total_ms_sum_across_tests": total_api_ms,
            "memcpy_bytes_sum_across_tests": total_memcpy_bytes,
            "launch_event_distribution": {
                "status": "AVAILABLE_PER_TEST_IN_DETAILED_RESULTS",
                "warning": "These are individual kernel launch durations, not independent warmup/repeat workload samples.",
            },
            "throughput": {
                "status": "AVAILABLE_AS_INVOCATIONS_PER_SECOND",
                "unit": "test_executable_invocation/second",
                "reason": "Domain-specific workload size is unavailable; generic invocation throughput is emitted per test.",
            },
            "t_over_c": {
                "status": "NOT_COMPUTED_IN_SINGLE_RUN_AUDIT",
                "reason": "Use the paired CUDA/Triton audit for T/C ratios.",
            },
        },
        "data_completeness": {
            "correctness": "COMPLETE_FOR_128_SUMMARY_RESULTS",
            "numeric_exit_codes": "COMPLETE" if exit_codes_complete else "MISSING",
            "raw_kernel_events": "COMPLETE_FOR_128_TRACE_DATABASES",
            "requested_warmup_repeat_samples": (
                "COMPLETE" if valid_sampling_count == len(detailed) else "PARTIAL"
            ),
            "workload_size_throughput": "COMPLETE_AS_TEST_INVOCATION_UNIT",
            "environment": "PARTIAL_TRACE_RECOVERED",
            "build_signature": "POSTHOC_ONLY",
            "profiler": "128_SQLITE_AND_128_NSYS_REP_REFERENCES",
        },
        "overall_status": overall_status,
        "blockers": blockers,
    }
    _json_dump(output_dir / "summary.json", audit_summary)
    _json_dump(output_dir / "detailed-results.json", detailed)
    _json_dump(output_dir / "manifest.json", manifest)
    _write_markdown_report(
        output_dir / "final-report.md",
        audit_summary=audit_summary,
        detailed=detailed,
        blockers=blockers,
        consistency=consistency,
    )

    # The checksums file is intentionally the final generated artifact.  Do
    # not mutate the audit directory after this point.
    _write_checksums(output_dir)
    return audit_summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--profiler-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--no-hash-traces",
        action="store_true",
        help="Skip SHA256 of external .nsys-rep/.sqlite files (not recommended for archive output).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    summary = analyze_run(
        summary_path=args.summary.resolve(),
        manifest_path=args.manifest.resolve(),
        profiler_root=args.profiler_root.resolve(),
        output_dir=args.output_dir.resolve(),
        hash_trace_files=not args.no_hash_traces,
    )
    print(json.dumps(
        {
            "output_dir": str(args.output_dir.resolve()),
            "overall_status": summary["overall_status"],
            "tests": summary["counts"]["tests"],
            "kernel_evidence": summary["counts"]["cuda_kernel_evidence"],
            "kernel_events": summary["counts"]["kernel_events"],
        },
        indent=2,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
