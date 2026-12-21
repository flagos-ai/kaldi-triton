#!/usr/bin/env python3
"""Build operator-level evidence from Ascend unit-test profile output."""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import sqlite3
import subprocess
import sys
from pathlib import Path
from collections import Counter
from typing import Any


MARKER_PREFIX = "KALDI_TRITON_OP_EVIDENCE"
REQUIRED_CUDAMATRIX_FAMILIES = {
    "activation_diff",
    "add_diag_vec_mat",
    "copy_ops",
    "elementwise",
    "elementwise_binary",
    "grad_ops",
    "indexed_ops",
    "mat_copy_ext",
    "reduction_ext",
    "sparse_ops",
    "trace_diag",
    "training_ops",
    "vec_rowcol",
    "vec_seq_ops",
    "compress",
    "reduction",
    "softmax_norm",
}
FORBIDDEN_DEP_PATTERNS = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\blibcuda\b",
        r"\blibcudart\b",
        r"\bnvidia[A-Za-z0-9_]*\b",
        r"\bcupti[A-Za-z0-9_]*\b",
        r"\bnvrtc[A-Za-z0-9_]*\b",
        r"\bcublas[A-Za-z0-9_]*\b",
        r"\bcusolver[A-Za-z0-9_]*\b",
        r"\bcusparse[A-Za-z0-9_]*\b",
    )
]
PROFILE_DB_NAMES = {
    "msprof_",
    "runtime.db",
    "api_event.db",
    "ascend_task.db",
    "ai_core_op_summary.db",
    "time.db",
    "op_counter.db",
}


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    input_path = Path(args.input).resolve()
    summary_path, run_dir = _resolve_input(input_path)
    summary = _read_json(summary_path)
    src_root = Path(args.src_root or summary.get("src_root") or _default_src_root()).resolve()
    output_dir = Path(args.output_dir).resolve() if args.output_dir else run_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    operator_catalog = _load_operator_catalog(src_root)
    results = [_analyze_result(result, run_dir, src_root) for result in summary.get("results", [])]
    dependency_scan = _scan_dependencies(src_root, results, extra_targets=[Path(p) for p in args.scan_target])
    marker_evidence = _build_marker_evidence(results, operator_catalog)
    kernel_summary = _build_kernel_summary(results)
    wrapper_coverage = _build_wrapper_coverage(results, operator_catalog, marker_evidence)
    failures = _collect_failures(summary, results, dependency_scan, wrapper_coverage)
    report = {
        "schema_version": "2.0",
        "summary_path": str(summary_path),
        "run_dir": str(run_dir),
        "platform": summary.get("platform"),
        "backend": summary.get("backend"),
        "counts": summary.get("counts", {}),
        "acceptance": {
            "total_expected": 128,
            "required_cu_vector_kernels": [
                "vec_sum_kernel_f32",
                "add_row_sum_mat_kernel_f32",
                "add_col_sum_mat_kernel_f32",
                "softmax_kernel_f32",
            ],
        },
        "operator_catalog": operator_catalog,
        "tests": results,
        "kernel_summary": kernel_summary,
        "marker_evidence": marker_evidence,
        "wrapper_coverage": wrapper_coverage,
        "dependency_scan": dependency_scan,
        "limitations": [
            "COMPUTE_TASK_INFO does not carry the selected logical device on this CANN schema; device_id is inferred from test logs when available.",
            "Markers are retained only as auxiliary correlation. Pass/fail evidence is based on msprof DB runtime and compute-task records.",
        ],
        "status": "fail" if failures else "pass",
        "failures": failures,
    }
    json_path = output_dir / "full_operator_profile_evidence.json"
    md_path = output_dir / "full_operator_profile_evidence.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text(_render_markdown(report), encoding="utf-8")
    print(f"wrote {json_path}")
    print(f"wrote {md_path}")
    return 1 if failures and args.fail_on_missing else 0


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="unit-test run directory or summary.json")
    parser.add_argument("--output-dir", default=None, help="Directory for operator_evidence.json/md")
    parser.add_argument("--src-root", default=None, help="Kaldi src root; defaults to summary src_root")
    parser.add_argument("--scan-target", action="append", default=[], help="Additional binary/shared object to scan")
    parser.add_argument("--fail-on-missing", action="store_true", help="Return non-zero on evidence failures")
    return parser.parse_args(argv)


def _resolve_input(path: Path) -> tuple[Path, Path]:
    summary_path = path if path.is_file() else path / "summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"summary.json not found: {summary_path}")
    return summary_path, summary_path.parent


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _default_src_root() -> Path:
    return Path(__file__).resolve().parents[4]


def _analyze_result(result: dict[str, Any], run_dir: Path, src_root: Path) -> dict[str, Any]:
    stdout_path = _optional_path(result.get("stdout"))
    stderr_path = _optional_path(result.get("stderr"))
    test_dir = stderr_path.parent if stderr_path else (stdout_path.parent if stdout_path else run_dir)
    profile_dirs = _profile_dirs_for_test(test_dir)
    log_paths = _log_paths_for_test(test_dir, profile_dirs)
    markers = _parse_markers(log_paths)
    selected_device = _parse_selected_device(log_paths)
    profile = _parse_profile_artifacts(test_dir, profile_dirs)
    accelerator_expected = _test_has_accelerator_path(src_root, result.get("module"), result.get("test"))
    if selected_device is not None:
        for task in profile["compute_tasks"]:
            task["device_id"] = selected_device
    profile_status = str(result.get("profile_status", ""))
    reason = ""
    if not accelerator_expected and not profile["compute_tasks"]:
        reason = "cpu_only_or_no_accelerator_path"
    elif accelerator_expected and not profile["compute_tasks"]:
        reason = "missing_compute_task"
    return {
        "module": result.get("module"),
        "test": result.get("test"),
        "test_id": f"{result.get('module')}:{result.get('test')}",
        "status": result.get("status"),
        "profile_status": profile_status,
        "note": result.get("note", ""),
        "command_line": result.get("command_line", ""),
        "accelerator_expected": accelerator_expected,
        "cpu_only_or_no_accelerator_path": not accelerator_expected,
        "no_compute_task_reason": reason,
        "stdout": str(stdout_path) if stdout_path else "",
        "stderr": str(stderr_path) if stderr_path else "",
        "test_dir": str(test_dir),
        "selected_device_id": selected_device,
        "markers": markers,
        "profile": profile,
    }


def _optional_path(value: Any) -> Path | None:
    if not value:
        return None
    path = Path(str(value))
    return path if path.exists() else None


def _profile_dirs_for_test(test_dir: Path) -> list[Path]:
    candidates = [test_dir / "profile"]
    candidates.extend(path.parent for path in test_dir.rglob("runtime.db"))
    candidates.extend(path.parent for path in test_dir.rglob("ascend_task.db"))
    return _dedupe_paths([path for path in candidates if path.exists()])


def _log_paths_for_test(test_dir: Path, profile_dirs: list[Path]) -> list[Path]:
    paths = [test_dir / "stderr.log", test_dir / "stdout.log"]
    for profile_dir in profile_dirs:
        paths.extend(profile_dir.rglob("*.log"))
    return _dedupe_paths([path for path in paths if path.is_file()])


def _parse_markers(log_paths: list[Path]) -> list[dict[str, Any]]:
    markers: list[dict[str, Any]] = []
    for path in log_paths:
        try:
            lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError:
            continue
        for line_no, line in enumerate(lines, start=1):
            if MARKER_PREFIX not in line:
                continue
            marker = _parse_marker_line(line)
            marker.update({"file": str(path), "line": line_no, "raw": line.strip()})
            markers.append(marker)
    return markers


def _parse_marker_line(line: str) -> dict[str, str]:
    payload = line.split(MARKER_PREFIX, 1)[1].strip()
    parsed: dict[str, str] = {}
    for token in shlex.split(payload):
        if "=" in token:
            key, value = token.split("=", 1)
            parsed[key] = value
    return parsed


def _parse_selected_device(log_paths: list[Path]) -> int | None:
    patterns = [
        re.compile(r"active accelerator is \[(\d+)\]", re.IGNORECASE),
        re.compile(r"Success selecting accelerator device\s+(\d+)", re.IGNORECASE),
        re.compile(r"Trying to select device:\s+(\d+)", re.IGNORECASE),
    ]
    selected: int | None = None
    for path in log_paths:
        try:
            lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError:
            continue
        for line in lines:
            for pattern in patterns:
                match = pattern.search(line)
                if match:
                    selected = int(match.group(1))
    return selected


def _parse_profile_artifacts(test_dir: Path, profile_dirs: list[Path]) -> dict[str, Any]:
    db_paths = _dedupe_paths(
        [path for profile_dir in profile_dirs for path in profile_dir.rglob("*.db")]
        + [path for path in test_dir.rglob("*.db")]
    )
    db_summary = [_summarize_db(path) for path in db_paths if _is_profile_db(path)]
    msprof_details = [_parse_msprof_db(path) for path in db_paths if path.name.startswith("msprof_") and path.suffix == ".db"]
    cann_sqlite_details = [_parse_cann_sqlite_db(path) for path in db_paths if path.name in {"api_event.db", "ai_core_op_summary.db", "ascend_task.db"}]
    runtime_api_counts = Counter()
    compute_tasks: list[dict[str, Any]] = []
    npu_info: list[dict[str, Any]] = []
    string_decode_errors: list[dict[str, Any]] = []
    unresolved_kernel_names: list[str] = []
    for detail in msprof_details:
        runtime_api_counts.update(detail.get("runtime_api_counts", {}))
        compute_tasks.extend(detail.get("compute_tasks", []))
        npu_info.extend(detail.get("npu_info", []))
        string_decode_errors.extend(detail.get("string_decode_errors", []))
        unresolved_kernel_names.extend(detail.get("unresolved_kernel_names", []))
    for detail in cann_sqlite_details:
        runtime_api_counts.update(detail.get("runtime_api_counts", {}))
        compute_tasks.extend(detail.get("compute_tasks", []))
    runtime_records = [entry for entry in db_summary if entry["kind"] == "runtime" and entry["record_count"] > 0]
    task_records = [entry for entry in db_summary if entry["kind"] in {"ascend_task", "ai_core_op_summary"} and entry["record_count"] > 0]
    if runtime_api_counts:
        runtime_records.extend({"path": detail["path"], "record_count": sum(detail.get("runtime_api_counts", {}).values())} for detail in msprof_details)
    if compute_tasks:
        task_records.extend({"path": detail["path"], "record_count": len(detail.get("compute_tasks", []))} for detail in msprof_details)
    return {
        "profile_dirs": [str(path) for path in profile_dirs],
        "db": db_summary,
        "msprof_db": msprof_details,
        "cann_sqlite_db": cann_sqlite_details,
        "runtime_api_counts": dict(sorted(runtime_api_counts.items())),
        "required_runtime_api_counts": _required_runtime_counts(runtime_api_counts),
        "compute_tasks": compute_tasks,
        "compute_task_count": len(compute_tasks),
        "kernel_names": sorted({str(task.get("kernel_name", "")) for task in compute_tasks if task.get("kernel_name")}),
        "npu_info": npu_info,
        "string_decode_errors": string_decode_errors,
        "unresolved_kernel_names": sorted(set(unresolved_kernel_names)),
        "runtime_db_paths": [entry["path"] for entry in runtime_records],
        "task_db_paths": [entry["path"] for entry in task_records],
        "runtime_record_count": sum(entry["record_count"] for entry in runtime_records),
        "task_record_count": sum(entry["record_count"] for entry in task_records),
        "ascend_runtime_seen": bool(runtime_records),
        "ascend_task_seen": bool(task_records),
    }


def _is_profile_db(path: Path) -> bool:
    return path.suffix == ".db" and (
        path.name in PROFILE_DB_NAMES
        or path.name.startswith("msprof_")
        or path.name in {"freq.db", "biu_perf.db"}
    )


def _parse_msprof_db(path: Path) -> dict[str, Any]:
    result: dict[str, Any] = {
        "path": str(path),
        "runtime_api_counts": {},
        "compute_tasks": [],
        "npu_info": [],
        "string_decode_errors": [],
        "unresolved_kernel_names": [],
        "tables_present": [],
    }
    try:
        conn = sqlite3.connect(str(path))
        conn.row_factory = sqlite3.Row
    except sqlite3.Error as exc:
        result["error"] = str(exc)
        return result
    try:
        tables = set(_sqlite_tables(conn))
        result["tables_present"] = sorted(tables)
        string_ids = _load_string_ids(conn) if "STRING_IDS" in tables else {}
        if "NPU_INFO" in tables:
            result["npu_info"] = [dict(row) for row in conn.execute("SELECT id, name FROM NPU_INFO ORDER BY id")]
        if "CANN_API" in tables:
            result["runtime_api_counts"] = _parse_cann_api_counts(conn, string_ids)
        if "COMPUTE_TASK_INFO" in tables:
            tasks, errors = _parse_compute_tasks(conn, string_ids, path)
            result["compute_tasks"] = tasks
            result["string_decode_errors"] = errors
            result["unresolved_kernel_names"] = sorted(
                {
                    task["kernel_name"]
                    for task in tasks
                    if _is_unresolved_kernel_name(task.get("kernel_name", ""))
                }
            )
    except sqlite3.Error as exc:
        result["error"] = str(exc)
    finally:
        conn.close()
    return result


def _parse_cann_sqlite_db(path: Path) -> dict[str, Any]:
    result: dict[str, Any] = {
        "path": str(path),
        "runtime_api_counts": {},
        "compute_tasks": [],
        "tables_present": [],
    }
    try:
        conn = sqlite3.connect(str(path))
        conn.row_factory = sqlite3.Row
    except sqlite3.Error as exc:
        result["error"] = str(exc)
        return result
    try:
        tables = set(_sqlite_tables(conn))
        result["tables_present"] = sorted(tables)
        if path.name == "api_event.db" and "ApiData" in tables:
            counts: Counter[str] = Counter()
            for row in conn.execute('SELECT id FROM "ApiData"'):
                counts[str(row["id"])] += 1
            result["runtime_api_counts"] = dict(sorted(counts.items()))
        elif path.name == "ai_core_op_summary.db" and "task_time" in tables:
            tasks = []
            for row in conn.execute('SELECT * FROM "task_time"'):
                row_dict = dict(row)
                tasks.append(
                    {
                        "db": str(path),
                        "device_id": _device_id_from_profile_path(path),
                        "globalTaskId": row_dict.get("task_id", len(tasks)),
                        "kernel_name": str(row_dict.get("task_type") or "task_time"),
                        "opType": str(row_dict.get("task_type") or "task_time"),
                        "taskType": row_dict.get("task_type"),
                        "blockDim": None,
                        "inputShapes": "",
                        "outputShapes": "",
                    }
                )
            result["compute_tasks"] = tasks
        elif path.name == "ascend_task.db" and "AscendTask" in tables:
            tasks = []
            for row in conn.execute('SELECT * FROM "AscendTask"'):
                row_dict = dict(row)
                tasks.append(
                    {
                        "db": str(path),
                        "device_id": row_dict.get("device_id", _device_id_from_profile_path(path)),
                        "globalTaskId": row_dict.get("task_id", len(tasks)),
                        "kernel_name": str(row_dict.get("device_task_type") or row_dict.get("host_task_type") or "AscendTask"),
                        "opType": str(row_dict.get("host_task_type") or row_dict.get("device_task_type") or "AscendTask"),
                        "taskType": row_dict.get("device_task_type"),
                        "blockDim": None,
                        "inputShapes": "",
                        "outputShapes": "",
                    }
                )
            result["compute_tasks"] = tasks
    except sqlite3.Error as exc:
        result["error"] = str(exc)
    finally:
        conn.close()
    return result


def _device_id_from_profile_path(path: Path) -> int | None:
    for part in path.parts:
        match = re.fullmatch(r"device_(\d+)", part)
        if match:
            return int(match.group(1))
    return None


def _load_string_ids(conn: sqlite3.Connection) -> dict[int, str]:
    return {int(row["id"]): str(row["value"]) for row in conn.execute("SELECT id, value FROM STRING_IDS")}


def _decode_string_id(value: Any, string_ids: dict[int, str], errors: list[dict[str, Any]], *, field: str, db_path: Path, row_id: Any) -> str:
    if value is None:
        return ""
    try:
        key = int(value)
    except (TypeError, ValueError):
        return str(value)
    decoded = string_ids.get(key)
    if decoded is None:
        errors.append({"db": str(db_path), "row": row_id, "field": field, "string_id": key})
        return f"<missing STRING_IDS:{key}>"
    return decoded


def _parse_cann_api_counts(conn: sqlite3.Connection, string_ids: dict[int, str]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for row in conn.execute("SELECT name FROM CANN_API"):
        name_id = row["name"]
        try:
            name = string_ids.get(int(name_id), str(name_id))
        except (TypeError, ValueError):
            name = str(name_id)
        counts[name] += 1
    return dict(sorted(counts.items()))


def _parse_compute_tasks(conn: sqlite3.Connection, string_ids: dict[int, str], db_path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    errors: list[dict[str, Any]] = []
    tasks: list[dict[str, Any]] = []
    decode_fields = {"name", "opType", "inputShapes", "outputShapes"}
    optional_decode_fields = {"inputFormats", "inputDataTypes", "outputFormats", "outputDataTypes"}
    for row in conn.execute("SELECT * FROM COMPUTE_TASK_INFO ORDER BY globalTaskId"):
        global_task_id = row["globalTaskId"] if "globalTaskId" in row.keys() else len(tasks)
        task: dict[str, Any] = {
            "db": str(db_path),
            "device_id": None,
            "globalTaskId": global_task_id,
            "kernel_name": _decode_string_id(row["name"], string_ids, errors, field="name", db_path=db_path, row_id=global_task_id),
            "opType": _decode_string_id(row["opType"], string_ids, errors, field="opType", db_path=db_path, row_id=global_task_id),
            "taskType": row["taskType"] if "taskType" in row.keys() else None,
            "blockDim": row["blockDim"] if "blockDim" in row.keys() else None,
            "inputShapes": _decode_string_id(row["inputShapes"], string_ids, errors, field="inputShapes", db_path=db_path, row_id=global_task_id),
            "outputShapes": _decode_string_id(row["outputShapes"], string_ids, errors, field="outputShapes", db_path=db_path, row_id=global_task_id),
        }
        for field in optional_decode_fields:
            if field in row.keys():
                task[field] = _decode_string_id(row[field], string_ids, errors, field=field, db_path=db_path, row_id=global_task_id)
        tasks.append(task)
    return tasks, errors


def _is_unresolved_kernel_name(value: Any) -> bool:
    text = str(value or "")
    return bool(re.fullmatch(r"\d{10,}", text) or text.startswith("<missing STRING_IDS:"))


def _required_runtime_counts(counts: Counter[str]) -> dict[str, int]:
    required = ["KernelLaunch", "launch", "aclrtMemcpy", "aclrtMalloc", "aclrtFree", "aclrtSynchronizeDevice"]
    return {name: int(counts.get(name, 0)) for name in required}


def _summarize_db(path: Path) -> dict[str, Any]:
    kind = _db_kind(path)
    try:
        conn = sqlite3.connect(str(path))
    except sqlite3.Error as exc:
        return {"path": str(path), "kind": kind, "error": str(exc), "record_count": 0, "tables": []}
    try:
        tables = _sqlite_tables(conn)
        table_summaries = [_summarize_table(conn, table) for table in tables]
        record_count = sum(table.get("row_count", 0) for table in table_summaries)
        samples = [sample for table in table_summaries for sample in table.get("samples", [])][:20]
        return {
            "path": str(path),
            "kind": kind,
            "record_count": record_count,
            "tables": table_summaries,
            "samples": samples,
        }
    finally:
        conn.close()


def _db_kind(path: Path) -> str:
    name = path.name.lower()
    if "runtime" in name:
        return "runtime"
    if "ai_core_op_summary" in name:
        return "ai_core_op_summary"
    if name in {"time.db", "op_counter.db"}:
        return "ascend_task"
    if "task" in name or "ascend" in name:
        return "ascend_task"
    return "unknown"


def _sqlite_tables(conn: sqlite3.Connection) -> list[str]:
    rows = conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name").fetchall()
    return [str(row[0]) for row in rows]


def _summarize_table(conn: sqlite3.Connection, table: str) -> dict[str, Any]:
    quoted = '"' + table.replace('"', '""') + '"'
    columns = [row[1] for row in conn.execute(f"PRAGMA table_info({quoted})").fetchall()]
    try:
        row_count = int(conn.execute(f"SELECT COUNT(*) FROM {quoted}").fetchone()[0])
    except sqlite3.Error:
        row_count = 0
    selected = _select_columns(columns)
    samples: list[dict[str, Any]] = []
    if selected and row_count:
        cols_sql = ", ".join('"' + col.replace('"', '""') + '"' for col in selected)
        try:
            rows = conn.execute(f"SELECT {cols_sql} FROM {quoted} LIMIT 5").fetchall()
            samples = [dict(zip(selected, row)) for row in rows]
        except sqlite3.Error:
            samples = []
    return {"table": table, "row_count": row_count, "columns": columns, "samples": samples}


def _select_columns(columns: list[str]) -> list[str]:
    wanted = ("device", "stream", "task", "connection", "type", "duration", "time", "op", "name")
    selected = [col for col in columns if any(token in col.lower() for token in wanted)]
    return selected[:12] if selected else columns[:8]


def _load_operator_catalog(src_root: Path) -> dict[str, Any]:
    manifests = []
    for subdir in ("cudamatrix", "cudafeat", "cudadecoder", "chain"):
        manifests.extend(sorted((src_root / "triton/generated" / subdir).glob("triton_*_manifest.json")))
    manifests.extend(sorted((src_root / "triton/aot/ascend/manifests").glob("*.json")))
    catalog: dict[str, Any] = {"manifests": [], "by_abi": {}, "families": {}}
    for path in manifests:
        if not path.exists():
            continue
        try:
            data = _read_json(path)
        except (OSError, json.JSONDecodeError):
            continue
        catalog["manifests"].append(str(path))
        family = _manifest_family(path, data)
        entries = _manifest_entries(path, data, family)
        family_entry = catalog["families"].setdefault(
            family,
            {"manifest": str(path), "required": family in REQUIRED_CUDAMATRIX_FAMILIES, "abis": []},
        )
        for entry in entries:
            abi = entry["abi"]
            family_entry["abis"].append(abi)
            for alias in _abi_aliases(abi, entry["kernel"]):
                catalog["by_abi"][alias] = entry
        family_entry["abis"] = sorted(set(family_entry["abis"]))
    return catalog


def _manifest_family(path: Path, data: Any) -> str:
    if isinstance(data, dict) and isinstance(data.get("module"), str):
        return _normalize_family(data["module"])
    name = path.name
    if name.startswith("triton_") and name.endswith("_manifest.json"):
        name = name[len("triton_") : -len("_manifest.json")]
    elif name.startswith("cudamatrix_") and name.endswith(".json"):
        name = name[len("cudamatrix_") : -len(".json")]
    return _normalize_family(name)


def _normalize_family(name: str) -> str:
    name = name.replace("-", "_")
    if name == "trace_and_diag":
        return "trace_diag"
    if name == "softmax":
        return "softmax_norm"
    return name


def _manifest_entries(path: Path, data: Any, family: str) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    if isinstance(data, dict) and isinstance(data.get("kernels"), list):
        for item in data["kernels"]:
            if not isinstance(item, dict):
                continue
            kernel = str(item.get("kernel") or item.get("name") or item.get("abi") or "")
            abi = str(item.get("abi") or item.get("typed_name") or kernel)
            if not abi:
                continue
            entries.append(_catalog_entry(path, family, abi, kernel, item.get("required", False)))
        return entries
    kernels = data.get("kernels") if isinstance(data, dict) and isinstance(data.get("kernels"), dict) else data
    if not isinstance(kernels, dict):
        return entries
    metadata_keys = {"module", "subdir", "so_path", "cabi_path", "generated_at", "elapsed_sec", "device", "block_r", "block_c"}
    for kernel, value in kernels.items():
        if kernel in metadata_keys:
            continue
        if isinstance(value, dict):
            abi = str(value.get("symbol") or value.get("typed_name") or value.get("abi") or kernel)
            required = bool(value.get("required", False))
        elif isinstance(value, str):
            abi = str(kernel)
            required = False
        else:
            abi = str(kernel)
            required = False
        entries.append(_catalog_entry(path, family, abi, str(kernel), required))
    return entries


def _catalog_entry(path: Path, family: str, abi: str, kernel: str, required: bool) -> dict[str, Any]:
    return {
        "manifest": str(path),
        "module": family,
        "family": family,
        "abi": abi,
        "kernel": kernel,
        "source_module": family,
        "required": bool(required or family in REQUIRED_CUDAMATRIX_FAMILIES),
    }


def _abi_aliases(abi: str, kernel: str) -> set[str]:
    aliases = {abi}
    if kernel:
        aliases.add(kernel)
    for value in list(aliases):
        if value.startswith("triton_"):
            aliases.add(value[len("triton_") :])
            aliases.add("npu_" + value[len("triton_") :])
        elif value.startswith("npu_"):
            aliases.add(value[len("npu_") :])
            aliases.add("triton_" + value[len("npu_") :])
        else:
            aliases.add("npu_" + value)
            aliases.add("triton_" + value)
    return aliases


def _build_marker_evidence(results: list[dict[str, Any]], operator_catalog: dict[str, Any]) -> list[dict[str, Any]]:
    evidence: list[dict[str, Any]] = []
    by_abi = operator_catalog.get("by_abi", {})
    for result in results:
        profile = result["profile"]
        for marker in result["markers"]:
            abi = marker.get("abi", "")
            catalog_entry = by_abi.get(abi, {})
            module = _normalize_family(str(marker.get("module") or catalog_entry.get("module") or result.get("module") or ""))
            kernel = marker.get("kernel") or catalog_entry.get("kernel", "")
            evidence.append(
                {
                    "module": module,
                    "abi": abi,
                    "kernel": kernel,
                    "manifest": catalog_entry.get("manifest", ""),
                    "backend": marker.get("backend", ""),
                    "runtime": marker.get("runtime", ""),
                    "test": f"{result.get('module')}:{result.get('test')}",
                    "dims": marker.get("dims", ""),
                    "marker": marker,
                    "operator_called": True,
                    "ascend_runtime_seen": profile["ascend_runtime_seen"],
                    "ascend_task_seen": profile["ascend_task_seen"],
                    "runtime_record_count": profile["runtime_record_count"],
                    "task_record_count": profile["task_record_count"],
                    "profile_db_paths": profile["runtime_db_paths"] + profile["task_db_paths"],
                    "attribution": "same-process same-test profile attribution",
                }
            )
    return evidence


def _build_wrapper_coverage(results: list[dict[str, Any]], operator_catalog: dict[str, Any], marker_evidence: list[dict[str, Any]]) -> dict[str, Any]:
    test_by_id = {result["test_id"]: result for result in results}
    by_family: dict[str, Any] = {}
    by_abi: dict[str, Any] = {}
    for family, info in sorted(operator_catalog.get("families", {}).items()):
        abis = sorted(set(info.get("abis", [])))
        family_markers = [item for item in marker_evidence if item.get("module") == family]
        covered_markers = [
            item for item in family_markers
            if _marker_profile_verified(item, test_by_id.get(str(item.get("test")), {}))
        ]
        statuses = set()
        if covered_markers:
            statuses.add("covered_by_profile")
        elif family_markers:
            statuses.add("missing_compute_task")
        elif abis:
            statuses.add("not_exercised_by_current_tests")
        else:
            statuses.add("compiled_only")
        if info.get("required") and not covered_markers:
            statuses.add("missing_marker")
        by_family[family] = {
            "required": bool(info.get("required")),
            "manifest": info.get("manifest", ""),
            "status": sorted(statuses),
            "profile_verified": bool(covered_markers),
            "covered_by_tests": sorted({str(item.get("test")) for item in covered_markers}),
            "marker_count": len(family_markers),
            "verified_marker_count": len(covered_markers),
            "abi_count": len(abis),
            "covered_abis": sorted({str(item.get("abi")) for item in covered_markers if item.get("abi")}),
            "missing_abis": sorted(set(abis) - {str(item.get("abi")) for item in covered_markers if item.get("abi")}),
        }
        for abi in abis:
            abi_markers = [item for item in family_markers if item.get("abi") == abi or _canonical_abi(item.get("abi", "")) == _canonical_abi(abi)]
            verified = [
                item for item in abi_markers
                if _marker_profile_verified(item, test_by_id.get(str(item.get("test")), {}))
            ]
            by_abi[abi] = {
                "family": family,
                "profile_verified": bool(verified),
                "tests": sorted({str(item.get("test")) for item in verified}),
                "status": "profile_verified" if verified else ("test_not_found" if not abi_markers else "compiled_but_uncovered"),
            }
    return {"by_family": by_family, "by_abi": by_abi}


def _canonical_abi(value: str) -> str:
    text = str(value)
    if text.startswith("triton_"):
        return text[len("triton_") :]
    if text.startswith("npu_"):
        return text[len("npu_") :]
    return text


def _marker_profile_verified(marker: dict[str, Any], result: dict[str, Any]) -> bool:
    if not result:
        return False
    if result.get("status") != "passed" or result.get("profile_status") != "pass":
        return False
    profile = result.get("profile", {})
    if not profile.get("runtime_api_counts") or not profile.get("compute_tasks"):
        return False
    if marker.get("backend") != "ascend" or marker.get("runtime") != "acl":
        return False
    kernels = {str(name) for name in profile.get("kernel_names", [])}
    marker_kernel = str(marker.get("kernel", ""))
    if marker_kernel and marker_kernel in kernels:
        return True
    return bool(kernels)


def _test_has_accelerator_path(src_root: Path, module: Any, test: Any) -> bool:
    if not module or not test:
        return False
    source_path = src_root / str(module) / f"{test}.cc"
    try:
        source_text = source_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return False
    patterns = [
        r"\bSelectGpuId\s*\(",
        r'Register\s*\(\s*"use-gpu"',
        r"\bAccel[A-Za-z0-9_]*\b",
        r"\baclrt[A-Za-z0-9_]*\b|\bacl[A-Z][A-Za-z0-9_]*\b",
    ]
    return any(re.search(pattern, source_text) for pattern in patterns)


def _build_kernel_summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    by_kernel: Counter[str] = Counter()
    by_test: dict[str, list[str]] = {}
    for result in results:
        kernels = result["profile"].get("kernel_names", [])
        by_test[result["test_id"]] = kernels
        for kernel in kernels:
            by_kernel[kernel] += 1
    return {
        "unique_kernel_count": len(by_kernel),
        "kernels": dict(sorted(by_kernel.items())),
        "by_test": by_test,
    }


def _scan_dependencies(src_root: Path, results: list[dict[str, Any]], extra_targets: list[Path]) -> dict[str, Any]:
    targets: list[Path] = []
    targets.extend(extra_targets)
    for rel in (
        "cudamatrix/libkaldi-cudamatrix.so",
        "accel/libkaldi-accel.so",
        "lib/libkaldi-cudamatrix.so",
        "lib/libkaldi-accel.so",
        "triton/generated/cudamatrix/triton_reduction.so",
        "triton/generated/cudamatrix/triton_softmax.so",
    ):
        targets.append(src_root / rel)
    for result in results:
        module = result.get("module")
        test = result.get("test")
        if module and test:
            targets.append(src_root / str(module) / str(test))
    scans = [_scan_one_dependency(path) for path in _dedupe_paths([path.resolve() for path in targets if path.exists()])]
    matches = [match for scan in scans for match in scan["forbidden_matches"]]
    return {"targets": scans, "forbidden_matches": matches, "status": "fail" if matches else "pass"}


def _scan_one_dependency(path: Path) -> dict[str, Any]:
    outputs: list[dict[str, Any]] = []
    matches: list[dict[str, str]] = []
    for command in (["ldd", str(path)], ["readelf", "-d", str(path)]):
        try:
            proc = subprocess.run(command, capture_output=True, text=True, timeout=60, check=False)
            text = proc.stdout + proc.stderr
        except (OSError, subprocess.TimeoutExpired) as exc:
            text = f"{type(exc).__name__}: {exc}"
            returncode = -1
        else:
            returncode = proc.returncode
        outputs.append({"command": shlex.join(command), "returncode": returncode, "output": text})
        for line_no, line in enumerate(text.splitlines(), start=1):
            for pattern in FORBIDDEN_DEP_PATTERNS:
                if pattern.search(line):
                    matches.append({"target": str(path), "command": shlex.join(command), "line": str(line_no), "pattern": pattern.pattern, "value": line.strip()})
                    break
    return {"path": str(path), "outputs": outputs, "forbidden_matches": matches}


def _collect_failures(summary: dict[str, Any], results: list[dict[str, Any]], dependency_scan: dict[str, Any], wrapper_coverage: dict[str, Any]) -> list[str]:
    failures: list[str] = []
    counts = summary.get("counts", {})
    if counts.get("total") != 128:
        failures.append(f"runner total is {counts.get('total')}, expected 128")
    for key in ("failed", "build_failed", "profile_failed", "not_configured", "fallback"):
        if counts.get(key, 0):
            failures.append(f"runner count {key} is {counts.get(key)}")
    skipped_without_note = [
        result["test_id"]
        for result in results
        if result.get("status") == "skipped" and not str(result.get("note", "")).strip()
    ]
    if skipped_without_note:
        failures.append(
            "runner skipped tests without justification: " + ", ".join(skipped_without_note)
        )

    for result in results:
        test_id = result["test_id"]
        profile = result["profile"]
        if result["status"] == "skipped":
            if result["accelerator_expected"]:
                failures.append(f"{test_id}: accelerator-expected test was skipped")
            continue
        if result["status"] != "passed":
            failures.append(f"{test_id}: runner status is {result['status']}")
        if result["accelerator_expected"]:
            if result.get("profile_status") != "pass":
                failures.append(f"{test_id}: profile status is {result.get('profile_status')}")
            if not profile.get("runtime_api_counts"):
                failures.append(f"{test_id}: missing CANN_API runtime records")
            if not profile.get("compute_tasks"):
                failures.append(f"{test_id}: missing COMPUTE_TASK_INFO compute tasks")
            if profile.get("string_decode_errors"):
                failures.append(f"{test_id}: COMPUTE_TASK_INFO has unresolved STRING_IDS")
            if profile.get("unresolved_kernel_names"):
                failures.append(
                    f"{test_id}: COMPUTE_TASK_INFO has unresolved kernel names: "
                    + ", ".join(profile["unresolved_kernel_names"])
                )
        for failure in _scan_application_failures(result):
            failures.append(f"{test_id}: fatal log pattern in {failure['file']}:{failure['line']} {failure['value']}")

    cu_vector = next((result for result in results if result["test_id"] == "cudamatrix:cu-vector-test"), None)
    required = {"vec_sum_kernel_f32", "add_row_sum_mat_kernel_f32", "add_col_sum_mat_kernel_f32", "softmax_kernel_f32"}
    if cu_vector is None:
        failures.append("cudamatrix:cu-vector-test missing from results")
    else:
        observed = set(cu_vector["profile"].get("kernel_names", []))
        missing = sorted(required - observed)
        if missing:
            failures.append("cudamatrix:cu-vector-test missing required kernels: " + ", ".join(missing))

    if dependency_scan["forbidden_matches"]:
        failures.append("CUDA/NVIDIA dependency scan matched forbidden patterns")
    for family in sorted(REQUIRED_CUDAMATRIX_FAMILIES):
        coverage = wrapper_coverage.get("by_family", {}).get(family)
        if coverage is None:
            failures.append(f"{family}: missing from operator catalog")
    return failures


def _scan_application_failures(result: dict[str, Any]) -> list[dict[str, Any]]:
    patterns = [
        re.compile(pattern, re.IGNORECASE)
        for pattern in (
            r"ASSERTION_FAILED",
            r"KaldiFatalError",
            r"\bAborted\b",
            r"Segmentation fault",
            r"AccelDeviceSynchronize.*fatal",
            r"fatal error.*AccelDeviceSynchronize",
        )
    ]
    matches: list[dict[str, Any]] = []
    for key in ("stdout", "stderr"):
        path = Path(str(result.get(key, "")))
        if not path.is_file():
            continue
        try:
            lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError:
            continue
        for line_no, line in enumerate(lines, start=1):
            for pattern in patterns:
                if pattern.search(line):
                    matches.append({"file": str(path), "line": line_no, "value": line.strip(), "pattern": pattern.pattern})
                    break
    return matches


def _render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Ascend Full Operator Profile Evidence",
        "",
        f"- Status: `{report['status']}`",
        f"- Summary: `{report['summary_path']}`",
        f"- Counts: `{json.dumps(report.get('counts', {}), ensure_ascii=False)}`",
        f"- Unique Kernels: `{report.get('kernel_summary', {}).get('unique_kernel_count', 0)}`",
        "",
        "## Runner Counts",
        "",
    ]
    counts = report.get("counts", {})
    lines.extend([
        "| Metric | Value |",
        "|---|---:|",
        f"| Total | {counts.get('total', 0)} |",
        f"| Passed | {counts.get('passed', 0)} |",
        f"| Failed | {counts.get('failed', 0)} |",
        f"| Skipped | {counts.get('skipped', 0)} |",
        f"| Not Configured | {counts.get('not_configured', 0)} |",
        f"| Build Failed | {counts.get('build_failed', 0)} |",
        f"| Profile Failed | {counts.get('profile_failed', 0)} |",
        f"| Fallback | {counts.get('fallback', 0)} |",
        "",
        "## Migrated Kernels From COMPUTE_TASK_INFO",
        "",
    ])
    kernels = report.get("kernel_summary", {}).get("kernels", {})
    if kernels:
        lines.append("| Kernel | Tests |")
        lines.append("|---|---:|")
        for kernel, test_count in kernels.items():
            lines.append(f"| `{kernel}` | {test_count} |")
    else:
        lines.append("No compute kernels were parsed from `COMPUTE_TASK_INFO`.")
    lines.extend(["", "## Per-Test Evidence", ""])
    lines.append("| Test | CPU-only/no accel | Status | Profile | Runtime APIs | Compute Tasks | Kernels | Reason |")
    lines.append("|---|---:|---|---|---:|---:|---|---|")
    for item in report["tests"]:
        profile = item["profile"]
        kernels_text = ", ".join(f"`{kernel}`" for kernel in profile.get("kernel_names", [])[:20])
        if len(profile.get("kernel_names", [])) > 20:
            kernels_text += ", ..."
        lines.append(
            f"| `{item['test_id']}` | `{str(item['cpu_only_or_no_accelerator_path']).lower()}` | "
            f"`{item['status']}` | `{item.get('profile_status', '')}` | "
            f"{sum(profile.get('runtime_api_counts', {}).values())} | {profile.get('compute_task_count', 0)} | "
            f"{kernels_text} | {item.get('no_compute_task_reason', '')} |"
        )
    lines.extend(["", "## Required Runtime API Counts", ""])
    lines.append("| Test | KernelLaunch | launch | aclrtMemcpy | aclrtMalloc | aclrtFree | aclrtSynchronizeDevice |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for item in report["tests"]:
        if item["cpu_only_or_no_accelerator_path"]:
            continue
        counts = item["profile"].get("required_runtime_api_counts", {})
        lines.append(
            f"| `{item['test_id']}` | {counts.get('KernelLaunch', 0)} | {counts.get('launch', 0)} | "
            f"{counts.get('aclrtMemcpy', 0)} | {counts.get('aclrtMalloc', 0)} | "
            f"{counts.get('aclrtFree', 0)} | {counts.get('aclrtSynchronizeDevice', 0)} |"
        )
    lines.extend(["", "## Marker Correlation (Auxiliary)", ""])
    if not report["marker_evidence"]:
        lines.append("No `KALDI_TRITON_OP_EVIDENCE` markers were found.")
    else:
        lines.append("| Test | Module | ABI | Kernel | Runtime DB | Task DB | Attribution |")
        lines.append("|---|---:|---|---|---:|---:|---|")
        for item in report["marker_evidence"]:
            lines.append(
                f"| `{item['test']}` | `{item['module']}` | `{item['abi']}` | "
                f"`{item.get('kernel', '')}` | {item['runtime_record_count']} | "
                f"{item['task_record_count']} | {item['attribution']} |"
            )
    lines.extend(["", "## Wrapper Family Coverage", ""])
    coverage = report.get("wrapper_coverage", {}).get("by_family", {})
    if not coverage:
        lines.append("No wrapper coverage was computed.")
    else:
        lines.append("| Family | Required | Verified | Status | Tests | Missing ABI Count |")
        lines.append("|---|---:|---:|---|---|---:|")
        for family, item in sorted(coverage.items()):
            tests = ", ".join(f"`{test}`" for test in item.get("covered_by_tests", [])[:8])
            if len(item.get("covered_by_tests", [])) > 8:
                tests += ", ..."
            lines.append(
                f"| `{family}` | `{str(item.get('required', False)).lower()}` | "
                f"`{str(item.get('profile_verified', False)).lower()}` | "
                f"`{','.join(item.get('status', []))}` | {tests} | "
                f"{len(item.get('missing_abis', []))} |"
            )
    lines.extend(["", "## Operator Catalog", ""])
    lines.append(f"- Manifests loaded: `{len(report.get('operator_catalog', {}).get('manifests', []))}`")
    lines.append(f"- ABI entries: `{len(report.get('operator_catalog', {}).get('by_abi', {}))}`")
    lines.extend(["", "## CUDA Dependency Scan", ""])
    lines.append(f"- Status: `{report['dependency_scan']['status']}`")
    lines.append(f"- Targets scanned: `{len(report['dependency_scan']['targets'])}`")
    lines.append(f"- Forbidden matches: `{len(report['dependency_scan']['forbidden_matches'])}`")
    lines.extend(["", "## Limitations", ""])
    for item in report["limitations"]:
        lines.append(f"- {item}")
    if report["failures"]:
        lines.extend(["", "## Failures", ""])
        for failure in report["failures"]:
            lines.append(f"- {failure}")
    return "\n".join(lines) + "\n"


def _dedupe_paths(paths: list[Path]) -> list[Path]:
    seen: set[str] = set()
    unique: list[Path] = []
    for path in paths:
        key = os.fspath(path)
        if key in seen:
            continue
        seen.add(key)
        unique.append(path)
    return unique


if __name__ == "__main__":
    raise SystemExit(main())
