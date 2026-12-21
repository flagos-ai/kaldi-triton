"""Profiler adapters and forbidden-call analyzers."""

from __future__ import annotations

import csv
import os
import re
import shutil
import shlex
import sqlite3
import subprocess
import time
from pathlib import Path


MARKER_PREFIX = "KALDI_TRITON_OP_EVIDENCE"

APPLICATION_FAILURE_PATTERNS = [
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


def run_with_optional_profile(
    command: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    timeout: int,
    stdout_path: Path,
    stderr_path: Path,
    profile_enabled: bool,
    profile_config: dict,
    profile_output_dir: Path,
) -> dict:
    if not profile_enabled:
        return _run_plain(command, cwd=cwd, env=env, timeout=timeout, stdout_path=stdout_path, stderr_path=stderr_path)

    tool = profile_config.get("tool", "none")
    if tool == "none":
        return _run_plain(command, cwd=cwd, env=env, timeout=timeout, stdout_path=stdout_path, stderr_path=stderr_path)
    if tool == "nsys":
        return _run_nsys(
            command,
            cwd=cwd,
            env=env,
            timeout=timeout,
            stdout_path=stdout_path,
            stderr_path=stderr_path,
            profile_config=profile_config,
            profile_output_dir=profile_output_dir,
        )
    if tool == "generic":
        return _run_generic(
            command,
            cwd=cwd,
            env=env,
            timeout=timeout,
            stdout_path=stdout_path,
            stderr_path=stderr_path,
            profile_config=profile_config,
            profile_output_dir=profile_output_dir,
        )
    if tool == "cnperf":
        return _run_cnperf(
            command,
            cwd=cwd,
            env=env,
            timeout=timeout,
            stdout_path=stdout_path,
            stderr_path=stderr_path,
            profile_config=profile_config,
            profile_output_dir=profile_output_dir,
        )
    if tool == "mupti":
        return _run_mupti(
            command,
            cwd=cwd,
            env=env,
            timeout=timeout,
            stdout_path=stdout_path,
            stderr_path=stderr_path,
            profile_config=profile_config,
            profile_output_dir=profile_output_dir,
        )
    raise ValueError(f"unsupported profile tool: {tool}")


def _run_plain(
    command: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    timeout: int,
    stdout_path: Path,
    stderr_path: Path,
) -> dict:
    start = time.time()
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    stderr_path.parent.mkdir(parents=True, exist_ok=True)
    with stdout_path.open("w", encoding="utf-8") as stdout_file, stderr_path.open("w", encoding="utf-8") as stderr_file:
        proc = subprocess.run(
            command,
            cwd=str(cwd),
            env=env,
            stdout=stdout_file,
            stderr=stderr_file,
            text=True,
            timeout=timeout,
            check=False,
        )
    return {
        "returncode": proc.returncode,
        "duration": time.time() - start,
        "profile": {
            "enabled": False,
            "tool": "none",
            "artifacts": [],
            "analysis": {
                "status": "disabled",
                "message": "profile disabled",
                "matches": []
            },
        },
    }


def _run_nsys(
    command: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    timeout: int,
    stdout_path: Path,
    stderr_path: Path,
    profile_config: dict,
    profile_output_dir: Path,
) -> dict:
    profile_output_dir.mkdir(parents=True, exist_ok=True)
    profile_stem = profile_output_dir / "profile"
    rep_path = profile_stem.with_suffix(".nsys-rep")

    nsys_command = [
        "nsys",
        "profile",
        "--force-overwrite=true",
        "--trace",
        profile_config.get("trace", "cuda,nvtx,osrt"),
    ]
    sample_mode = profile_config.get("sample", "")
    if sample_mode:
        nsys_command.extend(["--sample", str(sample_mode)])
    nsys_command.extend(["-o", str(profile_stem)])
    nsys_command.extend(command)

    start = time.time()
    with stdout_path.open("w", encoding="utf-8") as stdout_file, stderr_path.open("w", encoding="utf-8") as stderr_file:
        proc = subprocess.run(
            nsys_command,
            cwd=str(cwd),
            env=env,
            stdout=stdout_file,
            stderr=stderr_file,
            text=True,
            timeout=timeout,
            check=False,
        )

    artifacts = _collect_existing(
        [
            rep_path,
            rep_path.with_suffix(".sqlite"),
            profile_output_dir / "profile_cuda_api_sum_cuda_api_sum.csv",
            profile_output_dir / "profile_cuda_gpu_kern_sum_cuda_gpu_kern_sum.csv",
            profile_output_dir / "profile_nvtx_sum_nvtxsum.csv",
        ]
    )
    if rep_path.exists():
        artifacts.extend(_export_nsys_reports(rep_path, profile_stem, profile_output_dir, env))

    analysis = analyze_nsys(profile_output_dir, profile_config)
    return {
        "returncode": proc.returncode,
        "duration": time.time() - start,
        "profile": {
            "enabled": True,
            "tool": "nsys",
            "artifacts": [str(path) for path in _dedupe_paths(artifacts)],
            "analysis": analysis,
        },
    }


def _run_generic(
    command: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    timeout: int,
    stdout_path: Path,
    stderr_path: Path,
    profile_config: dict,
    profile_output_dir: Path,
) -> dict:
    template = profile_config.get("command_template", "").strip()
    if not template:
        raise ValueError("generic profile tool requires command_template")

    profile_output_dir.mkdir(parents=True, exist_ok=True)
    rendered = template.format(
        command=shlex.join(command),
        profile_output_dir=str(profile_output_dir),
        profile_stem=str(profile_output_dir / "profile"),
        cwd=str(cwd),
    )
    (profile_output_dir / "command.txt").write_text(rendered + "\n", encoding="utf-8")

    start = time.time()
    with stdout_path.open("w", encoding="utf-8") as stdout_file, stderr_path.open("w", encoding="utf-8") as stderr_file:
        proc = subprocess.run(
            ["bash", "-lc", rendered],
            cwd=str(cwd),
            env=env,
            stdout=stdout_file,
            stderr=stderr_file,
            text=True,
            timeout=timeout,
            check=False,
        )

    _copy_profile_log(stdout_path, profile_output_dir / "msprof.stdout.log")
    _copy_profile_log(stderr_path, profile_output_dir / "msprof.stderr.log")
    returncode = proc.returncode
    application_failure = _detect_application_failure([stdout_path, stderr_path])
    if (
        returncode != 0
        and not profile_config.get("require_ascend_runtime")
        and not profile_config.get("require_ascend_task")
        and not profile_config.get("require_thead_operator")
    ):
        rerun = _run_plain(
            command,
            cwd=cwd,
            env=env,
            timeout=timeout,
            stdout_path=stdout_path,
            stderr_path=stderr_path,
        )
        returncode = rerun["returncode"]
        application_failure = _detect_application_failure([stdout_path, stderr_path])
    _write_dependency_scan(profile_output_dir, command, cwd, env, profile_config)
    _write_symbol_scan(profile_output_dir, command, cwd, env, profile_config)
    analysis = analyze_generic(profile_output_dir, profile_config)
    if application_failure and analysis.get("status") != "fail":
        analysis = {
            "status": "fail",
            "message": "profiled application failed: " + application_failure["value"],
            "matches": [application_failure],
        }
    artifacts = [path for path in profile_output_dir.rglob("*") if path.is_file()]
    return {
        "returncode": returncode,
        "duration": time.time() - start,
        "profile": {
            "enabled": True,
            "tool": "generic",
            "artifacts": [str(path) for path in sorted(artifacts)],
            "analysis": analysis,
        },
    }


def _run_cnperf(
    command: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    timeout: int,
    stdout_path: Path,
    stderr_path: Path,
    profile_config: dict,
    profile_output_dir: Path,
) -> dict:
    profile_output_dir.mkdir(parents=True, exist_ok=True)
    report_path = profile_output_dir / "unit-test.cnperf-rep"
    cnperf_cli = Path(profile_config.get("cnperf_cli", "/usr/local/neuware/bin/cnperf-cli"))
    cnperf_options = [
        str(cnperf_cli),
        "record",
        "-f",
        "-o",
        str(report_path),
        "--device_task=kernel,memcpy,memset,notifier,host_func",
        "--device_task_mode",
        "detail",
        "--cndrv_backtrace",
        "all",
        "--os_runtime_api",
    ]
    if profile_config.get("cnperf_syscall"):
        cnperf_options.extend(["--syscall", "process_tree"])
    cnperf_command = [*cnperf_options, *command]

    (profile_output_dir / "command.txt").write_text(shlex.join(cnperf_command) + "\n", encoding="utf-8")
    start = time.time()
    try:
        with stdout_path.open("w", encoding="utf-8") as stdout_file, stderr_path.open("w", encoding="utf-8") as stderr_file:
            proc = subprocess.run(
                cnperf_command,
                cwd=str(cwd),
                env=env,
                stdout=stdout_file,
                stderr=stderr_file,
                text=True,
                timeout=timeout,
                check=False,
            )
        returncode = proc.returncode
    except OSError as exc:
        stderr_path.write_text(f"{type(exc).__name__}: {exc}\n", encoding="utf-8")
        returncode = 127

    _copy_profile_log(stdout_path, profile_output_dir / "stdout.log")
    _copy_profile_log(stderr_path, profile_output_dir / "stderr.log")
    _write_dependency_scan(profile_output_dir, command, cwd, env, profile_config)
    tool_failed = returncode != 0 and not _detect_application_failure([stdout_path, stderr_path])

    if report_path.exists():
        _export_cnperf_reports(report_path, profile_output_dir, cnperf_cli, env)

    analysis = analyze_cnperf(profile_output_dir, profile_config, tool_failed=tool_failed)
    artifacts = [path for path in profile_output_dir.rglob("*") if path.is_file()]
    return {
        "returncode": returncode,
        "duration": time.time() - start,
        "profile": {
            "enabled": True,
            "tool": "cnperf",
            "artifacts": [str(path) for path in sorted(artifacts)],
            "analysis": analysis,
        },
    }


def _run_mupti(
    command: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    timeout: int,
    stdout_path: Path,
    stderr_path: Path,
    profile_config: dict,
    profile_output_dir: Path,
) -> dict:
    profile_output_dir.mkdir(parents=True, exist_ok=True)
    profile_env = dict(env)
    if profile_config.get("ld_debug_libs", True):
        profile_env["LD_DEBUG"] = "libs"
    (profile_output_dir / "command.txt").write_text(shlex.join(command) + "\n", encoding="utf-8")
    _write_mupti_version(profile_output_dir, profile_config, profile_env)

    start = time.time()
    with stdout_path.open("w", encoding="utf-8") as stdout_file, stderr_path.open("w", encoding="utf-8") as stderr_file:
        proc = subprocess.run(
            command,
            cwd=str(cwd),
            env=profile_env,
            stdout=stdout_file,
            stderr=stderr_file,
            text=True,
            timeout=timeout,
            check=False,
        )

    _copy_profile_log(stdout_path, profile_output_dir / "stdout.log")
    _copy_profile_log(stderr_path, profile_output_dir / "stderr.log")
    _write_dependency_scan(profile_output_dir, command, cwd, env, profile_config)
    _write_symbol_scan(profile_output_dir, command, cwd, env, profile_config)
    application_failure = _detect_application_failure([stdout_path, stderr_path])
    analysis = analyze_mupti(profile_output_dir, profile_config)
    if application_failure and analysis.get("status") != "fail":
        analysis = {
            "status": "fail",
            "message": "profiled application failed: " + application_failure["value"],
            "matches": [application_failure],
            "musa_evidence": analysis.get("musa_evidence", {}),
            "failure_reasons": ["application_failure"],
        }
    artifacts = [path for path in profile_output_dir.rglob("*") if path.is_file()]
    return {
        "returncode": proc.returncode,
        "duration": time.time() - start,
        "profile": {
            "enabled": True,
            "tool": "mupti",
            "artifacts": [str(path) for path in sorted(artifacts)],
            "analysis": analysis,
        },
    }


def _write_mupti_version(profile_output_dir: Path, profile_config: dict, env: dict[str, str]) -> None:
    tool = profile_config.get(
        "mupti_version",
        "/opt/musa-sdk/MUSA_Toolkits_4.3.6/musa_toolkits_4.3.6/bin/MUPTI_version",
    )
    output_path = profile_output_dir / "mupti_version.txt"
    command = [str(tool)]
    if not Path(tool).exists():
        output_path.write_text(f"MUPTI_version not found: {tool}\n", encoding="utf-8")
        return
    try:
        proc = subprocess.run(
            command,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        output_path.write_text(f"{type(exc).__name__}: {exc}\n", encoding="utf-8")
        return
    output_path.write_text(proc.stdout + proc.stderr, encoding="utf-8")


def _export_cnperf_reports(report_path: Path, profile_output_dir: Path, cnperf_cli: Path, env: dict[str, str]) -> None:
    commands = [
        ([str(cnperf_cli), "info", str(report_path)], profile_output_dir / "cnperf-info.txt"),
        ([str(cnperf_cli), "report", "--csv", "-f", "-o", str(profile_output_dir / "report-csv"), str(report_path)], None),
        ([str(cnperf_cli), "kernel", "--csv", "-f", "-o", str(profile_output_dir / "kernel-csv"), str(report_path)], None),
    ]
    for command, output_path in commands:
        try:
            proc = subprocess.run(
                command,
                cwd=str(profile_output_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=300,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            if output_path is not None:
                output_path.write_text(f"{type(exc).__name__}: {exc}\n", encoding="utf-8")
            continue
        if output_path is not None:
            output_path.write_text(proc.stdout + proc.stderr, encoding="utf-8")


def _detect_application_failure(paths: list[Path]) -> dict | None:
    for path in paths:
        if not path.is_file():
            continue
        try:
            lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError:
            continue
        for line_no, line in enumerate(lines, start=1):
            for pattern in APPLICATION_FAILURE_PATTERNS:
                if pattern.search(line):
                    return {
                        "file": str(path),
                        "line": line_no,
                        "value": line.strip(),
                        "pattern": pattern.pattern,
                    }
    return None


def _export_nsys_reports(rep_path: Path, profile_stem: Path, profile_output_dir: Path, env: dict[str, str]) -> list[Path]:
    artifacts: list[Path] = []
    sqlite_output = profile_stem
    export_commands = [
        [
            "nsys",
            "export",
            "--type",
            "sqlite",
            "--force-overwrite=true",
            "--output",
            str(sqlite_output),
            str(rep_path),
        ],
        [
            "nsys",
            "stats",
            "--report",
            "nvtxsum",
            "--format",
            "csv",
            "--force-export=true",
            "--output",
            str(profile_output_dir / "profile_nvtx_sum"),
            str(rep_path),
        ],
        [
            "nsys",
            "stats",
            "--report",
            "cuda_api_sum",
            "--format",
            "csv",
            "--force-export=true",
            "--output",
            str(profile_output_dir / "profile_cuda_api_sum"),
            str(rep_path),
        ],
        [
            "nsys",
            "stats",
            "--report",
            "cuda_gpu_kern_sum",
            "--format",
            "csv",
            "--force-export=true",
            "--output",
            str(profile_output_dir / "profile_cuda_gpu_kern_sum"),
            str(rep_path),
        ],
    ]

    for cmd in export_commands:
        subprocess.run(
            cmd,
            cwd=str(profile_output_dir),
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            text=True,
            check=False,
        )

    artifacts.extend(path for path in profile_output_dir.glob("*.sqlite"))
    artifacts.extend(path for path in profile_output_dir.glob("*.csv"))
    return artifacts


def analyze_nsys(profile_output_dir: Path, profile_config: dict) -> dict:
    patterns = _compile_patterns(profile_config.get("forbidden_patterns", []))
    if not patterns:
        return {
            "status": "pass",
            "message": "no forbidden profile patterns configured for this platform",
            "matches": [],
        }

    matches: list[dict] = []
    csv_paths = sorted(profile_output_dir.glob("*cuda_api_sum*.csv")) + sorted(profile_output_dir.glob("*cuda_gpu_kern_sum*.csv"))
    if not csv_paths:
        return {
            "status": "warn",
            "message": "nsys artifacts missing analyzable csv reports",
            "matches": [],
        }

    for csv_path in csv_paths:
        with csv_path.open("r", encoding="utf-8", errors="ignore") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                name = (row.get("Name") or "").strip()
                if not name:
                    continue
                for pattern in patterns:
                    if pattern.search(name):
                        matches.append(
                            {
                                "file": str(csv_path),
                                "value": name,
                                "pattern": pattern.pattern,
                            }
                        )
                        break

    sqlite_matches = _scan_nsys_runtime_sqlite(profile_output_dir, patterns)
    matches.extend(sqlite_matches)

    if matches:
        return {
            "status": "fail",
            "message": "forbidden CUDA-related calls detected in nsys profile",
            "matches": matches,
        }
    return {
        "status": "pass",
        "message": "nsys profile does not contain forbidden CUDA-related calls",
        "matches": [],
    }


def _scan_nsys_runtime_sqlite(profile_output_dir: Path, patterns: list[re.Pattern[str]]) -> list[dict]:
    results: list[dict] = []
    sqlite_paths = sorted(profile_output_dir.glob("*.sqlite"))
    for sqlite_path in sqlite_paths:
        try:
            conn = sqlite3.connect(str(sqlite_path))
        except sqlite3.Error:
            continue
        try:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT s.value
                FROM CUPTI_ACTIVITY_KIND_RUNTIME AS runtime
                JOIN StringIds AS s
                  ON runtime.nameId = s.id
                """
            )
            for (value,) in cursor.fetchall():
                text = str(value or "")
                for pattern in patterns:
                    if pattern.search(text):
                        results.append(
                            {
                                "file": str(sqlite_path),
                                "value": text,
                                "pattern": pattern.pattern,
                            }
                        )
                        break
        except sqlite3.Error:
            continue
        finally:
            conn.close()
    return results


def analyze_generic(profile_output_dir: Path, profile_config: dict) -> dict:
    if profile_config.get("platform") == "t-head":
        return _analyze_thead_profile(profile_output_dir, profile_config)

    patterns = _compile_patterns(profile_config.get("forbidden_patterns", []))
    if profile_config.get("platform") == "hygon":
        patterns = [
            re.compile(r"(?<![a-z0-9_])libcuda(?![a-z0-9_])", re.IGNORECASE),
            re.compile(r"(?<![a-z0-9_])libcudart(?![a-z0-9_])", re.IGNORECASE),
            re.compile(r"(?<![a-z0-9_])cublas(?![a-z0-9_])", re.IGNORECASE),
            re.compile(r"(?<![a-z0-9_])cusolver(?![a-z0-9_])", re.IGNORECASE),
            re.compile(r"(?<![a-z0-9_])cusparse(?![a-z0-9_])", re.IGNORECASE),
            re.compile(r"(?<![a-z0-9_])curand(?![a-z0-9_])", re.IGNORECASE),
            re.compile(r"(?<![a-z0-9_])cufft(?![a-z0-9_])", re.IGNORECASE),
            re.compile(r"(?<![a-z0-9_])cupti(?![a-z0-9_])", re.IGNORECASE),
            re.compile(r"(?<![a-z0-9_])nvrtc(?![a-z0-9_])", re.IGNORECASE),
            re.compile(r"(?<![a-z0-9_])nvidia(?![a-z0-9_])", re.IGNORECASE),
        ]
    ascend_mode = bool(profile_config.get("require_ascend_runtime") or profile_config.get("require_ascend_task"))
    if not patterns:
        if ascend_mode:
            return _analyze_ascend_profile(profile_output_dir, [], profile_config)
        return {
            "status": "pass",
            "message": "no forbidden profile patterns configured for this platform",
            "matches": [],
        }

    globs = profile_config.get("artifact_globs", ["**/*.log", "**/*.txt", "**/*.csv", "**/*.json"])
    files: list[Path] = []
    for glob_expr in globs:
        files.extend(profile_output_dir.glob(glob_expr))
    files.extend(profile_output_dir.glob("**/*.db"))
    files.extend(profile_output_dir.glob("**/*.sqlite"))
    files = _dedupe_paths([path for path in files if path.is_file()])
    if not files:
        return {
            "status": "warn",
            "message": "generic profile completed but no analyzable artifacts were found",
            "matches": [],
        }

    matches: list[dict] = []
    for path in files:
        try:
            content = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for line_no, line in enumerate(content.splitlines(), start=1):
            for pattern in patterns:
                if pattern.search(line):
                    matches.append(
                        {
                            "file": str(path),
                            "line": line_no,
                            "value": line.strip(),
                            "pattern": pattern.pattern,
                        }
                    )
                    break

    if matches:
        return {
            "status": "fail",
            "message": "forbidden CUDA-related calls detected in generic profile artifacts",
            "matches": matches,
        }
    if ascend_mode:
        return _analyze_ascend_profile(profile_output_dir, files, profile_config)
    return {
        "status": "pass",
        "message": "generic profile artifacts do not contain forbidden CUDA-related calls",
        "matches": [],
    }


def analyze_cnperf(profile_output_dir: Path, profile_config: dict, *, tool_failed: bool = False) -> dict:
    files = [path for path in profile_output_dir.rglob("*") if path.is_file()]
    text_files = [
        path for path in files
        if path.suffix.lower() in {".log", ".txt", ".csv", ".json"} or path.name == "dependency_scan.txt"
    ]
    report_exists = any(path.suffix == ".cnperf-rep" for path in files)
    kernel_csv = [path for path in files if path.name.lower() == "kernelstatistics.csv"]
    function_csv = [path for path in files if path.name.lower() == "functionstatistics.csv"]

    forbidden_matches = _scan_forbidden_cuda_refs(text_files)
    fallback_hits = _scan_text_patterns(
        text_files,
        [
            re.compile(r"Running on CPU", re.IGNORECASE),
            re.compile(r"No CUDA GPU detected", re.IGNORECASE),
            re.compile(r"\bcpu[_ -]?fallback\b", re.IGNORECASE),
        ],
        max_matches=20,
    )
    marker_hits = _scan_text_patterns(text_files, [re.compile(MARKER_PREFIX)], max_matches=50)
    mlu_kernel_hits = _scan_mlu_kernel_hits(kernel_csv or text_files)
    runtime_hits = _scan_text_patterns(
        function_csv + text_files,
        [
            re.compile(r"\bcnrt[A-Za-z0-9_]*\b"),
            re.compile(r"\bcnInvokeKernel\b"),
            re.compile(r"\bcnMemcpy[A-Za-z0-9_]*\b"),
        ],
        max_matches=20,
    )

    evidence = {
        "report_exists": report_exists,
        "kernel_csv": [str(path) for path in kernel_csv],
        "function_csv": [str(path) for path in function_csv],
        "marker_hits": marker_hits,
        "mlu_kernel_hits": mlu_kernel_hits,
        "runtime_hits": runtime_hits,
        "forbidden_cuda_matches": forbidden_matches,
        "fallback_hits": fallback_hits,
    }
    require_operator = bool(profile_config.get("require_cambricon_operator"))

    failures: list[str] = []
    if tool_failed:
        failures.append("profile_tool_failed")
    if not report_exists or not kernel_csv:
        failures.append("missing_profile_artifact")
    if forbidden_matches:
        failures.append("forbidden_cuda_dependency")
    if fallback_hits:
        failures.append("cpu_fallback_detected")
    if require_operator and not marker_hits:
        failures.append("missing_kaldi_operator_marker")
    if require_operator and not mlu_kernel_hits:
        failures.append("missing_mlu_kernel_task")

    if failures:
        return {
            "status": "fail",
            "message": ",".join(failures),
            "matches": forbidden_matches + fallback_hits,
            "cambricon_evidence": evidence,
            "failure_reasons": failures,
        }
    return {
        "status": "pass",
        "message": "CNPerf profile contains required Cambricon operator evidence",
        "matches": [],
        "cambricon_evidence": evidence,
        "failure_reasons": [],
    }


def analyze_mupti(profile_output_dir: Path, profile_config: dict) -> dict:
    files = [path for path in profile_output_dir.rglob("*") if path.is_file()]
    text_files = [
        path for path in files
        if path.suffix.lower() in {".log", ".txt", ".csv", ".json"} or path.name in {"dependency_scan.txt", "symbol_scan.txt"}
    ]

    forbidden_matches = _scan_forbidden_cuda_refs(text_files)
    fallback_hits = _scan_text_patterns(
        text_files,
        [
            re.compile(r"Running on CPU", re.IGNORECASE),
            re.compile(r"No CUDA GPU detected", re.IGNORECASE),
            re.compile(r"\bcpu[_ -]?fallback\b", re.IGNORECASE),
        ],
        max_matches=20,
    )
    marker_hits = _scan_text_patterns(text_files, [re.compile(MARKER_PREFIX)], max_matches=50)
    runtime_hits = _scan_text_patterns(
        text_files,
        [
            re.compile(r"\blibmusart\.so", re.IGNORECASE),
            re.compile(r"\blibmusa\.so", re.IGNORECASE),
            re.compile(r"\bmusa(?:Malloc|Free|Memcpy|Memset|Stream|Event|Device|Get|Launch)[A-Za-z0-9_]*\b"),
            re.compile(r"\bmu(?:LaunchKernel|ModuleLoadData|ModuleGetFunction)\b"),
        ],
        max_matches=50,
    )
    kernel_hits = _scan_text_patterns(
        text_files,
        [
            re.compile(r"\btriton_[A-Za-z0-9_]*\b"),
            re.compile(r"\bmuLaunchKernel\b"),
            re.compile(r"\.mubin\b", re.IGNORECASE),
            re.compile(r"triton_gpu\.target\s*=\s*\"musa:31\"", re.IGNORECASE),
        ],
        max_matches=50,
    )
    loaded_artifact_hits = _scan_text_patterns(
        text_files,
        [
            re.compile(r"calling init: .*triton_.*\.so", re.IGNORECASE),
            re.compile(r"calling init: .*libmusa(?:rt)?\.so", re.IGNORECASE),
        ],
        max_matches=50,
    )

    evidence = {
        "marker_hits": marker_hits,
        "runtime_hits": runtime_hits,
        "kernel_hits": kernel_hits,
        "loaded_artifact_hits": loaded_artifact_hits,
        "forbidden_cuda_matches": forbidden_matches,
        "fallback_hits": fallback_hits,
    }
    require_operator = bool(profile_config.get("require_musa_operator"))

    failures: list[str] = []
    if forbidden_matches:
        failures.append("forbidden_cuda_dependency")
    if fallback_hits:
        failures.append("cpu_fallback_detected")
    if not runtime_hits:
        failures.append("missing_musa_runtime_evidence")
    if require_operator and not (marker_hits or kernel_hits):
        failures.append("missing_musa_kernel_or_launch_evidence")

    if failures:
        return {
            "status": "fail",
            "message": ",".join(failures),
            "matches": forbidden_matches + fallback_hits,
            "musa_evidence": evidence,
            "failure_reasons": failures,
        }
    message = "MUPTI profile artifacts contain MUSA runtime evidence"
    if require_operator:
        message = "MUPTI profile artifacts contain MUSA runtime and Triton operator evidence"
    return {
        "status": "pass",
        "message": message,
        "matches": [],
        "musa_evidence": evidence,
        "failure_reasons": [],
    }


def _analyze_ascend_profile(profile_output_dir: Path, files: list[Path], profile_config: dict) -> dict:
    if not files:
        files = [path for path in profile_output_dir.rglob("*") if path.is_file()]
    csv_files = [path for path in files if path.suffix.lower() == ".csv"]
    db_files = [path for path in files if path.suffix.lower() in {".db", ".sqlite"}]
    text_files = [path for path in files if path.suffix.lower() in {".log", ".txt", ".csv"}]

    matches: list[dict] = []
    runtime_hits = _scan_text_patterns(
        text_files,
        [
            re.compile(r"\bacl[A-Za-z0-9_]*\b", re.IGNORECASE),
            re.compile(r"runtime\s*api", re.IGNORECASE),
        ],
        max_matches=20,
    )
    task_hits = _scan_text_patterns(
        text_files,
        [
            re.compile(r"AI_(?:CORE|VECTOR_CORE)", re.IGNORECASE),
            re.compile(r"\btask[_ -]?time\b", re.IGNORECASE),
            re.compile(r"\bkernel\b", re.IGNORECASE),
        ],
        max_matches=20,
    )
    fallback_hits = _scan_text_patterns(
        text_files,
        [
            re.compile(r"Running on CPU", re.IGNORECASE),
            re.compile(r"No CUDA GPU detected", re.IGNORECASE),
        ],
        max_matches=20,
    )
    matches.extend(fallback_hits)

    api_csv = [path for path in csv_files if "api_statistic" in path.name.lower()]
    task_csv = [path for path in csv_files if "task_time" in path.name.lower()]
    runtime_db = [path for path in db_files if "runtime" in path.name.lower()]
    ascend_task_db = [
        path for path in db_files
        if (
            "task" in path.name.lower()
            or "ascend" in path.name.lower()
            or path.name.lower() in {"time.db", "op_counter.db"}
        )
    ]

    has_runtime = bool(runtime_hits or api_csv or runtime_db)
    has_task = bool(task_hits or task_csv or ascend_task_db)
    has_db = bool(runtime_db or ascend_task_db)

    evidence = {
        "api_csv": [str(path) for path in api_csv[:20]],
        "task_csv": [str(path) for path in task_csv[:20]],
        "runtime_db": [str(path) for path in runtime_db[:20]],
        "ascend_task_db": [str(path) for path in ascend_task_db[:20]],
        "runtime_hits": runtime_hits[:20],
        "task_hits": task_hits[:20],
    }

    if fallback_hits:
        return {
            "status": "fail",
            "message": "profile output indicates CPU/GPU-fallback execution, not Ascend operator evidence",
            "matches": matches,
            "ascend_evidence": evidence,
        }
    missing: list[str] = []
    if profile_config.get("require_ascend_runtime") and not has_runtime:
        missing.append("ACL runtime/API evidence")
    if profile_config.get("require_ascend_task") and not has_task:
        missing.append("Ascend task/kernel evidence")
    if missing:
        return {
            "status": "fail",
            "message": "missing " + " and ".join(missing),
            "matches": matches,
            "ascend_evidence": evidence,
        }
    message = "Ascend profile contains ACL/runtime and task evidence"
    if not has_db:
        message += "; runtime/task db artifact not found"
    return {
        "status": "pass",
        "message": message,
        "matches": [],
        "ascend_evidence": evidence,
    }


def _analyze_thead_profile(profile_output_dir: Path, profile_config: dict) -> dict:
    files = [path for path in profile_output_dir.rglob("*") if path.is_file()]
    text_files = [
        path for path in files
        if path.suffix.lower() in {".log", ".txt", ".csv", ".json"} or path.name in {"dependency_scan.txt", "symbol_scan.txt"}
    ]
    evidence_text_files = [path for path in text_files if path.name != "command.txt"]

    dependency_evidence = _scan_thead_dependency_refs(text_files)
    forbidden_matches = dependency_evidence["forbidden"]
    fallback_hits = _scan_text_patterns(
        evidence_text_files,
        [
            re.compile(r"Running on CPU", re.IGNORECASE),
            re.compile(r"No CUDA GPU detected", re.IGNORECASE),
            re.compile(r"\bcpu[_ -]?fallback\b", re.IGNORECASE),
        ],
        max_matches=20,
    )
    marker_hits = _scan_text_patterns(evidence_text_files, [re.compile(MARKER_PREFIX)], max_matches=50)
    runtime_hits = _scan_text_patterns(
        evidence_text_files,
        [
            re.compile(r"\bhggc[A-Za-z0-9_]*\b", re.IGNORECASE),
            re.compile(r"\bhgtx[A-Za-z0-9_]*\b", re.IGNORECASE),
            re.compile(r"\bppu[A-Za-z0-9_]*\b", re.IGNORECASE),
            re.compile(r"/usr/local/PPU_SDK/CUDA_SDK/.*/libcuda\.so", re.IGNORECASE),
            re.compile(r"\bAC[A-Za-z0-9_]*\b"),
        ],
        max_matches=50,
    )
    kernel_hits = _scan_text_patterns(
        evidence_text_files,
        [
            re.compile(r"\btriton_[A-Za-z0-9_]*\b", re.IGNORECASE),
            re.compile(r"\b[A-Za-z0-9_]*kernel[A-Za-z0-9_]*\b", re.IGNORECASE),
        ],
        max_matches=50,
    )
    hggc_kernel_trace = _scan_thead_hggc_kernel_trace(profile_output_dir)
    loaded_artifact_hits = _scan_text_patterns(
        evidence_text_files,
        [
            re.compile(r"calling init: .*triton_.*\.so", re.IGNORECASE),
            re.compile(r"\btriton_[A-Za-z0-9_]*\.so\b", re.IGNORECASE),
        ],
        max_matches=50,
    )

    evidence = {
        "marker_hits": marker_hits,
        "runtime_hits": runtime_hits,
        "kernel_hits": kernel_hits,
        "hggc_kernel_trace": hggc_kernel_trace,
        "loaded_artifact_hits": loaded_artifact_hits,
        "forbidden_dependency_matches": forbidden_matches,
        "allowed_ppu_sdk_cuda_compat_dependencies": dependency_evidence["allowed_ppu_sdk_cuda_compat"],
        "warning_ppu_sdk_cuda_compat_dependencies": dependency_evidence["warnings"],
        "fallback_hits": fallback_hits,
    }
    require_operator = bool(profile_config.get("require_thead_operator"))

    failures: list[str] = []
    if forbidden_matches:
        failures.append("forbidden_non_ppu_sdk_cuda_or_nvidia_dependency")
    if fallback_hits:
        failures.append("cpu_fallback_detected")
    if not runtime_hits:
        failures.append("missing_hggc_runtime_evidence")
    if require_operator and not marker_hits:
        failures.append("missing_kaldi_operator_marker")
    if require_operator and not loaded_artifact_hits:
        failures.append("missing_thead_generated_artifact_evidence")
    if require_operator and not hggc_kernel_trace["valid"]:
        failures.append("missing_hggc_ppu_kernel_trace")

    if failures:
        return {
            "status": "fail",
            "message": ",".join(failures),
            "matches": forbidden_matches + fallback_hits,
            "thead_evidence": evidence,
            "failure_reasons": failures,
        }
    message = "T-Head profile artifacts contain HGGC runtime evidence and no forbidden external CUDA/NVIDIA dependency"
    if require_operator:
        message = "T-Head profile artifacts contain HGGC runtime, generated artifact, and PPU kernel evidence"
    return {
        "status": "pass",
        "message": message,
        "matches": [],
        "thead_evidence": evidence,
        "failure_reasons": [],
    }


def _scan_text_patterns(files: list[Path], patterns: list[re.Pattern[str]], *, max_matches: int) -> list[dict]:
    matches: list[dict] = []
    for path in files:
        if len(matches) >= max_matches:
            break
        try:
            content = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for line_no, line in enumerate(content.splitlines(), start=1):
            for pattern in patterns:
                if pattern.search(line):
                    matches.append(
                        {
                            "file": str(path),
                            "line": line_no,
                            "value": line.strip(),
                            "pattern": pattern.pattern,
                        }
                    )
                    break
            if len(matches) >= max_matches:
                break
    return matches


def _scan_forbidden_cuda_refs(files: list[Path]) -> list[dict]:
    patterns = [
        re.compile(r"(?<![a-z0-9_])cuda(?!_decoder|decoder|[a-z0-9_])", re.IGNORECASE),
        re.compile(r"(?<![a-z0-9_])cudart(?![a-z0-9_])", re.IGNORECASE),
        re.compile(r"(?<![a-z0-9_])libcuda(?![a-z0-9_])", re.IGNORECASE),
        re.compile(r"(?<![a-z0-9_])nvidia(?![a-z0-9_])", re.IGNORECASE),
        re.compile(r"(?<![a-z0-9_])cublas(?![a-z0-9_])", re.IGNORECASE),
        re.compile(r"(?<![a-z0-9_])cusolver(?![a-z0-9_])", re.IGNORECASE),
        re.compile(r"(?<![a-z0-9_])cusparse(?![a-z0-9_])", re.IGNORECASE),
        re.compile(r"(?<![a-z0-9_])curand(?![a-z0-9_])", re.IGNORECASE),
        re.compile(r"(?<![a-z0-9_])cufft(?![a-z0-9_])", re.IGNORECASE),
        re.compile(r"(?<![a-z0-9_])cupti(?![a-z0-9_])", re.IGNORECASE),
        re.compile(r"(?<![a-z0-9_])nvrtc(?![a-z0-9_])", re.IGNORECASE),
    ]
    return _scan_text_patterns(files, patterns, max_matches=50)


def _scan_thead_forbidden_refs(files: list[Path]) -> list[dict]:
    return _scan_thead_dependency_refs(files)["forbidden"]


def _scan_thead_dependency_refs(files: list[Path]) -> dict:
    compat_lib_pattern = re.compile(
        r"(?<![a-z0-9_])"
        r"(libcuda|libcudart|cublas|cusolver|cusparse|curand|cufft|cupti|nvrtc)"
        r"(?:\.so(?:\.\d+)*)?"
        r"(?![a-z0-9_])",
        re.IGNORECASE,
    )
    ppu_sdk_path_pattern = re.compile(r"/usr/local/PPU_SDK/CUDA_SDK/[^ \t\n:;)]*", re.IGNORECASE)
    external_vendor_pattern = re.compile(
        r"(/usr/local/cuda(?:-[^/ \t\n:;)]*)?/|/usr/lib(?:64)?/[^ \t\n:;)]*nvidia|"
        r"/opt/nvidia/|\blibnvidia[A-Za-z0-9_.-]*\b)",
        re.IGNORECASE,
    )

    forbidden: list[dict] = []
    allowed: list[dict] = []
    warnings: list[dict] = []

    for path in files:
        try:
            content = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        allowed_lib_names = {
            _thead_compat_lib_key(match.group(0))
            for line in content.splitlines()
            if ppu_sdk_path_pattern.search(line)
            for match in compat_lib_pattern.finditer(line)
        }
        for line_no, line in enumerate(content.splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            vendor_match = external_vendor_pattern.search(stripped)
            if vendor_match and not ppu_sdk_path_pattern.search(stripped):
                forbidden.append(
                    {
                        "file": str(path),
                        "line": line_no,
                        "value": stripped,
                        "pattern": external_vendor_pattern.pattern,
                    }
                )
                if len(forbidden) >= 50:
                    return {
                        "forbidden": forbidden,
                        "allowed_ppu_sdk_cuda_compat": allowed[:50],
                        "warnings": warnings[:50],
                    }
                continue
            for match in compat_lib_pattern.finditer(stripped):
                lib_key = _thead_compat_lib_key(match.group(0))
                hit = {
                    "file": str(path),
                    "line": line_no,
                    "value": stripped,
                    "pattern": compat_lib_pattern.pattern,
                }
                if ppu_sdk_path_pattern.search(stripped) or lib_key in allowed_lib_names:
                    allowed.append(hit)
                    if lib_key not in {"libcuda", "libcudart"}:
                        warnings.append(hit)
                    break
                forbidden.append(hit)
                break

    return {
        "forbidden": forbidden[:50],
        "allowed_ppu_sdk_cuda_compat": allowed[:50],
        "warnings": warnings[:50],
    }


def _thead_compat_lib_key(value: str) -> str:
    lowered = value.lower()
    for prefix in ("libcuda", "libcudart", "cublas", "cusolver", "cusparse", "curand", "cufft", "cupti", "nvrtc"):
        if lowered.startswith(prefix):
            return prefix
    return lowered


def _scan_thead_hggc_kernel_trace(profile_output_dir: Path) -> dict:
    trace_paths = _dedupe_paths(
        [profile_output_dir / "hggc_ppu_kern_sum.txt"]
        + sorted(profile_output_dir.glob("hggc_ppu_kern_sum*"))
        + sorted(profile_output_dir.glob("*hggc_ppu_kern_sum*.csv"))
    )
    existing_paths = [path for path in trace_paths if path.exists() and path.is_file()]
    if not existing_paths:
        return {
            "valid": False,
            "state": "missing",
            "file": str(profile_output_dir / "hggc_ppu_kern_sum.txt"),
            "hits": [],
        }
    unreadable: list[str] = []
    no_trace_paths: list[str] = []
    empty_paths: list[str] = []
    all_hits: list[dict] = []
    for trace_path in existing_paths:
        result = _scan_thead_hggc_kernel_trace_file(trace_path)
        if result["valid"]:
            all_hits.extend(result["hits"])
            return {
                "valid": True,
                "state": "has_kernel_trace",
                "file": result["file"],
                "files": [str(path) for path in existing_paths],
                "hits": all_hits[:50],
            }
        state = result.get("state", "")
        if state.startswith("unreadable"):
            unreadable.append(result["file"])
        elif state == "no_kernel_trace":
            no_trace_paths.append(result["file"])
        else:
            empty_paths.append(result["file"])
    state = "no_kernel_trace" if no_trace_paths else ("unreadable" if unreadable else "empty")
    return {
        "valid": False,
        "state": state,
        "file": str(existing_paths[0]),
        "files": [str(path) for path in existing_paths],
        "hits": [],
    }


def _scan_thead_hggc_kernel_trace_file(trace_path: Path) -> dict:
    try:
        content = trace_path.read_text(encoding="utf-8", errors="ignore")
    except OSError as exc:
        return {
            "valid": False,
            "state": f"unreadable:{type(exc).__name__}",
            "file": str(trace_path),
            "hits": [],
        }
    if re.search(r"No HGGC kernel trace available|No .*kernel trace|No .*trace available", content, re.IGNORECASE):
        return {
            "valid": False,
            "state": "no_kernel_trace",
            "file": str(trace_path),
            "hits": [],
        }
    lines = [
        line.strip()
        for line in content.splitlines()
        if line.strip() and not line.lstrip().startswith("Row#")
    ]
    hits = [
        {
            "file": str(trace_path),
            "line": line_no,
            "value": line.strip(),
            "pattern": "non-empty hggc_ppu_kern_sum row",
        }
        for line_no, line in enumerate(content.splitlines(), start=1)
        if line.strip() and not line.lstrip().startswith("Row#")
    ][:50]
    return {
        "valid": bool(lines),
        "state": "has_kernel_trace" if lines else "empty",
        "file": str(trace_path),
        "hits": hits,
    }


def _scan_mlu_kernel_hits(files: list[Path]) -> list[dict]:
    patterns = [
        re.compile(r"\btriton_[A-Za-z0-9_]*\b", re.IGNORECASE),
        re.compile(r"\b[A-Za-z0-9]+_[A-Za-z0-9_]*kernel[A-Za-z0-9_]*\b", re.IGNORECASE),
        re.compile(r"\bcnInvokeKernel\b", re.IGNORECASE),
    ]
    hits = _scan_text_patterns(files, patterns, max_matches=50)
    return [
        hit for hit in hits
        if not re.search(r"\b(cnrt|cnMemcpy|cnMalloc|cnFree|cnQueue)\b", hit.get("value", ""), re.IGNORECASE)
    ]


def _copy_profile_log(source: Path, destination: Path) -> None:
    try:
        if source.exists():
            shutil.copyfile(source, destination)
    except OSError:
        return


def _write_dependency_scan(
    profile_output_dir: Path,
    command: list[str],
    cwd: Path,
    env: dict[str, str],
    profile_config: dict,
) -> None:
    scan_path = profile_output_dir / "dependency_scan.txt"
    targets = _dependency_scan_targets(command, cwd, env, profile_config)
    with scan_path.open("w", encoding="utf-8") as handle:
        for target in targets:
            handle.write(f"## {target}\n")
            for tool_command in (["ldd", str(target)], ["readelf", "-d", str(target)]):
                handle.write("$ " + shlex.join(tool_command) + "\n")
                try:
                    proc = subprocess.run(
                        tool_command,
                        cwd=str(cwd),
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=60,
                        check=False,
                    )
                except (OSError, subprocess.TimeoutExpired) as exc:
                    handle.write(f"{type(exc).__name__}: {exc}\n\n")
                    continue
                handle.write(proc.stdout)
                handle.write(proc.stderr)
                handle.write("\n")


def _write_symbol_scan(
    profile_output_dir: Path,
    command: list[str],
    cwd: Path,
    env: dict[str, str],
    profile_config: dict,
) -> None:
    scan_path = profile_output_dir / "symbol_scan.txt"
    targets = _dependency_scan_targets(command, cwd, env, profile_config)
    with scan_path.open("w", encoding="utf-8") as handle:
        for target in targets:
            handle.write(f"## {target}\n")
            tool_command = ["nm", "-D", str(target)]
            handle.write("$ " + shlex.join(tool_command) + "\n")
            try:
                proc = subprocess.run(
                    tool_command,
                    cwd=str(cwd),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=False,
                )
            except (OSError, subprocess.TimeoutExpired) as exc:
                handle.write(f"{type(exc).__name__}: {exc}\n\n")
                continue
            for line in (proc.stdout + proc.stderr).splitlines():
                if re.search(r"hggc|hgtx|ppu|musa|muLaunch|triton|cuda|cublas|cusolver|cusparse|curand|cufft|cupti|nvrtc|nvidia", line, re.IGNORECASE):
                    handle.write(line + "\n")
            handle.write("\n")


def _dependency_scan_targets(command: list[str], cwd: Path, env: dict[str, str], profile_config: dict) -> list[Path]:
    targets: list[Path] = []
    if command:
        executable = Path(command[0])
        if not executable.is_absolute():
            executable = cwd / executable
        if executable.exists():
            targets.append(executable.resolve())
    for glob_expr in profile_config.get("dependency_scan_globs", []):
        for path in cwd.glob(glob_expr):
            if path.is_file():
                targets.append(path.resolve())
    ld_paths = [Path(path) for path in env.get("LD_LIBRARY_PATH", "").split(":") if path]
    for directory in ld_paths:
        for name in (
            "libkaldi-base.so",
            "libkaldi-cudamatrix.so",
            "libkaldi-accel.so",
            "libascendcl.so",
            "libcnrt.so",
            "libmusa.so",
            "libmusa.so.1",
            "libmusart.so",
            "libmusart.so.4",
        ):
            path = directory / name
            if path.exists():
                targets.append(path.resolve())
    src_root = cwd.parent
    for rel_path in ("cudamatrix/libkaldi-cudamatrix.so", "accel/libkaldi-accel.so"):
        path = src_root / rel_path
        if path.exists():
            targets.append(path.resolve())
    generated_root = src_root / "triton" / "generated"
    if generated_root.exists():
        targets.extend(path.resolve() for path in generated_root.rglob("*.so"))
    return _dedupe_paths(targets)


def _compile_patterns(patterns: list[str]) -> list[re.Pattern[str]]:
    return [re.compile(pattern, re.IGNORECASE) for pattern in patterns if pattern]


def _collect_existing(paths: list[Path]) -> list[Path]:
    return [path for path in paths if path.exists()]


def _dedupe_paths(paths: list[Path]) -> list[Path]:
    unique: list[Path] = []
    seen: set[str] = set()
    for path in paths:
        key = os.fspath(path)
        if key in seen:
            continue
        seen.add(key)
        unique.append(path)
    return unique
