"""Kernel runner implementation for migrated operator tests."""

from __future__ import annotations

import json
import subprocess
import sys
import os
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from core.cli import build_common_parser, print_result_summary
from core.artifacts import prepare_artifact_bundle, sanitize_name
from builders.build_manager import prepare_kernel_build
from baseline_compare.registry import replay_backend_against_baseline
from core.baseline_runtime import platform_runtime_device, supported_backends, validate_runtime_device
from core.env import collect_environment_context
from core.manifest import ManifestCase, load_manifest
from core.platform_kernel_executor import get_platform_executor, normalize_platform_name
from core.report import render_template_file
from core.whitelist import load_whitelist
from perf import asr_scope
from perf.l1_benchmark import PerfSize, benchmark_module, module_case_ids, parse_perf_sizes, write_l1_artifacts
from perf.l2_benchmark import (
    DEFAULT_L2_SIZES,
    L2_SUPPORTED_MODULES,
    aggregate_module_records,
    benchmark_l2_module,
    write_l2_artifacts,
)
from perf.perf_timer import PerfTimerConfig
from runtime.runtime_context import initialize_runtime_context


TEMPLATES_DIR = Path(__file__).resolve().parents[1] / "templates"
RUNNER_ENTRY = Path(__file__).resolve().parents[2] / "run-kernel-test.py"
L1_CASE_WORKER_ENTRY = Path(__file__).resolve().parents[1] / "perf" / "l1_case_worker.py"
L2_CASE_WORKER_ENTRY = Path(__file__).resolve().parents[1] / "perf" / "l2_case_worker.py"


@dataclass(frozen=True)
class KernelExecutionRecord:
    case_id: str
    name: str
    legacy_family: str
    legacy_module: str
    status: str
    passed: int
    failed: int
    elapsed_seconds: float
    command: str
    reason: str = ""
    known_failure: bool = False
    input_ref: str = "-"
    output_ref: str = "-"
    result_text: str = "-"
    metadata: dict | None = None


def main(argv: list[str] | None = None) -> int:
    parser = build_common_parser("kernel", "Kaldi unified kernel-test runner")
    args = parser.parse_args(argv)
    platform_name = normalize_platform_name(args.platform)
    if args.output is not None and args.out_dir is None:
        args.out_dir = args.output
    elif args.output is not None and args.out_dir is not None and args.output.resolve() != args.out_dir.resolve():
        raise ValueError("--output and --out-dir point to different locations; use only one.")

    manifest = load_manifest(args.manifest)
    if manifest.metadata.get("scope") == "asr-test-gpu-operators":
        os.environ["KALDI_PERF_SCOPE"] = "asr-test"
        if args.perf_mode and args.perf_sizes:
            raise ValueError("Scoped manifest owns per-op dimensions; omit --perf-sizes to avoid invalid cross products")
    if manifest.kind != "kernel":
        raise ValueError(f"Kernel runner requires kind=kernel manifest: {manifest.source_path}")
    allowed_platforms = {normalize_platform_name(item) for item in manifest.platforms}
    if allowed_platforms and platform_name not in allowed_platforms:
        raise ValueError(
            f"Platform '{args.platform}' not allowed by manifest {manifest.name}: "
            f"{', '.join(manifest.platforms)}"
        )

    executor = get_platform_executor(platform_name)
    whitelist_path = Path(__file__).resolve().parents[2] / "whitelist.yaml"
    whitelist = load_whitelist(whitelist_path, platform=platform_name)
    skip_map = {item["case_id"]: item for item in whitelist.get("skip_cases", []) if isinstance(item, dict) and "case_id" in item}
    known_fail_map = {
        item["case_id"]: item for item in whitelist.get("known_failures", [])
        if isinstance(item, dict) and "case_id" in item
    }

    selected_cases = _select_cases(manifest.cases, args.module)
    if args.list_cases:
        print(f"[manifest] {manifest.name}")
        for case in selected_cases:
            family = case.metadata.get("legacy_family", manifest.metadata.get("legacy_family", "unit-test"))
            legacy_module = case.metadata.get("legacy_module", case.case_id)
            print(f"  - {case.case_id}: family={family} legacy_module={legacy_module}")
            if manifest.metadata.get("scope") == "asr-test-gpu-operators":
                operator = __import__(f"operators.{legacy_module}", fromlist=["*"])
                scoped_ids = module_case_ids(legacy_module)
                print(f"    scoped_case_count={len(scoped_ids)}")
                print("    scoped_cases=" + ",".join(scoped_ids))
                omitted = asr_scope.omitted_case_ids(legacy_module, operator)
                if omitted:
                    print("    omitted_cases=" + ",".join(omitted) + " reason=missing_generated_python_helper")
        return 0

    if args.run_id is None:
        args.run_id = _default_kernel_run_id(args.module)

    artifact_bundle = prepare_artifact_bundle(
        kind="kernel",
        platform_name=platform_name,
        manifest_name=manifest.name,
        out_dir=args.out_dir,
        run_id=args.run_id,
        report_name=args.report_name or (f"{args.perf_level}-perf-report.md" if args.perf_mode else None),
        summary_name=args.summary_name or (f"{args.perf_level}-summary.json" if args.perf_mode else None),
    )
    environment = collect_environment_context("kernel", platform_name, manifest.source_path)
    build_root = (args.build_root or (artifact_bundle.root / "build")).resolve()
    build_prep = prepare_kernel_build(
        platform_name=platform_name,
        manifest=manifest,
        selected_cases=selected_cases,
        build_root=build_root,
        build_mode="always" if args.force_rebuild else "auto",
        dry_run=args.dry_run,
        artifact_manifest_override=args.artifact_manifest,
    )
    build_prep.artifact_manifest["artifact_manifest_path"] = str(build_prep.artifact_manifest_path)
    # AOT build scripts may initialize CUDA in this interpreter while being
    # invoked by the build manager.  Restart after build so benchmark tensors
    # are created in a pristine CUDA context.  The child reuses the immutable
    # artifact manifest and skips the build phase.
    if args.perf_mode and platform_name in {"nvidia", "cuda"} and os.environ.get("KERNEL_RUNNER_REEXEC") != "1":
        child_argv = [sys.executable, str(RUNNER_ENTRY), *sys.argv[1:], "--artifact-manifest", str(build_prep.artifact_manifest_path)]
        child_env = dict(os.environ)
        child_env["KERNEL_RUNNER_REEXEC"] = "1"
        os.execve(sys.executable, child_argv, child_env)
    initialize_runtime_context(build_prep.artifact_manifest)
    # AOT preparation may load/warm up CUDA modules in-process.  Drain and
    # reset allocator state before correctness/performance adapters allocate
    # their first case tensors; otherwise a deferred CUDA 700 is reported at
    # the next torch allocation and obscures the originating module.

    if args.perf_mode:
        if args.perf_level == "l2":
            return _run_l2_perf_mode(args=args, manifest=manifest, selected_cases=selected_cases, platform_name=platform_name, executor=executor, artifact_bundle=artifact_bundle, build_prep=build_prep)
        return _run_l1_perf_mode(
            args=args,
            manifest=manifest,
            selected_cases=selected_cases,
            platform_name=platform_name,
            executor=executor,
            artifact_bundle=artifact_bundle,
            build_prep=build_prep,
        )

    isolate_cases = platform_name in {"ascend", "hygon"} and len(selected_cases) > 1

    records: list[KernelExecutionRecord] = []
    started_at = datetime.now(timezone.utc).astimezone()
    platform_preflight = executor.preflight()

    if not build_prep.ok and not args.dry_run:
        for case in selected_cases:
            records.append(
                KernelExecutionRecord(
                    case_id=case.case_id,
                    name=case.name,
                    legacy_family=_case_family(case, manifest.metadata),
                    legacy_module=_legacy_module(case),
                    status="build_failed",
                    passed=0,
                    failed=0,
                    elapsed_seconds=0.0,
                    command="",
                    reason=build_prep.reason or "kernel build preparation failed",
                    metadata={
                        "manifest_case": case.metadata,
                        "build": {
                            "status": build_prep.status,
                            "artifact_manifest": str(build_prep.artifact_manifest_path),
                        },
                    },
                )
            )
        finished_at = datetime.now(timezone.utc).astimezone()
        result = _summarize_records(
            records=records,
            platform_name=platform_name,
            manifest_name=manifest.name,
            manifest_path=manifest.source_path,
            run_id=artifact_bundle.root.name,
            whitelist=whitelist,
            started_at=started_at.isoformat(),
            finished_at=finished_at.isoformat(),
            profile_on=args.profile_on,
            profile_tool=args.profile_tool,
            profile_dir=args.profile_dir,
            requested_module=args.module,
            input_path=args.input,
            comparison_path=args.comparison,
            output_path=args.out_dir,
            build_prep=build_prep,
        )
        report_text = render_template_file(
            TEMPLATES_DIR / "kernel-report.md.j2",
            _build_report_context(result, environment, manifest.description),
        )
        artifact_bundle.report_path.write_text(report_text, encoding="utf-8")
        artifact_bundle.summary_path.write_text(
            json.dumps(
                {
                    "schema_version": "1.0",
                    "kind": "kernel",
                    "manifest": {
                        "name": manifest.name,
                        "path": str(manifest.source_path),
                        "description": manifest.description,
                        "platforms": list(manifest.platforms),
                        "tags": list(manifest.tags),
                        "metadata": manifest.metadata,
                    },
                    "run": result,
                    "environment": environment,
                    "cases": [record.__dict__ for record in records],
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print_result_summary(
            {
                "kind": "kernel",
                "platform": platform_name,
                "manifest_name": manifest.name,
                "run_id": artifact_bundle.root.name,
                "status": result["overall_status"],
                "case_count": result["totals"]["case_count"],
            },
            artifact_bundle.root,
        )
        return 1

    for case in selected_cases:
        if not case.enabled:
            records.append(
                KernelExecutionRecord(
                    case_id=case.case_id,
                    name=case.name,
                    legacy_family=_case_family(case, manifest.metadata),
                    legacy_module=_legacy_module(case),
                    status="disabled",
                    passed=0,
                    failed=0,
                    elapsed_seconds=0.0,
                    command="",
                    reason="disabled by manifest",
                    metadata=case.metadata,
                )
            )
            continue

        if case.case_id in skip_map:
            reason = str(skip_map[case.case_id].get("reason", "whitelisted skip"))
            records.append(
                KernelExecutionRecord(
                    case_id=case.case_id,
                    name=case.name,
                    legacy_family=_case_family(case, manifest.metadata),
                    legacy_module=_legacy_module(case),
                    status="skipped",
                    passed=0,
                    failed=0,
                    elapsed_seconds=0.0,
                    command="",
                    reason=reason,
                    metadata=case.metadata,
                )
            )
            continue

        if args.dry_run:
            records.append(
                KernelExecutionRecord(
                    case_id=case.case_id,
                    name=case.name,
                    legacy_family=_case_family(case, manifest.metadata),
                    legacy_module=_legacy_module(case),
                    status="planned",
                    passed=0,
                    failed=0,
                    elapsed_seconds=0.0,
                    command="",
                    reason="dry-run",
                    metadata=case.metadata,
                )
            )
            continue

        if not platform_preflight.get("ok", False):
            records.append(
                KernelExecutionRecord(
                    case_id=case.case_id,
                    name=case.name,
                    legacy_family=_case_family(case, manifest.metadata),
                    legacy_module=_legacy_module(case),
                    status="skipped",
                    passed=0,
                    failed=0,
                    elapsed_seconds=0.0,
                    command="",
                    reason=str(platform_preflight.get("reason", "platform unavailable")),
                    metadata=case.metadata,
                )
            )
            continue

        execution_context = _resolve_execution_context(platform_name, case, manifest.metadata, args.comparison)
        comparison_path = execution_context["comparison_path"]
        try:
            if isolate_cases:
                execution = _run_shared_kernel_case_subprocess(
                    case=case,
                    comparison_path=comparison_path,
                    backend=str(execution_context["backend"]),
                    runtime_device=str(execution_context["runtime_device"]),
                    platform_name=platform_name,
                    manifest_path=manifest.source_path,
                    out_dir=args.out_dir,
                    parent_run_id=args.run_id,
                    artifact_manifest_path=build_prep.artifact_manifest_path,
                    build_root=build_root,
                )
            else:
                execution = _run_shared_kernel_case(
                    case,
                    comparison_path,
                    backend=str(execution_context["backend"]),
                    runtime_device=str(execution_context["runtime_device"]),
                )
        except FileNotFoundError as exc:
            records.append(
                KernelExecutionRecord(
                    case_id=case.case_id,
                    name=case.name,
                    legacy_family=_case_family(case, manifest.metadata),
                    legacy_module=_legacy_module(case),
                    status="artifact_resolve_failed",
                    passed=0,
                    failed=0,
                    elapsed_seconds=0.0,
                    command="",
                    reason=str(exc),
                    metadata=case.metadata,
                )
            )
            continue
        except (ImportError, OSError) as exc:
            records.append(
                KernelExecutionRecord(
                    case_id=case.case_id,
                    name=case.name,
                    legacy_family=_case_family(case, manifest.metadata),
                    legacy_module=_legacy_module(case),
                    status="load_failed",
                    passed=0,
                    failed=0,
                    elapsed_seconds=0.0,
                    command="",
                    reason=str(exc),
                    metadata=case.metadata,
                )
            )
            continue
        except Exception as exc:
            records.append(
                KernelExecutionRecord(
                    case_id=case.case_id,
                    name=case.name,
                    legacy_family=_case_family(case, manifest.metadata),
                    legacy_module=_legacy_module(case),
                    status="replay_failed",
                    passed=0,
                    failed=0,
                    elapsed_seconds=0.0,
                    command="",
                    reason=str(exc),
                    metadata=case.metadata,
                )
            )
            continue
        status = execution["status"]
        if status == "failed" and case.case_id in known_fail_map:
            status = "known-failed"
        records.append(
            KernelExecutionRecord(
                case_id=case.case_id,
                name=case.name,
                legacy_family=execution["legacy_family"],
                legacy_module=execution["legacy_module"],
                status=status,
                passed=int(execution.get("passed", 0)),
                failed=int(execution.get("failed", 0)),
                elapsed_seconds=float(execution.get("elapsed_seconds", 0.0)),
                command=execution.get("command", ""),
                reason=execution.get("reason", ""),
                known_failure=case.case_id in known_fail_map,
                input_ref=execution.get("input_ref", "-"),
                output_ref=execution.get("output_ref", "-"),
                result_text=execution.get("result_text", status),
                metadata={
                    "manifest_case": case.metadata,
                    "execution_details": execution.get("details", {}),
                },
            )
        )

    finished_at = datetime.now(timezone.utc).astimezone()
    result = _summarize_records(
        records=records,
        platform_name=platform_name,
        manifest_name=manifest.name,
        manifest_path=manifest.source_path,
        run_id=artifact_bundle.root.name,
        whitelist=whitelist,
        started_at=started_at.isoformat(),
        finished_at=finished_at.isoformat(),
        profile_on=args.profile_on,
        profile_tool=args.profile_tool,
        profile_dir=args.profile_dir,
        requested_module=args.module,
        input_path=args.input,
        comparison_path=args.comparison,
        output_path=args.out_dir,
        build_prep=build_prep,
    )

    report_text = render_template_file(
        TEMPLATES_DIR / "kernel-report.md.j2",
        _build_report_context(result, environment, manifest.description),
    )
    artifact_bundle.report_path.write_text(report_text, encoding="utf-8")
    artifact_bundle.summary_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "kind": "kernel",
                "manifest": {
                    "name": manifest.name,
                    "path": str(manifest.source_path),
                    "description": manifest.description,
                    "platforms": list(manifest.platforms),
                    "tags": list(manifest.tags),
                    "metadata": manifest.metadata,
                },
                "run": result,
                "environment": environment,
                "cases": [record.__dict__ for record in records],
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print_result_summary(
        {
            "kind": "kernel",
            "platform": platform_name,
            "manifest_name": manifest.name,
            "run_id": artifact_bundle.root.name,
            "status": result["overall_status"],
            "case_count": result["totals"]["case_count"],
        },
        artifact_bundle.root,
    )
    return 0 if result["exit_code"] == 0 else 1


def _l1_worker_env(build_prep) -> dict[str, str]:
    env = dict(os.environ)
    env_section = build_prep.artifact_manifest.get("env", {}) if isinstance(build_prep.artifact_manifest, dict) else {}
    ld_paths = env_section.get("LD_LIBRARY_PATH", []) if isinstance(env_section, dict) else []
    if isinstance(ld_paths, list):
        env["LD_LIBRARY_PATH"] = ":".join([*[str(path) for path in ld_paths], env.get("LD_LIBRARY_PATH", "")])
    return env


def _l1_failed_worker_record(module_name: str, case_id: str, reason: str) -> dict:
    return {
        "module": module_name,
        "case_id": case_id,
        "description": case_id,
        "size": "-",
        "status": "failed",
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
        "judgment": "FAIL",
        "measurement_scope": "direct_operator",
    }


def _run_l1_cases_isolated(
    *,
    selected_cases: list[ManifestCase],
    platform_name: str,
    args,
    artifact_bundle,
    build_prep,
) -> list[dict]:
    """Run each L1 adapter case in a fresh subprocess on NVIDIA/H20.

    The direct benchmark is intentionally one adapter case per child.  CUDA
    asynchronous errors then cannot contaminate later tensor allocations or be
    attributed to the wrong module.  The parent only aggregates JSON records.
    """

    worker_root = artifact_bundle.root / "_l1_case_workers"
    worker_root.mkdir(parents=True, exist_ok=True)
    worker_env = _l1_worker_env(build_prep)
    records: list[dict] = []
    for manifest_case in selected_cases:
        module_name = _legacy_module(manifest_case)
        case_ids = module_case_ids(module_name)
        if not case_ids:
            records.append(_l1_failed_worker_record(module_name, manifest_case.case_id, "direct L1 adapter is not implemented for this module"))
            continue
        for index, case_id in enumerate(case_ids):
            output_path = worker_root / sanitize_name(module_name) / f"{index:03d}-{sanitize_name(case_id)}.json"
            command = [
                str(sys.executable),
                str(L1_CASE_WORKER_ENTRY),
                "--module", module_name,
                "--case-id", case_id,
                "--platform", platform_name,
                "--repeat", str(args.perf_repeat),
                "--warmup", str(args.perf_warmup),
                "--artifact-manifest", str(build_prep.artifact_manifest_path),
                "--output", str(output_path),
            ]
            if args.perf_sizes:
                command.extend(["--perf-sizes", args.perf_sizes])
            proc = subprocess.run(command, env=worker_env, capture_output=True, text=True, check=False)
            if proc.returncode != 0 or not output_path.exists():
                detail = (proc.stderr or proc.stdout).strip() or f"worker exit code {proc.returncode}"
                records.append(_l1_failed_worker_record(module_name, case_id, detail[:2000]))
                continue
            try:
                payload = json.loads(output_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                records.append(_l1_failed_worker_record(module_name, case_id, f"invalid worker JSON: {exc}"))
                continue
            if not isinstance(payload, list) or not payload:
                records.append(_l1_failed_worker_record(module_name, case_id, "worker returned no L1 record"))
                continue
            records.extend(payload)
    return records


def _run_l1_perf_mode(
    *,
    args,
    manifest,
    selected_cases: list[ManifestCase],
    platform_name: str,
    executor,
    artifact_bundle,
    build_prep,
) -> int:
    """Run the initial L1 direct microbenchmark adapters and write artifacts."""

    requested_sizes = parse_perf_sizes(args.perf_sizes)
    profiler = {
        "requested": bool(args.perf_profiler),
        "status": "not-run",
        "reason": "Profiler wrapping is available through perf_profiler.py; runner-level subprocess wrapping is deferred until all L1 adapters are available.",
    }
    if not build_prep.ok and not args.dry_run:
        records = [
            {
                "module": _legacy_module(case),
                "case_id": case.case_id,
                "description": case.name,
                "size": "-",
                "status": "failed",
                "reason": build_prep.reason or "kernel build preparation failed",
                "cuda_latency_ms": None,
                "triton_latency_ms": None,
                "cuda_p50_ms": None,
                "triton_p50_ms": None,
                "cuda_p99_ms": None,
                "triton_p99_ms": None,
                "cuda_thr_gelems_per_sec": None,
                "triton_thr_gelems_per_sec": None,
                "t_c_ratio": None,
                "judgment": "FAIL",
                "measurement_scope": "not_run",
            }
            for case in selected_cases
        ]
    elif args.dry_run:
        records = [
            {
                "module": _legacy_module(case), "case_id": case.case_id, "description": case.name, "size": "-",
                "status": "skipped", "reason": "dry-run", "cuda_latency_ms": None, "triton_latency_ms": None,
                "cuda_p50_ms": None, "triton_p50_ms": None, "cuda_p99_ms": None, "triton_p99_ms": None,
                "cuda_thr_gelems_per_sec": None, "triton_thr_gelems_per_sec": None, "t_c_ratio": None,
                "judgment": "NOT_COMPARABLE", "measurement_scope": "not_run",
            }
            for case in selected_cases
        ]
    else:
        preflight = executor.preflight()
        if not preflight.get("ok", False):
            records = [
                {
                    "module": _legacy_module(case), "case_id": case.case_id, "description": case.name, "size": "-",
                    "status": "skipped", "reason": str(preflight.get("reason", "platform unavailable")),
                    "cuda_latency_ms": None, "triton_latency_ms": None, "cuda_p50_ms": None, "triton_p50_ms": None,
                    "cuda_p99_ms": None, "triton_p99_ms": None, "cuda_thr_gelems_per_sec": None,
                    "triton_thr_gelems_per_sec": None, "t_c_ratio": None, "judgment": "NOT_COMPARABLE",
                    "measurement_scope": "not_run",
                }
                for case in selected_cases
            ]
        else:
            records = []
            if platform_name in {"nvidia", "cuda", "t-head", "hygon"}:
                records = _run_l1_cases_isolated(
                    selected_cases=selected_cases,
                    platform_name=platform_name,
                    args=args,
                    artifact_bundle=artifact_bundle,
                    build_prep=build_prep,
                )
            else:
                timer_config = PerfTimerConfig(
                    warmup_runs=args.perf_warmup,
                    repeat_runs=args.perf_repeat,
                    sync_device=platform_runtime_device(platform_name),
                )
                for case in selected_cases:
                    try:
                        records.extend(
                            benchmark_module(
                                _legacy_module(case),
                                platform_name=platform_name,
                                sizes=requested_sizes,
                                timer_config=timer_config,
                            )
                        )
                    except Exception as exc:  # noqa: BLE001 - keep one bad case from killing the whole L1 run
                        # Non-isolated platforms (mtt, ascend, ...) run the
                        # direct adapters in-process (the isolated-worker path
                        # is nvidia/t-head only), so an exception in a single
                        # adapter case must be recorded as that case's failure
                        # rather than aborting the entire collection run.
                        records.append(_l1_failed_worker_record(_legacy_module(case), case.case_id, str(exc)))

    summary = write_l1_artifacts(
        artifact_bundle.root,
        report_path=artifact_bundle.report_path,
        summary_path=artifact_bundle.summary_path,
        platform_name=platform_name,
        manifest_name=manifest.name,
        records=records,
        requested_sizes=requested_sizes,
        profiler=profiler,
    )
    print_result_summary(
        {
            "kind": "kernel-performance", "platform": platform_name, "manifest_name": manifest.name,
            "run_id": artifact_bundle.root.name, "status": summary["status"], "case_count": summary["totals"]["case_count"],
        },
        artifact_bundle.root,
    )
    return 1 if summary["status"] == "failed" else 0


def _run_l2_perf_mode(*, args, manifest, selected_cases, platform_name, executor, artifact_bundle, build_prep) -> int:
    sizes = parse_perf_sizes(args.perf_sizes) or DEFAULT_L2_SIZES
    if not build_prep.ok or args.dry_run or not executor.preflight().get("ok", False):
        records = aggregate_module_records([{ "module": _legacy_module(case), "size": "-", "status": "skipped", "reason": build_prep.reason or "dry-run or platform unavailable", "judgment": "NOT_COMPARABLE" } for case in selected_cases])
    elif platform_name in {"nvidia", "cuda", "t-head", "hygon"}:
        records = _run_l2_modules_isolated(
            selected_cases=selected_cases,
            platform_name=platform_name,
            args=args,
            artifact_bundle=artifact_bundle,
            build_prep=build_prep,
            sizes=sizes,
        )
    else:
        timer = PerfTimerConfig(
            warmup_runs=args.perf_warmup,
            repeat_runs=args.perf_repeat,
            sync_device=platform_runtime_device(platform_name),
        )
        records = []
        for case in selected_cases:
            module_name = _legacy_module(case)
            if module_name in L2_SUPPORTED_MODULES:
                records.extend(
                    benchmark_l2_module(
                        module_name,
                        sizes=sizes,
                        timer_config=timer,
                    )
                )
            else:
                records.append(
                    {
                        "module": module_name,
                        "workload": "-",
                        "case_id": "-",
                        "description": "no section-5 L2 workload is defined",
                        "status": "skipped",
                        "reason": "module is outside the approved L2 workload matrix",
                        "judgment": "NOT_COMPARABLE",
                        "comparison_status": "NOT_COMPARABLE",
                        "throughput_unit": "GElems/s",
                        "work_units": None,
                        "cuda_latency_ms": None,
                        "triton_latency_ms": None,
                        "cuda_samples_ms": [],
                        "triton_samples_ms": [],
                        "cuda_throughput": None,
                        "triton_throughput": None,
                        "t_c_ratio": None,
                    }
                )
    # ``records`` are case/workload-level for the new L2 protocol.  The
    # artifact writer performs the module aggregation while preserving every
    # raw sample in l2-detailed-results.json.
    summary = write_l2_artifacts(
        artifact_bundle.root,
        report_path=artifact_bundle.report_path,
        summary_path=artifact_bundle.summary_path,
        platform_name=platform_name,
        manifest_name=manifest.name,
        records=records,
        profiler={
            "requested": bool(args.perf_profiler or args.profile_on),
            "status": "not-run",
            "reason": "nsys is collected in the separate profiler pass; latency samples exclude profiler overhead",
        },
        environment=collect_environment_context("kernel-performance", platform_name, manifest.source_path),
        build_signature=build_prep.artifact_manifest,
    )
    print_result_summary({"kind": "kernel-performance", "platform": platform_name, "manifest_name": manifest.name, "run_id": artifact_bundle.root.name, "status": summary["status"], "case_count": summary["totals"]["workload_count"]}, artifact_bundle.root)
    return 1 if summary["status"] == "failed" and not args.perf_no_gate else 0


def _run_l2_modules_isolated(
    *,
    selected_cases: list[ManifestCase],
    platform_name: str,
    args,
    artifact_bundle,
    build_prep,
    sizes: tuple[PerfSize, ...],
) -> list[dict]:
    """Run one clean worker per L2 module, not per case x size.

    This keeps Triton JIT startup amortized and avoids the several-hour
    process-launch behavior of the previous L1-isolation implementation.
    """

    worker_root = artifact_bundle.root / "_l2_module_workers"
    worker_root.mkdir(parents=True, exist_ok=True)
    worker_env = _l1_worker_env(build_prep)
    modules: list[str] = []
    for manifest_case in selected_cases:
        module_name = _legacy_module(manifest_case)
        if module_name in L2_SUPPORTED_MODULES and module_name not in modules:
            modules.append(module_name)
    records: list[dict] = []
    for module_name in modules:
        if module_name == "lstm" and not asr_scope.enabled():
            for workload_name in (
                "lstm_256x512_forward",
                "lstm_2048x512_forward_backward",
                "lstm_8192x512_forward",
            ):
                output_path = worker_root / f"{sanitize_name(module_name)}-{sanitize_name(workload_name)}.json"
                command = [
                    str(sys.executable),
                    str(L2_CASE_WORKER_ENTRY),
                    "--module", module_name,
                    "--platform", platform_name,
                    "--repeat", str(args.perf_repeat),
                    "--warmup", str(args.perf_warmup),
                    "--workload", workload_name,
                    "--artifact-manifest", str(build_prep.artifact_manifest_path),
                    "--output", str(output_path),
                ]
                proc = subprocess.run(command, env=worker_env, capture_output=True, text=True, check=False)
                if proc.returncode != 0 or not output_path.exists():
                    detail = (proc.stderr or proc.stdout).strip() or f"worker exit code {proc.returncode}"
                    records.append(_l2_failed_worker_record(module_name, workload_name, detail))
                    continue
                try:
                    payload = json.loads(output_path.read_text(encoding="utf-8"))
                except json.JSONDecodeError as exc:
                    records.append(_l2_failed_worker_record(module_name, workload_name, f"invalid worker JSON: {exc}"))
                    continue
                if isinstance(payload, list):
                    records.extend(payload)
                else:
                    records.append(_l2_failed_worker_record(module_name, workload_name, "worker returned a non-list payload"))
            continue
        output_path = worker_root / f"{sanitize_name(module_name)}.json"
        command = [
            str(sys.executable),
            str(L2_CASE_WORKER_ENTRY),
            "--module", module_name,
            "--platform", platform_name,
            "--repeat", str(args.perf_repeat),
            "--warmup", str(args.perf_warmup),
            "--artifact-manifest", str(build_prep.artifact_manifest_path),
            "--output", str(output_path),
        ]
        if args.perf_sizes:
            command.extend(["--perf-sizes", args.perf_sizes])
        proc = subprocess.run(command, env=worker_env, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not output_path.exists():
            detail = (proc.stderr or proc.stdout).strip() or f"worker exit code {proc.returncode}"
            records.append(
                {
                    "module": module_name,
                    "workload": "-",
                    "case_id": "-",
                    "description": "L2 worker",
                    "status": "failed",
                    "reason": detail[:4000],
                    "judgment": "FAIL",
                    "comparison_status": "INCOMPLETE",
                    "throughput_unit": "GElems/s",
                    "work_units": 0,
                    "cuda_latency_ms": None,
                    "triton_latency_ms": None,
                    "cuda_samples_ms": [],
                    "triton_samples_ms": [],
                    "cuda_throughput": None,
                    "triton_throughput": None,
                    "t_c_ratio": None,
                }
            )
            continue
        try:
            payload = json.loads(output_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            records.append(
                {
                    "module": module_name,
                    "workload": "-",
                    "case_id": "-",
                    "description": "L2 worker",
                    "status": "failed",
                    "reason": f"invalid worker JSON: {exc}",
                    "judgment": "FAIL",
                    "comparison_status": "INCOMPLETE",
                    "throughput_unit": "GElems/s",
                    "work_units": 0,
                    "cuda_latency_ms": None,
                    "triton_latency_ms": None,
                    "cuda_samples_ms": [],
                    "triton_samples_ms": [],
                    "cuda_throughput": None,
                    "triton_throughput": None,
                    "t_c_ratio": None,
                }
            )
            continue
        if isinstance(payload, list):
            records.extend(payload)
        else:
            records.append(
                {
                    "module": module_name,
                    "workload": "-",
                    "case_id": "-",
                    "description": "L2 worker",
                    "status": "failed",
                    "reason": "worker returned a non-list payload",
                    "judgment": "FAIL",
                    "comparison_status": "INCOMPLETE",
                    "throughput_unit": "GElems/s",
                    "work_units": 0,
                    "cuda_latency_ms": None,
                    "triton_latency_ms": None,
                    "cuda_samples_ms": [],
                    "triton_samples_ms": [],
                    "cuda_throughput": None,
                    "triton_throughput": None,
                    "t_c_ratio": None,
                }
            )
    return records


def _l2_failed_worker_record(module_name: str, workload: str, reason: str) -> dict:
    return {
        "module": module_name,
        "workload": workload,
        "case_id": "-",
        "description": "L2 worker",
        "status": "failed",
        "reason": reason[:4000],
        "judgment": "FAIL",
        "comparison_status": "INCOMPLETE",
        "throughput_unit": "GElems/s",
        "work_units": 0,
        "cuda_latency_ms": None,
        "triton_latency_ms": None,
        "cuda_samples_ms": [],
        "cuda_throughput": None,
        "triton_throughput": None,
        "t_c_ratio": None,
    }


def _run_l2_cases_isolated(
    *,
    selected_cases: list[ManifestCase],
    platform_name: str,
    args,
    artifact_bundle,
    build_prep,
    sizes: tuple[PerfSize, ...],
) -> list[dict]:
    """Run L2 representative-size workloads in the same isolated-worker model as L1."""

    worker_root = artifact_bundle.root / "_l2_case_workers"
    worker_root.mkdir(parents=True, exist_ok=True)
    worker_env = _l1_worker_env(build_prep)
    l1_records: list[dict] = []
    for manifest_case in selected_cases:
        module_name = _legacy_module(manifest_case)
        case_ids = module_case_ids(module_name)
        if not case_ids:
            l1_records.append(_l1_failed_worker_record(module_name, manifest_case.case_id, "direct L1 adapter is not implemented for this module"))
            continue
        for case_id in case_ids:
            for size_index, size in enumerate(sizes):
                output_path = (
                    worker_root
                    / sanitize_name(module_name)
                    / f"{sanitize_name(case_id)}-{size_index:03d}-{sanitize_name(size.label)}.json"
                )
                command = [
                    str(sys.executable),
                    str(L1_CASE_WORKER_ENTRY),
                    "--module", module_name,
                    "--case-id", case_id,
                    "--platform", platform_name,
                    "--repeat", str(args.perf_repeat),
                    "--warmup", str(args.perf_warmup),
                    "--perf-sizes", size.label,
                    "--artifact-manifest", str(build_prep.artifact_manifest_path),
                    "--output", str(output_path),
                ]
                proc = subprocess.run(command, env=worker_env, capture_output=True, text=True, check=False)
                if proc.returncode != 0 or not output_path.exists():
                    detail = (proc.stderr or proc.stdout).strip() or f"worker exit code {proc.returncode}"
                    l1_records.append(_l1_failed_worker_record(module_name, case_id, detail[:2000]))
                    continue
                try:
                    payload = json.loads(output_path.read_text(encoding="utf-8"))
                except json.JSONDecodeError as exc:
                    l1_records.append(_l1_failed_worker_record(module_name, case_id, f"invalid worker JSON: {exc}"))
                    continue
                if not isinstance(payload, list) or not payload:
                    l1_records.append(_l1_failed_worker_record(module_name, case_id, "worker returned no L1 record"))
                    continue
                l1_records.extend(payload)
    return aggregate_module_records(l1_records)


def _default_kernel_run_id(module: str | None) -> str:
    label = sanitize_name(module or "all")
    stamp = datetime.now().strftime("%Y%m%d%H%M")
    return f"{label}_{stamp}"


def _select_cases(cases: tuple[ManifestCase, ...], module: str | None) -> list[ManifestCase]:
    if module in (None, "", "all"):
        return list(cases)

    selected = []
    for case in cases:
        legacy_module = str(case.metadata.get("legacy_module", case.case_id))
        covers = case.metadata.get("covers", [])
        if not isinstance(covers, (list, tuple, set)):
            covers = [covers]
        cover_matches = {str(item) for item in covers if item is not None}
        if case.case_id == module or legacy_module == module or module in cover_matches:
            selected.append(case)

    if not selected:
        available = sorted(
            {case.case_id for case in cases}
            | {str(case.metadata.get("legacy_module", case.case_id)) for case in cases}
            | {
                str(cover)
                for case in cases
                for cover in (case.metadata.get("covers", []) or [])
                if cover is not None
            }
        )
        raise ValueError(f"Unknown kernel module '{module}'. Available: {', '.join(available)}")
    return selected


def _run_shared_kernel_case(
    case: ManifestCase,
    comparison_path: Path,
    *,
    backend: str,
    runtime_device: str,
) -> dict:
    replay = replay_backend_against_baseline(
        case.case_id,
        comparison_path,
        backend=backend,
        runtime_device=runtime_device,
    )
    reason_parts = []
    for item in replay["case_results"]:
        status = "PASS" if item["passed"] else "FAIL"
        note = item.get("note", item.get("description", ""))
        reason_parts.append(f"{status} {item['id']} max_diff={item['max_diff']:.3e} {note}".strip())
    return {
        "legacy_family": "shared-baseline",
        "legacy_module": case.case_id,
        "status": replay["status"],
        "passed": replay["passed_count"],
        "failed": replay["failed_count"],
        "elapsed_seconds": 0.0,
        "command": (
            f"shared-baseline-replay --backend {backend} "
            f"--runtime-device {runtime_device} --comparison {comparison_path}"
        ),
        "reason": " | ".join(reason_parts)[:4000],
        "input_ref": str(comparison_path) + "::case-inputs",
        "output_ref": str(comparison_path) + "::case-expected",
        "result_text": f"{replay['passed_count']}/{replay['case_count']} passed",
        "details": {"case_results": replay["case_results"]},
    }


def _run_shared_kernel_case_subprocess(
    *,
    case: ManifestCase,
    comparison_path: Path,
    backend: str,
    runtime_device: str,
    platform_name: str,
    manifest_path: Path,
    out_dir: Path,
    parent_run_id: str,
    artifact_manifest_path: Path,
    build_root: Path,
) -> dict:
    child_root = out_dir / "_isolated_cases"
    child_run_id = f"{sanitize_name(parent_run_id)}__{sanitize_name(case.case_id)}"
    child_summary = child_root / platform_name / "kernel" / child_run_id / "kernel-summary.json"
    command = [
        str(Path(sys.executable).resolve()),
        str(RUNNER_ENTRY),
        "--platform",
        platform_name,
        "--manifest",
        str(manifest_path),
        "--module",
        case.case_id,
        "--out-dir",
        str(child_root),
        "--run-id",
        child_run_id,
        "--artifact-manifest",
        str(artifact_manifest_path),
        "--build-root",
        str(build_root),
        "--comparison",
        str(comparison_path),
    ]
    proc = subprocess.run(command, capture_output=True, text=True, check=False)
    if proc.returncode not in (0, 1):
        detail = (proc.stderr or proc.stdout).strip() or f"child exit code {proc.returncode}"
        raise RuntimeError(detail)
    if not child_summary.exists():
        detail = (proc.stderr or proc.stdout).strip() or "child summary missing"
        raise FileNotFoundError(detail)

    payload = json.loads(child_summary.read_text(encoding="utf-8"))
    records = payload.get("cases", [])
    if len(records) != 1:
        raise RuntimeError(f"unexpected child case count for {case.case_id}: {len(records)}")
    record = records[0]
    execution = {
        "legacy_family": record.get("legacy_family", "shared-baseline"),
        "legacy_module": record.get("legacy_module", case.case_id),
        "status": record.get("status", "failed"),
        "passed": int(record.get("passed", 0)),
        "failed": int(record.get("failed", 0)),
        "elapsed_seconds": float(record.get("elapsed_seconds", 0.0)),
        "command": record.get("command", ""),
        "reason": record.get("reason", ""),
        "input_ref": record.get("input_ref", "-"),
        "output_ref": record.get("output_ref", "-"),
        "result_text": record.get("result_text", record.get("status", "failed")),
        "details": (record.get("metadata") or {}).get("execution_details", {}),
    }
    return execution


def _resolve_comparison_path(
    case: ManifestCase,
    manifest_metadata: dict,
    explicit_path: Path | None,
) -> Path | None:
    if explicit_path is not None:
        return explicit_path
    comparison_policy = str(
        case.metadata.get("comparison_policy", manifest_metadata.get("comparison_policy", ""))
    ).strip()
    if comparison_policy != "shared-baseline":
        return None
    baseline_case_id = {
        "trace_diag": "trace_and_diag",
    }.get(case.case_id, case.case_id)
    default_bundle = Path(__file__).resolve().parents[2] / "cuda-baseline" / f"{baseline_case_id}_cuda"
    return default_bundle if default_bundle.exists() else None


def _resolve_execution_context(
    platform_name: str,
    case: ManifestCase,
    manifest_metadata: dict,
    explicit_comparison_path: Path | None,
) -> dict[str, object]:
    backend = str(case.metadata.get("backend", manifest_metadata.get("backend", "triton"))).strip() or "triton"
    if backend not in set(supported_backends()):
        supported = ", ".join(supported_backends())
        raise ValueError(
            f"Unsupported kernel backend '{backend}' for case '{case.case_id}'. Supported: {supported}"
        )

    runtime_device = str(
        case.metadata.get(
            "runtime_device",
            manifest_metadata.get("runtime_device", platform_runtime_device(platform_name)),
        )
    ).strip() or platform_runtime_device(platform_name)
    runtime_device = validate_runtime_device(backend, runtime_device)

    comparison_policy = str(
        case.metadata.get("comparison_policy", manifest_metadata.get("comparison_policy", ""))
    ).strip()
    if comparison_policy != "shared-baseline":
        raise ValueError(
            "Kernel tests must run through the shared baseline path. "
            f"Case '{case.case_id}' has comparison_policy='{comparison_policy or '-'}'."
        )

    comparison_path = _resolve_comparison_path(case, manifest_metadata, explicit_comparison_path)
    if comparison_path is None:
        raise ValueError(
            f"Shared baseline bundle missing for kernel case '{case.case_id}'. "
            "Provide --comparison or add the shared baseline bundle."
        )

    return {
        "backend": backend,
        "runtime_device": runtime_device,
        "comparison_path": comparison_path,
    }


def _case_family(case: ManifestCase, manifest_metadata: dict) -> str:
    return str(case.metadata.get("legacy_family", manifest_metadata.get("legacy_family", "unit-test")))


def _legacy_module(case: ManifestCase) -> str:
    return str(case.metadata.get("legacy_module", case.case_id))


def _summarize_records(
    *,
    records: list[KernelExecutionRecord],
    platform_name: str,
    manifest_name: str,
    manifest_path: Path,
    run_id: str,
    whitelist: dict,
    started_at: str,
    finished_at: str,
    profile_on: bool,
    profile_tool: str | None,
    profile_dir: Path | None,
    requested_module: str,
    input_path: Path | None,
    comparison_path: Path | None,
    output_path: Path | None,
    build_prep,
) -> dict:
    counter = Counter(record.status for record in records)
    totals = {
        "case_count": len(records),
        "passed_count": counter["passed"],
        "failed_count": counter["failed"],
        "known_failed_count": counter["known-failed"],
        "skipped_count": counter["skipped"] + counter["disabled"],
        "planned_count": counter["planned"],
        "disabled_count": counter["disabled"],
        "build_failed_count": counter["build_failed"],
        "artifact_resolve_failed_count": counter["artifact_resolve_failed"],
        "load_failed_count": counter["load_failed"],
        "replay_failed_count": counter["replay_failed"],
    }
    total_assertions = sum(record.passed + record.failed for record in records)
    overall_status = "passed"
    exit_code = 0
    if (
        totals["failed_count"] > 0
        or totals["build_failed_count"] > 0
        or totals["artifact_resolve_failed_count"] > 0
        or totals["load_failed_count"] > 0
        or totals["replay_failed_count"] > 0
    ):
        overall_status = "failed"
        exit_code = 1
    elif totals["passed_count"] == 0 and totals["skipped_count"] > 0:
        overall_status = "skipped"
    elif totals["planned_count"] > 0:
        overall_status = "planned"

    known_failure_ids = [record.case_id for record in records if record.status == "known-failed"]
    new_failure_ids = [record.case_id for record in records if record.status == "failed"]

    return {
        "suite_title": "Kernel Test Report",
        "platform": platform_name,
        "manifest_name": manifest_name,
        "manifest_path": str(manifest_path),
        "run_id": run_id,
        "started_at": started_at,
        "finished_at": finished_at,
        "overall_status": overall_status,
        "total_assertions": total_assertions,
        "totals": totals,
        "known_failure_ids": known_failure_ids,
        "new_failure_ids": new_failure_ids,
        "profile": {
            "enabled": profile_on,
            "tool": profile_tool,
            "dir": str(profile_dir) if profile_dir else None,
        },
        "input_path": str(input_path) if input_path else None,
        "comparison_path": str(comparison_path) if comparison_path else None,
        "output_path": str(output_path) if output_path else None,
        "kernel_cli": {
            "module": requested_module,
            "input": str(input_path) if input_path else None,
            "comparison": str(comparison_path) if comparison_path else None,
            "output": str(output_path) if output_path else None,
        },
        "build": {
            "status": build_prep.status,
            "reason": build_prep.reason,
            "root": str(build_prep.build_root),
            "build_plan_path": str(build_prep.build_plan_path),
            "build_signature_path": str(build_prep.build_signature_path),
            "artifact_manifest_path": str(build_prep.artifact_manifest_path),
            "commands": list(build_prep.command_log),
        },
        "whitelist": {
            "path": whitelist.get("path"),
            "skip_cases": whitelist.get("skip_cases", []),
            "known_failures": whitelist.get("known_failures", []),
        },
        "records": [record.__dict__ for record in records],
        "exit_code": exit_code,
    }


def _build_report_context(result: dict, environment: dict, manifest_description: str) -> dict[str, str]:
    record_rows = [
        "| Case ID | Name | Family | Legacy Module | Status | Passed | Failed | Elapsed(s) | Reason |",
        "|---|---|---|---|---|:---:|:---:|:---:|---|",
    ]
    if not result["records"]:
        record_rows.append("| - | - | - | - | - | - | - | - | - |")
    else:
        for record in result["records"]:
            reason = str(record.get("reason") or "-").replace("\n", " ")
            record_rows.append(
                f"| {record['case_id']} | {record['name']} | {record['legacy_family']} | "
                f"{record['legacy_module']} | {record['status']} | {record['passed']} | "
                f"{record['failed']} | {record['elapsed_seconds']:.1f} | {reason} |"
            )

    known_failures = result["known_failure_ids"] or ["none"]
    new_failures = result["new_failure_ids"] or ["none"]
    commands = [
        f"- `{record['command']}`"
        for record in result["records"]
        if record.get("command")
    ] or ["- none"]

    detail_rows = [
        "| 用例名称 | 输入 | 输出/基线 | 测试结果 | 说明 |",
        "|---|---|---|---|---|",
    ]
    for record in result["records"]:
        execution_details = (record.get("metadata") or {}).get("execution_details", {})
        case_results = execution_details.get("case_results", [])
        if case_results:
            for item in case_results:
                prefix = f"case::{item['id']}"
                input_keys = item.get("input_keys") or []
                if result["comparison_path"] and input_keys:
                    input_ref = ", ".join(f"{result['comparison_path']}::{prefix}::{key}" for key in input_keys)
                else:
                    input_ref = "-"
                output_key = item.get("expected_key", "expected")
                output_ref = f"{result['comparison_path']}::{prefix}::{output_key}" if result["comparison_path"] else "-"
                test_result = "PASS" if item["passed"] else "FAIL"
                note = item.get("note", f"max_diff={item['max_diff']:.3e}")
                detail_rows.append(
                    f"| {item['description']} | {input_ref} | {output_ref} | {test_result} | {note} |"
                )
        else:
            detail_rows.append(
                f"| {record['name']} | {record.get('input_ref', '-')} | {record.get('output_ref', '-')} | "
                f"{record.get('result_text', record['status'])} | {record['reason'] or '-'} |"
            )

    return {
        "run_id": result["run_id"],
        "platform": result["platform"],
        "manifest_name": result["manifest_name"],
        "manifest_path": result["manifest_path"],
        "manifest_description": manifest_description or "-",
        "started_at": result["started_at"],
        "finished_at": result["finished_at"],
        "generated_at": environment["generated_at"],
        "overall_status": result["overall_status"],
        "baseline_path": result["comparison_path"] or "-",
        "case_count": str(result["totals"]["case_count"]),
        "passed_count": str(result["totals"]["passed_count"]),
        "failed_count": str(result["totals"]["failed_count"]),
        "known_failed_count": str(result["totals"]["known_failed_count"]),
        "skipped_count": str(result["totals"]["skipped_count"]),
        "build_failed_count": str(result["totals"]["build_failed_count"]),
        "artifact_resolve_failed_count": str(result["totals"]["artifact_resolve_failed_count"]),
        "load_failed_count": str(result["totals"]["load_failed_count"]),
        "replay_failed_count": str(result["totals"]["replay_failed_count"]),
        "total_assertions": str(result["total_assertions"]),
        "known_failures": "\n".join(f"- {item}" for item in known_failures),
        "new_failures": "\n".join(f"- {item}" for item in new_failures),
        "command_list": "\n".join(commands),
        "record_rows": "\n".join(record_rows),
        "case_detail_rows": "\n".join(detail_rows),
        "profile_on": "yes" if result["profile"]["enabled"] else "no",
        "profile_tool": result["profile"]["tool"] or "-",
        "profile_dir": result["profile"]["dir"] or "-",
        "requested_module": result["kernel_cli"]["module"] or "all",
        "input_path": result["kernel_cli"]["input"] or "-",
        "comparison_path": result["kernel_cli"]["comparison"] or "-",
        "output_path": result["kernel_cli"]["output"] or "-",
        "hostname": environment["hostname"],
        "python_version": environment["python_version"],
        "os": environment["os"],
        "cwd": environment["cwd"],
    }


if __name__ == "__main__":
    raise SystemExit(main())
