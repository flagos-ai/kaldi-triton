"""Runner for official Kaldi system-level unit tests."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from .bootstrap import build_backend_env, build_platform_env
from .makefile_discovery import discover_modules
from .manifest import (
    default_manifest_path,
    expected_failure_reason,
    load_manifest,
    merge_profile_settings,
    module_requirement_reason,
    module_skip_reason,
)
from .profiler import run_with_optional_profile
from .report import write_reports
from .whitelist import load_whitelist


SRC_ROOT = Path(__file__).resolve().parents[5]
TRITON_TESTS_ROOT = Path(__file__).resolve().parents[3]
OUTPUT_ROOT = TRITON_TESTS_ROOT / "output"

KNOWN_ACCELERATOR_PLATFORMS = {
    "ascend",
    "cambricon",
    "hygon",
    "mtt",
    "nvidia",
    "t-head",
}

PLATFORM_FAMILY_ALIASES = {
    "bw1000-amd-gfx936": "hygon",
    "cnnl": "cambricon",
    "cnrt": "cambricon",
    "hip": "hygon",
    "mlu": "cambricon",
    "moore-threads": "mtt",
    "moore_threads": "mtt",
    "musa": "mtt",
    "musa-s5000": "mtt",
    "ppu": "t-head",
    "rocm": "hygon",
    "thead": "t-head",
}

RUNTIME_ALIASES = {
    "cann": "acl",
    "cnnl": "cnrt",
    "cuda-compatible": "hggc",
    "rocm": "hip",
}

EXPECTED_RUNTIME_BY_PLATFORM = {
    "ascend": {"acl"},
    "cambricon": {"cnrt"},
    "hygon": {"hip"},
    "mtt": {"musa"},
    "nvidia": {"cuda"},
    "t-head": {"hggc"},
}

NVIDIA_TRITON_INCOMPATIBLE_RE = re.compile(
    r"PyRun_|PyImport_|PyObject|PyErr_|PyGILState|Py_Initialize|"
    r"torch_npu|torch[.]npu|(^|[^A-Za-z0-9_])npu_|_npu|NPU|"
    r"Ascend|ASCEND|aclnn|aclrt",
    re.MULTILINE,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Kaldi upstream official unit tests discovered from Makefile TESTFILES.",
    )
    parser.add_argument(
        "--suite",
        default=str(default_manifest_path()),
        help="Path to the manifest JSON. Defaults to kaldi-official-make-test.json.",
    )
    parser.add_argument(
        "--python-executable",
        default=None,
        help="Restart the runner with the specified Python executable before platform bootstrap.",
    )
    parser.add_argument(
        "--platform",
        default=os.environ.get("KALDI_TEST_PLATFORM", "unknown"),
        help="Logical platform name, used for output path and profile rules.",
    )
    parser.add_argument(
        "--backend",
        choices=["cuda", "triton"],
        default=None,
        help="Override runtime backend selection. Applies after platform defaults.",
    )
    parser.add_argument(
        "--mode",
        choices=["default", "opensource-cuda-baseline"],
        default="default",
        help="Convenience preset. 'opensource-cuda-baseline' forces the official tests onto Kaldi's native CUDA path.",
    )
    parser.add_argument(
        "--src-root",
        default=str(SRC_ROOT),
        help="Kaldi src root. Defaults to kaldi/src.",
    )
    parser.add_argument(
        "--module",
        action="append",
        default=[],
        help="Only run selected module(s). Can be repeated.",
    )
    parser.add_argument(
        "--test",
        action="append",
        default=[],
        help="Only run selected test(s). Accepts test-name or module:test-name. Can be repeated.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List discovered upstream tests after manifest filtering, then exit.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Resolve the execution plan without building or running tests.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=1800,
        help="Per-test timeout in seconds. Default: 1800.",
    )
    parser.add_argument(
        "--make-jobs",
        type=int,
        default=1,
        help="Parallelism for 'make test_compile'. Default: 1.",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=None,
        help="Number of unprofiled warmup executions per test. Defaults to manifest performance.warmup.",
    )
    parser.add_argument(
        "--repeat",
        type=int,
        default=None,
        help="Number of measured executions per test. Defaults to manifest performance.repeat.",
    )
    parser.add_argument(
        "--force-rebuild",
        action="store_true",
        help="Force 'make test_compile' to rebuild targets with -B before running tests.",
    )
    parser.add_argument(
        "--output-root",
        default=None,
        help="Override output root. Defaults to src/triton/tests/output/<platform>/unit-test.",
    )
    parser.add_argument(
        "--whitelist",
        default=None,
        help="Path to whitelist YAML/JSON. Defaults to src/triton/tests/unit-test/whitelist.yaml.",
    )
    parser.add_argument(
        "--profile-on",
        action="store_true",
        help="Enable profile collection before each official test executable runs.",
    )
    parser.add_argument(
        "--profile-tool",
        choices=["none", "nsys", "generic", "cnperf", "mupti"],
        default=None,
        help="Override profile tool.",
    )
    parser.add_argument(
        "--profile-dir",
        default=None,
        help="Optional root directory for profile artifacts.",
    )
    parser.add_argument(
        "--profile-command-template",
        default=None,
        help="Shell template for generic profiler. Supports {command}, {profile_output_dir}, {profile_stem}, {cwd}.",
    )
    parser.add_argument(
        "--cnperf-cli",
        default=None,
        help="Path to cnperf-cli when --profile-tool cnperf is used.",
    )
    parser.add_argument(
        "--cnperf-syscall",
        action="store_true",
        help="Enable cnperf syscall process_tree collection; may require elevated privileges.",
    )
    parser.add_argument(
        "--profile-forbid-regex",
        action="append",
        default=[],
        help="Additional forbidden regex for profile analysis. Can be repeated.",
    )
    parser.add_argument(
        "--force-accelerator-argv",
        action="store_true",
        help="Append accelerator-selecting argv to official tests that declare compatible options.",
    )
    parser.add_argument(
        "--test-arg",
        action="append",
        default=[],
        help=(
            "Append argv to selected test executables. Accepts ARG for all tests, "
            "test-name:ARG, or module:test-name:ARG. Can be repeated."
        ),
    )
    parser.add_argument(
        "--env",
        action="append",
        default=[],
        help="Extra environment assignment KEY=VALUE. Can be repeated.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    manifest = load_manifest(Path(args.suite))
    platform = _normalize_platform(args.platform)
    try:
        backend_name = _resolve_backend_name(args.mode, args.backend, platform)
    except ValueError as exc:
        parser.error(str(exc))
    extra_env = _parse_env_assignments(args.env)
    backend_env_override = extra_env.get("KALDI_KERNEL_BACKEND")
    if backend_env_override is not None and backend_env_override != backend_name:
        parser.error("KALDI_KERNEL_BACKEND from --env must match the selected backend")
    src_root = Path(args.src_root).resolve()
    output_root = _resolve_output_root(args.output_root, platform)
    whitelist = load_whitelist(_resolve_whitelist_path(args.whitelist), platform=platform)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = output_root / run_id
    artifacts_root = run_dir / "artifacts"
    profile_root_override = Path(args.profile_dir).resolve() if args.profile_dir else None
    build_facts = _read_kaldi_build_facts(src_root)
    build_fact_validation = _validate_kaldi_build_facts(build_facts, platform)

    module_names = args.module or manifest.get("module_roots", [])
    modules = discover_modules(src_root, module_names)
    selected = _plan_execution(modules, manifest, platform, src_root, args.test)
    if not isinstance(manifest.get("frozen_tests"), dict):
        selected = _order_selected_by_make_dependencies(selected, src_root)
    else:
        selected = _order_selected_by_frozen_manifest(selected, manifest)
    selected.extend(_missing_requested_module_entries(args.module, modules, src_root))
    performance = manifest.get("performance", {})
    warmup_count = max(0, int(args.warmup if args.warmup is not None else performance.get("warmup", 0)))
    repeat_count = max(1, int(args.repeat if args.repeat is not None else performance.get("repeat", 1)))

    if args.list or args.dry_run:
        _print_plan(
            selected,
            explicit_test_args=args.test_arg,
            force_accelerator_argv=args.force_accelerator_argv,
        )
        if not build_fact_validation["ok"]:
            print(f"[NOT_CONFIGURED] {build_fact_validation['message']}", file=sys.stderr)
        return 0

    env = os.environ.copy()
    env.pop("MAKEFLAGS", None)
    env.update(build_platform_env(platform, src_root))
    env.update(build_backend_env(backend_name, platform, src_root))
    env.update(extra_env)
    _prepend_env_paths(env, "LD_LIBRARY_PATH", _kaldi_runtime_library_paths(src_root))
    env.setdefault("KALDI_ACCELERATOR_PLATFORM", platform)
    runtime_name = str(build_facts.get("accelerator_runtime", ""))
    if runtime_name:
        env.setdefault("KALDI_ACCELERATOR_RUNTIME", runtime_name)
    execution_metadata = _build_execution_metadata(
        requested_platform=platform,
        requested_backend=backend_name,
        build_facts=build_facts,
        build_fact_validation=build_fact_validation,
        env=env,
    )
    profile_config = merge_profile_settings(manifest, platform)
    profile_config["platform"] = platform
    if args.profile_tool is not None:
        profile_config["tool"] = args.profile_tool
    if args.profile_command_template is not None:
        profile_config["command_template"] = args.profile_command_template
    if args.cnperf_cli is not None:
        profile_config["cnperf_cli"] = args.cnperf_cli
    if args.cnperf_syscall:
        profile_config["cnperf_syscall"] = True
    if args.profile_forbid_regex:
        profile_config["forbidden_patterns"] = list(profile_config.get("forbidden_patterns", [])) + list(args.profile_forbid_regex)

    results: list[dict] = []
    if not build_fact_validation["ok"]:
        results = _build_not_configured_results(selected, build_fact_validation["message"], build_facts)
        summary = _build_summary(
            manifest=manifest,
            platform=platform,
            src_root=src_root,
            run_dir=run_dir,
            mode=args.mode,
            backend=backend_name,
            profile_enabled=args.profile_on,
            profile_tool=str(profile_config.get("tool", "none")),
            whitelist=whitelist,
            results=results,
            build_facts=build_facts,
            execution_metadata=execution_metadata,
        )
        report_paths = write_reports(run_dir, summary)
        _print_summary(summary, report_paths)
        return 1

    aot_ok, aot_note, aot_stdout, aot_stderr = _ensure_nvidia_generated_shared_libs(
        src_root,
        env,
        artifacts_root / "_aot",
        platform,
        backend_name,
    )
    if not aot_ok:
        for module_entry in selected:
            for test_name in module_entry["tests"]:
                results.append(
                    _build_result(
                        module=module_entry["module"],
                        test=test_name,
                        status="build_failed",
                        note=aot_note,
                        duration=0.0,
                        stdout=str(aot_stdout),
                        stderr=str(aot_stderr),
                        profile_status="disabled",
                        profile_matches=[],
                        command=[],
                        profile_artifacts=[],
                        profile_analysis={},
                    )
                )
        summary = _build_summary(
            manifest=manifest,
            platform=platform,
            src_root=src_root,
            run_dir=run_dir,
            mode=args.mode,
            backend=backend_name,
            profile_enabled=args.profile_on,
            profile_tool=str(profile_config.get("tool", "none")),
            whitelist=whitelist,
            results=results,
            build_facts=build_facts,
            execution_metadata=execution_metadata,
        )
        report_paths = write_reports(run_dir, summary)
        _print_summary(summary, report_paths)
        return 1

    prebuilt_modules: set[str] = set()
    for module_entry in selected:
        module_name = module_entry["module"]
        if module_entry["status"] != "ready":
            for test_name in module_entry["tests"]:
                results.append(
                    _build_result(
                        module=module_name,
                        test=test_name,
                        status=module_entry["status"],
                        note=module_entry["note"],
                        duration=0.0,
                        stdout="",
                        stderr="",
                        profile_status="disabled",
                        profile_matches=[],
                        command=[],
                        profile_artifacts=[],
                        profile_analysis={},
                    )
                )
            continue

        module_build_dir = artifacts_root / module_name / "_build"
        dep_ok, dep_note, dep_stdout, dep_stderr = _ensure_make_dependencies_built(
            module_entry,
            env,
            args.make_jobs,
            artifacts_root / "_deps",
            args.force_rebuild,
            prebuilt_modules,
        )
        if not dep_ok:
            for test_name in module_entry["tests"]:
                artifact_dir = artifacts_root / module_name / test_name
                artifact_dir.mkdir(parents=True, exist_ok=True)
                results.append(
                    _build_result(
                        module=module_name,
                        test=test_name,
                        status="build_failed",
                        note=dep_note,
                        duration=0.0,
                        stdout=str(dep_stdout),
                        stderr=str(dep_stderr),
                        profile_status="disabled",
                        profile_matches=[],
                        command=[],
                        profile_artifacts=[],
                        profile_analysis={},
                    )
                )
            continue

        build_ok, build_note, build_stdout, build_stderr = _build_module(
            module_entry,
            env,
            args.make_jobs,
            module_build_dir,
            args.force_rebuild,
        )
        if not build_ok:
            for test_name in module_entry["tests"]:
                known_failure = _match_whitelist_entry(whitelist.get("known_failures", []), module_name, test_name)
                artifact_dir = artifacts_root / module_name / test_name
                artifact_dir.mkdir(parents=True, exist_ok=True)
                results.append(
                    _build_result(
                        module=module_name,
                        test=test_name,
                        status="known_failed" if known_failure is not None else "build_failed",
                        note=_compose_note(
                            known_failure.get("reason", "whitelisted known failure") if known_failure else build_note,
                            build_note if known_failure else "",
                        ),
                        duration=0.0,
                        stdout=str(build_stdout),
                        stderr=str(build_stderr),
                        profile_status="disabled",
                        profile_matches=[],
                        command=[],
                        profile_artifacts=[],
                        profile_analysis={},
                    )
            )
            continue
        prebuilt_modules.add(module_name)

        for test_name in module_entry["tests"]:
            artifact_dir = artifacts_root / module_name / test_name
            artifact_dir.mkdir(parents=True, exist_ok=True)
            stdout_path = artifact_dir / "stdout.log"
            stderr_path = artifact_dir / "stderr.log"
            profile_output_dir = (
                profile_root_override / run_id / module_name / test_name
                if profile_root_override is not None
                else artifact_dir / "profile"
            )

            executable_path = module_entry["path"] / test_name
            skip_entry = _match_whitelist_entry(whitelist.get("skip_cases", []), module_name, test_name)
            if skip_entry is not None:
                results.append(
                    _build_result(
                        module=module_name,
                        test=test_name,
                        status="skipped",
                        note=str(skip_entry.get("reason", "whitelisted skip")),
                        duration=0.0,
                        stdout=str(stdout_path),
                        stderr=str(stderr_path),
                        profile_status="disabled",
                        profile_matches=[],
                        command=[],
                        profile_artifacts=[],
                        profile_analysis={},
                    )
                )
                continue

            known_failure = _match_whitelist_entry(whitelist.get("known_failures", []), module_name, test_name)
            if not executable_path.exists():
                results.append(
                    _build_result(
                        module=module_name,
                        test=test_name,
                        status="known_failed" if known_failure is not None else "build_failed",
                        note=_compose_note(
                            known_failure.get("reason", "whitelisted known failure") if known_failure else "",
                            f"compiled test executable missing: {executable_path}",
                        ),
                        duration=0.0,
                        stdout=str(stdout_path),
                        stderr=str(stderr_path),
                        profile_status="disabled",
                        profile_matches=[],
                        command=[],
                        profile_artifacts=[],
                        profile_analysis={},
                    )
                )
                continue

            command = _build_test_command(
                module_name=module_name,
                test_name=test_name,
                module_path=module_entry["path"],
                explicit_test_args=args.test_arg,
                force_accelerator_argv=args.force_accelerator_argv,
            )
            test_profile_config = dict(profile_config)
            if platform == "ascend" and args.profile_on:
                expect_accelerator = _test_has_accelerator_path(module_entry["path"], test_name)
                test_profile_config["require_ascend_runtime"] = expect_accelerator
                test_profile_config["require_ascend_task"] = expect_accelerator
                test_profile_config["ascend_expected_operator_evidence"] = expect_accelerator
            if platform == "cambricon" and args.profile_on:
                expect_accelerator = _test_has_cambricon_operator_path(module_name, test_name)
                test_profile_config["require_cambricon_operator"] = expect_accelerator
                test_profile_config["cambricon_expected_operator_evidence"] = expect_accelerator
            if platform == "mtt" and args.profile_on:
                expect_accelerator = _test_has_mtt_operator_path(module_name, test_name)
                test_profile_config["require_musa_operator"] = expect_accelerator
                test_profile_config["musa_expected_operator_evidence"] = expect_accelerator
            if platform == "t-head" and args.profile_on:
                expect_accelerator = _test_has_thead_operator_path(module_name, test_name)
                test_profile_config["require_thead_operator"] = expect_accelerator
                test_profile_config["thead_expected_operator_evidence"] = expect_accelerator
            try:
                run_result = _run_test_repeated(
                    command,
                    cwd=module_entry["path"],
                    env=env,
                    timeout=args.timeout,
                    stdout_path=stdout_path,
                    stderr_path=stderr_path,
                    profile_enabled=args.profile_on,
                    profile_config=test_profile_config,
                    profile_output_dir=profile_output_dir,
                    sample_dir=artifact_dir / "raw-samples",
                    warmup_count=warmup_count,
                    repeat_count=repeat_count,
                )
            except Exception as exc:  # pragma: no cover - defensive path
                results.append(
                    _build_result(
                        module=module_name,
                        test=test_name,
                        status="known_failed" if known_failure is not None else ("profile_failed" if args.profile_on else "failed"),
                        note=_compose_note(
                            known_failure.get("reason", "whitelisted known failure") if known_failure else "",
                            str(exc),
                        ),
                        duration=0.0,
                        stdout=str(stdout_path),
                        stderr=str(stderr_path),
                        profile_status="error",
                        profile_matches=[],
                        command=command,
                        profile_artifacts=[],
                        profile_analysis={},
                    )
                )
                continue

            expected_reason = expected_failure_reason(manifest, module_name, test_name)
            status, note = _resolve_test_status(
                returncode=run_result["returncode"],
                expected_failure=expected_reason,
                profile_analysis=run_result["profile"]["analysis"],
                whitelist_reason=str(known_failure.get("reason", "")) if known_failure is not None else None,
            )
            if note == "" and expected_reason and status == "expected_failed":
                note = expected_reason
            profile_status = run_result["profile"]["analysis"]["status"]
            if not note and profile_status == "warn":
                note = run_result["profile"]["analysis"].get("message", "")
            results.append(
                _build_result(
                    module=module_name,
                    test=test_name,
                    status=status,
                    note=note,
                    duration=run_result["duration"],
                    stdout=str(stdout_path),
                    stderr=str(stderr_path),
                    profile_status=profile_status,
                    profile_matches=run_result["profile"]["analysis"].get("matches", []),
                    command=command,
                    profile_artifacts=run_result["profile"].get("artifacts", []),
                    profile_analysis=run_result["profile"].get("analysis", {}),
                    returncode=run_result.get("returncode"),
                    latency=run_result.get("latency"),
                    sample_artifacts=run_result.get("sample_artifacts", []),
                )
            )

    summary = _build_summary(
        manifest=manifest,
        platform=platform,
        src_root=src_root,
        run_dir=run_dir,
        mode=args.mode,
        backend=backend_name,
        profile_enabled=args.profile_on,
        profile_tool=profile_config.get("tool", "none"),
        whitelist=whitelist,
        results=results,
        build_facts=build_facts,
        execution_metadata=execution_metadata,
    )
    summary["performance"] = {
        "warmup": warmup_count,
        "repeat": repeat_count,
        "sampling_source": "manifest_or_cli",
        "profile_strategy": "one_representative_profiled_run_after_unprofiled_samples",
    }
    report_paths = write_reports(run_dir, summary)
    _print_summary(summary, report_paths)

    return 1 if _has_hard_failures(summary["results"]) else 0


def _plan_execution(
    modules: list[dict],
    manifest: dict,
    platform: str,
    src_root: Path,
    test_filters: list[str],
) -> list[dict]:
    requested_tests = _parse_test_filters(test_filters)
    selected: list[dict] = []

    for module in modules:
        module_name = module["module"]
        tests = list(module["tests"])
        # A frozen audit manifest may pin the exact executable inventory.  Do
        # not silently pick up newly added Makefile tests during a run.
        frozen = manifest.get("frozen_tests")
        if isinstance(frozen, dict) and module_name in frozen:
            discovered = set(tests)
            tests = [name for name in frozen[module_name] if name in discovered]
        if not tests:
            continue

        skip_reason = module_skip_reason(manifest, module_name, platform)
        requirement_reason = module_requirement_reason(manifest, module_name, src_root)
        if requested_tests:
            tests = _filter_tests(module_name, tests, requested_tests)
            if not tests:
                continue

        if skip_reason is not None:
            selected.append(
                {
                    "module": module_name,
                    "path": module["path"],
                    "tests": tests,
                    "status": "skipped",
                    "note": skip_reason,
                }
            )
            continue

        if requirement_reason is not None:
            selected.append(
                {
                    "module": module_name,
                    "path": module["path"],
                    "tests": tests,
                    "status": "skipped",
                    "note": requirement_reason,
                }
            )
            continue

        selected.append(
            {
                "module": module_name,
                "path": module["path"],
                "tests": tests,
                "status": "ready",
                "note": "",
            }
        )
    return selected


def _order_selected_by_make_dependencies(selected: list[dict], src_root: Path) -> list[dict]:
    """Build selected modules after other selected modules they link against."""
    ready_by_name = {entry["module"]: entry for entry in selected if entry.get("status") == "ready"}
    ordered_ready: list[dict] = []
    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(module_name: str) -> None:
        if module_name in visited:
            return
        if module_name in visiting:
            return
        entry = ready_by_name.get(module_name)
        if entry is None:
            return
        visiting.add(module_name)
        for dependency in _makefile_dependency_modules(entry["path"], src_root):
            if dependency in ready_by_name:
                visit(dependency)
        visiting.remove(module_name)
        visited.add(module_name)
        ordered_ready.append(entry)

    for entry in selected:
        if entry.get("status") == "ready":
            visit(entry["module"])

    skipped = [entry for entry in selected if entry.get("status") != "ready"]
    return ordered_ready + skipped


def _order_selected_by_frozen_manifest(selected: list[dict], manifest: dict) -> list[dict]:
    """Keep a frozen manifest's module order and per-module test order."""
    by_module = {entry["module"]: entry for entry in selected}
    ordered: list[dict] = []
    frozen = manifest.get("frozen_tests", {})
    if isinstance(frozen, dict):
        for module_name, frozen_tests in frozen.items():
            entry = by_module.get(module_name)
            if entry is None:
                continue
            available = set(entry.get("tests", []))
            entry = dict(entry)
            entry["tests"] = [test for test in frozen_tests if test in available]
            if entry["tests"]:
                ordered.append(entry)
    ordered_names = {entry["module"] for entry in ordered}
    ordered.extend(entry for entry in selected if entry["module"] not in ordered_names)
    return ordered


def _missing_requested_module_entries(requested_modules: list[str], discovered_modules: list[dict], src_root: Path) -> list[dict]:
    if not requested_modules:
        return []
    discovered = {module["module"] for module in discovered_modules}
    entries: list[dict] = []
    for module_name in _dedupe_preserve_order(requested_modules):
        if module_name in discovered:
            continue
        entries.append(
            {
                "module": module_name,
                "path": (src_root / module_name).resolve(),
                "tests": ["*"],
                "status": "not_configured",
                "note": f"requested module has no Makefile under {src_root / module_name}",
            }
        )
    return entries


def _makefile_dependency_modules(module_path: Path, src_root: Path) -> list[str]:
    makefile_path = module_path / "Makefile"
    try:
        makefile_text = makefile_path.read_text(encoding="utf-8")
    except OSError:
        return []
    dependencies: list[str] = []
    seen: set[str] = set()
    for match in re.finditer(r"\.\./([^/\s]+)/kaldi-[A-Za-z0-9_-]+\.a", makefile_text):
        dependency = match.group(1)
        if dependency in seen or not (src_root / dependency / "Makefile").exists():
            continue
        seen.add(dependency)
        dependencies.append(dependency)
    return dependencies


def _read_kaldi_build_facts(src_root: Path) -> dict:
    kaldi_mk = src_root / "kaldi.mk"
    raw = _read_kaldi_make_vars(
        kaldi_mk,
        [
            "ACCELERATOR_PLATFORM",
            "ACCELERATOR_RUNTIME",
            "ACCELERATOR_RUNTIME_IMPLEMENTED",
            "IS_GPU_BUILD",
            "CUDA",
            "ROCM",
            "HAVE_ACCEL",
            "HAVE_ACCEL_NVIDIA",
            "HAVE_ACCEL_CUDA",
            "HAVE_ACCEL_RUNTIME_CUDA",
            "HAVE_ACCEL_ASCEND",
            "HAVE_ACCEL_ACL",
            "HAVE_ACCEL_RUNTIME_ACL",
            "HAVE_ACCEL_CAMBRICON",
            "HAVE_ACCEL_CNRT",
            "HAVE_ACCEL_RUNTIME_CNRT",
            "HAVE_ACCEL_HYGON",
            "HAVE_ACCEL_HIP",
            "HAVE_ACCEL_RUNTIME_HIP",
            "HAVE_ACCEL_MTT",
            "HAVE_ACCEL_MUSA",
            "HAVE_ACCEL_RUNTIME_MUSA",
            "HAVE_ACCEL_THEAD",
            "HAVE_ACCEL_HGGC",
            "HAVE_ACCEL_RUNTIME_HGGC",
        ],
    )
    configured_platform = _normalize_platform(raw.get("ACCELERATOR_PLATFORM", ""))
    accelerator_runtime = _normalize_runtime(raw.get("ACCELERATOR_RUNTIME", ""))

    if not configured_platform:
        if _make_bool(raw.get("CUDA")):
            configured_platform = "nvidia"
        elif _make_bool(raw.get("ROCM")):
            configured_platform = "hygon"
    if not accelerator_runtime:
        if _make_bool(raw.get("CUDA")):
            accelerator_runtime = "cuda"
        elif _make_bool(raw.get("ROCM")):
            accelerator_runtime = "hip"

    have_accel = (
        _make_bool(raw.get("HAVE_ACCEL"))
        or _make_bool(raw.get("CUDA"))
        or _make_bool(raw.get("ROCM"))
    )
    gpu_build = (
        _make_bool(raw.get("IS_GPU_BUILD"))
        or _make_bool(raw.get("CUDA"))
        or _make_bool(raw.get("ROCM"))
    )
    return {
        "kaldi_mk": str(kaldi_mk),
        "kaldi_mk_exists": kaldi_mk.exists(),
        "configured_platform": configured_platform,
        "accelerator_runtime": accelerator_runtime,
        "runtime_implemented": not _make_false(raw.get("ACCELERATOR_RUNTIME_IMPLEMENTED")),
        "have_accel": have_accel,
        "gpu_build": gpu_build,
        "raw": raw,
    }


def _validate_kaldi_build_facts(build_facts: dict, requested_platform: str) -> dict:
    requested_family = _platform_family(requested_platform)
    configured_platform = str(build_facts.get("configured_platform", ""))
    configured_family = _platform_family(configured_platform)
    accelerator_runtime = str(build_facts.get("accelerator_runtime", ""))

    if requested_platform in {"", "unknown"}:
        return {"ok": True, "status": "ok", "message": ""}

    if requested_family not in KNOWN_ACCELERATOR_PLATFORMS:
        return {"ok": True, "status": "ok", "message": ""}

    if not build_facts.get("kaldi_mk_exists", False):
        return {
            "ok": False,
            "status": "not_configured",
            "message": f"kaldi.mk is missing at {build_facts.get('kaldi_mk')}; run ./configure from src before unit tests",
        }

    if requested_family in KNOWN_ACCELERATOR_PLATFORMS and not build_facts.get("have_accel", False):
        return {
            "ok": False,
            "status": "not_configured",
            "message": "kaldi.mk does not enable an accelerator build; refusing to run platform tests as CPU-only",
        }

    if requested_family in KNOWN_ACCELERATOR_PLATFORMS and not configured_platform:
        return {
            "ok": False,
            "status": "not_configured",
            "message": "kaldi.mk is missing ACCELERATOR_PLATFORM build fact",
        }

    if requested_family in KNOWN_ACCELERATOR_PLATFORMS and not build_facts.get("gpu_build", False):
        return {
            "ok": False,
            "status": "not_configured",
            "message": "kaldi.mk does not enable IS_GPU_BUILD; refusing to run accelerator tests as CPU-only",
        }

    if configured_platform and requested_family != configured_family:
        return {
            "ok": False,
            "status": "not_configured",
            "message": (
                f"requested platform {requested_platform} does not match kaldi.mk "
                f"ACCELERATOR_PLATFORM={configured_platform}"
            ),
        }

    expected_runtimes = EXPECTED_RUNTIME_BY_PLATFORM.get(requested_family, set())
    if expected_runtimes and accelerator_runtime not in expected_runtimes:
        return {
            "ok": False,
            "status": "not_configured",
            "message": (
                f"requested platform {requested_platform} expects runtime "
                f"{'/'.join(sorted(expected_runtimes))}, but kaldi.mk has "
                f"ACCELERATOR_RUNTIME={accelerator_runtime or '<missing>'}"
            ),
        }

    if not build_facts.get("runtime_implemented", True):
        return {
            "ok": False,
            "status": "not_configured",
            "message": (
                f"kaldi.mk records ACCELERATOR_PLATFORM={configured_platform} "
                f"and ACCELERATOR_RUNTIME={accelerator_runtime}, but this "
                "workspace marks that host runtime integration as not implemented"
            ),
        }

    return {"ok": True, "status": "ok", "message": ""}


def _build_execution_metadata(
    *,
    requested_platform: str,
    requested_backend: str,
    build_facts: dict,
    build_fact_validation: dict,
    env: dict[str, str],
) -> dict:
    configured_platform = str(build_facts.get("configured_platform", ""))
    accelerator_runtime = str(build_facts.get("accelerator_runtime", ""))
    actual_backend = env.get("KALDI_KERNEL_BACKEND", requested_backend)
    build_fact_ok = bool(build_fact_validation.get("ok", False))
    return {
        "requested_platform": requested_platform,
        "configured_platform": configured_platform or "not_configured",
        "accelerator_runtime": accelerator_runtime or "not_configured",
        "requested_backend": requested_backend,
        "actual_execution_path": (
            f"{configured_platform or 'not_configured'}:"
            f"{accelerator_runtime or 'not_configured'}:"
            f"{actual_backend or 'not_configured'}"
        ),
        "fallback_status": "none" if build_fact_ok else "not_configured",
        "build_fact_status": str(build_fact_validation.get("status", "ok" if build_fact_ok else "not_configured")),
        "build_fact_message": str(build_fact_validation.get("message", "")),
        "runtime_evidence": {
            "status": "kaldi_mk" if build_facts.get("kaldi_mk_exists") else "missing",
            "path": build_facts.get("kaldi_mk", ""),
            "keys": {
                key: value
                for key, value in build_facts.get("raw", {}).items()
                if key.startswith("ACCELERATOR_") or key.startswith("HAVE_ACCEL") or key in {"CUDA", "ROCM", "IS_GPU_BUILD"}
            },
        },
        "kernel_evidence": {
            "status": "env",
            "path": "",
            "keys": {
                "KALDI_KERNEL_BACKEND": actual_backend,
            },
        },
    }


def _build_not_configured_results(selected: list[dict], note: str, build_facts: dict) -> list[dict]:
    entries = selected or [
        {
            "module": "unit-test",
            "tests": ["configuration"],
            "note": note,
        }
    ]
    stderr = str(build_facts.get("kaldi_mk", ""))
    results: list[dict] = []
    for module_entry in entries:
        for test_name in module_entry.get("tests", []) or ["*"]:
            results.append(
                _build_result(
                    module=module_entry["module"],
                    test=test_name,
                    status="not_configured",
                    note=note,
                    duration=0.0,
                    stdout="",
                    stderr=stderr,
                    profile_status="disabled",
                    profile_matches=[],
                    command=[],
                    profile_artifacts=[],
                    profile_analysis={},
                )
            )
    return results


def _build_test_command(
    *,
    module_name: str,
    test_name: str,
    module_path: Path,
    explicit_test_args: list[str],
    force_accelerator_argv: bool,
) -> list[str]:
    command = [f"./{test_name}"]
    if force_accelerator_argv:
        command.extend(_accelerator_args_for_test(module_path, test_name))
    command.extend(_explicit_args_for_test(module_name, test_name, explicit_test_args))
    return command


def _run_plain_sample(
    command: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    timeout: int,
    stdout_path: Path,
    stderr_path: Path,
) -> dict:
    """Execute one measured sample without profiler/export overhead."""
    import time

    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    stderr_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    timed_out = False
    try:
        with stdout_path.open("w", encoding="utf-8") as stdout_file, stderr_path.open(
            "w", encoding="utf-8"
        ) as stderr_file:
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
        returncode = proc.returncode
    except subprocess.TimeoutExpired:
        timed_out = True
        returncode = 124
        stderr_path.write_text(
            f"timeout after {timeout}s while running {' '.join(command)}\n",
            encoding="utf-8",
        )
    return {
        "returncode": returncode,
        "duration": time.perf_counter() - started,
        "timed_out": timed_out,
        "stdout": str(stdout_path),
        "stderr": str(stderr_path),
    }


def _run_test_repeated(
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
    sample_dir: Path,
    warmup_count: int,
    repeat_count: int,
) -> dict:
    """Run warmups and measured repetitions, with one representative profile.

    The profiler is intentionally kept out of measured samples: Nsight export
    and report generation can dominate short Kaldi tests.  One additional
    representative invocation is profiled after the measured repetitions, so
    every test still has a trace without contaminating its latency samples.
    """
    warmup_samples: list[dict] = []
    measured_samples: list[dict] = []
    sample_artifacts: list[str] = []
    sample_dir.mkdir(parents=True, exist_ok=True)

    for index in range(warmup_count):
        sample = _run_plain_sample(
            command,
            cwd=cwd,
            env=env,
            timeout=timeout,
            stdout_path=sample_dir / f"warmup-{index + 1:02d}.stdout.log",
            stderr_path=sample_dir / f"warmup-{index + 1:02d}.stderr.log",
        )
        warmup_samples.append(sample)
        sample_artifacts.extend([sample["stdout"], sample["stderr"]])

    for index in range(repeat_count):
        sample = _run_plain_sample(
            command,
            cwd=cwd,
            env=env,
            timeout=timeout,
            stdout_path=sample_dir / f"repeat-{index + 1:02d}.stdout.log",
            stderr_path=sample_dir / f"repeat-{index + 1:02d}.stderr.log",
        )
        measured_samples.append(sample)
        sample_artifacts.extend([sample["stdout"], sample["stderr"]])

    representative = None
    if profile_enabled and str(profile_config.get("tool", "none")) != "none":
        representative = run_with_optional_profile(
            command,
            cwd=cwd,
            env=env,
            timeout=timeout,
            stdout_path=stdout_path,
            stderr_path=stderr_path,
            profile_enabled=True,
            profile_config=profile_config,
            profile_output_dir=profile_output_dir,
        )
    else:
        # Keep the normal result paths useful when profiling is disabled.
        final_sample = measured_samples[-1]
        stdout_path.write_text(Path(final_sample["stdout"]).read_text(encoding="utf-8", errors="replace"), encoding="utf-8")
        stderr_path.write_text(Path(final_sample["stderr"]).read_text(encoding="utf-8", errors="replace"), encoding="utf-8")
        representative = {
            "returncode": final_sample["returncode"],
            "duration": final_sample["duration"],
            "profile": {
                "enabled": False,
                "tool": "none",
                "artifacts": [],
                "analysis": {
                    "status": "disabled",
                    "message": "profile disabled",
                    "matches": [],
                },
            },
        }

    all_samples = [*warmup_samples, *measured_samples]
    nonzero = next((sample for sample in all_samples if sample["returncode"] != 0), None)
    returncode = nonzero["returncode"] if nonzero is not None else 0
    measured_ms = [sample["duration"] * 1000.0 for sample in measured_samples]
    sorted_ms = sorted(measured_ms)

    def percentile(percentile_value: float) -> float:
        if len(sorted_ms) == 1:
            return sorted_ms[0]
        rank = (len(sorted_ms) - 1) * percentile_value / 100.0
        low = int(rank)
        high = min(low + 1, len(sorted_ms) - 1)
        return sorted_ms[low] + (sorted_ms[high] - sorted_ms[low]) * (rank - low)

    latency = {
        "warmup": warmup_count,
        "repeat": repeat_count,
        "raw_samples_ms": measured_ms,
        "p50_ms": percentile(50.0),
        "p95_ms": percentile(95.0),
        "p99_ms": percentile(99.0),
        "source": "plain_process_wall_clock_excluding_profile",
        "device_kernel_latency_available": False,
        "profile_representative_run": bool(profile_enabled and profile_config.get("tool", "none") != "none"),
        "warmup_returncodes": [sample["returncode"] for sample in warmup_samples],
        "repeat_returncodes": [sample["returncode"] for sample in measured_samples],
        "timed_out": any(sample["timed_out"] for sample in all_samples),
    }
    return {
        "returncode": returncode,
        "duration": sum(sample["duration"] for sample in measured_samples),
        "latency": latency,
        "sample_artifacts": sample_artifacts,
        "profile": representative["profile"],
        "profile_representative_returncode": representative.get("returncode"),
    }


def _accelerator_args_for_test(module_path: Path, test_name: str) -> list[str]:
    source_text = _read_test_source(module_path, test_name)
    if re.search(r'Register\s*\(\s*"use-gpu"', source_text):
        return ["--use-gpu=yes"]
    return []


def _test_has_accelerator_path(module_path: Path, test_name: str) -> bool:
    source_text = _read_test_source(module_path, test_name)
    if not source_text:
        return False
    patterns = [
        r"\bSelectGpuId\s*\(",
        r'Register\s*\(\s*"use-gpu"',
        r"\bAccel[A-Za-z0-9_]*\b",
        r"\baclrt[A-Za-z0-9_]*\b|\bacl[A-Z][A-Za-z0-9_]*\b",
    ]
    return any(re.search(pattern, source_text) for pattern in patterns)


def _test_has_cambricon_operator_path(module_name: str, test_name: str) -> bool:
    """Official tests that naturally exercise migrated Cambricon Triton kernels.

    Many Kaldi tests mention accelerator setup or host-backed Cu* containers but
    do not dispatch a staged Triton operator on Cambricon.  CNPerf operator
    evidence is only required for tests known to cover the staged dispatch
    surface in the official suite.
    """
    expected = {
        ("chain", "chain-supervision-test"),
        ("cudamatrix", "cu-compressed-matrix-test"),
        ("cudamatrix", "cu-matrix-speed-test"),
        ("cudamatrix", "cu-rand-speed-test"),
        ("cudamatrix", "cu-vector-speed-test"),
        ("cudamatrix", "cu-vector-test"),
        ("nnet3", "nnet-component-test"),
        ("nnet3", "nnet-compute-test"),
        ("nnet3", "nnet-optimize-test"),
    }
    return (module_name, test_name) in expected


def _test_has_mtt_operator_path(module_name: str, test_name: str) -> bool:
    """Official tests that naturally dispatch migrated MTT/MUSA Triton kernels."""
    expected = {
        ("chain", "chain-supervision-test"),
        ("cudamatrix", "cu-compressed-matrix-test"),
    }
    return (module_name, test_name) in expected


def _test_has_thead_operator_path(module_name: str, test_name: str) -> bool:
    """Official tests that naturally dispatch migrated T-Head PPU Triton kernels."""
    expected = {
        ("chain", "chain-supervision-test"),
        ("cudamatrix", "cu-compressed-matrix-test"),
        ("cudamatrix", "cu-matrix-speed-test"),
        ("cudamatrix", "cu-rand-speed-test"),
        ("cudamatrix", "cu-vector-speed-test"),
        ("cudamatrix", "cu-vector-test"),
        ("nnet3", "nnet-component-test"),
        ("nnet3", "nnet-compute-test"),
        ("nnet3", "nnet-optimize-test"),
    }
    return (module_name, test_name) in expected


def _read_test_source(module_path: Path, test_name: str) -> str:
    source_path = module_path / f"{test_name}.cc"
    try:
        return source_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return ""


def _explicit_args_for_test(module_name: str, test_name: str, values: list[str]) -> list[str]:
    result: list[str] = []
    for value in values:
        parts = value.split(":", 2)
        if len(parts) == 3:
            if parts[0] == module_name and parts[1] == test_name:
                result.append(parts[2])
            continue
        if len(parts) == 2:
            if parts[0] == test_name or parts[0] == f"{module_name}/{test_name}":
                result.append(parts[1])
            continue
        result.append(value)
    return result


def _ensure_nvidia_generated_shared_libs(
    src_root: Path,
    env: dict[str, str],
    artifact_dir: Path,
    platform: str,
    backend: str,
) -> tuple[bool, str, Path, Path]:
    if platform == "cambricon" and backend == "triton":
        return _ensure_cambricon_generated_manifests(src_root, artifact_dir)
    if platform != "nvidia" or backend != "triton":
        return True, "", Path(""), Path("")

    generated_root = src_root / "triton" / "generated"
    sources = sorted(generated_root.glob("*/triton_*.cc"))
    incompatible_outputs = [
        source.with_suffix(".so") for source in sources
        if _is_nvidia_incompatible_triton_artifact(source.with_suffix(".so"))
    ]
    stale_sources = [
        source for source in sources
        if not source.with_suffix(".so").exists()
        or source.with_suffix(".so").stat().st_mtime < source.stat().st_mtime
        or source.with_suffix(".so") in incompatible_outputs
    ]
    if not stale_sources:
        return True, "", Path(""), Path("")

    artifact_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = artifact_dir / "build.stdout.log"
    stderr_path = artifact_dir / "build.stderr.log"
    cxx = env.get("CXX") or _read_kaldi_make_var(src_root / "kaldi.mk", "CXX") or "c++"
    cudatk_dir = (
        _read_kaldi_make_var(src_root / "kaldi.mk", "CUDATKDIR")
        or env.get("CUDATKDIR")
        or env.get("CUDA_PATH")
        or "/usr/local/cuda"
    )
    cuda_root = Path(cudatk_dir)

    with stdout_path.open("w", encoding="utf-8") as stdout_file, stderr_path.open("w", encoding="utf-8") as stderr_file:
        for source in stale_sources:
            output = source.with_suffix(".so")
            command = [
                cxx,
                "-shared",
                "-fPIC",
                "-std=c++17",
                "-DHAVE_CUDA=1",
                "-I",
                str(source.parent),
                "-I",
                str(src_root),
                "-I",
                str(cuda_root / "include"),
                str(source),
                "-o",
                str(output),
                "-L",
                str(cuda_root / "lib64" / "stubs"),
                "-L",
                str(cuda_root / "lib64"),
                "-Wl,-rpath," + str(cuda_root / "lib64"),
                "-lcuda",
            ]
            stdout_file.write(" ".join(command) + "\n")
            stdout_file.flush()
            proc = subprocess.run(
                command,
                cwd=str(src_root),
                env=env,
                stdout=stdout_file,
                stderr=stderr_file,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                return False, f"NVIDIA generated Triton shared library build failed for {source}", stdout_path, stderr_path

    incompatible_after_rebuild = [
        str(source.with_suffix(".so")) for source in stale_sources
        if _is_nvidia_incompatible_triton_artifact(source.with_suffix(".so"))
    ]
    if incompatible_after_rebuild:
        return (
            False,
            "NVIDIA generated Triton shared library remains incompatible after rebuild: "
            + ", ".join(incompatible_after_rebuild),
            stdout_path,
            stderr_path,
        )
    return True, "", stdout_path, stderr_path


_CAMBRICON_REQUIRED_MANIFESTS = {
    "cudamatrix": (
        "triton_activation_diff_manifest.json",
        "triton_add_diag_vec_mat_manifest.json",
        "triton_compress_manifest.json",
        "triton_copy_ops_manifest.json",
        "triton_elementwise_manifest.json",
        "triton_grad_ops_manifest.json",
        "triton_indexed_ops_manifest.json",
        "triton_lstm_manifest.json",
        "triton_mat_copy_ext_manifest.json",
        "triton_reduction_ext_manifest.json",
        "triton_reduction_manifest.json",
        "triton_softmax_manifest.json",
        "triton_sparse_ops_manifest.json",
        "triton_trace_diag_manifest.json",
        "triton_training_ops_manifest.json",
        "triton_vec_rowcol_manifest.json",
        "triton_vec_seq_ops_manifest.json",
    ),
    "cudafeat": (
        "triton_batched_cmvn_manifest.json",
        "triton_batched_ivector_manifest.json",
        "triton_batched_spectral_manifest.json",
        "triton_cmvn_manifest.json",
        "triton_ivector_manifest.json",
        "triton_spectral_manifest.json",
    ),
    "cudadecoder": (
        "triton_batched_nnet3_manifest.json",
        "triton_cuda_decoder_manifest.json",
    ),
    "chain": (
        "triton_chain_hmm_manifest.json",
    ),
}


def _ensure_cambricon_generated_manifests(src_root: Path, artifact_dir: Path) -> tuple[bool, str, Path, Path]:
    artifact_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = artifact_dir / "cambricon_manifest_gate.stdout.log"
    stderr_path = artifact_dir / "cambricon_manifest_gate.stderr.log"
    generated_root = src_root / "triton" / "generated"

    required_paths = [
        generated_root / family / manifest_name
        for family, manifest_names in _CAMBRICON_REQUIRED_MANIFESTS.items()
        for manifest_name in manifest_names
    ]
    report = {
        "platform": "cambricon",
        "runtime_device": "mlu",
        "required_manifests": [str(path) for path in required_paths],
        "blocking_failures": [],
        "unsupported_optional": [],
        "dispatch_covered": [],
        "validated_manifests": [],
    }

    for manifest_path in required_paths:
        validation = _validate_cambricon_aot_manifest(manifest_path)
        report["validated_manifests"].append(validation)
        report["blocking_failures"].extend(validation["blocking_failures"])
        report["unsupported_optional"].extend(validation["unsupported_optional"])
        report["dispatch_covered"].extend(validation["dispatch_covered"])

    stdout_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if report["blocking_failures"]:
        stderr_path.write_text(
            "\n".join(
                f"{item.get('manifest', '')}: {item.get('name', '')}: {item.get('reason', '')}"
                for item in report["blocking_failures"]
            )
            + "\n",
            encoding="utf-8",
        )
        return (
            False,
            (
                "Cambricon AOT manifest gate failed: "
                f"blocking_failures={len(report['blocking_failures'])}, "
                f"unsupported_optional={len(report['unsupported_optional'])}, "
                f"dispatch_covered={len(report['dispatch_covered'])}. "
                f"See {stdout_path}"
            ),
            stdout_path,
            stderr_path,
        )

    stderr_path.write_text("", encoding="utf-8")
    return True, "", stdout_path, stderr_path


def _validate_cambricon_aot_manifest(manifest_path: Path) -> dict:
    validation = {
        "manifest": str(manifest_path),
        "module": "",
        "status": "",
        "kernel_count": 0,
        "compiled_count": 0,
        "failed_count": 0,
        "unsupported_optional_count": 0,
        "dispatch_covered_count": 0,
        "blocking_failures": [],
        "unsupported_optional": [],
        "dispatch_covered": [],
    }

    if not manifest_path.exists():
        validation["blocking_failures"].append(
            {"manifest": str(manifest_path), "name": manifest_path.name, "reason": "required manifest missing"}
        )
        return validation

    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        validation["blocking_failures"].append(
            {"manifest": str(manifest_path), "name": manifest_path.name, "reason": f"manifest unreadable: {exc}"}
        )
        return validation

    module = str(data.get("module", ""))
    status = str(data.get("status", ""))
    kernels = data.get("kernels", [])
    if not isinstance(kernels, list):
        kernels = []

    unsupported_records = _cambricon_manifest_records_by_status(data, kernels, {"unsupported", "unsupported_optional"})
    dispatch_records = _cambricon_manifest_records_by_status(data, kernels, {"covered_by_dispatch_loop"})
    blocking_records = [
        record for record in kernels
        if isinstance(record, dict)
        and str(record.get("status", "")) not in {"ready", "unsupported", "unsupported_optional", "covered_by_dispatch_loop"}
    ]

    kernel_count = _manifest_int(data, "kernel_count", len(kernels))
    compiled_count = _manifest_int(
        data,
        "compiled_count",
        len([record for record in kernels if isinstance(record, dict) and record.get("status") == "ready"]),
    )
    failed_count = _manifest_int(data, "failed_count", _manifest_int(data, "failure_count", len(blocking_records)))
    unsupported_count = _manifest_int(data, "unsupported_optional_count", _manifest_int(data, "unsupported_count", len(unsupported_records)))
    dispatch_count = _manifest_int(data, "dispatch_covered_count", len(dispatch_records))

    validation.update(
        {
            "module": module,
            "status": status,
            "kernel_count": kernel_count,
            "compiled_count": compiled_count,
            "failed_count": failed_count,
            "unsupported_optional_count": unsupported_count,
            "dispatch_covered_count": dispatch_count,
        }
    )

    required_fields = ("platform", "runtime_device", "status", "kernel_count", "compiled_count", "failed_count")
    for field in required_fields:
        if field not in data:
            validation["blocking_failures"].append(
                {"manifest": str(manifest_path), "name": field, "reason": "required manifest field missing"}
            )
    if data.get("platform") != "cambricon":
        validation["blocking_failures"].append(
            {"manifest": str(manifest_path), "name": "platform", "reason": f"expected cambricon, got {data.get('platform')!r}"}
        )
    if data.get("runtime_device") != "mlu":
        validation["blocking_failures"].append(
            {"manifest": str(manifest_path), "name": "runtime_device", "reason": f"expected mlu, got {data.get('runtime_device')!r}"}
        )
    if status not in {"ready", "ready_with_unsupported"}:
        validation["blocking_failures"].append(
            {"manifest": str(manifest_path), "name": "status", "reason": f"unsupported manifest status {status!r}"}
        )
    if failed_count != 0:
        validation["blocking_failures"].append(
            {"manifest": str(manifest_path), "name": "failed_count", "reason": f"expected 0, got {failed_count}"}
        )

    accounted = compiled_count + dispatch_count + unsupported_count
    if accounted != kernel_count:
        validation["blocking_failures"].append(
            {
                "manifest": str(manifest_path),
                "name": "kernel_coverage",
                "reason": (
                    "compiled_count + dispatch_covered_count + unsupported_optional_count "
                    f"must equal kernel_count ({compiled_count} + {dispatch_count} + {unsupported_count} != {kernel_count})"
                ),
            }
        )

    for record in unsupported_records:
        name = str(record.get("name", ""))
        reason = str(record.get("reason") or record.get("stderr") or "")
        item = {"manifest": str(manifest_path), "module": module, "name": name, "reason": reason}
        validation["unsupported_optional"].append(item)
        if not name or not reason:
            validation["blocking_failures"].append(
                {"manifest": str(manifest_path), "name": name or "unsupported", "reason": "unsupported optional record must include name and reason"}
            )

    for record in dispatch_records:
        name = str(record.get("name", ""))
        covered_by = str(record.get("covered_by", ""))
        note = str(record.get("note", ""))
        item = {"manifest": str(manifest_path), "module": module, "name": name, "covered_by": covered_by, "note": note}
        validation["dispatch_covered"].append(item)
        if not name or not covered_by or not note:
            validation["blocking_failures"].append(
                {"manifest": str(manifest_path), "name": name or "dispatch_covered", "reason": "dispatch covered record must include name, covered_by, and note"}
            )

    for record in blocking_records:
        validation["blocking_failures"].append(
            {
                "manifest": str(manifest_path),
                "name": str(record.get("name", "kernel")),
                "reason": str(record.get("stderr") or record.get("reason") or record.get("status") or "kernel not ready"),
            }
        )

    shared_library = data.get("shared_library")
    if isinstance(shared_library, dict) and not bool(shared_library.get("exists", False)):
        validation["blocking_failures"].append(
            {"manifest": str(manifest_path), "name": "shared_library", "reason": f"missing {shared_library.get('path', '')}"}
        )
    combined_header = data.get("combined_header")
    if isinstance(combined_header, dict) and not bool(combined_header.get("exists", False)):
        validation["blocking_failures"].append(
            {"manifest": str(manifest_path), "name": "combined_header", "reason": f"missing {combined_header.get('path', '')}"}
        )
    link = data.get("link")
    if isinstance(link, dict) and link.get("status") != "ready":
        validation["blocking_failures"].append(
            {"manifest": str(manifest_path), "name": "link", "reason": str(link.get("stderr") or link.get("reason") or "link not ready")}
        )
    launcher = data.get("launcher")
    if isinstance(launcher, dict) and launcher.get("status") != "ready":
        validation["blocking_failures"].append(
            {"manifest": str(manifest_path), "name": "launcher", "reason": str(launcher.get("stderr") or launcher.get("reason") or "launcher not ready")}
        )

    return validation


def _cambricon_manifest_records_by_status(data: dict, kernels: list, statuses: set[str]) -> list[dict]:
    records = [
        record for record in kernels
        if isinstance(record, dict) and str(record.get("status", "")) in statuses
    ]
    if statuses & {"unsupported", "unsupported_optional"}:
        extra = data.get("unsupported", [])
        if isinstance(extra, list):
            for record in extra:
                if isinstance(record, dict) and record not in records:
                    normalized = dict(record)
                    normalized.setdefault("status", "unsupported")
                    records.append(normalized)
    return records


def _manifest_int(data: dict, key: str, default: int) -> int:
    try:
        return int(data.get(key, default))
    except (TypeError, ValueError):
        return default


def _is_nvidia_incompatible_triton_artifact(path: Path) -> bool:
    if not path.exists() or not path.is_file():
        return False
    for command in (["nm", "-D", str(path)], ["strings", str(path)]):
        try:
            proc = subprocess.run(command, capture_output=True, text=True, check=False)
        except OSError:
            continue
        if NVIDIA_TRITON_INCOMPATIBLE_RE.search(proc.stdout) or NVIDIA_TRITON_INCOMPATIBLE_RE.search(proc.stderr):
            return True
    return False


def _read_kaldi_make_var(kaldi_mk: Path, key: str) -> str | None:
    try:
        text = kaldi_mk.read_text(encoding="utf-8")
    except OSError:
        return None
    pattern = re.compile(rf"^{re.escape(key)}\s*[:?+]?=\s*(.+?)\s*$")
    for line in text.splitlines():
        match = pattern.match(line)
        if match:
            return match.group(1).strip()
    return None


def _read_kaldi_make_vars(kaldi_mk: Path, keys: list[str]) -> dict[str, str]:
    try:
        text = kaldi_mk.read_text(encoding="utf-8")
    except OSError:
        return {}
    wanted = set(keys)
    result: dict[str, str] = {}
    pattern = re.compile(r"^([A-Za-z0-9_]+)\s*[:?+]?=\s*(.+?)\s*$")
    for line in text.splitlines():
        match = pattern.match(line)
        if match is None:
            continue
        key, value = match.groups()
        if key in wanted:
            result[key] = value.strip()
    return result


def _kaldi_runtime_library_paths(src_root: Path) -> list[str]:
    kaldi_mk = src_root / "kaldi.mk"
    raw = _read_kaldi_make_vars(
        kaldi_mk,
        [
            "ASCEND_LDFLAGS",
            "CNRT_LDFLAGS",
            "LDFLAGS",
            "LDLIBS",
            "KALDILIBDIR",
            "MATHLIB_RUNTIME_DIR",
            "OPENBLASLIBS",
            "OPENFSTLDFLAGS",
        ],
    )
    paths: list[str] = []
    for key, value in raw.items():
        if key.endswith("_RUNTIME_DIR"):
            paths.append(value)
        elif key == "KALDILIBDIR":
            paths.append(value)
        else:
            paths.extend(_library_paths_from_linker_flags(value))
    paths.append(str(src_root / "lib"))
    paths.extend(str(path.parent) for path in src_root.glob("*/libkaldi-*.so"))
    paths.append("/opt/kaldi-resources/debs/openblas-local/prefix/lib")
    return _dedupe_preserve_order(paths)


def _library_paths_from_linker_flags(value: str) -> list[str]:
    paths: list[str] = []
    tokens = value.split()
    for index, token in enumerate(tokens):
        if token == "-L" and index + 1 < len(tokens):
            paths.append(tokens[index + 1])
            continue
        if token.startswith("-L") and len(token) > 2:
            paths.append(token[2:])
            continue
        if token.startswith("-Wl,"):
            parts = token.split(",")
            for part_index, part in enumerate(parts):
                if part.startswith("-rpath="):
                    paths.append(part.split("=", 1)[1])
                elif part == "-rpath" and part_index + 1 < len(parts):
                    paths.append(parts[part_index + 1])
    return paths


def _prepend_env_paths(env: dict[str, str], key: str, paths: list[str]) -> None:
    existing = env.get(key, "")
    filtered = [path for path in paths if path and Path(path).exists()]
    if not filtered:
        return
    parts = _dedupe_preserve_order(filtered + ([existing] if existing else []))
    env[key] = ":".join(parts)


def _ensure_make_dependencies_built(
    module_entry: dict,
    env: dict[str, str],
    make_jobs: int,
    dependency_artifacts_root: Path,
    force_rebuild: bool,
    prebuilt_modules: set[str],
) -> tuple[bool, str, Path, Path]:
    for dependency in _makefile_dependency_modules(module_entry["path"], module_entry["path"].parent):
        if dependency in prebuilt_modules:
            continue
        dependency_path = module_entry["path"].parent / dependency
        if not dependency_path.exists():
            continue
        if _module_library_is_built(dependency_path, dependency):
            prebuilt_modules.add(dependency)
            continue
        ok, note, stdout_path, stderr_path = _build_dependency_module(
            dependency,
            dependency_path,
            env,
            make_jobs,
            dependency_artifacts_root / dependency,
            force_rebuild,
            prebuilt_modules,
        )
        if not ok:
            return False, f"dependency build failed for {module_entry['module']}: {note}", stdout_path, stderr_path
    return True, "", Path(""), Path("")


def _build_dependency_module(
    module_name: str,
    module_path: Path,
    env: dict[str, str],
    make_jobs: int,
    build_artifact_dir: Path,
    force_rebuild: bool,
    prebuilt_modules: set[str],
) -> tuple[bool, str, Path, Path]:
    for dependency in _makefile_dependency_modules(module_path, module_path.parent):
        if dependency in prebuilt_modules:
            continue
        dependency_path = module_path.parent / dependency
        if _module_library_is_built(dependency_path, dependency):
            prebuilt_modules.add(dependency)
            continue
        ok, note, stdout_path, stderr_path = _build_dependency_module(
            dependency,
            dependency_path,
            env,
            make_jobs,
            build_artifact_dir.parent / dependency,
            force_rebuild,
            prebuilt_modules,
        )
        if not ok:
            return False, note, stdout_path, stderr_path

    build_artifact_dir.mkdir(parents=True, exist_ok=True)
    build_stdout = build_artifact_dir / "build.stdout.log"
    build_stderr = build_artifact_dir / "build.stderr.log"
    command = ["make", f"-j{make_jobs}"]
    if force_rebuild:
        command.append("-B")
    with build_stdout.open("w", encoding="utf-8") as stdout_file, build_stderr.open("w", encoding="utf-8") as stderr_file:
        proc = subprocess.run(
            command,
            cwd=str(module_path),
            env=env,
            stdout=stdout_file,
            stderr=stderr_file,
            text=True,
            check=False,
        )
    if proc.returncode != 0:
        return False, f"make failed in {module_path}", build_stdout, build_stderr
    prebuilt_modules.add(module_name)
    return True, "", build_stdout, build_stderr


def _module_library_is_built(module_path: Path, module_name: str) -> bool:
    return (
        (module_path / f"kaldi-{module_name}.a").exists()
        or (module_path / f"libkaldi-{module_name}.so").exists()
    )


def _build_module(
    module_entry: dict,
    env: dict[str, str],
    make_jobs: int,
    build_artifact_dir: Path,
    force_rebuild: bool,
) -> tuple[bool, str, Path, Path]:
    build_artifact_dir.mkdir(parents=True, exist_ok=True)
    build_stdout = build_artifact_dir / "build.stdout.log"
    build_stderr = build_artifact_dir / "build.stderr.log"
    command = ["make", f"-j{make_jobs}"]
    if force_rebuild:
        command.append("-B")
    command.append("test_compile")
    with build_stdout.open("w", encoding="utf-8") as stdout_file, build_stderr.open("w", encoding="utf-8") as stderr_file:
        proc = subprocess.run(
            command,
            cwd=str(module_entry["path"]),
            env=env,
            stdout=stdout_file,
            stderr=stderr_file,
            text=True,
            check=False,
        )
    if proc.returncode == 0:
        return True, "", build_stdout, build_stderr
    return False, f"make test_compile failed in {module_entry['path']}", build_stdout, build_stderr


def _resolve_test_status(
    *,
    returncode: int,
    expected_failure: str | None,
    profile_analysis: dict,
    whitelist_reason: str | None,
) -> tuple[str, str]:
    profile_status = profile_analysis.get("status")
    if returncode == 0:
        if profile_status == "fail":
            if whitelist_reason:
                return "known_failed", _compose_note(
                    whitelist_reason,
                    profile_analysis.get("message", "profile analysis failed"),
                )
            return "profile_failed", profile_analysis.get("message", "profile analysis failed")
        if whitelist_reason:
            return "unexpected_passed", "whitelist marks this test as known-failure but it passed"
        if expected_failure:
            return "unexpected_passed", "manifest marks this test as expected-failure but it passed"
        return "passed", ""

    if whitelist_reason:
        return "known_failed", whitelist_reason
    if expected_failure:
        return "expected_failed", expected_failure
    return "failed", "test executable returned non-zero"


def _build_summary(
    *,
    manifest: dict,
    platform: str,
    src_root: Path,
    run_dir: Path,
    mode: str,
    backend: str,
    profile_enabled: bool,
    profile_tool: str,
    whitelist: dict,
    results: list[dict],
    build_facts: dict,
    execution_metadata: dict,
) -> dict:
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    counts = {
        "total": len(results),
        "passed": sum(item["status"] == "passed" for item in results),
        "failed": sum(item["status"] == "failed" for item in results),
        "known_failed": sum(item["status"] == "known_failed" for item in results),
        "expected_failed": sum(item["status"] == "expected_failed" for item in results),
        "unexpected_passed": sum(item["status"] == "unexpected_passed" for item in results),
        "skipped": sum(item["status"] == "skipped" for item in results),
        "not_configured": sum(item["status"] == "not_configured" for item in results),
        "fallback": sum(item["status"] == "fallback" for item in results),
        "build_failed": sum(item["status"] == "build_failed" for item in results),
        "profile_failed": sum(item["status"] == "profile_failed" for item in results),
    }

    return {
        "suite_name": manifest.get("suite_name", "kaldi-official-unit-test"),
        "manifest_path": manifest.get("_manifest_path", ""),
        "platform": platform,
        "requested_platform": execution_metadata.get("requested_platform", platform),
        "configured_platform": execution_metadata.get("configured_platform", ""),
        "accelerator_runtime": execution_metadata.get("accelerator_runtime", ""),
        "src_root": str(src_root),
        "generated_at": generated_at,
        "output_dir": str(run_dir),
        "mode": mode,
        "backend": backend,
        "requested_backend": execution_metadata.get("requested_backend", backend),
        "actual_execution_path": execution_metadata.get("actual_execution_path", ""),
        "fallback_status": execution_metadata.get("fallback_status", ""),
        "build_fact_status": execution_metadata.get("build_fact_status", ""),
        "build_fact_message": execution_metadata.get("build_fact_message", ""),
        "runtime_evidence": execution_metadata.get("runtime_evidence", {}),
        "kernel_evidence": execution_metadata.get("kernel_evidence", {}),
        "build_facts": build_facts,
        "profile": {
            "enabled": profile_enabled,
            "tool": profile_tool,
        },
        "whitelist": {
            "path": whitelist.get("path"),
            "skip_cases": whitelist.get("skip_cases", []),
            "known_failures": whitelist.get("known_failures", []),
        },
        "counts": counts,
        "results": results,
    }


def _build_result(
    *,
    module: str,
    test: str,
    status: str,
    note: str,
    duration: float,
    stdout: str,
    stderr: str,
    profile_status: str,
    profile_matches: list[dict],
    command: list[str],
    profile_artifacts: list[str],
    profile_analysis: dict,
    returncode: int | None = None,
    latency: dict | None = None,
    sample_artifacts: list[str] | None = None,
) -> dict:
    if latency is None:
        latency = {
            "warmup": 0,
            "repeat": 1,
            "raw_samples_ms": [duration * 1000.0],
            "p50_ms": duration * 1000.0,
            "p95_ms": duration * 1000.0,
            "p99_ms": duration * 1000.0,
            "source": "process_wall_clock",
            "device_kernel_latency_available": False,
        }
    return {
        "module": module,
        "test": test,
        "status": status,
        "note": note,
        "duration": duration,
        "returncode": returncode,
        "latency": latency,
        "stdout": stdout,
        "stderr": stderr,
        "command": command,
        "command_line": " ".join(command),
        "profile_status": profile_status,
        "profile_matches": profile_matches,
        "profile_artifacts": profile_artifacts,
        "profile_analysis": profile_analysis,
        "sample_artifacts": sample_artifacts or [],
    }


def _parse_test_filters(filters: list[str]) -> list[tuple[str | None, str]]:
    parsed: list[tuple[str | None, str]] = []
    for item in filters:
        if ":" in item:
            module_name, test_name = item.split(":", 1)
            parsed.append((module_name, test_name))
        else:
            parsed.append((None, item))
    return parsed


def _filter_tests(module_name: str, tests: list[str], filters: list[tuple[str | None, str]]) -> list[str]:
    selected: list[str] = []
    for test_name in tests:
        for filter_module, filter_test in filters:
            if filter_module is not None and filter_module != module_name:
                continue
            if filter_test == test_name:
                selected.append(test_name)
                break
    return selected


def _resolve_output_root(output_root: str | None, platform: str) -> Path:
    if output_root:
        return Path(output_root).resolve()
    return (OUTPUT_ROOT / platform / "unit-test").resolve()


def _resolve_whitelist_path(whitelist_path: str | None) -> Path:
    if whitelist_path:
        return Path(whitelist_path).resolve()
    return Path(__file__).resolve().parents[2] / "whitelist.yaml"


def _resolve_backend_name(mode: str, backend: str | None, platform: str) -> str:
    if backend == "cuda" and platform != "nvidia":
        raise ValueError("--backend cuda is only valid with --platform nvidia")
    if backend is not None:
        return backend
    if mode == "opensource-cuda-baseline":
        if platform != "nvidia":
            raise ValueError("--mode opensource-cuda-baseline is only valid with --platform nvidia")
        return "cuda"
    return "triton"


def _normalize_platform(platform: str) -> str:
    normalized = platform.strip().lower()
    aliases = {
        "npu": "ascend",
        "mlu": "cambricon",
        "moore-threads": "mtt",
        "moore_threads": "mtt",
        "musa": "mtt",
        "musa-s5000": "mtt",
        "ppu": "t-head",
        "thead": "t-head",
    }
    return aliases.get(normalized, normalized)


def _platform_family(platform: str) -> str:
    normalized = _normalize_platform(platform)
    return PLATFORM_FAMILY_ALIASES.get(normalized, normalized)


def _normalize_runtime(runtime: str) -> str:
    normalized = runtime.strip().lower().replace(" ", "_")
    return RUNTIME_ALIASES.get(normalized, normalized)


def _make_bool(value: str | None) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


def _make_false(value: str | None) -> bool:
    return str(value or "").strip().lower() in {"0", "false", "no", "off"}


def _parse_env_assignments(values: list[str]) -> dict[str, str]:
    env: dict[str, str] = {}
    for item in values:
        if "=" not in item:
            raise ValueError(f"invalid --env assignment: {item}")
        key, value = item.split("=", 1)
        env[key] = value
    return env


def _match_whitelist_entry(entries: list[dict], module_name: str, test_name: str) -> dict | None:
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        entry_module = str(entry.get("module", "")).strip()
        entry_test = str(entry.get("test", "")).strip()
        entry_test_id = str(entry.get("test_id", "")).strip()
        if entry_test_id and entry_test_id != f"{module_name}:{test_name}":
            continue
        if entry_module and entry_module != module_name:
            continue
        if entry_test and entry_test not in {test_name, "*"}:
            continue
        if not entry_test_id and not entry_module and not entry_test:
            continue
        return entry
    return None


def _compose_note(primary: str, secondary: str) -> str:
    primary = str(primary).strip()
    secondary = str(secondary).strip()
    if primary and secondary:
        return f"{primary} | observed: {secondary}"
    return primary or secondary


def _dedupe_preserve_order(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        result.append(value)
    return result


def _print_plan(
    selected: list[dict],
    *,
    explicit_test_args: list[str] | None = None,
    force_accelerator_argv: bool = False,
) -> None:
    explicit_test_args = explicit_test_args or []
    for entry in selected:
        state = entry["status"].upper()
        print(f"[{state}] {entry['module']}")
        if entry["note"]:
            print(f"  note: {entry['note']}")
        for test_name in entry["tests"]:
            command = _build_test_command(
                module_name=entry["module"],
                test_name=test_name,
                module_path=entry["path"],
                explicit_test_args=explicit_test_args,
                force_accelerator_argv=force_accelerator_argv,
            )
            print(f"  - {test_name}: {' '.join(command)}")


def _print_summary(summary: dict, report_paths: dict[str, Path]) -> None:
    counts = summary["counts"]
    print("")
    print("======================================================================")
    print(f"Kaldi Official Unit Test ({summary['platform']})")
    print(f"Mode: {summary['mode']} | Backend: {summary['backend']}")
    print(f"Output: {summary['output_dir']}")
    print(f"Manifest: {summary['manifest_path']}")
    print("----------------------------------------------------------------------")
    print(
        "Total {total} | Passed {passed} | Failed {failed} | Known-Failed {known_failed} | Expected-Fail {expected_failed} | "
        "Unexpected-Pass {unexpected_passed} | Skipped {skipped} | Not-Configured {not_configured} | "
        "Fallback {fallback} | Build-Failed {build_failed} | Profile-Failed {profile_failed}".format(**counts)
    )
    print(
        "Requested Platform: {requested_platform} | Configured Platform: {configured_platform} | "
        "Runtime: {accelerator_runtime} | Requested Backend: {requested_backend} | Fallback: {fallback_status}".format(
            **summary
        )
    )
    if summary.get("build_fact_message"):
        print(f"Build facts: {summary['build_fact_message']}")
    print(f"Whitelist: {summary['whitelist']['path']}")
    print("----------------------------------------------------------------------")
    print(f"Markdown: {report_paths['markdown']}")
    print(f"JSON:     {report_paths['json']}")
    print("======================================================================")


def _has_hard_failures(results: list[dict]) -> bool:
    bad_states = {"failed", "build_failed", "not_configured", "profile_failed"}
    return any(item["status"] in bad_states for item in results)
