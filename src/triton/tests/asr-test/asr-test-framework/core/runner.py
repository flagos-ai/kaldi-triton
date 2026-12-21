"""Runner for migrated Kaldi ASR validation suites."""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import statistics
import subprocess
from datetime import datetime
from pathlib import Path

from adapters.aishell_s5_tdnn import run_dataset as run_aishell_s5_tdnn
from adapters.librispeech_chain import run_dataset as run_librispeech_chain
from adapters.mgb2_arabic import run_dataset as run_mgb2_arabic
from adapters.vosk_smoke import run_dataset as run_vosk_smoke

from .command import run_command
from .decode_timing import collect_decode_timing as _collect_decode_timing
from .manifest import default_manifest_path, load_manifest, model_for_dataset, select_datasets, suite_description
from .report import write_reports


SRC_ROOT = Path(__file__).resolve().parents[5]
REPO_ROOT = SRC_ROOT.parent
TRITON_TESTS_ROOT = Path(__file__).resolve().parents[3]
OUTPUT_ROOT = TRITON_TESTS_ROOT / "output"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run migrated Kaldi ASR data/model/backend validation.")
    parser.add_argument(
        "--manifest",
        default=str(default_manifest_path()),
        help="Path to ASR manifest JSON. Defaults to asr-test-case/asr-test-manifest.json.",
    )
    parser.add_argument(
        "--suite",
        default="chinese-smoke",
        help="Suite name from the manifest. Default: chinese-smoke.",
    )
    parser.add_argument(
        "--dataset",
        action="append",
        default=[],
        help="Only run selected dataset(s). Can be repeated.",
    )
    parser.add_argument(
        "--platform",
        default=os.environ.get("KALDI_TEST_PLATFORM", "nvidia"),
        help="Logical platform name for output paths and backend policy.",
    )
    parser.add_argument(
        "--backend",
        choices=["cuda", "triton", "both"],
        default="both",
        help="Backend selection. Default: both.",
    )
    parser.add_argument(
        "--kaldi-root",
        default=str(REPO_ROOT),
        help="Kaldi repository root. Defaults to this worktree.",
    )
    parser.add_argument(
        "--resource-root",
        default=None,
        help="ASR resource root. Defaults to manifest defaults.resource_root.",
    )
    parser.add_argument(
        "--output-root",
        default=None,
        help="Output root. Defaults to src/triton/tests/output/<platform>/asr-test.",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Explicit output run id. Combine with --resume to continue an interrupted run.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse an existing run dir and skip completed backend decodes with score files.",
    )
    parser.add_argument(
        "--nj",
        type=int,
        default=10,
        help="Kaldi job count for feature, iVector, and decode stages. Default: 10.",
    )
    parser.add_argument(
        "--cmd",
        default="run.pl",
        help="Kaldi command runner passed to steps scripts. Default: run.pl.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=86400,
        help="Timeout per heavy stage in seconds. Default: 86400.",
    )
    parser.add_argument(
        "--force-data-export",
        action="store_true",
        help="Re-export data-dir even if the expected Kaldi files already exist.",
    )
    parser.add_argument(
        "--no-data-export",
        action="store_true",
        help="Skip resource export and validate existing data-dir only.",
    )
    parser.add_argument(
        "--no-validate-data",
        action="store_true",
        help="Skip validate_data_dir.sh.",
    )
    parser.add_argument(
        "--prepare-data-only",
        action="store_true",
        help="Stop after export and validate_data_dir.sh.",
    )
    parser.add_argument(
        "--max-utts",
        type=int,
        default=None,
        help="Limit each dataset to the first N utterances inside the isolated workspace. Shared exported data is not modified.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List selected ASR datasets and exit.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Resolve the execution plan without exporting, decoding, or writing reports.",
    )
    parser.add_argument(
        "--perf-mode",
        choices=["none", "rtf", "throughput"],
        default="none",
        help="Collect decode wall-time, RTF, and throughput metrics.",
    )
    parser.add_argument(
        "--perf-no-gate",
        action="store_true",
        help="Record ASR correctness/performance failures without a non-zero exit code during profiling.",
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
    manifest_path = Path(args.manifest).resolve()
    manifest = load_manifest(manifest_path)
    platform = _normalize_platform(args.platform)
    # Hygon exposes HIP through the CUDA-compatible Kaldi decoder, but its
    # auto device selector sees all GPUs inside every worker.  Always use the
    # workspace GPU-balanced runner for Hygon and provide an explicit device
    # count (nvidia-smi is not available on this platform).
    if platform == "hygon" and args.cmd == "run.pl":
        args.cmd = "local/run_gpu_balanced.pl"
    kaldi_root = Path(args.kaldi_root).resolve()
    resource_root = Path(args.resource_root or manifest.get("defaults", {}).get("resource_root", "")).resolve()
    output_root = _resolve_output_root(args.output_root, platform)
    backends = _resolve_backends(args.backend, platform)

    try:
        selected = select_datasets(manifest, args.suite, args.dataset)
        plan = [(dataset, model_for_dataset(manifest, dataset)) for dataset in selected]
    except ValueError as exc:
        parser.error(str(exc))
    backends = _resolve_plan_backends(plan, backends)

    if args.list or args.dry_run:
        _print_plan(manifest, args.suite, plan, resource_root, backends, dry_run=args.dry_run)
        return 0

    if args.resume and not args.run_id:
        parser.error("--resume requires --run-id so the runner can reuse the intended output directory")

    run_id = args.run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = output_root / run_id
    if args.run_id and run_dir.exists() and not args.resume:
        parser.error(f"output run id already exists: {run_dir}; pass --resume to reuse it")

    artifact_root = run_dir / "artifacts"
    base_env = os.environ.copy()
    base_env.update(_parse_env_assignments(args.env))
    if platform == "hygon":
        _set_hygon_gpu_count(base_env)
    include_decode_checks = not args.prepare_data_only and _plan_needs_kaldi_decode(plan)
    runtime_checks = _runtime_checks(
        kaldi_root,
        resource_root,
        manifest,
        include_decode=include_decode_checks,
    )
    execution = _build_execution(
        args=args,
        run_id=run_id,
        run_dir=run_dir,
        backends=backends,
        kaldi_root=kaldi_root,
        resource_root=resource_root,
        include_decode_checks=include_decode_checks,
        fail_fast=_runtime_failed(runtime_checks),
    )
    if execution["fail_fast"]:
        summary = _build_summary(
            manifest=manifest,
            manifest_path=manifest_path,
            suite=args.suite,
            platform=platform,
            backend_selection=args.backend,
            kaldi_root=kaldi_root,
            resource_root=resource_root,
            run_dir=run_dir,
            runtime_checks=runtime_checks,
            execution=execution,
            results=[],
        )
        report_paths = write_reports(run_dir, summary)
        _print_summary(summary, report_paths)
        return 1

    results: list[dict] = []
    for dataset, model in plan:
        artifact_dir = artifact_root / dataset["name"]
        artifact_dir.mkdir(parents=True, exist_ok=True)
        data_result = _prepare_data(
            dataset=dataset,
            kaldi_root=kaldi_root,
            resource_root=resource_root,
            artifact_dir=artifact_dir,
            env=base_env,
            force_export=args.force_data_export,
            no_export=args.no_data_export,
            no_validate=args.no_validate_data,
            timeout=args.timeout,
        )
        result = _base_result(
            dataset,
            model,
            artifact_dir,
            data_result,
            max_utts=args.max_utts,
            nj=args.nj,
            cmd_runner=args.cmd,
        )
        if data_result["status"] == "failed":
            result["status"] = "failed"
            result["note"] = "data export or validation failed"
            results.append(result)
            continue
        if args.prepare_data_only:
            result["status"] = "passed"
            result["note"] = "prepare-data-only completed"
            results.append(result)
            continue

        adapter_result = _run_adapter(
            dataset=dataset,
            model=model,
            data_dir=Path(data_result["data_dir"]),
            kaldi_root=kaldi_root,
            artifact_dir=artifact_dir,
            backends=backends,
            nj=args.nj,
            cmd_runner=args.cmd,
            max_utts=args.max_utts,
            timeout=args.timeout,
            base_env=base_env,
            resume=args.resume,
        )
        result.update(adapter_result)
        if args.perf_mode != "none":
            _attach_asr_perf_metrics(result, Path(data_result["data_dir"]), args.perf_mode)
        results.append(result)

    summary = _build_summary(
        manifest=manifest,
        manifest_path=manifest_path,
        suite=args.suite,
        platform=platform,
        backend_selection=args.backend,
        kaldi_root=kaldi_root,
        resource_root=resource_root,
        run_dir=run_dir,
        runtime_checks=runtime_checks,
        execution=execution,
        results=results,
    )
    report_paths = write_reports(run_dir, summary)
    _print_summary(summary, report_paths)
    return 1 if _has_blocking_failures(results) and not args.perf_no_gate else 0


def _prepare_data(
    *,
    dataset: dict,
    kaldi_root: Path,
    resource_root: Path,
    artifact_dir: Path,
    env: dict[str, str],
    force_export: bool,
    no_export: bool,
    no_validate: bool,
    timeout: int | None,
) -> dict:
    data_dir = _resource_path(resource_root, dataset["data_dir"])
    audio_dir = _resource_path(resource_root, dataset.get("audio_dir", ""))
    export_stdout = artifact_dir / "data-export.stdout.log"
    export_stderr = artifact_dir / "data-export.stderr.log"
    validate_stdout = artifact_dir / "validate-data.stdout.log"
    validate_stderr = artifact_dir / "validate-data.stderr.log"

    export_result = {
        "status": "skipped",
        "command": "",
        "returncode": 0,
        "duration": 0.0,
        "stdout": str(export_stdout),
        "stderr": str(export_stderr),
    }
    if not no_export:
        if _data_dir_ready(data_dir) and not force_export:
            export_result["status"] = "cached"
        else:
            command = _build_export_command(dataset, resource_root, data_dir, audio_dir)
            export_result = run_command(
                ["bash", "-lc", command],
                cwd=resource_root,
                env=env,
                stdout_path=export_stdout,
                stderr_path=export_stderr,
                timeout=timeout,
            )
            export_result["status"] = "passed" if export_result["returncode"] == 0 else "failed"

    validate_result = {
        "status": "skipped",
        "command": "",
        "returncode": 0,
        "duration": 0.0,
        "stdout": str(validate_stdout),
        "stderr": str(validate_stderr),
    }
    if export_result["status"] != "failed" and not no_validate:
        _normalize_kaldi_text_whitespace(data_dir / "text")
        validate_script = kaldi_root / "egs" / "wsj" / "s5" / "utils" / "validate_data_dir.sh"
        validate_options = ["--no-feats"]
        if _allows_non_print_text(dataset):
            validate_options.append("--non-print")
        command = " ".join(
            [shlex.quote(str(validate_script))]
            + [shlex.quote(option) for option in validate_options]
            + [shlex.quote(str(data_dir))]
        )
        validate_result = run_command(
            ["bash", "-lc", command],
            cwd=kaldi_root / "egs" / "wsj" / "s5",
            env=env,
            stdout_path=validate_stdout,
            stderr_path=validate_stderr,
            timeout=timeout,
        )
        validate_result["status"] = "passed" if validate_result["returncode"] == 0 else "failed"

    status = "failed" if export_result["status"] == "failed" or validate_result["status"] == "failed" else "passed"
    return {
        "status": status,
        "data_dir": str(data_dir),
        "audio_dir": str(audio_dir),
        "export_status": export_result["status"],
        "validate_status": validate_result["status"],
        "command": export_result.get("command", ""),
        "stdout": export_result.get("stdout", ""),
        "stderr": export_result.get("stderr", ""),
        "validate_stdout": validate_result.get("stdout", ""),
        "validate_stderr": validate_result.get("stderr", ""),
    }


def _allows_non_print_text(dataset: dict) -> bool:
    if dataset.get("allow_non_print_text"):
        return True
    # FLEURS transcripts can carry Unicode control marks from the source
    # export (notably zero-width direction/formatting characters).  Kaldi's
    # validator rejects those even though scoring normalizes them; all FLEURS
    # datasets therefore use the explicit non-print validation contract.
    if str(dataset.get("name", "")).startswith("fleurs-"):
        return True
    return bool({"chinese", "arabic"} & set(dataset.get("tags", [])))


def _build_export_command(dataset: dict, resource_root: Path, data_dir: Path, audio_dir: Path) -> str:
    source_type = dataset.get("source_type")
    if source_type == "lmdb":
        tool = resource_root / "tools" / "export_lmdb_to_kaldi_data.py"
        source = _resource_path(resource_root, dataset["source"])
        return " ".join(
            [
                "python3",
                shlex.quote(str(tool)),
                "--dataset-dir",
                shlex.quote(str(source)),
                "--data-dir",
                shlex.quote(str(data_dir)),
                "--audio-dir",
                shlex.quote(str(audio_dir)),
                "--overwrite",
            ]
        )
    if source_type == "aishell_csv":
        tool = resource_root / "tools" / "export_aishell_csv_to_kaldi_data.py"
        csv_path = _resource_path(resource_root, dataset["csv"])
        root = _resource_path(resource_root, dataset["root"])
        return " ".join(
            [
                "python3",
                shlex.quote(str(tool)),
                "--csv",
                shlex.quote(str(csv_path)),
                "--root",
                shlex.quote(str(root)),
                "--data-dir",
                shlex.quote(str(data_dir)),
                "--overwrite",
            ]
        )
    raise ValueError(f"unsupported source_type for {dataset['name']}: {source_type}")


def _run_adapter(
    *,
    dataset: dict,
    model: dict,
    data_dir: Path,
    kaldi_root: Path,
    artifact_dir: Path,
    backends: list[str],
    nj: int,
    cmd_runner: str,
    max_utts: int | None,
    timeout: int | None,
    base_env: dict[str, str],
    resume: bool,
) -> dict:
    adapter = model.get("adapter")
    if adapter == "aishell_s5_tdnn":
        return run_aishell_s5_tdnn(
            dataset=dataset,
            model=model,
            data_dir=data_dir,
            kaldi_root=kaldi_root,
            artifact_dir=artifact_dir,
            backends=backends,
            nj=nj,
            cmd_runner=cmd_runner,
            max_utts=max_utts,
            timeout=timeout,
            base_env=base_env,
            resume=resume,
        )
    if adapter == "librispeech_chain":
        return run_librispeech_chain(
            dataset=dataset,
            model=model,
            data_dir=data_dir,
            kaldi_root=kaldi_root,
            artifact_dir=artifact_dir,
            backends=backends,
            nj=nj,
            cmd_runner=cmd_runner,
            max_utts=max_utts,
            timeout=timeout,
            base_env=base_env,
            resume=resume,
        )
    if adapter == "mgb2_arabic":
        return run_mgb2_arabic(
            dataset=dataset,
            model=model,
            data_dir=data_dir,
            kaldi_root=kaldi_root,
            artifact_dir=artifact_dir,
            backends=backends,
            nj=nj,
            cmd_runner=cmd_runner,
            max_utts=max_utts,
            timeout=timeout,
            base_env=base_env,
            resume=resume,
        )
    if adapter == "vosk_smoke":
        return run_vosk_smoke(
            dataset=dataset,
            model=model,
            data_dir=data_dir,
            kaldi_root=kaldi_root,
            artifact_dir=artifact_dir,
            backends=backends,
            nj=nj,
            cmd_runner=cmd_runner,
            max_utts=max_utts,
            timeout=timeout,
            base_env=base_env,
            resume=resume,
        )
    return {
        "status": "blocked",
        "note": f"model adapter contract is not implemented yet: {adapter}",
        "backend_results": [],
        "comparison": {},
    }


def _base_result(
    dataset: dict,
    model: dict,
    artifact_dir: Path,
    data_result: dict,
    *,
    max_utts: int | None,
    nj: int,
    cmd_runner: str,
) -> dict:
    return {
        "dataset": dataset["name"],
        "model": model["name"],
        "adapter": model.get("adapter", ""),
        "validation_type": model.get("validation_type", ""),
        "score_metric": dataset.get("score_metric", ""),
        "status": "partial",
        "note": "",
        "artifact_dir": str(artifact_dir),
        "data": data_result,
        "run_options": {
            "max_utts": max_utts,
            "subset": max_utts is not None,
            "nj": nj,
            "cmd": cmd_runner,
        },
        "backend_results": [],
        "comparison": {},
    }


def _runtime_checks(kaldi_root: Path, resource_root: Path, manifest: dict, *, include_decode: bool) -> list[dict]:
    checks = [
        ("kaldi_root", kaldi_root, "dir"),
        ("resource_root", resource_root, "dir"),
        ("lmdb_export_tool", resource_root / "tools" / "export_lmdb_to_kaldi_data.py", "file"),
        ("aishell_csv_export_tool", resource_root / "tools" / "export_aishell_csv_to_kaldi_data.py", "file"),
        ("validate_data_dir", kaldi_root / "egs" / "wsj" / "s5" / "utils" / "validate_data_dir.sh", "file"),
    ]
    if include_decode:
        checks.append(("nnet3_decode", kaldi_root / "egs" / "wsj" / "s5" / "steps" / "nnet3" / "decode.sh", "file"))
        for rel in manifest.get("defaults", {}).get("required_binaries", []):
            checks.append((f"binary:{rel}", kaldi_root / rel, "file"))
    results = []
    for name, path, kind in checks:
        exists = path.is_dir() if kind == "dir" else path.is_file()
        results.append({"name": name, "status": "passed" if exists else "failed", "detail": str(path)})
    return results


def _runtime_failed(runtime_checks: list[dict]) -> bool:
    return any(item.get("status") == "failed" for item in runtime_checks)


def _plan_needs_kaldi_decode(plan: list[tuple[dict, dict]]) -> bool:
    return any(model.get("validation_type") == "native_kaldi_cuda_triton" for _dataset, model in plan)


def _build_execution(
    *,
    args: argparse.Namespace,
    run_id: str,
    run_dir: Path,
    backends: list[str],
    kaldi_root: Path,
    resource_root: Path,
    include_decode_checks: bool,
    fail_fast: bool,
) -> dict:
    return {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "resume": bool(args.resume),
        "max_utts": args.max_utts,
        "subset": args.max_utts is not None,
        "nj": args.nj,
        "cmd": args.cmd,
        "timeout": args.timeout,
        "prepare_data_only": bool(args.prepare_data_only),
        "force_data_export": bool(args.force_data_export),
        "no_data_export": bool(args.no_data_export),
        "no_validate_data": bool(args.no_validate_data),
        "backends": backends,
        "kaldi_root": str(kaldi_root),
        "kaldi_root_external": kaldi_root != REPO_ROOT.resolve(),
        "resource_root": str(resource_root),
        "runtime_check_scope": "data+decode" if include_decode_checks else "data-only",
        "perf_mode": args.perf_mode,
        "perf_no_gate": bool(args.perf_no_gate),
        "fail_fast": fail_fast,
    }


def _build_summary(
    *,
    manifest: dict,
    manifest_path: Path,
    suite: str,
    platform: str,
    backend_selection: str,
    kaldi_root: Path,
    resource_root: Path,
    run_dir: Path,
    runtime_checks: list[dict],
    execution: dict,
    results: list[dict],
) -> dict:
    return {
        "suite_name": manifest.get("suite_name", "kaldi-asr-test"),
        "suite": suite,
        "suite_description": suite_description(manifest, suite),
        "platform": platform,
        "backend_selection": backend_selection,
        "kaldi_root": str(kaldi_root),
        "resource_root": str(resource_root),
        "manifest_path": str(manifest_path),
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "output_dir": str(run_dir),
        "execution": execution,
        "runtime_checks": runtime_checks,
        "counts": _counts(results),
        "results": results,
    }


def _counts(results: list[dict]) -> dict[str, int]:
    statuses = ["passed", "failed", "blocked", "skipped", "partial"]
    counts = {status: 0 for status in statuses}
    for item in results:
        status = item.get("status", "partial")
        counts[status] = counts.get(status, 0) + 1
    counts["total"] = len(results)
    return counts


def _print_plan(manifest: dict, suite: str, plan: list[tuple[dict, dict]], resource_root: Path, backends: list[str], *, dry_run: bool) -> None:
    mode = "dry-run" if dry_run else "list"
    print(f"ASR {mode}: suite={suite} backends={','.join(backends)}")
    print(f"resource_root={resource_root}")
    print("| Dataset | Model | Adapter | Validation Type | Data Dir |")
    print("|---|---|---|---|---|")
    for dataset, model in plan:
        data_dir = _resource_path(resource_root, dataset["data_dir"])
        print(
            f"| {dataset['name']} | {model['name']} | {model.get('adapter', '-')} | "
            f"{model.get('validation_type', '-')} | {data_dir} |"
        )
    if dry_run:
        print("")
        print("Resolved stages: env-check -> prepare-data -> validate-data -> prepare-model -> decode -> score -> compare -> report")


def _print_summary(summary: dict, report_paths: dict[str, Path]) -> None:
    counts = summary["counts"]
    print(
        "ASR summary: total={total} passed={passed} failed={failed} blocked={blocked} skipped={skipped} partial={partial}".format(
            **counts
        )
    )
    print(f"report: {report_paths['markdown']}")
    print(f"summary: {report_paths['json']}")


def _resolve_output_root(raw_output_root: str | None, platform: str) -> Path:
    if raw_output_root:
        return Path(raw_output_root).resolve()
    return OUTPUT_ROOT / platform / "asr-test"


def _resolve_backends(selection: str, platform: str) -> list[str]:
    if selection == "both":
        # Hygon's DTK runtime exposes the CUDA-compatible Kaldi native path
        # through HIP.  It is a valid same-device denominator for Triton and
        # must not be silently reduced to a Triton-only run.
        if platform in {"nvidia", "hygon"}:
            return ["cuda", "triton"]
        return ["triton"]
    return [selection]


def _resolve_plan_backends(plan: list[tuple[dict, dict]], requested_backends: list[str]) -> list[str]:
    if plan and all(model.get("adapter") == "vosk_smoke" for _dataset, model in plan):
        return ["vosk"]
    return requested_backends


def _normalize_platform(platform: str) -> str:
    aliases = {
        "cuda": "nvidia",
        "gpu": "nvidia",
        "npu": "ascend",
        "mlu": "cambricon",
        "dcu": "hygon",
        "musa-s5000": "mtt",
    }
    return aliases.get(platform, platform)


def _set_hygon_gpu_count(env: dict[str, str]) -> None:
    """Resolve the Hygon scheduler width without assuming a fixed card count.

    ``KALDI_RUN_GPU_COUNT`` remains an explicit override so a caller can limit
    a run to a subset of visible devices.  Otherwise prefer the visibility
    masks, then the HIP-aware PyTorch runtime, and finally DTK's command-line
    tools.  If no probe is available we leave the variable unset; the local
    runner's conservative single-device fallback is safer than inventing a
    machine-specific count.
    """
    explicit = env.get("KALDI_RUN_GPU_COUNT")
    if explicit is not None:
        try:
            count = int(explicit)
        except ValueError as exc:
            raise ValueError("KALDI_RUN_GPU_COUNT must be a positive integer") from exc
        if count <= 0:
            raise ValueError("KALDI_RUN_GPU_COUNT must be a positive integer")
        env["KALDI_RUN_GPU_COUNT"] = str(count)
        return

    count = _visible_hygon_device_count(env)
    if count is None:
        count = _runtime_hygon_device_count(env)
    if count is not None and count > 0:
        env["KALDI_RUN_GPU_COUNT"] = str(count)


def _visible_hygon_device_count(env: dict[str, str]) -> int | None:
    """Count devices explicitly exposed by HIP/CUDA visibility masks."""
    for key in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
        if key not in env:
            continue
        raw = env[key].strip()
        if not raw or raw == "-1":
            return 0
        values = [item.strip() for item in raw.split(",") if item.strip()]
        values = [item for item in values if item != "-1"]
        if values:
            return len(values)
    return None


def _runtime_hygon_device_count(env: dict[str, str] | None = None) -> int | None:
    """Probe the HIP runtime and DTK tools for the installed device count."""
    try:
        import torch  # type: ignore

        count = int(torch.cuda.device_count())
        if count > 0:
            return count
    except Exception:
        pass

    process_env = os.environ if env is None else env
    dtk_root_text = process_env.get("DTKROOT") or process_env.get("ROCM_PATH")
    dtk_root = Path(dtk_root_text) if dtk_root_text else None
    candidates: list[tuple[str, str, list[str]]] = []
    for name, args in (
        ("rocm-smi", ["--showproductname"]),
        ("rocminfo", []),
    ):
        command = shutil.which(name)
        if command:
            candidates.append((name, command, args))
        if dtk_root is not None:
            bundled = dtk_root / "bin" / name
            if bundled.is_file() and str(bundled) != command:
                candidates.append((name, str(bundled), args))

    for name, command, args in candidates:
        try:
            result = subprocess.run(
                [command, *args],
                check=False,
                capture_output=True,
                text=True,
                timeout=15,
            )
        except (OSError, subprocess.SubprocessError):
            continue
        output = result.stdout + result.stderr
        if name == "rocm-smi":
            matches = set(re.findall(r"(?m)^\s*HCU\[(\d+)\]\s*:\s*Card Series", output))
        else:
            matches = set(re.findall(r"(?mi)^\s*Device Type:\s*(?:GPU|HCU)\s*$", output))
        if matches:
            if name == "rocm-smi":
                return len(matches)
            # rocminfo does not print a stable card index.  HCU appears once
            # per accelerator in normal output; deduplicate only exact lines
            # when the tool emits repeated sections.
            return sum(1 for line in output.splitlines() if re.match(r"^\s*Device Type:\s*(?:GPU|HCU)\s*$", line, re.I))
    return None


def _parse_env_assignments(assignments: list[str]) -> dict[str, str]:
    env: dict[str, str] = {}
    for item in assignments:
        if "=" not in item:
            raise ValueError(f"--env must be KEY=VALUE, got: {item}")
        key, value = item.split("=", 1)
        if not key:
            raise ValueError(f"--env key is empty in: {item}")
        env[key] = value
    return env


def _resource_path(resource_root: Path, value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return resource_root / path


def _data_dir_ready(data_dir: Path) -> bool:
    return all((data_dir / name).is_file() and (data_dir / name).stat().st_size > 0 for name in ["wav.scp", "text", "utt2spk", "spk2utt"])


def _normalize_kaldi_text_whitespace(path: Path) -> None:
    if not path.is_file():
        return
    original = path.read_text(encoding="utf-8", errors="replace")
    normalized_lines = []
    changed = False
    for line in original.splitlines():
        parts = line.split(maxsplit=1)
        if len(parts) != 2:
            normalized_lines.append(line)
            continue
        utt, text = parts
        # Exported FLEURS text may contain embedded control characters.  They
        # are not acoustic content and make Kaldi's strict data-dir validator
        # reject an otherwise usable full-dataset run; remove them while
        # preserving printable Unicode text and whitespace normalization.
        normalized_text = " ".join("".join(ch for ch in text if ch.isprintable()).split())
        normalized_line = f"{utt} {normalized_text}" if normalized_text else utt
        if normalized_line != line:
            changed = True
        normalized_lines.append(normalized_line)
    if changed:
        path.write_text("\n".join(normalized_lines) + "\n", encoding="utf-8")


def _has_blocking_failures(results: list[dict]) -> bool:
    for item in results:
        if item.get("status") == "failed":
            return True
        if item.get("status") == "blocked" and not _is_expected_contract_block(item):
            return True
    return False


def _attach_asr_perf_metrics(result: dict, data_dir: Path, perf_mode: str) -> None:
    """Attach decode-only RTF/throughput metrics without timing data preparation."""
    metric_data_dir = data_dir
    workspace = result.get("workspace")
    if workspace:
        # Adapters copy the isolated source data to ``data/<dataset>`` and
        # Kaldi's MFCC stage creates the measured ``*_hires`` directory.
        # Prefer the latter, while retaining the source directory as a
        # fallback for prepare-only or failed runs.
        workspace_data = Path(workspace) / "data"
        for candidate in (
            workspace_data / f"{result.get('dataset', '')}_hires",
            workspace_data / str(result.get("dataset", "")),
        ):
            if candidate.is_dir() and (candidate / "utt2dur").is_file():
                metric_data_dir = candidate
                break
    audio_seconds = _audio_duration_seconds(metric_data_dir)
    metrics: list[dict] = []
    for backend in result.get("backend_results", []):
        timing = _collect_decode_timing(
            backend=backend,
            data_dir=metric_data_dir,
            artifact_dir=Path(result.get("artifact_dir", metric_data_dir)),
        )
        timing_audio = float(timing.get("audio_seconds", 0.0))
        timing_wall = timing.get("decode_wall_seconds")
        # Concurrent decode wall span is not the sum of overlapping job times.
        # Command time includes scoring; retain it but never substitute it.
        wall_seconds = timing_wall
        measured_audio = timing_audio if timing_audio > 0 else audio_seconds
        metric = {
            "backend": backend.get("backend", "-"),
            "wall_time_seconds": wall_seconds,
            "command_wall_time_seconds": float(backend.get("duration", 0.0)),
            "total_audio_seconds": measured_audio,
            "rtf": wall_seconds / measured_audio if wall_seconds is not None and measured_audio > 0 else None,
            "throughput_hours_per_hour": measured_audio / wall_seconds if wall_seconds is not None and wall_seconds > 0 else None,
            "job_work_seconds": timing.get("job_work_seconds"),
            "decode_wall_status": timing.get("decode_wall_status"),
            "wall_time_resolution_seconds": timing.get("wall_time_resolution_seconds"),
            "rtf_job_p95": timing.get("rtf_job_p95"),
            "rtf_job_p95_status": timing.get("rtf_job_p95_status"),
            "timing_boundary": timing.get("timing_boundary"),
            "utterance_sample_count": timing.get("utterance_sample_count"),
            "expected_utterance_count": timing.get("expected_utterance_count"),
            "coverage": timing.get("coverage"),
            "rtf_p95": timing.get("rtf_p95"),
            "rtf_p95_status": timing.get("rtf_p95_status"),
            "rtf_p95_reason": timing.get("rtf_p95_reason"),
            "rtf_utterance_p95": timing.get("rtf_utterance_p95"),
            "rtf_utterance_p95_status": timing.get("rtf_utterance_p95_status"),
            "rtf_utterance_p95_reason": timing.get("rtf_utterance_p95_reason"),
            "timing_source": timing.get("timing_source"),
            "timing_file": timing.get("timing_file"),
            "timing_sample_count": timing.get("sample_count", 0),
            "first_decode_event": timing.get("first_decode_event"),
        }
        backend["performance"] = metric
        metrics.append(metric)
    result["performance"] = {
        "mode": perf_mode,
        "audio_duration_source": _audio_duration_source(metric_data_dir),
        "audio_duration_data_dir": str(metric_data_dir),
        "backend_metrics": metrics,
        "aggregation_note": "No percentile pooled across CUDA and Triton; use backend_metrics",
    }



def _audio_duration_source(data_dir: Path) -> str:
    if (data_dir / "utt2dur").is_file():
        return "utt2dur"
    if (data_dir / "segments").is_file():
        return "segments"
    return "unavailable"


def _audio_duration_seconds(data_dir: Path) -> float:
    source = _audio_duration_source(data_dir)
    path = data_dir / source
    total = 0.0
    if source == "utt2dur":
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            parts = line.split()
            if len(parts) >= 2:
                try: total += float(parts[1])
                except ValueError: pass
    elif source == "segments":
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            parts = line.split()
            if len(parts) >= 4:
                try: total += max(0.0, float(parts[3]) - float(parts[2]))
                except ValueError: pass
    return total


def _is_expected_contract_block(item: dict) -> bool:
    return (
        item.get("validation_type") == "vosk_smoke_not_migrated_backend"
        and item.get("comparison", {}).get("invariant") == "not_applicable_not_migrated_backend"
        and "blocked_license_unconfirmed" in str(item.get("model_entry", {}).get("status", ""))
    )
