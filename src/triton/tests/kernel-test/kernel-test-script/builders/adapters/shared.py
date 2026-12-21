"""Shared AOT build adapter for kernel-test platforms."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from core.platform_env_record import load_platform_env

from builders import aot_registry
from builders.build_plan import BuildArtifact, BuildPlan, BuildTarget

_FRESHNESS_SUFFIXES = {
    ".cc",
    ".cpp",
    ".cu",
    ".cuh",
    ".h",
    ".hpp",
    ".c",
    ".py",
}


@dataclass(frozen=True)
class BuildExecution:
    ok: bool
    status: str
    reason: str
    artifact_payload: dict
    commands: tuple[str, ...]


def build_plan_for_cases(
    case_ids: list[str],
    *,
    backend: str,
    runtime_device: str,
    platform: str = "nvidia",
) -> BuildPlan:
    targets: list[BuildTarget] = []
    included: set[str] = set()
    for case_id in case_ids:
        spec = aot_registry.get_module_target(platform, case_id)
        public_deps = () if platform in {"ascend", "cambricon", "t-head", "hygon", "mtt"} else spec.public_deps
        for dep in public_deps:
            if dep in included:
                continue
            public_spec = aot_registry.get_public_target(dep)
            included.add(dep)
            targets.append(
                BuildTarget(
                    id=public_spec.id,
                    kind="shared-lib",
                    scope="public",
                    platform=platform,
                    module=None,
                    build_backend="existing-lib",
                    script=None,
                    inputs=(public_spec.artifact_path.as_posix(),),
                    artifacts=(
                        BuildArtifact(
                            key=public_spec.artifact_key,
                            type=public_spec.artifact_type,
                            path=public_spec.artifact_path.as_posix(),
                            preload_order=public_spec.preload_order,
                        ),
                    ),
                    metadata={
                        "source_roots": [path.as_posix() for path in public_spec.source_roots],
                    },
                )
            )
        if backend == "cuda":
            continue
        if spec.module in included:
            continue
        included.add(spec.module)
        targets.append(
            BuildTarget(
                id=f"module.{spec.module}",
                kind="kernel-lib",
                scope="module",
                platform=platform,
                module=spec.module,
                build_backend=spec.build_backend,
                script=spec.script_path.as_posix(),
                inputs=tuple(
                    [spec.script_path.as_posix(), *(path.as_posix() for path in spec.source_inputs)]
                ),
                artifacts=(
                    BuildArtifact(
                        key=spec.generated_artifact_key,
                        type=spec.generated_artifact_type,
                        path=spec.generated_artifact_path.as_posix(),
                        preload_order=10,
                    ),
                ),
                deps=public_deps,
            )
        )
    return BuildPlan(
        schema_version="1.0",
        platform=platform,
        backend=backend,
        runtime_device=runtime_device,
        suite="kernel-test",
        selected_cases=tuple(case_ids),
        targets=tuple(targets),
        metadata={"adapter": platform},
    )


def execute_build_plan(
    plan: BuildPlan,
    *,
    build_mode: str,
    build_root: Path,
    dry_run: bool,
) -> BuildExecution:
    logs_dir = build_root / "logs"
    target_manifests_dir = build_root / "target-manifests"
    logs_dir.mkdir(parents=True, exist_ok=True)
    target_manifests_dir.mkdir(parents=True, exist_ok=True)

    commands: list[str] = []
    artifact_records: dict[str, dict] = {}
    target_records: list[dict] = []

    for target in plan.targets:
        script_invoked = False
        target_manifest_payload: dict | None = None
        target_manifest_path: Path | None = None
        invocation_reason = _script_invocation_reason(target, build_mode=build_mode, dry_run=dry_run)
        if target.build_backend == "existing-lib":
            freshness = _existing_lib_freshness_reason(target)
            if freshness is not None:
                invocation_reason = "stale-existing-lib"
                if not dry_run:
                    rebuilt, reason = _rebuild_public_target(
                        target,
                        logs_dir=logs_dir,
                        commands=commands,
                    )
                    if not rebuilt:
                        return BuildExecution(
                            ok=False,
                            status="build_failed" if reason.startswith("Public library rebuild failed") else "artifact_resolve_failed",
                            reason=reason or freshness,
                            artifact_payload={},
                            commands=tuple(commands),
                        )
        if target.script and invocation_reason in {"dry-run", "build-mode-always", "missing-artifact", "stale-artifact"}:
            script_invoked = True
            target_manifest_path = target_manifests_dir / f"{target.id}.json"
            primary_artifact = target.artifacts[0]
            invoke_script = Path(__file__).resolve().parents[1] / "invoke_aot.py"
            command = [
                sys.executable,
                str(invoke_script),
                "--platform",
                plan.platform,
                "--module",
                str(target.module or target.id),
                "--target-id",
                target.id,
                "--target-kind",
                target.kind,
                "--target-scope",
                target.scope,
                "--build-backend",
                str(target.build_backend or ""),
                "--script",
                str(target.script),
                "--artifact-key",
                primary_artifact.key,
                "--artifact-type",
                primary_artifact.type,
                "--expected-artifact",
                primary_artifact.path,
                "--output-manifest",
                str(target_manifest_path),
            ]
            for dep in target.deps:
                command.extend(["--dep", dep])
            for item in target.inputs:
                command.extend(["--input", item])
            if dry_run:
                command.append("--dry-run")
            commands.append(" ".join(command))
            log_path = logs_dir / f"{target.id}.log"
            completed = subprocess.run(
                command,
                cwd=build_root,
                capture_output=True,
                text=True,
                check=False,
            )
            log_path.write_text(
                completed.stdout + ("\n" if completed.stdout and completed.stderr else "") + completed.stderr,
                encoding="utf-8",
            )
            if target_manifest_path.exists():
                target_manifest_payload = json.loads(target_manifest_path.read_text(encoding="utf-8"))
            if completed.returncode != 0:
                return BuildExecution(
                    ok=False,
                    status="build_failed",
                    reason=f"AOT script failed for {target.id}: {log_path}",
                    artifact_payload={},
                    commands=tuple(commands),
                )

        artifact_items = []
        for artifact in target.artifacts:
            artifact_path = Path(artifact.path)
            exists = artifact_path.exists()
            record = {
                "key": artifact.key,
                "type": artifact.type,
                "path": artifact.path,
                "required": artifact.required,
                "exists": exists,
                "producer": target.id,
                "preload_order": artifact.preload_order,
                "script_invoked": script_invoked,
                "target_manifest": str(target_manifest_path.resolve()) if target_manifest_path is not None else None,
                "deps": list(target.deps),
            }
            artifact_records[artifact.key] = record
            artifact_items.append(record)
            if artifact.required and not exists and not dry_run:
                return BuildExecution(
                    ok=False,
                    status="artifact_resolve_failed",
                    reason=f"Missing required artifact for {target.id}: {artifact.path}",
                    artifact_payload={},
                    commands=tuple(commands),
                )
        target_record = {
            "id": target.id,
            "kind": target.kind,
            "scope": target.scope,
            "module": target.module,
            "build_backend": target.build_backend,
            "script": target.script,
            "deps": list(target.deps),
            "inputs": list(target.inputs),
            "invocation_reason": invocation_reason,
            "target_manifest": str(target_manifest_path.resolve()) if target_manifest_path is not None else None,
            "target_manifest_payload": target_manifest_payload,
            "artifacts": artifact_items,
            "metadata": target.metadata,
        }
        if target_manifest_payload:
            target_record["target_manifest_payload"] = _enrich_target_manifest(
                target_manifest_payload,
                target=target,
                target_manifest_path=target_manifest_path,
                invocation_reason=invocation_reason,
                artifacts=artifact_items,
            )
            target_manifest_path.write_text(
                json.dumps(target_record["target_manifest_payload"], ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        target_records.append(target_record)

    for target in plan.targets:
        if target.build_backend != "existing-lib":
            continue
        if _existing_lib_freshness_reason(target) is None:
            continue
        if dry_run:
            continue
        rebuilt, reason = _rebuild_public_target(
            target,
            logs_dir=logs_dir,
            commands=commands,
            log_suffix=".post",
        )
        if not rebuilt:
            return BuildExecution(
                ok=False,
                status="build_failed" if reason.startswith("Public library rebuild failed") else "artifact_resolve_failed",
                reason=reason,
                artifact_payload={},
                commands=tuple(commands),
            )

    payload = {
        "schema_version": "1.0",
        "platform": plan.platform,
        "backend": plan.backend,
        "runtime_device": plan.runtime_device,
        "build_mode": build_mode,
        "selected_cases": list(plan.selected_cases),
        "targets": target_records,
        "artifacts": artifact_records,
        "target_manifests": {
            target["id"]: target["target_manifest"] for target in target_records if target.get("target_manifest")
        },
        "python_paths": [(aot_registry.REPO_ROOT / "src").as_posix()],
        "env": {
            "LD_LIBRARY_PATH": _runtime_library_paths(plan, artifact_records),
            **_platform_runtime_env(plan.platform),
        },
        "commands": commands,
    }
    return BuildExecution(
        ok=True,
        status="ready" if not dry_run else "planned",
        reason="",
        artifact_payload=payload,
        commands=tuple(commands),
    )


def _runtime_library_paths(plan: BuildPlan, records: dict[str, dict]) -> list[str]:
    """Return a complete, deterministic NVIDIA user-space library path.

    Artifact directories alone omit Kaldi's bundled BLAS/Fortran runtimes;
    the dynamic loader then resolves a different libgfortran/libblas (or a
    stale CUDA dependency), poisoning the CUDA context before the first case.
    """
    paths = [str(Path(r["path"]).resolve().parent) for r in records.values() if r.get("exists")]
    if plan.platform == "t-head":
        # The public kaldi libs are hand-relinked with a RUNPATH that covers
        # OpenFst/OpenBLAS/CUDA SDK but not the AOT-generated triton_*.so
        # runtime libraries (linked as DT_NEEDED).  The generated dirs are
        # artifact dirs, so the record loop above already covers those; the
        # public-lib dir must also be on the path for the triton_* symlinks
        # placed next to libkaldi-cudadecoder.so.
        root = aot_registry.REPO_ROOT
        paths.extend([
            str(root / "src" / "cudadecoder"),
            str(root / "src" / "cudamatrix"),
            str(root / "src" / "cudafeat"),
            str(root / "src" / "chain"),
            "/usr/local/PPU_SDK/CUDA_SDK/lib64",
        ])
    if plan.platform == "nvidia":
        root = aot_registry.REPO_ROOT
        paths.extend([
            str(root / "src" / "lib"),
            str(root / "tools" / "openblas" / "usr" / "lib" / "x86_64-linux-gnu" / "openblas-pthread"),
            str(root / "tools" / "openblas" / "usr" / "lib"),
            str(root / "tools" / "gfortran" / "usr" / "lib" / "x86_64-linux-gnu"),
            str(root / "tools" / "gfortran" / "usr" / "lib"),
            "/usr/local/cuda/lib64",
        ])
    return list(dict.fromkeys(p for p in paths if Path(p).exists()))
def _platform_runtime_env(platform: str) -> dict:
    if platform == "cambricon":
        neuware_home = Path("/usr/local/neuware")
        return {
            "NEUWARE_HOME": neuware_home.as_posix(),
            "PATH": [str(neuware_home / "bin")],
            "LD_LIBRARY_PATH": [str(neuware_home / "lib64")],
            "PYTHONNOUSERSITE": "1",
            "TORCH_DEVICE_BACKEND_AUTOLOAD": "0",
        }
    if platform == "t-head":
        thead_cuda = Path("/usr/local/PPU_SDK/CUDA_SDK")
        return {
            "CUDA_PATH": thead_cuda.as_posix(),
            "PPU_SDK": str(thead_cuda.parent),
            "PATH": [str(thead_cuda / "bin")],
        }
    if platform == "hygon":
        payload = load_platform_env("hygon", "runtime")
        env = dict(payload.get("env", {}))
        env["PATH"] = list(payload.get("path_entries", []))
        env["LD_LIBRARY_PATH"] = list(payload.get("library_paths", []))
        env["KERNEL_TEST_HYGON_ENV_RECORD"] = str(payload.get("record_path") or "")
        return env
    if platform == "mtt":
        # Respect an already-configured MUSA_HOME (e.g. the audit container
        # sets /opt/musa-sdk/...); a hardcoded host absolute path would fail
        # in the container, where the host default path does not exist and
        # triton's mtgpu backend would fail to find libdevice.31.bc. Same
        # precedence as builders/invoke_aot.py:_apply_mtt_compiler_env.
        musa_home = Path(
            os.environ.get("MUSA_HOME")
            or "/opt/musa-sdk/MUSA_Toolkits_4.3.6/musa_toolkits_4.3.6"
        )
        return {
            "MUSA_HOME": musa_home.as_posix(),
            "MUSA_PATH": musa_home.as_posix(),
            "MUSA_LIBDEVICE_PATH": str(musa_home / "mtgpu" / "bitcode" / "libdevice.31.bc"),
            "PATH": [str(musa_home / "bin")],
            "LD_LIBRARY_PATH": [
                str(musa_home / "lib"),
                # /opt/musa-sdk/driver_lib is intentionally omitted: it
                # carries a 4.3.6 user-space libmusa.so.4 that mismatches the
                # installed 3.3.5 kernel driver ("MUSA driver error:
                # initialization error"). The system libmusa.so.4 is used.
            ],
            "PYTHONNOUSERSITE": "1",
        }
    return {}


def _script_invocation_reason(target: BuildTarget, *, build_mode: str, dry_run: bool) -> str:
    if not target.script:
        return "no-script"
    if dry_run or not target.script:
        return "dry-run"
    if build_mode == "never":
        return "build-mode-never"
    if build_mode == "always":
        return "build-mode-always"
    artifact_paths = [Path(artifact.path) for artifact in target.artifacts]
    if any(not path.exists() for path in artifact_paths):
        return "missing-artifact"
    input_paths = [Path(item) for item in target.inputs]
    existing_inputs = [path for path in input_paths if path.exists()]
    if not existing_inputs:
        return "reuse-existing-artifacts"
    newest_input_mtime = max(path.stat().st_mtime for path in existing_inputs)
    oldest_artifact_mtime = min(path.stat().st_mtime for path in artifact_paths)
    if newest_input_mtime > oldest_artifact_mtime:
        return "stale-artifact"
    return "reuse-existing-artifacts"


def _enrich_target_manifest(
    payload: dict,
    *,
    target: BuildTarget,
    target_manifest_path: Path | None,
    invocation_reason: str,
    artifacts: list[dict],
) -> dict:
    enriched = dict(payload)
    enriched["target"] = {
        "id": target.id,
        "kind": target.kind,
        "scope": target.scope,
        "module": target.module,
        "build_backend": target.build_backend,
    }
    enriched["inputs"] = list(target.inputs)
    enriched["deps"] = list(target.deps)
    enriched["artifacts"] = artifacts
    enriched["invocation_reason"] = invocation_reason
    enriched["target_manifest_path"] = str(target_manifest_path.resolve()) if target_manifest_path is not None else None
    return enriched


def _existing_lib_freshness_reason(target: BuildTarget) -> str | None:
    artifact_paths = [Path(item.path) for item in target.artifacts]
    if not artifact_paths or any(not item.exists() for item in artifact_paths):
        return None
    source_roots = [Path(item) for item in (target.metadata or {}).get("source_roots", [])]
    if not source_roots:
        return None

    oldest_artifact = min(artifact_paths, key=lambda item: item.stat().st_mtime)
    oldest_artifact_mtime = oldest_artifact.stat().st_mtime
    newest_source: Path | None = None
    newest_source_mtime = 0.0

    for root in source_roots:
        if not root.exists():
            continue
        if root.is_file():
            candidates = [root] if root.suffix in _FRESHNESS_SUFFIXES else []
        else:
            candidates = [item for item in root.rglob("*") if item.is_file() and item.suffix in _FRESHNESS_SUFFIXES]
        for candidate in candidates:
            # Skip artifacts themselves if source roots overlap generated outputs.
            if candidate in artifact_paths:
                continue
            mtime = candidate.stat().st_mtime
            if mtime > newest_source_mtime:
                newest_source_mtime = mtime
                newest_source = candidate

    if newest_source is None or newest_source_mtime <= oldest_artifact_mtime:
        return None

    return (
        f"Existing shared library is stale for {target.id}: "
        f"{oldest_artifact} is older than source {newest_source}. "
        "Please rebuild public Kaldi libraries before running kernel-test "
        "(do not validate against historical .so artifacts)."
    )


def _public_rebuild_command(target: BuildTarget) -> list[str] | None:
    if target.build_backend != "existing-lib" or not target.artifacts:
        return None
    artifact = Path(target.artifacts[0].path)
    if not artifact.name.startswith("libkaldi-") or artifact.suffix != ".so":
        return None
    return ["make", "-C", str(artifact.parent), "-B", artifact.name, "-j4"]


def _rebuild_public_target(
    target: BuildTarget,
    *,
    logs_dir: Path,
    commands: list[str],
    log_suffix: str = "",
) -> tuple[bool, str]:
    freshness = _existing_lib_freshness_reason(target)
    rebuild_command = _public_rebuild_command(target)
    if rebuild_command is None:
        return False, freshness or f"No rebuild command available for {target.id}"
    commands.append(" ".join(rebuild_command))
    log_path = logs_dir / f"{target.id}{log_suffix}.log"
    completed = subprocess.run(
        rebuild_command,
        capture_output=True,
        text=True,
        check=False,
    )
    log_path.write_text(
        completed.stdout
        + ("\n" if completed.stdout and completed.stderr else "")
        + completed.stderr,
        encoding="utf-8",
    )
    if completed.returncode != 0:
        return False, f"Public library rebuild failed for {target.id}: {log_path}"
    freshness_after = _existing_lib_freshness_reason(target)
    if freshness_after is not None:
        return False, freshness_after
    return True, ""
