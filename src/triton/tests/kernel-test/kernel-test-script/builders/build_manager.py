"""Build manager for kernel-test."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from builders.adapters import shared as shared_adapter
from builders.artifact_manifest import load_artifact_manifest, save_artifact_manifest
from builders.build_plan import BuildPlan, save_build_plan
from builders.signature import compute_plan_signature, save_signature
from core.manifest import ManifestCase, TestManifest


@dataclass(frozen=True)
class BuildPreparation:
    ok: bool
    status: str
    reason: str
    build_root: Path
    build_plan_path: Path
    build_signature_path: Path
    artifact_manifest_path: Path
    artifact_manifest: dict
    command_log: tuple[str, ...]


def prepare_kernel_build(
    *,
    platform_name: str,
    manifest: TestManifest,
    selected_cases: list[ManifestCase],
    build_root: Path,
    build_mode: str,
    dry_run: bool,
    artifact_manifest_override: Path | None = None,
) -> BuildPreparation:
    build_root.mkdir(parents=True, exist_ok=True)
    build_plan_path = build_root / "build-plan.json"
    build_signature_path = build_root / "build-signature.json"
    artifact_manifest_path = artifact_manifest_override or (build_root / "artifacts.json")

    if artifact_manifest_override is not None:
        payload = load_artifact_manifest(artifact_manifest_override)
        return BuildPreparation(
            ok=True,
            status="ready",
            reason="",
            build_root=build_root,
            build_plan_path=build_plan_path,
            build_signature_path=build_signature_path,
            artifact_manifest_path=artifact_manifest_override,
            artifact_manifest=payload,
            command_log=(),
        )

    plan = _build_plan(platform_name, manifest, selected_cases)
    save_build_plan(build_plan_path, plan)

    signature = compute_plan_signature(plan)
    save_signature(build_signature_path, signature)

    execution = shared_adapter.execute_build_plan(
        plan,
        build_mode=build_mode,
        build_root=build_root,
        dry_run=dry_run,
    )
    payload = execution.artifact_payload or {
        "schema_version": "1.0",
        "platform": platform_name,
        "status": execution.status,
        "reason": execution.reason,
        "commands": list(execution.commands),
    }
    save_artifact_manifest(artifact_manifest_path, payload)
    return BuildPreparation(
        ok=execution.ok,
        status=execution.status,
        reason=execution.reason,
        build_root=build_root,
        build_plan_path=build_plan_path,
        build_signature_path=build_signature_path,
        artifact_manifest_path=artifact_manifest_path,
        artifact_manifest=payload,
        command_log=execution.commands,
    )


def _build_plan(platform_name: str, manifest: TestManifest, selected_cases: list[ManifestCase]) -> BuildPlan:
    backend = str(manifest.metadata.get("backend", "triton")) or "triton"
    runtime_device = str(manifest.metadata.get("runtime_device", "cuda")) or "cuda"
    case_ids = [case.case_id for case in selected_cases]
    if platform_name in {"nvidia", "ascend", "cambricon", "t-head", "hygon", "mtt"}:
        return shared_adapter.build_plan_for_cases(
            case_ids,
            backend=backend,
            runtime_device=(
                "npu" if platform_name == "ascend"
                else "mlu" if platform_name == "cambricon"
                else "cuda" if platform_name == "hygon"
                else "musa" if platform_name == "mtt"
                else runtime_device
            ),
            platform=platform_name,
        )
    return BuildPlan(
        schema_version="1.0",
        platform=platform_name,
        backend=backend,
        runtime_device=runtime_device,
        suite="kernel-test",
        selected_cases=tuple(case_ids),
        targets=(),
        metadata={"adapter": "unimplemented"},
    )
