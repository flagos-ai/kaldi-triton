"""Datatypes and serialization helpers for kernel-test build plans."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class BuildArtifact:
    key: str
    type: str
    path: str
    required: bool = True
    preload_order: int | None = None


@dataclass(frozen=True)
class BuildTarget:
    id: str
    kind: str
    scope: str
    platform: str
    module: str | None = None
    build_backend: str | None = None
    script: str | None = None
    inputs: tuple[str, ...] = ()
    artifacts: tuple[BuildArtifact, ...] = ()
    deps: tuple[str, ...] = ()
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True)
class BuildPlan:
    schema_version: str
    platform: str
    backend: str
    runtime_device: str
    suite: str
    selected_cases: tuple[str, ...]
    targets: tuple[BuildTarget, ...]
    metadata: dict = field(default_factory=dict)


def build_plan_to_dict(plan: BuildPlan) -> dict:
    payload = asdict(plan)
    payload["targets"] = []
    for target in plan.targets:
        item = asdict(target)
        item["artifacts"] = [asdict(artifact) for artifact in target.artifacts]
        payload["targets"].append(item)
    return payload


def save_build_plan(path: Path, plan: BuildPlan) -> None:
    path.write_text(
        json.dumps(build_plan_to_dict(plan), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

