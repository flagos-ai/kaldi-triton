"""Manifest helpers for the official Kaldi unit-test suite."""

from __future__ import annotations

import json
from pathlib import Path


def default_manifest_path() -> Path:
    return Path(__file__).resolve().parents[2] / "unit-test-manifest" / "kaldi-official-make-test.json"


def load_manifest(path: Path | None) -> dict:
    target = (path or default_manifest_path()).resolve()
    data = json.loads(target.read_text(encoding="utf-8"))
    data["_manifest_path"] = str(target)
    return data


def module_skip_reason(manifest: dict, module_name: str, platform: str) -> str | None:
    for rule in manifest.get("skip_rules", []):
        if rule.get("module") == module_name:
            return rule.get("reason", "skipped by manifest")
    for rule in manifest.get("platform_overrides", {}).get(platform, {}).get("skip_rules", []):
        if rule.get("module") == module_name:
            return rule.get("reason", "skipped by platform override")
    return None


def module_requirement_reason(manifest: dict, module_name: str, src_root: Path) -> str | None:
    repo_root = src_root.parent
    for rule in manifest.get("global_requirements", []):
        if not _requirement_satisfied(rule, repo_root):
            return rule.get("reason", "global prerequisites not satisfied")
    for rule in manifest.get("module_requirements", []):
        if rule.get("module") != module_name:
            continue
        if _requirement_satisfied(rule, repo_root):
            return None
        return rule.get("reason", "module prerequisites not satisfied")
    return None


def expected_failure_reason(manifest: dict, module_name: str, test_name: str) -> str | None:
    for rule in manifest.get("expected_failures", []):
        if rule.get("module") == module_name and rule.get("test") == test_name:
            return rule.get("reason", "expected failure")
    return None


def merge_profile_settings(manifest: dict, platform: str) -> dict:
    merged = dict(manifest.get("profile", {}))
    platform_profile = (
        manifest.get("platform_overrides", {})
        .get(platform, {})
        .get("profile", {})
    )

    for key, value in platform_profile.items():
        if key == "forbidden_patterns":
            merged[key] = list(merged.get(key, [])) + list(value)
        elif key == "artifact_globs":
            merged[key] = list(merged.get(key, [])) + list(value)
        else:
            merged[key] = value

    merged["forbidden_patterns"] = _dedupe(merged.get("forbidden_patterns", []))
    merged["artifact_globs"] = _dedupe(merged.get("artifact_globs", []))
    return merged


def _dedupe(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        result.append(value)
    return result


def _requirement_satisfied(rule: dict, repo_root: Path) -> bool:
    for relpath in rule.get("all_of", []):
        if not (repo_root / relpath).exists():
            return False

    any_groups = rule.get("any_of", [])
    for group in any_groups:
        if not any((repo_root / relpath).exists() for relpath in group):
            return False
    return True
