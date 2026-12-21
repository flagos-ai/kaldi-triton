"""Manifest loading and selection for ASR tests."""

from __future__ import annotations

import json
from pathlib import Path


ASR_TEST_ROOT = Path(__file__).resolve().parents[2]


def default_manifest_path() -> Path:
    return ASR_TEST_ROOT / "asr-test-case" / "asr-test-manifest.json"


def load_manifest(path: Path) -> dict:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["_manifest_path"] = str(path.resolve())
    _validate_manifest(manifest)
    return manifest


def select_datasets(manifest: dict, suite_name: str, requested: list[str]) -> list[dict]:
    datasets_by_name = {item["name"]: dict(item) for item in manifest.get("datasets", [])}
    if requested:
        names = requested
    else:
        suites = manifest.get("suites", {})
        if suite_name not in suites:
            raise ValueError(f"unknown ASR suite: {suite_name}")
        names = list(suites[suite_name].get("datasets", []))

    selected: list[dict] = []
    missing: list[str] = []
    for name in names:
        item = datasets_by_name.get(name)
        if item is None:
            missing.append(name)
            continue
        selected.append(item)
    if missing:
        raise ValueError(f"unknown ASR dataset(s): {', '.join(missing)}")
    return selected


def model_for_dataset(manifest: dict, dataset: dict) -> dict:
    model_name = dataset.get("model")
    model = manifest.get("models", {}).get(model_name)
    if model is None:
        raise ValueError(f"dataset {dataset['name']} references unknown model: {model_name}")
    result = dict(model)
    result["name"] = model_name
    return result


def suite_description(manifest: dict, suite_name: str) -> str:
    return str(manifest.get("suites", {}).get(suite_name, {}).get("description", ""))


def _validate_manifest(manifest: dict) -> None:
    if "datasets" not in manifest:
        raise ValueError("ASR manifest is missing datasets")
    if "models" not in manifest:
        raise ValueError("ASR manifest is missing models")
    if "suites" not in manifest:
        raise ValueError("ASR manifest is missing suites")
    names = [item.get("name") for item in manifest["datasets"]]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"duplicate ASR dataset names: {', '.join(duplicates)}")
