"""Artifact resolution and loading helpers for kernel-test runtime."""

from __future__ import annotations

import ctypes
import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path

from builders import aot_registry
from runtime.runtime_context import current_artifact_manifest


_LOADED_LIBRARIES: dict[str, ctypes.CDLL] = {}
_RUNTIME_PATHS_APPLIED = False


def resolve_artifact_path(key: str, fallback: str | Path | None = None) -> Path:
    manifest = current_artifact_manifest()
    artifacts = manifest.get("artifacts", {}) if isinstance(manifest, dict) else {}
    record = artifacts.get(key) if isinstance(artifacts, dict) else None
    if isinstance(record, dict):
        path = record.get("path")
        if path:
            resolved = Path(path).resolve()
            if str(record.get("type", "")) == "aot-manifest":
                return _resolve_primary_artifact_from_manifest(resolved)
            return resolved
    default_path = default_artifact_path(key)
    if default_path is not None:
        if default_path.suffix == ".json":
            return _resolve_primary_artifact_from_manifest(default_path)
        return default_path
    if fallback is None:
        raise FileNotFoundError(f"Artifact key '{key}' not found in runtime manifest and no fallback provided.")
    return Path(fallback).resolve()


def apply_runtime_paths() -> None:
    global _RUNTIME_PATHS_APPLIED
    if _RUNTIME_PATHS_APPLIED:
        return
    manifest = current_artifact_manifest()
    env = manifest.get("env", {}) if isinstance(manifest, dict) else {}
    if isinstance(env, dict):
        ld_paths = env.get("LD_LIBRARY_PATH", [])
        if isinstance(ld_paths, list):
            _prepend_env_paths("LD_LIBRARY_PATH", [Path(item) for item in ld_paths])
        path_paths = env.get("PATH", [])
        if isinstance(path_paths, list):
            _prepend_env_paths("PATH", [Path(item) for item in path_paths])
        for key, value in env.items():
            if key in {"LD_LIBRARY_PATH", "PATH"}:
                continue
            # Never overwrite an env var the caller/container already set;
            # keep the same precedence semantics as
            # runtime.runtime_context.apply_runtime_env so a manifest carrying
            # host-local SDK paths cannot clobber the container runtime env.
            if isinstance(value, str) and key not in os.environ:
                os.environ[key] = value
    python_paths = manifest.get("python_paths", []) if isinstance(manifest, dict) else []
    if isinstance(python_paths, list):
        for item in reversed(python_paths):
            path = str(Path(item).resolve())
            if path not in sys.path:
                sys.path.insert(0, path)
    _RUNTIME_PATHS_APPLIED = True


def default_artifact_path(key: str) -> Path | None:
    if key in aot_registry.PUBLIC_TARGETS:
        return aot_registry.get_public_target(key).artifact_path.resolve()
    module = key.removeprefix("module.")
    if module in aot_registry.NVIDIA_MODULE_TARGETS:
        return aot_registry.get_nvidia_module_target(module).generated_artifact_path.resolve()
    if module in aot_registry.ASCEND_MODULE_TARGETS:
        return aot_registry.get_ascend_module_target(module).generated_artifact_path.resolve()
    if module in aot_registry.CAMBRICON_MODULE_TARGETS:
        return aot_registry.get_cambricon_module_target(module).generated_artifact_path.resolve()
    if module in aot_registry.THEAD_MODULE_TARGETS:
        return aot_registry.get_thead_module_target(module).generated_artifact_path.resolve()
    if module in aot_registry.HYGON_MODULE_TARGETS:
        return aot_registry.get_hygon_module_target(module).generated_artifact_path.resolve()
    if module in aot_registry.MTT_MODULE_TARGETS:
        return aot_registry.get_mtt_module_target(module).generated_artifact_path.resolve()
    return None


def ensure_runtime_shared_library_aliases() -> None:
    # The formal contract is the canonical generated artifact path from the
    # registry/manifest. Do not synthesize lib-prefixed aliases at runtime.
    return


def preload_manifest_shared_libraries() -> None:
    ensure_runtime_shared_library_aliases()
    manifest = current_artifact_manifest()
    artifacts = manifest.get("artifacts", {}) if isinstance(manifest, dict) else {}
    records = [item for item in artifacts.values() if isinstance(item, dict)]
    records.sort(key=lambda item: int(item.get("preload_order") or 0))
    for record in records:
        if record.get("type") != "shared-lib":
            continue
        if not record.get("exists", True):
            continue
        key = str(record.get("key") or "")
        path = record.get("path")
        if key and path:
            load_shared_library(key, fallback=path)


def load_shared_library(key: str, fallback: str | Path | None = None) -> ctypes.CDLL:
    if key in _LOADED_LIBRARIES:
        return _LOADED_LIBRARIES[key]
    apply_runtime_paths()
    ensure_runtime_shared_library_aliases()
    path = resolve_artifact_path(key, fallback=fallback)
    with _temporary_cwd(path.parent):
        lib = ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL)
    _LOADED_LIBRARIES[key] = lib
    return lib


def load_public_library(key: str) -> ctypes.CDLL:
    return load_shared_library(key)


def load_module_library(module: str) -> ctypes.CDLL:
    return load_shared_library(f"module.{module}")


def _prepend_env_paths(env_key: str, paths: list[Path]) -> None:
    new_parts = [str(path.resolve()) for path in paths if path.exists()]
    if not new_parts:
        return
    existing = os.environ.get(env_key, "")
    parts = []
    seen = set()
    for item in new_parts + ([part for part in existing.split(":") if part] if existing else []):
        if item not in seen:
            seen.add(item)
            parts.append(item)
    os.environ[env_key] = ":".join(parts)


def _resolve_primary_artifact_from_manifest(path: Path) -> Path:
    payload = json.loads(path.read_text(encoding="utf-8"))
    artifacts = payload.get("artifacts", {}) if isinstance(payload, dict) else {}
    primary = artifacts.get("primary") if isinstance(artifacts, dict) else None
    if not primary:
        raise FileNotFoundError(f"AOT manifest missing primary artifact: {path}")
    return Path(str(primary)).resolve()


@contextmanager
def _temporary_cwd(path: Path):
    prev_cwd = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(prev_cwd)
