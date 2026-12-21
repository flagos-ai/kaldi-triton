"""
file_resolver.py — Load module file contents from modules.json manifest.

Usage:
    from file_resolver import resolve_module
    files = resolve_module("vec_rowcol")
    # files is a dict: {role: {"path": str, "content": str|None, "missing": bool}}
"""

import json
import os
from pathlib import Path
from typing import Dict, Any, Optional

ICVTEST_DIR = Path(__file__).parent          # agent-isolation-test/
TRITON_ROOT = Path(__file__).parents[2]      # kaldi/src/triton/
KALDI_SRC   = Path(__file__).parents[3]      # kaldi/src/

with open(ICVTEST_DIR / "modules.json") as f:
    _MANIFEST = json.load(f)

# Build module lookup: id -> module dict
_MODULE_MAP: Dict[str, Dict] = {m["id"]: m for m in _MANIFEST["modules"]}


def _read(path: Path) -> Optional[str]:
    if path.exists():
        return path.read_text(encoding="utf-8")
    return None


def _resolve_path(role: str, rel: Optional[str]) -> Optional[Path]:
    if rel is None:
        return None

    if role == "jit":
        base = TRITON_ROOT if rel.startswith("kernels/") else KALDI_SRC
    elif role == "dispatch":
        base = KALDI_SRC
    else:
        base = TRITON_ROOT

    return base / rel


def resolve_module(module_id: str) -> Dict[str, Any]:
    """
    Returns a dict with all file contents for the given module.

    Structure:
    {
      "module": {...},          # raw manifest entry
      "jit": [{"path": ..., "content": ..., "missing": bool}, ...],
      "aot_script": {...},
      "generated_h": [...],
      "generated_cc": [...],
      "dispatch": [...],
      "test_unit": {...},
      "test_dispatch": {...},
      "warnings": [...]         # list of missing-file warnings
    }
    """
    if module_id not in _MODULE_MAP:
        available = sorted(_MODULE_MAP.keys())
        raise KeyError(f"Unknown module '{module_id}'. Available: {available}")

    mod = _MODULE_MAP[module_id]
    warnings = []

    def load_files(paths, role):
        result = []
        for rel in paths:
            abs_path = _resolve_path(role, rel)
            content = _read(abs_path)
            missing = content is None
            if missing:
                warnings.append(f"MISSING: {abs_path}")
            result.append({"path": str(abs_path), "content": content, "missing": missing})
        return result

    def load_file(rel, role):
        abs_path = _resolve_path(role, rel)
        if abs_path is None:
            return None
        content = _read(abs_path)
        if content is None:
            warnings.append(f"MISSING: {abs_path}")
        return {"path": str(abs_path), "content": content, "missing": content is None}

    result = {
        "module": mod,
        "jit": load_files(mod["jit_files"], "jit"),
        "aot_script": load_file(mod.get("aot_script"), "aot_script"),
        "generated_h": load_files(mod["generated_h"], "generated_h"),
        "generated_cc": load_files(mod["generated_cc"], "generated_cc"),
        "dispatch": load_files(mod["dispatch_files"], "dispatch"),
        "test_unit": load_file(mod.get("test_unit"), "test_unit"),
        "test_dispatch": load_file(mod.get("test_dispatch"), "test_dispatch"),
        "warnings": warnings,
    }

    return result


def list_modules():
    return [m["id"] for m in _MANIFEST["modules"]]


if __name__ == "__main__":
    import sys
    mid = sys.argv[1] if len(sys.argv) > 1 else "vec_rowcol"
    data = resolve_module(mid)
    print(f"Module: {data['module']['label']}")
    print(f"Macro:  {data['module']['have_triton_macro']}")
    for role in ("jit", "generated_h", "generated_cc", "dispatch"):
        for f in data[role]:
            status = "MISSING" if f["missing"] else f"OK ({len(f['content'])} chars)"
            print(f"  [{role}] {f['path']}: {status}")
    if data["warnings"]:
        print("WARNINGS:")
        for w in data["warnings"]:
            print(f"  {w}")
