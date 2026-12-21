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

ICVTEST_DIR = Path(__file__).parent
TRITON_ROOT = Path(__file__).parents[4]
KALDI_SRC = TRITON_ROOT.parent
ASCEND_ROOT = TRITON_ROOT

with open(ICVTEST_DIR / "modules.json") as f:
    _MANIFEST = json.load(f)

_raw_base = _MANIFEST.get("_base", "__triton_root__")
if _raw_base == "__triton_root__":
    _BASE = TRITON_ROOT
elif _raw_base == "__npu_root__":
    _BASE = ASCEND_ROOT
else:
    _BASE = Path(_raw_base)

_raw_dispatch = _MANIFEST.get("_dispatch_base", "__kaldi_src__")
_DISPATCH_BASE = KALDI_SRC if _raw_dispatch == "__kaldi_src__" else Path(_raw_dispatch)

# Build module lookup: id -> module dict
_MODULE_MAP: Dict[str, Dict] = {m["id"]: m for m in _MANIFEST["modules"]}


def _read(path: Path) -> Optional[str]:
    if path.exists():
        return path.read_text(encoding="utf-8")
    return None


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

    def load_files(paths, base):
        result = []
        for rel in paths:
            abs_path = base / rel
            content = _read(abs_path)
            missing = content is None
            if missing:
                warnings.append(f"MISSING: {abs_path}")
            result.append({"path": str(abs_path), "content": content, "missing": missing})
        return result

    def load_file(rel, base):
        if rel is None:
            return None
        abs_path = base / rel
        content = _read(abs_path)
        if content is None:
            warnings.append(f"MISSING: {abs_path}")
        return {"path": str(abs_path), "content": content, "missing": content is None}

    result = {
        "module": mod,
        "jit": load_files(mod["jit_files"], _BASE),
        "aot_script": load_file(mod.get("aot_script"), _BASE),
        "generated_h": load_files(mod["generated_h"], _BASE),
        "generated_cc": load_files(mod["generated_cc"], _BASE),
        "dispatch": load_files(mod["dispatch_files"], _DISPATCH_BASE),
        "test_unit": load_file(mod.get("test_unit"), _BASE),
        "test_dispatch": load_file(mod.get("test_dispatch"), _BASE),
        "warnings": warnings,
    }

    return result


def list_modules():
    return [{"id": m["id"], "label": m.get("label", m["id"])} for m in _MANIFEST["modules"]]


if __name__ == "__main__":
    import sys
    mid = sys.argv[1] if len(sys.argv) > 1 else "vec_rowcol"
    data = resolve_module(mid)
    print(f"Module: {data['module']['label']}")
    macro = data['module'].get('have_npu_macro') or data['module'].get('have_triton_macro', 'UNKNOWN')
    print(f"Macro:  {macro}")
    for role in ("jit", "generated_h", "generated_cc", "dispatch"):
        for f in data[role]:
            status = "MISSING" if f["missing"] else f"OK ({len(f['content'])} chars)"
            print(f"  [{role}] {f['path']}: {status}")
    if data["warnings"]:
        print("WARNINGS:")
        for w in data["warnings"]:
            print(f"  {w}")
