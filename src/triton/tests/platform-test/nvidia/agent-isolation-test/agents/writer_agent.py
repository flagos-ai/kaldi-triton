"""
writer_agent.py — Agent 1: Code Artifact Packager.

职责：
  读取已有 Triton 移植代码文件，整理为结构化产物（writer_result），
  并通过 LLM 生成客观的接口清单（manifest）。

隔离边界：
  Writer Agent 是数据的"来源端"。它读取磁盘文件并通过 LLM
  将文件内容提炼为结构化清单，供 Review Agent 独立核查使用。
  Writer Agent 不做任何质量判断。
"""

import json
from pathlib import Path

from .base_agent import BaseAgent

PROMPTS_DIR = Path(__file__).parent.parent / "prompts"
# Max chars per file sent to LLM to avoid token overflow
_MAX_FILE_CHARS = 60_000


class WriterAgent:
    """
    Agent 1 — Code Artifact Packager.

    Input:  resolved dict from file_resolver.resolve_module()
    Output: writer_result dict
      {
        "module_id": str,
        "label": str,
        "files": {
          "jit":          [{"path": str, "content": str, "missing": bool}],
          "generated_h":  [...],
          "generated_cc": [...],
          "dispatch":     [...]
        },
        "manifest": {   # LLM-generated, objective code summary
          "jit_kernels":    [...],
          "aot_signatures": [...],
          "dispatch_calls": [...],
          "missing_files":  [...],
          "notes":          str
        },
        "warnings": [str]
      }
    """

    def __init__(self):
        system = (PROMPTS_DIR / "writer_system.md").read_text(encoding="utf-8")
        self._agent = BaseAgent(system_prompt=system)

    def run(self, resolved: dict) -> dict:
        mod = resolved["module"]

        files = {
            "jit":          _pack(resolved["jit"]),
            "generated_h":  _pack(resolved["generated_h"]),
            "generated_cc": _pack(resolved["generated_cc"]),
            "dispatch":     _pack(resolved["dispatch"]),
        }

        # LLM sees the actual file contents to produce the manifest
        user_payload = {
            "module_id":         mod["id"],
            "label":             mod["label"],
            "have_triton_macro": mod["have_triton_macro"],
            "files":             files,
        }

        try:
            manifest = self._agent.run_json(
                json.dumps(user_payload, ensure_ascii=False),
                max_tokens=4096,
            )
        except json.JSONDecodeError as e:
            manifest = {"error": f"JSON parse failed: {e}", "parse_failed": True}
        except Exception as e:
            manifest = {"error": str(e), "parse_failed": True}

        return {
            "module_id": mod["id"],
            "label":     mod["label"],
            "files":     files,
            "manifest":  manifest,
            "warnings":  resolved["warnings"],
        }


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _pack(file_list: list) -> list:
    """Convert resolved file list to serialisable dicts, truncating large files."""
    result = []
    for f in file_list:
        content = f["content"] or ""
        if len(content) > _MAX_FILE_CHARS:
            content = content[:_MAX_FILE_CHARS] + "\n... [truncated]"
        result.append({
            "path":    f["path"],
            "content": content,
            "missing": f["missing"],
        })
    return result
