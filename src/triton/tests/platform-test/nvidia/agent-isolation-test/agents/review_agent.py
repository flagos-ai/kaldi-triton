"""
review_agent.py — Agent 2: Independent Code Reviewer.

职责：
  接收 Writer Agent 的结构化产物和 icv_engine 的静态分析结果，
  对三层接口契约进行独立的 LLM 语义审查，输出合并后的 review_result。

隔离边界：
  Review Agent **看不到** Writer Agent 的推理过程和对话历史。
  它只接收两类输入：
    1. writer_result（代码文件内容 + 接口清单）
    2. static_icv（icv_engine 的纯机械性检查结果）
  通过独立上下文审查，避免"确认偏误"——即不会因为知道作者
  的意图而对问题视而不见。
"""

import json
from pathlib import Path

from .base_agent import BaseAgent

PROMPTS_DIR = Path(__file__).parent.parent / "prompts"

_RANK = {"PASS": 0, "WARN": 1, "FAIL": 2}


class ReviewAgent:
    """
    Agent 2 — Independent Code Reviewer.

    Input:
      writer_result: dict from WriterAgent.run()
      static_icv:   dict from icv_engine.run_icv()

    Output: review_result dict
      {
        "module_id":      str,
        "static_icv":     dict,   # raw icv_engine output
        "llm_review":     dict,   # LLM verdict per kernel
        "overall_verdict": "PASS|WARN|FAIL"
      }
    """

    def __init__(self):
        system = (PROMPTS_DIR / "review_system.md").read_text(encoding="utf-8")
        self._agent = BaseAgent(system_prompt=system)

    def run(self, writer_result: dict, static_icv: dict) -> dict:
        # Pass JIT source content (primary review target) + manifest + static results.
        # Intentionally omit generated_cc to reduce token usage — h file is sufficient.
        user_payload = {
            "writer_result": {
                "module_id": writer_result["module_id"],
                "label":     writer_result["label"],
                "manifest":  writer_result["manifest"],
                "jit_content": [
                    {"path": f["path"], "content": f["content"]}
                    for f in writer_result["files"]["jit"]
                    if not f["missing"]
                ],
                "generated_h_content": [
                    {"path": f["path"], "content": f["content"]}
                    for f in writer_result["files"]["generated_h"]
                    if not f["missing"]
                ],
                "dispatch_content": [
                    {"path": f["path"], "content": f["content"]}
                    for f in writer_result["files"]["dispatch"]
                    if not f["missing"]
                ],
            },
            "static_icv": static_icv,
        }

        try:
            llm_review = self._agent.run_json(
                json.dumps(user_payload, ensure_ascii=False),
                max_tokens=8192,
            )
        except json.JSONDecodeError as e:
            llm_review = {
                "kernel_reviews":   [],
                "overall_verdict":  "FAIL",
                "summary":          f"LLM review JSON parse failed: {e}",
            }
        except Exception as e:
            llm_review = {
                "kernel_reviews":   [],
                "overall_verdict":  "FAIL",
                "summary":          f"LLM review failed: {e}",
            }

        # Final verdict = worse of static and LLM
        static_verdict = static_icv.get("overall_verdict", "PASS")
        llm_verdict    = llm_review.get("overall_verdict", "PASS")
        overall        = _worse(static_verdict, llm_verdict)

        return {
            "module_id":       writer_result["module_id"],
            "static_icv":      static_icv,
            "llm_review":      llm_review,
            "overall_verdict": overall,
        }


def _worse(a: str, b: str) -> str:
    return a if _RANK.get(a, 0) >= _RANK.get(b, 0) else b
