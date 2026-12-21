"""
test_agent.py — Agent 3: Test Engineer.

职责：
  接收 Writer Agent 的代码产物和 Review Agent 的审查结果，
  独立设计并生成测试用例；若 GPU 可用则自动运行，否则标记为待执行。

隔离边界：
  Test Agent **看不到** Writer Agent 和 Review Agent 的推理过程。
  它只接收：
    1. writer_result（JIT 源代码）
    2. review_result（每个 kernel 的 verdict 和 issues，不含推理链）
  基于代码本身和已知缺陷设计测试，而不是为了"通过"某个特定实现。
"""

import json
import subprocess
import sys
from pathlib import Path

from .base_agent import BaseAgent

PROMPTS_DIR = Path(__file__).parent.parent / "prompts"

# kaldi Triton 测试目录（从文件位置推导，不依赖 modules.json）
_KALDI_TRITON_BASE = Path(__file__).parents[3]   # kaldi/src/triton/
_KALDI_TESTS_DIR   = _KALDI_TRITON_BASE / "tests"


class TestAgent:
    """
    Agent 3 — Test Engineer.

    Input:
      writer_result: dict from WriterAgent.run()
      review_result: dict from ReviewAgent.run()
      run_dir:       Path to current run directory (for saving artifacts)

    Output: test_result dict
      {
        "module_id":     str,
        "test_files":    [{"path": str, "content": str}],
        "test_cases":    [{"name": str, "target_kernel": str, "description": str}],
        "gpu_available": bool,
        "run_results":   [{"test_name": str, "status": "PASS|FAIL|SKIP", "output": str}],
        "overall":       "PASS|FAIL|SKIP"
      }
    """

    def __init__(self):
        system = (PROMPTS_DIR / "test_system.md").read_text(encoding="utf-8")
        self._agent = BaseAgent(system_prompt=system)

    def run(self, writer_result: dict, review_result: dict, run_dir: Path) -> dict:
        module_id    = writer_result["module_id"]
        gpu_available = _check_gpu()

        # Compose review summary (verdicts only, no reasoning chains)
        kernel_verdicts = []
        for r in review_result.get("llm_review", {}).get("kernel_reviews", []):
            kernel_verdicts.append({
                "kernel":  r["kernel"],
                "verdict": r["verdict"],
                "issues":  r.get("issues", []),
            })
        # Fall back to static ICV if LLM review has no kernel_reviews
        if not kernel_verdicts:
            for r in review_result.get("static_icv", {}).get("kernel_results", []):
                kernel_verdicts.append({
                    "kernel":  r["kernel"],
                    "verdict": r["verdict"],
                    "issues":  r.get("issues", []),
                })

        user_payload = {
            "module_id": module_id,
            "jit_content": [
                {"path": f["path"], "content": f["content"]}
                for f in writer_result["files"]["jit"]
                if not f["missing"]
            ],
            "review_summary": {
                "overall_verdict": review_result["overall_verdict"],
                "kernel_verdicts": kernel_verdicts,
                "static_summary":  review_result["static_icv"].get("summary", ""),
            },
            "gpu_available": gpu_available,
        }

        try:
            llm_out = self._agent.run_json(
                json.dumps(user_payload, ensure_ascii=False),
                max_tokens=16384,
            )
        except json.JSONDecodeError as e:
            return _error_result(module_id, gpu_available, f"JSON parse failed: {e}")
        except Exception as e:
            return _error_result(module_id, gpu_available, str(e))

        test_content = llm_out.get("test_file_content", "")
        test_cases   = llm_out.get("test_cases", [])

        # --- Write test file to run_dir ---
        test_filename = f"test_{module_id}_agent.py"
        run_test_file = run_dir / test_filename
        run_test_file.write_text(test_content, encoding="utf-8")

        # --- Also write to kaldi tests dir ---
        kaldi_test_file = None
        try:
            _KALDI_TESTS_DIR.mkdir(parents=True, exist_ok=True)
            kaldi_test_file = _KALDI_TESTS_DIR / test_filename
            kaldi_test_file.write_text(test_content, encoding="utf-8")
        except Exception:
            kaldi_test_file = None

        saved_files = [{"path": str(run_test_file), "content": test_content}]
        if kaldi_test_file:
            saved_files.append({"path": str(kaldi_test_file), "content": test_content})

        # --- Run tests if GPU available ---
        if gpu_available and test_content.strip():
            run_results, overall = _run_pytest(run_test_file)
        else:
            run_results = [
                {"test_name": tc["name"], "status": "SKIP", "output": "No GPU available"}
                for tc in test_cases
            ]
            overall = "SKIP"

        return {
            "module_id":     module_id,
            "test_files":    saved_files,
            "test_cases":    test_cases,
            "priority_tests": llm_out.get("priority_tests", []),
            "gpu_available": gpu_available,
            "run_results":   run_results,
            "overall":       overall,
        }


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _check_gpu() -> bool:
    try:
        r = subprocess.run(
            ["nvidia-smi"], capture_output=True, timeout=5
        )
        return r.returncode == 0
    except Exception:
        return False


def _run_pytest(test_file: Path) -> tuple[list, str]:
    """Run pytest on test_file. Returns (results, overall)."""
    try:
        r = subprocess.run(
            [
                sys.executable, "-m", "pytest",
                str(test_file), "-v", "--tb=short", "--timeout=120",
            ],
            capture_output=True, text=True, timeout=300,
        )
        output = r.stdout + r.stderr
        results = []
        for line in output.splitlines():
            if " PASSED" in line and "::" in line:
                name = line.split("::")[1].split()[0]
                results.append({"test_name": name, "status": "PASS", "output": ""})
            elif " FAILED" in line and "::" in line:
                name = line.split("::")[1].split()[0]
                results.append({"test_name": name, "status": "FAIL", "output": ""})
            elif " ERROR" in line and "::" in line:
                name = line.split("::")[1].split()[0]
                results.append({"test_name": name, "status": "FAIL", "output": "ERROR"})
        overall = "PASS" if r.returncode == 0 else "FAIL"
        return results, overall
    except subprocess.TimeoutExpired:
        return [{"test_name": "all", "status": "FAIL", "output": "Timeout (300s)"}], "FAIL"
    except Exception as e:
        return [{"test_name": "all", "status": "FAIL", "output": str(e)}], "FAIL"


def _error_result(module_id: str, gpu: bool, msg: str) -> dict:
    return {
        "module_id":     module_id,
        "test_files":    [],
        "test_cases":    [],
        "priority_tests": [],
        "gpu_available": gpu,
        "run_results":   [{"test_name": "all", "status": "FAIL", "output": msg}],
        "overall":       "FAIL",
    }
