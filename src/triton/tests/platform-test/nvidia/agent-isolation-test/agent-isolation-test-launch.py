#!/usr/bin/env python3
"""
agent-isolation-test-launch.py — Pipeline CLI entry point.

Usage:
    python agent-isolation-test-launch.py [module_id] [--mode static|llm]

    No argument  — run ICV for ALL modules sequentially
    module_id    — run ICV for a single module

Modes:
    static  (default)  — Run ICV via static code analysis (no API key needed)
    llm                — Run three-agent isolation pipeline (requires ANTHROPIC_API_KEY)

Examples:
    cd "$KALDI_ROOT"/src/triton/tests/agent-isolation-test
    python agent-isolation-test-launch.py                        # all modules, static mode
    python agent-isolation-test-launch.py vec_rowcol             # single module, static mode
    python agent-isolation-test-launch.py vec_rowcol --mode llm  # single module, LLM mode
    python agent-isolation-test-launch.py --mode static          # all modules, static mode
"""

import argparse
import json
import os
import sys
from datetime import date
from pathlib import Path

# Add agent-isolation-test dir to path
sys.path.insert(0, str(Path(__file__).parent))

from file_resolver import resolve_module, list_modules
from icv_engine import run_icv
from icv_renderer import render_icv_report
from archive import create_run_dir, save_json, save_text, save_pipeline_state


# ---------------------------------------------------------------------------
# Static mode (unchanged)
# ---------------------------------------------------------------------------

def run_static(module_id: str, project: str, out_icv: str = None) -> int:
    """Run ICV using static code analysis engine."""
    print(f"[pipeline] Running static ICV for module: {module_id}")

    # Step 1: Resolve files
    print("[pipeline] Step 1: Resolving module files...")
    resolved = resolve_module(module_id)
    mod = resolved["module"]
    if resolved["warnings"]:
        for w in resolved["warnings"]:
            print(f"  WARNING: {w}")

    # Step 2: Create run directory
    run_dir = create_run_dir(module_id)
    print(f"[pipeline] Run directory: {run_dir}")

    # Save initial state
    state = {
        "task_id": run_dir.name,
        "module_id": module_id,
        "label": mod["label"],
        "project": project,
        "mode": "static",
        "status": "running",
        "steps": {}
    }
    save_pipeline_state(run_dir, state)

    # Save resolved file index (paths only, no content to keep it readable)
    file_index = {
        "jit": [{"path": f["path"], "missing": f["missing"]} for f in resolved["jit"]],
        "generated_h": [{"path": f["path"], "missing": f["missing"]} for f in resolved["generated_h"]],
        "generated_cc": [{"path": f["path"], "missing": f["missing"]} for f in resolved["generated_cc"]],
        "dispatch": [{"path": f["path"], "missing": f["missing"]} for f in resolved["dispatch"]],
    }
    save_json(run_dir, "1_file_index.json", file_index)
    print(f"[pipeline] Step 1: Files resolved ({len(resolved['warnings'])} warnings)")

    # Step 3: Run ICV
    print("[pipeline] Step 2: Running ICV (static analysis)...")
    icv_result = run_icv(resolved)
    save_json(run_dir, "2_icv_result.json", icv_result)
    print(f"[pipeline] Step 2: ICV complete — {icv_result['summary']}")
    print(f"[pipeline]          Overall verdict: {icv_result['overall_verdict']}")

    state["steps"]["icv"] = {
        "verdict": icv_result["overall_verdict"],
        "summary": icv_result["summary"]
    }

    # Gate: FAIL blocks archiving to icv-archive/ directory
    if icv_result["overall_verdict"] == "FAIL":
        state["status"] = "blocked"
        state["block_reason"] = {
            "step": "icv",
            "reason": "ICV FAIL — fix interface mismatches before archiving"
        }
        save_pipeline_state(run_dir, state)
        print(f"[pipeline] BLOCKED: ICV FAIL — see {run_dir}/2_icv_result.json")
        return 1

    # Step 4: Render ICV report
    print("[pipeline] Step 3: Rendering ICV report...")
    md_report = render_icv_report(icv_result, project=project)
    save_text(run_dir, "3_icv_report.md", md_report)

    # Step 5: Archive ICV report
    today = date.today().isoformat()
    icv_dir = Path(__file__).parent / "icv-archive"
    icv_dir.mkdir(parents=True, exist_ok=True)

    icv_md_path = icv_dir / f"{today}-{project}-{module_id}-icv.md"
    icv_json_path = icv_dir / f"{today}-{project}-{module_id}-icv.json"

    if out_icv:
        icv_md_path = Path(out_icv)

    icv_md_path.write_text(md_report, encoding="utf-8")
    with open(icv_json_path, "w", encoding="utf-8") as f:
        json.dump(icv_result, f, ensure_ascii=False, indent=2)

    print(f"[pipeline] Step 3: ICV report archived:")
    print(f"           MD:   {icv_md_path}")
    print(f"           JSON: {icv_json_path}")

    state["status"] = "completed"
    state["icv_report_md"] = str(icv_md_path)
    state["icv_report_json"] = str(icv_json_path)
    save_pipeline_state(run_dir, state)

    print(f"[pipeline] Pipeline completed. Run dir: {run_dir}")
    print()
    print("=" * 60)
    print(f"ICV Summary: {mod['label']}")
    print("=" * 60)
    for r in icv_result["kernel_results"]:
        icon = {"PASS": "✅", "WARN": "⚠️", "FAIL": "❌"}.get(r["verdict"], "?")
        print(f"  {icon} {r['kernel']}")
        for iss in r["issues"]:
            print(f"       [{iss['severity']}] {iss['msg']}")
    print("=" * 60)
    print(f"Overall: {icv_result['overall_verdict']} — {icv_result['summary']}")

    return 0


# ---------------------------------------------------------------------------
# LLM mode — three-agent isolation pipeline
# ---------------------------------------------------------------------------

def run_llm(module_id: str, project: str, out_icv: str = None) -> int:
    """
    Run three-agent isolation pipeline:
      Agent 1 (Writer)  → writer_result.json
      Agent 2 (Review)  → review_result.json   [gate: FAIL stops here]
      Agent 3 (Test)    → test_result.json

    Each agent runs in a completely isolated context.
    Agents communicate only via structured JSON artifacts.
    """
    print(f"[pipeline] Running LLM pipeline for module: {module_id}")
    print(f"[pipeline] Mode: three-agent isolation (Writer → Review → Test)")
    print()

    # --- Resolve files ---
    resolved = resolve_module(module_id)
    mod = resolved["module"]
    if resolved["warnings"]:
        for w in resolved["warnings"]:
            print(f"  WARNING: {w}")

    run_dir = create_run_dir(module_id + "_llm")
    print(f"[pipeline] Run directory: {run_dir}")

    state = {
        "task_id":   run_dir.name,
        "module_id": module_id,
        "label":     mod["label"],
        "project":   project,
        "mode":      "llm",
        "status":    "running",
        "steps":     {},
    }
    save_pipeline_state(run_dir, state)

    file_index = {
        "jit":          [{"path": f["path"], "missing": f["missing"]} for f in resolved["jit"]],
        "generated_h":  [{"path": f["path"], "missing": f["missing"]} for f in resolved["generated_h"]],
        "generated_cc": [{"path": f["path"], "missing": f["missing"]} for f in resolved["generated_cc"]],
        "dispatch":     [{"path": f["path"], "missing": f["missing"]} for f in resolved["dispatch"]],
    }
    save_json(run_dir, "1_file_index.json", file_index)

    # --- Agent 1: Writer ---
    print("[pipeline] ── Agent 1/3: Writer Agent ──────────────────────────")
    from agents.writer_agent import WriterAgent
    try:
        writer_result = WriterAgent().run(resolved)
    except EnvironmentError as e:
        print(f"[pipeline] ERROR: {e}")
        return 1

    save_json(run_dir, "2_writer_result.json", writer_result)
    n_kernels = len(writer_result.get("manifest", {}).get("jit_kernels", []))
    print(f"[pipeline] Writer Agent complete. Kernels in manifest: {n_kernels}")
    state["steps"]["writer"] = {"status": "complete", "kernel_count": n_kernels}
    save_pipeline_state(run_dir, state)

    # --- Agent 2: Review (static ICV + LLM) ---
    print()
    print("[pipeline] ── Agent 2/3: Review Agent ─────────────────────────")
    print("[pipeline]    Step 2a: Running static ICV...")
    static_icv = run_icv(resolved)
    print(f"[pipeline]    Static ICV: {static_icv['summary']} → {static_icv['overall_verdict']}")

    print("[pipeline]    Step 2b: Running LLM review...")
    from agents.review_agent import ReviewAgent
    try:
        review_result = ReviewAgent().run(writer_result, static_icv)
    except EnvironmentError as e:
        print(f"[pipeline] ERROR: {e}")
        return 1

    save_json(run_dir, "3_review_result.json", review_result)
    print(f"[pipeline] Review Agent complete. Overall verdict: {review_result['overall_verdict']}")
    state["steps"]["review"] = {
        "static_verdict": static_icv["overall_verdict"],
        "llm_verdict":    review_result["llm_review"].get("overall_verdict", "N/A"),
        "overall_verdict": review_result["overall_verdict"],
    }
    save_pipeline_state(run_dir, state)

    # Gate: FAIL blocks test agent
    if review_result["overall_verdict"] == "FAIL":
        state["status"] = "blocked"
        state["block_reason"] = {
            "step":   "review",
            "reason": "Review FAIL — fix interface issues before running tests",
        }
        save_pipeline_state(run_dir, state)
        print()
        print(f"[pipeline] BLOCKED: Review FAIL — see {run_dir}/3_review_result.json")
        return 1

    # Archive ICV report (static portion) regardless of LLM result
    _archive_icv(static_icv, project, module_id, out_icv, run_dir)

    # --- Agent 3: Test ---
    print()
    print("[pipeline] ── Agent 3/3: Test Agent ───────────────────────────")
    from agents.test_agent import TestAgent
    try:
        test_result = TestAgent().run(writer_result, review_result, run_dir)
    except EnvironmentError as e:
        print(f"[pipeline] ERROR: {e}")
        return 1

    save_json(run_dir, "4_test_result.json", test_result)
    gpu_str = "GPU available" if test_result["gpu_available"] else "no GPU (SKIP)"
    print(f"[pipeline] Test Agent complete. Overall: {test_result['overall']} ({gpu_str})")
    if test_result["test_files"]:
        for tf in test_result["test_files"]:
            print(f"           Test file: {tf['path']}")

    state["steps"]["test"] = {
        "overall":       test_result["overall"],
        "gpu_available": test_result["gpu_available"],
        "test_count":    len(test_result["test_cases"]),
    }
    state["status"] = "completed"
    save_pipeline_state(run_dir, state)

    # --- Final summary ---
    print()
    print("=" * 60)
    print(f"LLM Pipeline Summary: {mod['label']}")
    print("=" * 60)
    llm_kernels = review_result.get("llm_review", {}).get("kernel_reviews", [])
    for r in llm_kernels:
        icon = {"PASS": "✅", "WARN": "⚠️", "FAIL": "❌"}.get(r["verdict"], "?")
        print(f"  {icon} {r['kernel']}")
        for iss in r.get("issues", []):
            print(f"       [{iss['severity']}] {iss['msg']}")
    print("=" * 60)
    print(f"Review:  {review_result['overall_verdict']}")
    print(f"Test:    {test_result['overall']}")
    print(f"Run dir: {run_dir}")

    return 0


def _archive_icv(static_icv: dict, project: str, module_id: str,
                 out_icv: str | None, run_dir: Path):
    today = date.today().isoformat()
    icv_dir = Path(__file__).parent / "icv-archive"
    icv_dir.mkdir(parents=True, exist_ok=True)

    icv_md_path   = icv_dir / f"{today}-{project}-{module_id}-icv.md"
    icv_json_path = icv_dir / f"{today}-{project}-{module_id}-icv.json"
    if out_icv:
        icv_md_path = Path(out_icv)

    md_report = render_icv_report(static_icv, project=project)
    save_text(run_dir, "3_icv_report.md", md_report)
    icv_md_path.write_text(md_report, encoding="utf-8")
    with open(icv_json_path, "w", encoding="utf-8") as f:
        json.dump(static_icv, f, ensure_ascii=False, indent=2)

    print(f"[pipeline]    ICV report archived:")
    print(f"              MD:   {icv_md_path}")
    print(f"              JSON: {icv_json_path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    all_modules = list_modules()
    parser = argparse.ArgumentParser(
        description="Triton ICV pipeline runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"Available modules: {', '.join(all_modules)}"
    )
    parser.add_argument(
        "module_id", nargs="?", default=None,
        help="Module to analyze. Omit to run ALL modules sequentially."
    )
    parser.add_argument("--project", default="kaldi", help="Project name (default: kaldi)")
    parser.add_argument(
        "--mode", choices=["static", "llm"], default="static",
        help="static: deterministic regex analysis (no API key). "
             "llm: three-agent isolation pipeline (requires ANTHROPIC_API_KEY)."
    )
    parser.add_argument("--out-icv", default=None, help="Override output ICV report path (single-module only)")
    args = parser.parse_args()

    if args.mode == "llm" and not os.environ.get("ANTHROPIC_API_KEY"):
        print("ERROR: ANTHROPIC_API_KEY not set. Use --mode static or export the key.")
        return 1

    runner = run_llm if args.mode == "llm" else run_static

    # Single module
    if args.module_id is not None:
        if args.module_id not in all_modules:
            print(f"ERROR: Unknown module '{args.module_id}'. Available: {all_modules}")
            return 1
        return runner(args.module_id, args.project, args.out_icv)

    # All modules
    print(f"[pipeline] Running {args.mode} ICV for ALL {len(all_modules)} modules")
    print()
    results = {}
    for mid in all_modules:
        print(f"{'=' * 60}")
        ret = runner(mid, args.project, out_icv=None)
        results[mid] = "OK" if ret == 0 else "FAIL"
        print()

    # Final summary
    print("=" * 60)
    print(f"ALL MODULES SUMMARY ({args.mode} mode)")
    print("=" * 60)
    for mid, status in results.items():
        icon = "✅" if status == "OK" else "❌"
        print(f"  {icon} {mid}")
    fail_count = sum(1 for s in results.values() if s == "FAIL")
    print("=" * 60)
    print(f"Result: {len(all_modules) - fail_count}/{len(all_modules)} passed")
    return 0 if fail_count == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
