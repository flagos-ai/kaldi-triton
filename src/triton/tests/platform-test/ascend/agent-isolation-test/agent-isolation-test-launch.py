#!/usr/bin/env python3
"""
agent-isolation-test-launch.py — NPU ICV Pipeline CLI entry point.

Usage:
    python agent-isolation-test-launch.py [module_id] [--mode static|llm]

    No argument  — run ICV for ALL modules sequentially
    module_id    — run ICV for a single module

Modes:
    static  (default)  — Run ICV via static code analysis (no API key needed)
    llm                — Run three-agent isolation pipeline (requires ANTHROPIC_API_KEY)

Examples:
    cd "$KALDI_ROOT"/src/triton/tests/platform-test/ascend/agent-isolation-test
    python agent-isolation-test-launch.py                           # all modules, static mode
    python agent-isolation-test-launch.py elementwise_binary         # single module, static mode
    python agent-isolation-test-launch.py vec_rowcol --mode llm     # single module, LLM mode
"""

import argparse
import json
import os
import sys
from datetime import date
from pathlib import Path
import subprocess

# Add agent-isolation-test dir to path
sys.path.insert(0, str(Path(__file__).parent))

from file_resolver import resolve_module, list_modules
from icv_engine import run_icv
from icv_renderer import render_icv_report
from archive import create_run_dir, save_json, save_text, save_pipeline_state


def run_static(module_id: str, project: str = "kaldi", out_icv: str = None) -> int:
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
        "platform": mod["platform"],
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
        print(f"[pipeline] ⛔ BLOCKED: ICV failed — check {run_dir}/2_icv_result.json")
        return 1

    # Step 4: Render ICV report
    print("[pipeline] Step 3: Rendering ICV report...")
    icv_report = render_icv_report(icv_result)
    archive_name = f"{date.today().isoformat()}-{project}-{module_id}-npu-icv"
    save_text(run_dir, f"{archive_name}.md", icv_report)

    state["steps"]["render"] = {"status": "completed"}
    state["status"] = "completed"
    save_pipeline_state(run_dir, state)

    # Step 5: Archive to icv-archive/
    print("[pipeline] Step 4: Archiving results...")
    archive_dir = Path(__file__).parent / "icv-archive"
    archive_dir.mkdir(parents=True, exist_ok=True)

    # Save Markdown report
    archive_path_md = archive_dir / f"{archive_name}.md"
    with open(archive_path_md, "w") as f:
        f.write(icv_report)
    print(f"[pipeline] Archived: {archive_path_md}")

    # Save JSON data
    archive_path_json = archive_dir / f"{archive_name}.json"
    with open(archive_path_json, "w") as f:
        json.dump(icv_result, f, indent=2)
    print(f"[pipeline] Archived: {archive_path_json}")

    print(f"\n[pipeline] ✅ PASS: Module {module_id} passed ICV")
    print(f"[pipeline] Report: {archive_path_md}")
    return 0


def main():
    parser = argparse.ArgumentParser(
        description="NPU ICV Pipeline — Interface Contract Validation for Triton-Ascend kernels"
    )
    parser.add_argument(
        "module_id",
        nargs="?",
        help="Module ID to test (e.g., 'elementwise_binary'). Omit to test all modules."
    )
    parser.add_argument(
        "--mode",
        choices=["static", "llm"],
        default="static",
        help="ICV mode: 'static' (no API key) or 'llm' (requires ANTHROPIC_API_KEY)"
    )

    args = parser.parse_args()

    # List available modules
    available_modules = list_modules()
    available_ids = [m["id"] for m in available_modules]
    print(f"[pipeline] Available modules ({len(available_modules)}): {', '.join(available_ids)}")

    # Run for specific module or all modules
    if args.module_id:
        if args.module_id not in available_ids:
            print(f"[pipeline] ERROR: Module '{args.module_id}' not found in modules.json")
            sys.exit(1)
        modules_to_run = [args.module_id]
    else:
        modules_to_run = available_ids

    print(f"[pipeline] Running ICV for {len(modules_to_run)} module(s) in {args.mode} mode\n")

    failed = []
    for i, mod_id in enumerate(modules_to_run, 1):
        print(f"\n[pipeline] ╔{'═' * 76}╗")
        print(f"[pipeline] ║ Module {i}/{len(modules_to_run)}: {mod_id:<69} ║")
        print(f"[pipeline] ╚{'═' * 76}╝\n")

        if args.mode == "static":
            rc = run_static(mod_id)
        else:
            # llm mode - TODO: implement three-agent isolation pipeline
            print(f"[pipeline] ERROR: LLM mode not yet implemented for NPU")
            rc = 1

        if rc != 0:
            failed.append(mod_id)

    # Summary
    print("\n" + "=" * 80)
    print(f"[pipeline] SUMMARY: {len(modules_to_run) - len(failed)}/{len(modules_to_run)} modules PASS")
    if failed:
        print(f"[pipeline] Failed modules: {', '.join(failed)}")
        sys.exit(1)
    else:
        print(f"[pipeline] ✅ All modules passed ICV")
        sys.exit(0)


if __name__ == "__main__":
    main()
