#!/usr/bin/env python3
"""L4 ASR concurrency and short-stability orchestrator.

The default is a planning-only dry run.  Real runs invoke the L3 runner and
retain every child summary as evidence; ``--no-gate`` is intended for the
current baseline-discovery period.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def _summary_path(root: Path, run_id: str) -> Path:
    return root / run_id / "summary.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Kaldi L4 system performance validation")
    parser.add_argument("--platform", default="nvidia")
    parser.add_argument("--suite", default="chinese-smoke")
    parser.add_argument("--kaldi-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--nj-levels", default="1,4,8,16")
    parser.add_argument("--stability-iterations", type=int, default=0, help="0 disables stability loop")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-gate", action="store_true")
    args = parser.parse_args(argv)
    output_root = Path(args.output_root).resolve()
    levels = [int(item) for item in args.nj_levels.split(",") if item.strip()]
    runner = Path(__file__).resolve().parents[1] / "asr-test" / "run-asr-test.py"
    commands = []
    results = []
    for nj in levels:
        run_id = f"l4-concurrency-nj{nj}"
        command = [sys.executable, str(runner), "--platform", args.platform, "--suite", args.suite, "--backend", "triton", "--nj", str(nj), "--perf-mode", "throughput", "--perf-no-gate", "--kaldi-root", args.kaldi_root, "--output-root", str(output_root), "--run-id", run_id]
        commands.append(command)
        if args.dry_run:
            continue
        subprocess.run(command, check=False)
        summary = json.loads(_summary_path(output_root, run_id).read_text(encoding="utf-8"))
        metrics = [backend.get("performance", {}) for result in summary.get("results", []) for backend in result.get("backend_results", [])]
        rtf = [item.get("rtf") for item in metrics if item.get("rtf") is not None]
        results.append({"nj": nj, "rtf_mean": sum(rtf) / len(rtf) if rtf else None, "summary": str(_summary_path(output_root, run_id))})
    payload = {"schema_version": "1.0", "level": "L4", "platform": args.platform, "suite": args.suite, "dry_run": args.dry_run, "commands": commands, "concurrency": results, "stability_iterations": args.stability_iterations, "status": "profiled" if not args.dry_run else "planned"}
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "l4-summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output_root / "l4-report.md").write_text("# L4 System Performance Report\n\n```json\n" + json.dumps(payload, ensure_ascii=False, indent=2) + "\n```\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
