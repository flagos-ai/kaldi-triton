"""Run exactly one L1 adapter case in a fresh CUDA process.

The unified kernel runner historically benchmarks every manifest module in one
interpreter.  A CUDA 13/H20 asynchronous error can then survive a correctness
call and surface at the next tensor allocation, obscuring the originating
case.  This worker keeps each L1 case isolated so failures are attributed to
the exact Triton/CUDA operator that produced them.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any


SCRIPT_ROOT = Path(__file__).resolve().parents[1]
if str(SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPT_ROOT))

from perf.l1_benchmark import PerfTimerConfig, benchmark_module, parse_perf_sizes
from core.baseline_runtime import platform_runtime_device
from runtime.runtime_context import apply_runtime_env, initialize_runtime_context


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Isolated L1 kernel benchmark worker")
    parser.add_argument("--module", required=True)
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--platform", required=True)
    parser.add_argument("--repeat", type=int, required=True)
    parser.add_argument("--warmup", type=int, required=True)
    parser.add_argument("--perf-sizes", default=None)
    parser.add_argument("--artifact-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    artifact_manifest = json.loads(args.artifact_manifest.read_text(encoding="utf-8"))
    initialize_runtime_context(artifact_manifest)
    apply_runtime_env()
    sizes = parse_perf_sizes(args.perf_sizes)
    # Map the platform to its runtime device so PerfTimerConfig accepts it;
    # t-head/hygon GPUs use the CUDA-compatible runtime ("cuda").
    from core.baseline_runtime import platform_runtime_device

    timer = PerfTimerConfig(
        warmup_runs=args.warmup,
        repeat_runs=args.repeat,
        sync_device=platform_runtime_device(args.platform),
    )
    records = benchmark_module(
        args.module,
        platform_name=args.platform,
        sizes=sizes,
        timer_config=timer,
        case_ids={args.case_id},
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
