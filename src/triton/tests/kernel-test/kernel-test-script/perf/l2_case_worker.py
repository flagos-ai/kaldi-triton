"""Run one section-5 L2 module in a clean process.

Keeping one process per module amortizes Triton JIT startup while still
isolating CUDA asynchronous failures between unrelated modules.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

SCRIPT_ROOT = Path(__file__).resolve().parents[1]
if str(SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPT_ROOT))

def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Section-5 L2 module benchmark worker")
    parser.add_argument("--module", required=True)
    parser.add_argument("--platform", default="nvidia")
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--perf-sizes", default=None)
    parser.add_argument("--workload", default=None, help="Run one named section-5 workload")
    parser.add_argument("--artifact-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    manifest = json.loads(args.artifact_manifest.read_text(encoding="utf-8"))
    env_paths = manifest.get("env", {}).get("LD_LIBRARY_PATH", [])
    if isinstance(env_paths, list):
        current = os.environ.get("LD_LIBRARY_PATH", "")
        os.environ["LD_LIBRARY_PATH"] = ":".join([*[str(item) for item in env_paths], current])
    # Import torch-dependent benchmark modules only after the dynamic-loader
    # environment has been installed.
    from core.baseline_runtime import platform_runtime_device
    from perf.l1_benchmark import parse_perf_sizes
    from perf.l2_benchmark import PLAN_MATRIX_SIZES, benchmark_l2_module
    from perf.perf_timer import PerfTimerConfig
    from runtime.runtime_context import apply_runtime_env, initialize_runtime_context

    initialize_runtime_context(manifest)
    apply_runtime_env()
    runtime_device = platform_runtime_device(args.platform)
    sizes = parse_perf_sizes(args.perf_sizes) or PLAN_MATRIX_SIZES
    timer = PerfTimerConfig(warmup_runs=args.warmup, repeat_runs=args.repeat, sync_device=runtime_device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    os.environ["KALDI_DECODER_API_ARTIFACT_DIR"] = str(args.output.parent / "decoder-api")
    records = benchmark_l2_module(
        args.module,
        sizes=sizes,
        timer_config=timer,
        workload_filter=args.workload,
    )
    args.output.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
