"""CLI helpers for unified test runners."""

from __future__ import annotations

import argparse
from pathlib import Path


def _non_negative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be greater than or equal to zero")
    return parsed


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be greater than zero")
    return parsed


def build_common_parser(kind: str, description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--platform", required=True, help="Target platform, e.g. nvidia/ascend")
    parser.add_argument("--manifest", required=True, type=Path, help="Manifest file path")
    parser.add_argument("--out-dir", type=Path, default=Path("src/triton/tests/output"), help="Output root directory")
    parser.add_argument("--run-id", default=None, help="Optional run id")
    parser.add_argument("--report-name", default=None, help="Override report file name")
    parser.add_argument("--summary-name", default=None, help="Override summary file name")
    parser.add_argument("--dry-run", action="store_true", help="Only plan cases")
    parser.add_argument("--list-cases", action="store_true", help="Print manifest cases")
    parser.add_argument("--module", default=None, help="Run only one module/case")
    parser.add_argument("--profile-on", action="store_true", help="Enable profiling")
    parser.add_argument("--profile-tool", default=None, help="Profiling backend name")
    parser.add_argument("--profile-dir", type=Path, default=None, help="Profiling output directory")

    # Performance testing mode
    parser.add_argument("--perf-mode", action="store_true", help="Enable performance benchmarking mode")
    parser.add_argument("--perf-level", choices=("l1", "l2"), default="l1", help="Performance level to run")
    parser.add_argument("--perf-repeat", type=_positive_int, default=10, help="Number of repeat runs for perf mode")
    parser.add_argument("--perf-warmup", type=_non_negative_int, default=2, help="Number of warmup runs")
    parser.add_argument("--perf-sizes", default=None, help="Comma-separated matrix sizes, e.g. '128x128,1024x512'")
    parser.add_argument("--perf-profiler", action="store_true", help="Enable profiler (nsys/rocprof) in perf mode")
    parser.add_argument("--perf-no-gate", action="store_true", help="Record performance failures without returning a non-zero exit code")

    if kind == "kernel":
        parser.add_argument(
            "--python-executable",
            type=Path,
            default=None,
            help="Restart the runner with the specified Python executable before bootstrapping the platform.",
        )
        parser.add_argument("--input", type=Path, default=None, help="Optional input bundle")
        parser.add_argument("--comparison", type=Path, default=None, help="Baseline bundle root")
        parser.add_argument("--output", type=Path, default=None, help="Compatibility alias for --out-dir")
        parser.add_argument(
            "--force-rebuild",
            action="store_true",
            help="Force rebuild of kernel artifacts before running tests.",
        )
        parser.add_argument("--build-root", type=Path, default=None, help="Override kernel build output root")
        parser.add_argument(
            "--artifact-manifest",
            type=Path,
            default=None,
            help="Reuse an existing artifacts.json instead of preparing build outputs",
        )
    return parser


def print_result_summary(result: dict, artifact_root: Path) -> None:
    print("[summary]")
    print(f"  kind: {result.get('kind', '-')}")
    print(f"  platform: {result.get('platform', '-')}")
    print(f"  manifest: {result.get('manifest_name', '-')}")
    print(f"  run_id: {result.get('run_id', '-')}")
    print(f"  status: {result.get('status', result.get('overall_status', '-'))}")
    print(f"  case_count: {result.get('case_count', '-')}")
    print(f"  artifacts: {artifact_root}")
