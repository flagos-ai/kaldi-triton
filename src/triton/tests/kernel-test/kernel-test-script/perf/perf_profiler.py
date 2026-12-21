"""Cross-platform profiler integration."""

from __future__ import annotations

import csv
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Literal


@dataclass(frozen=True)
class ProfilerConfig:
    """Profiler configuration."""

    platform: Literal["nvidia", "hygon", "mtt", "ascend", "cambricon", "t-head"]
    output_dir: Path
    trace: str = "cuda,nvtx"
    timeout_seconds: int = 600


@dataclass(frozen=True)
class ProfilerResult:
    """Profiler execution result."""

    report_path: Path
    kern_sum_path: Path | None
    success: bool
    stderr: str = ""


def profile_command(
    command: list[str],
    config: ProfilerConfig,
) -> ProfilerResult:
    """
    Wrap command with platform-specific profiler.

    Args:
        command: Command to profile
        config: Profiler configuration

    Returns:
        ProfilerResult with report paths
    """
    config.output_dir.mkdir(parents=True, exist_ok=True)

    if config.platform == "nvidia":
        report_path = config.output_dir / "profile.nsys-rep"
        cmd = [
            "nsys",
            "profile",
            "--output",
            str(report_path),
            "--trace",
            config.trace,
            "--stats",
            "true",
            *command,
        ]
    elif config.platform == "hygon":
        report_path = config.output_dir / "profile.hip-trace"
        cmd = [
            "rocprof",
            "--stats",
            "--timestamp",
            "on",
            "--output-file",
            str(report_path),
            *command,
        ]
    elif config.platform == "mtt":
        report_path = config.output_dir / "profile.musa-trace"
        cmd = ["musa-prof", "--output", str(report_path), *command]
    elif config.platform == "ascend":
        report_path = config.output_dir / "profile"
        cmd = [
            "msprof",
            "--output",
            str(report_path),
            "--application",
            *command,
        ]
    elif config.platform == "cambricon":
        report_path = config.output_dir / "profile.cnpx"
        cmd = ["cnpx", "--output", str(report_path), *command]
    elif config.platform == "t-head":
        # T-HEAD PPU uses the Asight Systems profiler (`asys`), the PPU
        # equivalent of nsys.  Trace hggc/hgtx/osrt mirror cuda/nvtx/osrt.
        report_path = config.output_dir / "profile.asysrep"
        cmd = [
            "asys",
            "profile",
            "--sample=none",
            "--trace=hggc,hgtx,osrt",
            "--output",
            str(report_path),
            *command,
        ]
    else:
        raise ValueError(f"Unsupported profiler platform: {config.platform}")

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=config.timeout_seconds,
        )
        success = result.returncode == 0
        stderr = result.stderr
    except subprocess.TimeoutExpired:
        return ProfilerResult(report_path, None, False, "Profiler timeout")
    except FileNotFoundError as e:
        return ProfilerResult(report_path, None, False, f"Profiler not found: {e}")

    # Extract kernel summary (platform-specific)
    kern_sum_path = None
    if config.platform == "nvidia" and success:
        kern_sum_path = config.output_dir / "kern_sum.csv"
        try:
            with open(kern_sum_path, "w") as f:
                subprocess.run(
                    ["nsys", "stats", "--report", "cuda_gpu_kern_sum", str(report_path)],
                    stdout=f,
                    stderr=subprocess.DEVNULL,
                    timeout=60,
                )
        except (subprocess.TimeoutExpired, FileNotFoundError):
            kern_sum_path = None
    elif config.platform == "t-head" and success:
        # hggc_ppu_kern_sum is the asys equivalent of nsys cuda_gpu_kern_sum.
        kern_sum_path = config.output_dir / "kern_sum.csv"
        try:
            with open(kern_sum_path, "w") as f:
                subprocess.run(
                    ["asys", "stats", "--report", "hggc_ppu_kern_sum", str(report_path)],
                    stdout=f,
                    stderr=subprocess.DEVNULL,
                    timeout=120,
                )
        except (subprocess.TimeoutExpired, FileNotFoundError):
            kern_sum_path = None

    return ProfilerResult(report_path, kern_sum_path, success, stderr)


def parse_kern_sum_csv(path: Path) -> list[dict]:
    """
    Parse nsys cuda_gpu_kern_sum CSV output.

    Args:
        path: Path to kern_sum.csv

    Returns:
        List of kernel statistics dicts
    """
    if not path.exists():
        return []

    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return [row for row in reader]
