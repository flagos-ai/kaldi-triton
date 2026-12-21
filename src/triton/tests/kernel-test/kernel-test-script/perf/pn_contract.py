"""P/N normalization and threshold governance for performance reports.

This module deliberately has no default performance threshold.  A first run
creates a profile; only an approved, versioned threshold table can produce a
formal PASS/WARN/FAIL decision.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal


MetricDirection = Literal["higher", "lower"]
Decision = Literal["PROFILED", "PASS", "WARN", "FAIL", "NOT_COMPARABLE"]


@dataclass(frozen=True)
class PnResult:
    """Normalized platform/A40 value and the reason when it is unavailable."""

    value: float | None
    direction: MetricDirection
    status: Decision
    reason: str = ""


@dataclass(frozen=True)
class Threshold:
    platform: str
    level: str
    workload: str
    metric: str
    pass_min: float
    warn_min: float

    def __post_init__(self) -> None:
        if not all(math.isfinite(value) and value >= 0 for value in (self.pass_min, self.warn_min)):
            raise ValueError("P/N thresholds must be finite non-negative numbers")
        if self.warn_min > self.pass_min:
            raise ValueError("warn_min must be less than or equal to pass_min")


def compute_pn_ratio(platform_value: float | None, a40_value: float | None, direction: MetricDirection) -> PnResult:
    """Return platform/A40 P/N with greater values always meaning better.

    ``direction='higher'`` is for throughput-like metrics.  ``'lower'`` is
    for RTF and latency-like metrics, so the ratio is A40/platform.
    """

    if platform_value is None or a40_value is None:
        return PnResult(None, direction, "NOT_COMPARABLE", "missing metric value")
    if not math.isfinite(platform_value) or not math.isfinite(a40_value):
        return PnResult(None, direction, "NOT_COMPARABLE", "metric value is not finite")
    if platform_value <= 0 or a40_value <= 0:
        return PnResult(None, direction, "NOT_COMPARABLE", "metric value must be greater than zero")
    if direction == "higher":
        return PnResult(platform_value / a40_value, direction, "PROFILED")
    if direction == "lower":
        return PnResult(a40_value / platform_value, direction, "PROFILED")
    raise ValueError(f"unsupported P/N direction: {direction}")


def load_approved_thresholds(path: Path) -> list[Threshold]:
    """Load a reviewed table; draft or malformed tables cannot gate results."""

    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("status") != "approved":
        raise ValueError(f"threshold table is not approved: {path}")
    baseline = payload.get("baseline", {})
    if baseline.get("platform") != "nvidia-h20" or baseline.get("backend") != "kaldi-native-cuda":
        raise ValueError("threshold table must name NVIDIA H20 native Kaldi CUDA as its baseline")
    if not baseline.get("run_id"):
        raise ValueError("threshold table must name an immutable H20 baseline run_id")
    result: list[Threshold] = []
    for entry in payload.get("thresholds", []):
        result.append(
            Threshold(
                platform=str(entry["platform"]),
                level=str(entry["level"]),
                workload=str(entry["workload"]),
                metric=str(entry["metric"]),
                pass_min=float(entry["pass_min"]),
                warn_min=float(entry["warn_min"]),
            )
        )
    return result


def judge_pn(result: PnResult, threshold: Threshold | None, *, first_run: bool) -> Decision:
    """Apply the first-run/profile policy or a reviewed P/N threshold."""

    if result.status == "NOT_COMPARABLE":
        return "NOT_COMPARABLE"
    if first_run:
        return "PROFILED"
    if threshold is None:
        return "FAIL"
    if result.value is None:
        return "NOT_COMPARABLE"
    if result.value >= threshold.pass_min:
        return "PASS"
    if result.value >= threshold.warn_min:
        return "WARN"
    return "FAIL"
