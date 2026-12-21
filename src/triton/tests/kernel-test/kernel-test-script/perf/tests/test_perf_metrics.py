from __future__ import annotations

import pytest

from perf.perf_metrics import compute_rtf, compute_t_c_ratio, compute_thr, judge_perf


def test_ratio_and_rate_calculations() -> None:
    assert compute_t_c_ratio(90, 100) == 0.9
    assert compute_t_c_ratio(1, 0) == float("inf")
    assert compute_rtf(5, 20) == 0.25
    assert compute_rtf(1, 0) == float("inf")
    assert compute_thr(2, 0.5) == 4
    assert compute_thr(1, 0) == float("inf")


@pytest.mark.parametrize(
    ("ratio", "metric_type", "expected"),
    [
        (0.95, "throughput", "PASS"),
        (0.87, "throughput", "WARN"),
        (0.80, "throughput", "FAIL"),
        (1.05, "latency", "PASS"),
        (1.16, "latency", "WARN"),
        (1.25, "latency", "FAIL"),
    ],
)
def test_judge_perf(ratio: float, metric_type: str, expected: str) -> None:
    assert judge_perf(ratio, metric_type) == expected


def test_judge_perf_rejects_unknown_metric_type() -> None:
    with pytest.raises(ValueError, match="Unknown metric_type"):
        judge_perf(1.0, "memory")
