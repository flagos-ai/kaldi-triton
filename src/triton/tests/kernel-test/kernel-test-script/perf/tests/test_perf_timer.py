from __future__ import annotations

import time

import pytest

from perf.perf_timer import PerfTimerConfig, benchmark_kernel


def test_benchmark_kernel_runs_warmup_and_records_all_samples() -> None:
    calls = 0

    def kernel() -> None:
        nonlocal calls
        calls += 1
        time.sleep(0.001)

    result = benchmark_kernel(
        kernel,
        PerfTimerConfig(warmup_runs=1, repeat_runs=3, sync_device="none"),
    )

    assert calls == 4
    assert len(result.samples) == 3
    assert result.min_ms <= result.p50_ms <= result.max_ms
    assert result.p50_ms <= result.p95_ms <= result.p99_ms
    assert result.mean_ms >= 1.0


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"warmup_runs": -1}, "warmup_runs"),
        ({"repeat_runs": 0}, "repeat_runs"),
        ({"sync_device": "unknown"}, "sync_device"),
    ],
)
def test_timer_config_rejects_invalid_values(kwargs: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        PerfTimerConfig(**kwargs)
