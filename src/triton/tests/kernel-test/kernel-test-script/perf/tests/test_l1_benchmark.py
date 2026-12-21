from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pytest

from perf.l1_benchmark import (
    TRITON_ONLY_PLATFORMS,
    PerfSize,
    _resize_spec,
    parse_perf_sizes,
    write_l1_artifacts,
)
from perf.l2_benchmark import aggregate_module_records


@dataclass(frozen=True)
class FakeSpec:
    rows: int
    cols: int
    stride: int | None
    src_stride: int | None


def test_parse_perf_sizes() -> None:
    assert parse_perf_sizes("128x128, 1024x512") == (PerfSize(128, 128), PerfSize(1024, 512))
    assert parse_perf_sizes(None) == ()


@pytest.mark.parametrize("value", ["128", "x128", "128x0", "1.5x2"])
def test_parse_perf_sizes_rejects_invalid_input(value: str) -> None:
    with pytest.raises(ValueError, match="Invalid --perf-sizes entry"):
        parse_perf_sizes(value)


def test_resize_spec_preserves_valid_padded_strides() -> None:
    resized = _resize_spec(FakeSpec(rows=8, cols=4, stride=8, src_stride=6), PerfSize(16, 12))

    # Strides cover max(rows, cols): padded-stride specs may pair the matrix
    # with a transposed counterpart (e.g. trace_mat_mat_trans stores "b" as
    # (cols, rows)), so a resize to rows > cols must keep every stride valid
    # for the larger dimension.  Extra padding only, logical elements are
    # unchanged, so this is safe for every platform.
    assert resized == FakeSpec(rows=16, cols=12, stride=16, src_stride=16)


def test_resize_spec_keeps_original_padded_stride_when_larger() -> None:
    resized = _resize_spec(FakeSpec(rows=8, cols=4, stride=32, src_stride=None), PerfSize(16, 12))

    assert resized == FakeSpec(rows=16, cols=12, stride=32, src_stride=None)


def test_write_l1_artifacts_writes_report_and_summary(tmp_path: Path) -> None:
    records = [
        {
            "module": "elementwise", "case_id": "sigmoid", "description": "sigmoid", "size": "128x128",
            "status": "passed", "reason": "", "cuda_latency_ms": 1.0, "triton_latency_ms": 1.1,
            "cuda_p50_ms": 1.0, "triton_p50_ms": 1.1, "cuda_p99_ms": 1.0, "triton_p99_ms": 1.1,
            "cuda_thr_gelems_per_sec": 2.0, "triton_thr_gelems_per_sec": 1.8, "t_c_ratio": 0.9,
            "judgment": "PASS", "measurement_scope": "direct_operator",
        }
    ]
    report = tmp_path / "l1-perf-report.md"
    summary = write_l1_artifacts(
        tmp_path,
        report_path=report,
        summary_path=tmp_path / "l1-summary.json",
        platform_name="nvidia",
        manifest_name="smoke",
        records=records,
        requested_sizes=(PerfSize(128, 128),),
        profiler={"requested": False, "status": "not-run"},
    )

    assert summary["status"] == "passed"
    assert json.loads((tmp_path / "l1-summary.json").read_text(encoding="utf-8"))["level"] == "L1"
    assert json.loads((tmp_path / "l1-detailed-results.json").read_text(encoding="utf-8"))[0]["case_id"] == "sigmoid"
    assert "L1 Kernel Microbenchmark Report" in report.read_text(encoding="utf-8")


def test_write_l1_artifacts_fails_the_gate_for_a_performance_failure(tmp_path: Path) -> None:
    records = [
        {
            "module": "elementwise", "case_id": "sigmoid", "description": "sigmoid", "size": "128x128",
            "status": "passed", "reason": "", "cuda_latency_ms": 1.0, "triton_latency_ms": 2.0,
            "cuda_p50_ms": 1.0, "triton_p50_ms": 2.0, "cuda_p99_ms": 1.0, "triton_p99_ms": 2.0,
            "cuda_thr_gelems_per_sec": 2.0, "triton_thr_gelems_per_sec": 1.0, "t_c_ratio": 0.5,
            "judgment": "FAIL", "measurement_scope": "direct_operator",
        }
    ]

    summary = write_l1_artifacts(
        tmp_path,
        report_path=tmp_path / "l1-perf-report.md",
        summary_path=tmp_path / "l1-summary.json",
        platform_name="nvidia",
        manifest_name="smoke",
        records=records,
        requested_sizes=(),
        profiler={"requested": False, "status": "not-run"},
    )

    assert summary["status"] == "failed"
    assert summary["totals"]["performance_failed_count"] == 1


def test_write_l1_artifacts_marks_partial_adapter_coverage_incomplete(tmp_path: Path) -> None:
    records = [
        {
            "module": "unported", "case_id": "-", "description": "-", "size": "-",
            "status": "skipped", "reason": "direct L1 adapter is not implemented for this module",
            "cuda_latency_ms": None, "triton_latency_ms": None,
            "cuda_p50_ms": None, "triton_p50_ms": None, "cuda_p99_ms": None, "triton_p99_ms": None,
            "cuda_thr_gelems_per_sec": None, "triton_thr_gelems_per_sec": None, "t_c_ratio": None,
            "judgment": "NOT_COMPARABLE", "measurement_scope": "not_run",
        }
    ]

    summary = write_l1_artifacts(
        tmp_path,
        report_path=tmp_path / "l1-perf-report.md",
        summary_path=tmp_path / "l1-summary.json",
        platform_name="nvidia",
        manifest_name="kernel-test",
        records=records,
        requested_sizes=(),
        profiler={"requested": False, "status": "not-run"},
    )

    assert summary["status"] == "incomplete"


def test_write_l1_artifacts_marks_triton_only_as_profiled(tmp_path: Path) -> None:
    records = [
        {
            "module": "elementwise", "case_id": "sigmoid", "description": "sigmoid", "size": "128x128",
            "status": "passed", "reason": "TRITON_ONLY", "cuda_latency_ms": None, "triton_latency_ms": 1.1,
            "cuda_p50_ms": None, "triton_p50_ms": 1.1, "cuda_p99_ms": None, "triton_p99_ms": 1.1,
            "cuda_thr_gelems_per_sec": None, "triton_thr_gelems_per_sec": 1.8, "t_c_ratio": None,
            "judgment": "TRITON_ONLY", "comparison_status": "NOT_COMPARABLE",
            "measurement_scope": "direct_triton_operator",
        }
    ]
    summary = write_l1_artifacts(
        tmp_path,
        report_path=tmp_path / "l1-perf-report.md",
        summary_path=tmp_path / "l1-summary.json",
        platform_name="ascend",
        manifest_name="smoke",
        records=records,
        requested_sizes=(),
        profiler={"requested": False, "status": "not-run"},
    )

    assert summary["status"] == "profiled"
    assert summary["totals"]["triton_only_count"] == 1
    report = (tmp_path / "l1-perf-report.md").read_text(encoding="utf-8")
    assert "Triton-only" in report
    assert "| 1 | 1 | 0 | 0 | 0 | 0 | 1 | 0 |" in report


def test_ascend_only_dispatch_does_not_redirect_other_platforms() -> None:
    """Keep the NPU alias and timer path specific to Ascend."""

    assert TRITON_ONLY_PLATFORMS == frozenset({"ascend"})
    assert "cambricon" not in TRITON_ONLY_PLATFORMS
    assert "mtt" not in TRITON_ONLY_PLATFORMS
    assert "hygon" not in TRITON_ONLY_PLATFORMS
    assert "t-head" not in TRITON_ONLY_PLATFORMS


def test_l2_aggregation_uses_total_workload_elements_and_latency() -> None:
    records = [
        {"module": "elementwise", "size": "1024x512", "status": "passed", "reason": "", "cuda_latency_ms": 1.0, "triton_latency_ms": 2.0, "judgment": "PASS"},
        {"module": "elementwise", "size": "1024x512", "status": "passed", "reason": "", "cuda_latency_ms": 1.0, "triton_latency_ms": 2.0, "judgment": "FAIL"},
    ]
    result = aggregate_module_records(records)[0]

    assert result["case_count"] == 2
    assert result["performance_failed_count"] == 1
    assert result["t_c_ratio"] == 0.5
