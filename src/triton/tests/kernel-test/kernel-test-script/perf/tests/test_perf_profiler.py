from __future__ import annotations

from pathlib import Path

import pytest

import perf.perf_profiler as perf_profiler
from perf.perf_profiler import ProfilerConfig, parse_kern_sum_csv, profile_command


def test_profile_command_returns_a_nonfatal_result_when_tool_is_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def missing_profiler(*args: object, **kwargs: object) -> None:
        raise FileNotFoundError("nsys")

    monkeypatch.setattr(perf_profiler.subprocess, "run", missing_profiler)
    result = profile_command(
        ["python", "-c", "pass"],
        ProfilerConfig(platform="nvidia", output_dir=tmp_path),
    )

    assert result.success is False
    assert result.kern_sum_path is None
    assert "Profiler not found" in result.stderr
    assert result.report_path == tmp_path / "profile.nsys-rep"


def test_parse_kern_sum_csv(tmp_path: Path) -> None:
    report = tmp_path / "kern_sum.csv"
    report.write_text("Name,Calls,Avg (ns)\nmy_kernel,3,120\n", encoding="utf-8")

    assert parse_kern_sum_csv(report) == [{"Name": "my_kernel", "Calls": "3", "Avg (ns)": "120"}]
    assert parse_kern_sum_csv(tmp_path / "missing.csv") == []


def test_profile_command_rejects_unsupported_platform(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unsupported profiler platform"):
        profile_command(["python", "-c", "pass"], ProfilerConfig(platform="invalid", output_dir=tmp_path))  # type: ignore[arg-type]
