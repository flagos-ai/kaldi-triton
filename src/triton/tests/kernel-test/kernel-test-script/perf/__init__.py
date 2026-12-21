"""Performance testing core modules for Kaldi Triton kernel benchmarking."""

from __future__ import annotations

__all__ = [
    "PerfTimerConfig",
    "PerfTimerResult",
    "benchmark_kernel",
    "ProfilerConfig",
    "ProfilerResult",
    "profile_command",
    "KernelPerfMetrics",
    "ModulePerfMetrics",
    "ASRPerfMetrics",
    "PerfComparison",
    "compute_t_c_ratio",
    "compute_rtf",
    "compute_thr",
    "judge_perf",
    "PnResult",
    "Threshold",
    "compute_pn_ratio",
    "judge_pn",
    "load_approved_thresholds",
]

from .perf_metrics import (
    ASRPerfMetrics,
    KernelPerfMetrics,
    ModulePerfMetrics,
    PerfComparison,
    compute_rtf,
    compute_t_c_ratio,
    compute_thr,
    judge_perf,
)
from .perf_profiler import ProfilerConfig, ProfilerResult, profile_command
from .perf_timer import PerfTimerConfig, PerfTimerResult, benchmark_kernel
from .pn_contract import PnResult, Threshold, compute_pn_ratio, judge_pn, load_approved_thresholds
