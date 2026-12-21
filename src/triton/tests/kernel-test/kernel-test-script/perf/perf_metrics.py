"""Performance metrics calculation utilities."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class KernelPerfMetrics:
    """L1 Kernel performance metrics."""

    kernel_name: str
    avg_latency_us: float
    p50_latency_us: float
    p99_latency_us: float
    throughput_gelems_per_sec: float
    memory_bandwidth_gb_per_sec: float | None = None


@dataclass(frozen=True)
class ModulePerfMetrics:
    """L2 Module performance metrics."""

    module_name: str
    throughput_gelems_per_sec: float
    latency_p50_us: float
    latency_p99_us: float


@dataclass(frozen=True)
class ASRPerfMetrics:
    """L3 ASR performance metrics."""

    dataset: str
    backend: str
    rtf_mean: float
    rtf_p95: float
    thr_hours_per_hour: float
    total_audio_hours: float
    wall_time_seconds: float
    gpu_mem_peak_mib: int
    cer_or_wer_percent: float


@dataclass(frozen=True)
class PerfComparison:
    """Performance comparison between CUDA and Triton."""

    cuda_value: float
    triton_value: float
    t_c_ratio: float  # triton / cuda
    p_n_ratio: float | None = None  # platform / nvidia (for cross-platform)
    judgment: str = "PASS"  # PASS / WARN / FAIL


def compute_t_c_ratio(triton_value: float, cuda_value: float) -> float:
    """
    Calculate Triton/CUDA ratio (for throughput-like metrics).

    Args:
        triton_value: Triton metric value
        cuda_value: CUDA baseline metric value

    Returns:
        Ratio (triton / cuda)
    """
    if cuda_value == 0:
        return float("inf")
    return triton_value / cuda_value


def compute_rtf(decode_wall_seconds: float, audio_duration_seconds: float) -> float:
    """
    Real-Time Factor: decode_time / audio_duration.

    RTF < 1.0 means faster than real-time.

    Args:
        decode_wall_seconds: Wall-clock time for decoding
        audio_duration_seconds: Total audio duration

    Returns:
        RTF value
    """
    if audio_duration_seconds == 0:
        return float("inf")
    return decode_wall_seconds / audio_duration_seconds


def compute_thr(total_audio_hours: float, wall_time_hours: float) -> float:
    """
    Throughput: hours-audio / hour-wall.

    Higher is better.

    Args:
        total_audio_hours: Total audio processed (hours)
        wall_time_hours: Wall-clock time (hours)

    Returns:
        Throughput (hours-audio per hour-wall)
    """
    if wall_time_hours == 0:
        return float("inf")
    return total_audio_hours / wall_time_hours


def judge_perf(
    t_c_ratio: float,
    metric_type: str,
    threshold_pass: float = 0.90,
    threshold_warn: float = 0.85,
) -> str:
    """
    Judge performance based on T/C ratio.

    Args:
        t_c_ratio: Triton / CUDA ratio
        metric_type: "throughput" (higher is better) or "latency" (lower is better)
        threshold_pass: Pass if >= this (for throughput)
        threshold_warn: Warn if >= this but < pass

    Returns:
        "PASS" | "WARN" | "FAIL"
    """
    if metric_type == "throughput":
        if t_c_ratio >= threshold_pass:
            return "PASS"
        elif t_c_ratio >= threshold_warn:
            return "WARN"
        else:
            return "FAIL"
    elif metric_type == "latency":
        # latency: lower is better, so invert ratio
        inverse_ratio = 1.0 / t_c_ratio if t_c_ratio > 0 else 0.0
        if inverse_ratio >= threshold_pass:
            return "PASS"
        elif inverse_ratio >= threshold_warn:
            return "WARN"
        else:
            return "FAIL"
    else:
        raise ValueError(f"Unknown metric_type: {metric_type}")
