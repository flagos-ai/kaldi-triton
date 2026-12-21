"""Performance timer with warmup, repeat, and statistics."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np


@dataclass(frozen=True)
class PerfTimerConfig:
    """Configuration for performance timer."""

    warmup_runs: int = 2
    repeat_runs: int = 10
    sync_device: str = "cuda"  # cuda / npu / mlu / musa

    def __post_init__(self) -> None:
        if self.warmup_runs < 0:
            raise ValueError("warmup_runs must be greater than or equal to zero")
        if self.repeat_runs <= 0:
            raise ValueError("repeat_runs must be greater than zero")
        if self.sync_device not in {"cuda", "npu", "mlu", "musa", "none"}:
            raise ValueError(f"unsupported sync_device: {self.sync_device}")


@dataclass(frozen=True)
class PerfTimerResult:
    """Performance timing statistics."""

    mean_ms: float
    std_ms: float
    min_ms: float
    max_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    samples: list[float]


def benchmark_kernel(
    func: Callable[[], Any],
    config: PerfTimerConfig,
    sync_before: bool = True,
    sync_after: bool = True,
) -> PerfTimerResult:
    """
    Benchmark a kernel function with warmup and repeat.

    Args:
        func: Callable that executes the kernel (no args, side-effect only)
        config: Timer configuration
        sync_before: Whether to sync device before each run
        sync_after: Whether to sync device after each run

    Returns:
        PerfTimerResult with timing statistics

    Example:
        >>> config = PerfTimerConfig(warmup_runs=2, repeat_runs=10)
        >>> result = benchmark_kernel(lambda: my_kernel(...), config)
        >>> print(f"Mean: {result.mean_ms:.3f} ms")
    """
    import torch

    def _sync():
        if config.sync_device == "cuda":
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        elif config.sync_device == "npu":
            if hasattr(torch, "npu"):
                torch.npu.synchronize()
        elif config.sync_device == "mlu":
            if hasattr(torch, "mlu"):
                torch.mlu.synchronize()
        elif config.sync_device == "musa":
            if hasattr(torch, "musa"):
                torch.musa.synchronize()

    # Warmup phase
    for _ in range(config.warmup_runs):
        if sync_before:
            _sync()
        func()
        if sync_after:
            _sync()

    # Measurement phase
    samples = []
    for _ in range(config.repeat_runs):
        if sync_before:
            _sync()
        t0 = time.perf_counter()
        func()
        if sync_after:
            _sync()
        t1 = time.perf_counter()
        samples.append((t1 - t0) * 1000)  # convert to ms

    return PerfTimerResult(
        mean_ms=float(np.mean(samples)),
        std_ms=float(np.std(samples)),
        min_ms=float(np.min(samples)),
        max_ms=float(np.max(samples)),
        p50_ms=float(np.percentile(samples, 50)),
        p95_ms=float(np.percentile(samples, 95)),
        p99_ms=float(np.percentile(samples, 99)),
        samples=samples,
    )


def benchmark_cuda_events(func: Callable[[], Any], config: PerfTimerConfig) -> PerfTimerResult:
    """Measure device work with device events, excluding Python launch gaps.

    The callable must enqueue work without calling a device synchronize.  Event
    pairs are queued for every sample and synchronized only once after
    the final sample.  This captures the GPU timeline for the operation while
    excluding Python/Triton launcher work between iterations.
    """

    import torch

    if config.sync_device not in {"cuda", "musa"}:
        raise ValueError("benchmark_cuda_events requires sync_device='cuda' or 'musa'")
    if config.sync_device == "musa":
        if not hasattr(torch, "musa") or torch.musa.device_count() == 0:
            raise RuntimeError("MUSA event timing requires an available MUSA device")
        device_api = torch.musa
    else:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA event timing requires an available CUDA device")
        device_api = torch.cuda

    for _ in range(config.warmup_runs):
        func()
    device_api.synchronize()

    # Queue a short device-side pacing operation before each start event.  The
    # Python Triton launcher can take longer than a 3-us microkernel to submit
    # it; without pacing the GPU becomes idle after ``start.record()`` and
    # that host gap is incorrectly attributed to the device interval.  The
    # start event is ordered *after* the sleep, so sleep time is not sampled.
    pacing_cycles = 1_000_000
    event_pairs: list[tuple[Any, Any]] = []
    for _ in range(config.repeat_runs):
        device_api._sleep(pacing_cycles)
        start = device_api.Event(enable_timing=True)
        end = device_api.Event(enable_timing=True)
        start.record()
        func()
        end.record()
        event_pairs.append((start, end))
    device_api.synchronize()
    samples = [float(start.elapsed_time(end)) for start, end in event_pairs]

    return PerfTimerResult(
        mean_ms=float(np.mean(samples)),
        std_ms=float(np.std(samples)),
        min_ms=float(np.min(samples)),
        max_ms=float(np.max(samples)),
        p50_ms=float(np.percentile(samples, 50)),
        p95_ms=float(np.percentile(samples, 95)),
        p99_ms=float(np.percentile(samples, 99)),
        samples=samples,
    )


def benchmark_device_timer(func: Callable[[], Any], config: PerfTimerConfig) -> PerfTimerResult:
    """Measure a device call with host wall time and explicit completion.

    Ascend/Torch-NPU does not expose the CUDA event API used by
    :func:`benchmark_cuda_events`.  This helper keeps the same warmup/repeat
    contract while synchronizing the selected accelerator around each sample,
    so the reported interval includes the actual Triton launch and device
    execution but never an outstanding operation from the previous sample.
    """

    return benchmark_kernel(func, config, sync_before=True, sync_after=True)
