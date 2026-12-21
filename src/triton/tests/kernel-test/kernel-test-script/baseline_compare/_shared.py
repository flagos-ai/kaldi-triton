"""Shared helpers for runtime-device aware baseline replay."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any

from core.baseline_runtime import ensure_backend_available, tensor_device
from runtime.runtime_context import apply_runtime_env


_ACTIVE_REPLAY_DEVICE = "cuda"


def prepare_replay_context(backend: str = "triton", runtime_device: str | None = None) -> str:
    global _ACTIVE_REPLAY_DEVICE
    apply_runtime_env()
    ensure_backend_available(backend, runtime_device)
    _ACTIVE_REPLAY_DEVICE = tensor_device(backend, runtime_device)
    return _ACTIVE_REPLAY_DEVICE


def replay_device() -> str:
    return _ACTIVE_REPLAY_DEVICE


def invoke_operator(
    run_operator: Callable[..., Any],
    backend: str,
    runtime_device: str | None = None,
    /,
    **kwargs: Any,
):
    parameters = inspect.signature(run_operator).parameters
    accepts_kwargs = any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()
    )
    if runtime_device is not None and (accepts_kwargs or "runtime_device" in parameters):
        kwargs = dict(kwargs)
        kwargs["runtime_device"] = runtime_device
    return run_operator(backend, **kwargs)
