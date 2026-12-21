"""Runtime helpers for shared baseline replay."""

from __future__ import annotations


_BACKEND_RUNTIME_COMPATIBILITY = {
    "cuda": {"cuda"},
    "triton": {"cuda", "hip", "mlu", "npu", "musa"},
}
_DEFAULT_RUNTIME_DEVICE = {
    "cuda": "cuda",
    "triton": "cuda",
}


def supported_backends() -> tuple[str, ...]:
    return tuple(sorted(_BACKEND_RUNTIME_COMPATIBILITY))


def ensure_backend_available(backend: str, runtime_device: str | None = None) -> None:
    import torch

    resolved_runtime_device = validate_runtime_device(backend, runtime_device)
    if resolved_runtime_device in {"cuda", "hip"}:
        if not torch.cuda.is_available():
            raise RuntimeError(f"{resolved_runtime_device.upper()} runtime is required through torch.cuda.")
        return
    if resolved_runtime_device == "npu":
        try:
            import torch_npu  # noqa: F401
        except Exception as exc:  # pragma: no cover - environment dependent
            raise RuntimeError(f"NPU runtime unavailable: {exc}") from exc
        if torch.npu.device_count() == 0:
            raise RuntimeError("NPU runtime unavailable: torch.npu.device_count() == 0")
        return
    if resolved_runtime_device == "mlu":
        try:
            import torch_mlu  # noqa: F401
        except Exception as exc:  # pragma: no cover - environment dependent
            raise RuntimeError(f"MLU runtime unavailable: {exc}") from exc
        if torch.mlu.device_count() == 0:
            raise RuntimeError("MLU runtime unavailable: torch.mlu.device_count() == 0")
        return
    if resolved_runtime_device == "musa":
        if not hasattr(torch, "musa"):
            raise RuntimeError("MUSA runtime unavailable: torch.musa is missing")
        if torch.musa.device_count() == 0:
            raise RuntimeError("MUSA runtime unavailable: torch.musa.device_count() == 0")
        return
    raise ValueError(f"Unsupported runtime device: {resolved_runtime_device}")


def tensor_device(backend: str, runtime_device: str | None = None) -> str:
    resolved = validate_runtime_device(backend, runtime_device)
    if resolved == "hip":
        return "cuda"
    return resolved


def platform_runtime_device(platform_name: str) -> str:
    aliases = {
        "nvidia": "cuda",
        "cuda": "cuda",
        "t-head": "cuda",
        "thead": "cuda",
        "hygon": "cuda",
        "dcu": "cuda",
        "hip": "cuda",
        "mtt": "musa",
        "ascend": "npu",
        "npu": "npu",
        "cambricon": "mlu",
        "mlu": "mlu",
    }
    resolved = aliases.get(platform_name, platform_name)
    if resolved not in {"cuda", "mlu", "npu", "musa"}:
        raise ValueError(f"Unsupported platform/runtime device mapping: {platform_name}")
    return resolved


def synchronize_runtime_device(runtime_device: str | None = None) -> None:
    import torch

    resolved_runtime_device = runtime_device
    if resolved_runtime_device is None:
        if torch.cuda.is_available():
            resolved_runtime_device = "cuda"
        elif hasattr(torch, "npu"):
            resolved_runtime_device = "npu"
        elif hasattr(torch, "mlu"):
            resolved_runtime_device = "mlu"
        else:
            return

    if resolved_runtime_device == "cuda":
        torch.cuda.synchronize()
        return
    if resolved_runtime_device == "npu":
        if hasattr(torch, "npu"):
            torch.npu.synchronize()
            return
        raise RuntimeError("NPU runtime unavailable for synchronization.")
    if resolved_runtime_device == "mlu":
        if hasattr(torch, "mlu"):
            torch.mlu.synchronize()
            return
        raise RuntimeError("MLU runtime unavailable for synchronization.")
    if resolved_runtime_device == "musa":
        if hasattr(torch, "musa"):
            torch.musa.synchronize()
            return
        raise RuntimeError("MUSA runtime unavailable for synchronization.")
    raise ValueError(f"Unsupported runtime device for synchronization: {resolved_runtime_device}")


def validate_runtime_device(backend: str, runtime_device: str | None = None) -> str:
    try:
        supported_runtime_devices = _BACKEND_RUNTIME_COMPATIBILITY[backend]
    except KeyError as exc:
        supported_backends = ", ".join(supported_backends())
        raise ValueError(f"Unsupported backend: {backend}. Supported: {supported_backends}") from exc

    resolved_runtime_device = runtime_device or _DEFAULT_RUNTIME_DEVICE[backend]
    if resolved_runtime_device not in supported_runtime_devices:
        supported = ", ".join(sorted(supported_runtime_devices))
        raise ValueError(
            f"Unsupported runtime device '{resolved_runtime_device}' for backend '{backend}'. "
            f"Supported: {supported}"
        )
    return resolved_runtime_device
