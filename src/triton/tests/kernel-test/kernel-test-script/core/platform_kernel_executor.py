"""Platform-specific preflight helpers for shared kernel execution."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class KernelPlatformExecutor:
    name: str

    def preflight(self) -> dict[str, str | bool]:
        if self.name in {"nvidia", "t-head", "hygon"}:
            return _nvidia_preflight()
        if self.name == "mtt":
            return _mtt_preflight()
        if self.name == "ascend":
            return _ascend_preflight()
        if self.name == "cambricon":
            return _cambricon_preflight()
        raise ValueError(f"Unsupported kernel platform: {self.name}")

    def run_kernel_case(self, case, manifest_metadata: dict) -> dict:
        raise RuntimeError(
            "Platform-specific kernel execution has been removed. "
            f"Case '{case.case_id}' on platform '{self.name}' must use the shared baseline path."
        )


def get_platform_executor(platform_name: str) -> KernelPlatformExecutor:
    normalized = normalize_platform_name(platform_name)
    if normalized not in {"nvidia", "ascend", "cambricon", "t-head", "hygon", "mtt"}:
        raise ValueError(f"Unsupported kernel platform: {platform_name}")
    return KernelPlatformExecutor(name=normalized)


def normalize_platform_name(platform_name: str) -> str:
    aliases = {
        "mlu": "cambricon",
        "npu": "ascend",
        "thead": "t-head",
        "dcu": "hygon",
        "mtgpu": "mtt",
        "musa-s5000": "mtt",
    }
    return aliases.get(platform_name, platform_name)


def _nvidia_preflight() -> dict[str, str | bool]:
    try:
        import torch
    except ImportError as exc:
        return {"ok": False, "reason": f"torch unavailable: {exc}"}

    if not torch.cuda.is_available():
        return {"ok": False, "reason": "torch.cuda.is_available() is False"}
    return {"ok": True, "reason": ""}


def _mtt_preflight() -> dict[str, str | bool]:
    try:
        import torch
        import torch_musa  # noqa: F401
    except Exception as exc:
        return {"ok": False, "reason": f"MTT kernel-test unavailable: {exc}"}

    if not hasattr(torch, "musa"):
        return {"ok": False, "reason": "MTT kernel-test unavailable: torch.musa is missing"}
    if torch.musa.device_count() == 0:
        return {"ok": False, "reason": "MTT kernel-test unavailable: torch.musa.device_count() == 0"}
    return {"ok": True, "reason": ""}


def _ascend_preflight() -> dict[str, str | bool]:
    return _ascend_unit_preflight()


def _ascend_unit_preflight() -> dict[str, str | bool]:
    try:
        import torch
        import torch_npu  # noqa: F401
    except Exception as exc:
        return {"ok": False, "reason": f"Ascend unit-test unavailable: {exc}"}

    try:
        if torch.npu.device_count() == 0:
            return {"ok": False, "reason": "Ascend unit-test unavailable: torch.npu.device_count() == 0"}
    except Exception as exc:
        return {"ok": False, "reason": f"Ascend unit-test unavailable: {exc}"}
    return {"ok": True, "reason": ""}


def _cambricon_preflight() -> dict[str, str | bool]:
    try:
        import torch
        import torch_mlu  # noqa: F401
    except Exception as exc:
        return {"ok": False, "reason": f"Cambricon kernel-test unavailable: {exc}"}

    try:
        if torch.mlu.device_count() == 0:
            return {"ok": False, "reason": "Cambricon kernel-test unavailable: torch.mlu.device_count() == 0"}
    except Exception as exc:
        return {"ok": False, "reason": f"Cambricon kernel-test unavailable: {exc}"}
    return {"ok": True, "reason": ""}
