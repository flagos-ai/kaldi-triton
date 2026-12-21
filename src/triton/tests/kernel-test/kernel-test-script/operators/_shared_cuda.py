"""Shared CUDA ctypes helpers for kernel baseline operators."""

from __future__ import annotations

import ctypes
from pathlib import Path

import torch
from runtime.artifact_loader import (
    ensure_runtime_shared_library_aliases,
    load_public_library,
)


REPO_ROOT = Path(__file__).resolve().parents[6]


def _resolve_torch_device() -> str:
    """Return the torch device string backing direct operator tensors.

    NVIDIA/t-head/hygon route through ``torch.cuda``.  On MTT the CUDA
    backend is absent and ``torch_musa`` registers MUSA as a PrivateUse1
    backend, so ``device="cuda"`` raises NotImplementedError at tensor
    creation.  Prefer the native accelerator when only one is present.
    """
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch, "musa"):
        try:
            if torch.musa.device_count() > 0:
                return "musa"
        except Exception:
            pass
    if hasattr(torch, "mlu"):
        try:
            if torch.mlu.device_count() > 0:
                return "mlu"
        except Exception:
            pass
    if hasattr(torch, "npu"):
        try:
            if torch.npu.device_count() > 0:
                return "npu"
        except Exception:
            pass
    return "cuda"


TORCH_DEVICE = _resolve_torch_device()


class dim3(ctypes.Structure):
    _fields_ = [("x", ctypes.c_uint), ("y", ctypes.c_uint), ("z", ctypes.c_uint)]


class MatrixDim(ctypes.Structure):
    _fields_ = [("rows", ctypes.c_int32), ("cols", ctypes.c_int32), ("stride", ctypes.c_int32)]


def ensure_cuda() -> None:
    if TORCH_DEVICE == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required.")



def synchronize_runtime_device(runtime_device: str | None = None) -> None:
    resolved_runtime_device = runtime_device
    if resolved_runtime_device is None:
        if torch.cuda.is_available():
            resolved_runtime_device = "cuda"
        elif hasattr(torch, "musa") and torch.musa.device_count() > 0:
            resolved_runtime_device = "musa"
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


def ensure_triton_runtime_symlinks() -> None:
    ensure_runtime_shared_library_aliases()


def load_cuda_library():
    ensure_triton_runtime_symlinks()
    # Load only the public library requested by the operator.  Preloading the
    # complete artifact manifest mixes unrelated Kaldi CUDA libraries in one
    # process and can poison the H20 CUDA context before the first case.
    return load_public_library("public.cudamatrix")
