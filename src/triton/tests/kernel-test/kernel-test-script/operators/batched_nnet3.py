"""Shared batched_nnet3 logical operators with backend switch."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from operators._shared_cuda import synchronize_runtime_device, TORCH_DEVICE
from runtime.artifact_loader import load_public_library


REPO_ROOT = Path(__file__).resolve().parents[6]
SRC_ROOT = REPO_ROOT / "src" / "triton"


@dataclass(frozen=True)
class CaseSpec:
    case_id: str
    op: str
    description: str
    seed: int
    params: dict[str, Any]
    atol: float = 1e-4
    rtol: float = 0.0


DEFAULT_CASE_SPECS = (
    CaseSpec(
        "build_basic_left_context",
        "build_batch_with_context",
        "build basic left-context",
        101,
        {
            "slot_cfgs": (
                {"channel": 0, "n_frames_already_in_context": 0, "n_new_frames": 5},
                {"channel": 1, "n_frames_already_in_context": 3, "n_new_frames": 4},
            ),
            "num_channels": 3,
            "total_context": 7,
            "max_frames": 16,
            "input_dim": 32,
            "ivector_dim": 20,
            "total_left": 4,
        },
    ),
    CaseSpec(
        "build_single_batch",
        "build_batch_with_context",
        "build single batch",
        102,
        {
            "slot_cfgs": (
                {"channel": 1, "n_frames_already_in_context": 0, "n_new_frames": 6},
            ),
            "num_channels": 2,
            "total_context": 8,
            "max_frames": 16,
            "input_dim": 64,
            "ivector_dim": 16,
            "total_left": 3,
        },
    ),
    CaseSpec(
        "build_large_dim",
        "build_batch_with_context",
        "build large dim",
        103,
        {
            "slot_cfgs": (
                {"channel": 0, "n_frames_already_in_context": 2, "n_new_frames": 8},
            ),
            "num_channels": 1,
            "total_context": 10,
            "max_frames": 20,
            "input_dim": 256,
            "ivector_dim": 40,
            "total_left": 4,
        },
    ),
    CaseSpec(
        "build_multi_slot",
        "build_batch_with_context",
        "build multi-slot",
        104,
        {
            "slot_cfgs": (
                {"channel": 0, "n_frames_already_in_context": 0, "n_new_frames": 3},
                {"channel": 1, "n_frames_already_in_context": 5, "n_new_frames": 2},
                {"channel": 2, "n_frames_already_in_context": 1, "n_new_frames": 7},
            ),
            "num_channels": 3,
            "total_context": 9,
            "max_frames": 18,
            "input_dim": 48,
            "ivector_dim": 24,
            "total_left": 2,
        },
    ),
    CaseSpec(
        "build_no_left_dup",
        "build_batch_with_context",
        "build no-left-dup",
        105,
        {
            "slot_cfgs": (
                {"channel": 0, "n_frames_already_in_context": 4, "n_new_frames": 4},
            ),
            "num_channels": 1,
            "total_context": 8,
            "max_frames": 16,
            "input_dim": 96,
            "ivector_dim": 12,
            "total_left": 4,
        },
    ),
    CaseSpec(
        "flush_basic",
        "build_batch_with_context_context_flush",
        "flush basic",
        201,
        {
            "slot_cfgs": (
                {"channel": 0, "n_frames_already_in_context": 5, "n_new_frames": 0},
                {"channel": 1, "n_frames_already_in_context": 3, "n_new_frames": 0},
            ),
            "num_channels": 2,
            "total_context": 8,
            "max_frames": 16,
            "input_dim": 32,
            "ivector_dim": 20,
            "total_right": 3,
        },
    ),
    CaseSpec(
        "flush_single_frame",
        "build_batch_with_context_context_flush",
        "flush single frame",
        202,
        {
            "slot_cfgs": (
                {"channel": 0, "n_frames_already_in_context": 1, "n_new_frames": 0},
            ),
            "num_channels": 1,
            "total_context": 8,
            "max_frames": 12,
            "input_dim": 64,
            "ivector_dim": 16,
            "total_right": 4,
        },
    ),
    CaseSpec(
        "flush_large_context",
        "build_batch_with_context_context_flush",
        "flush large context",
        203,
        {
            "slot_cfgs": (
                {"channel": 0, "n_frames_already_in_context": 8, "n_new_frames": 0},
            ),
            "num_channels": 1,
            "total_context": 12,
            "max_frames": 20,
            "input_dim": 128,
            "ivector_dim": 32,
            "total_right": 5,
        },
    ),
    CaseSpec(
        "flush_multi_slot",
        "build_batch_with_context_context_flush",
        "flush multi-slot",
        204,
        {
            "slot_cfgs": (
                {"channel": 0, "n_frames_already_in_context": 2, "n_new_frames": 0},
                {"channel": 1, "n_frames_already_in_context": 6, "n_new_frames": 0},
                {"channel": 2, "n_frames_already_in_context": 4, "n_new_frames": 0},
            ),
            "num_channels": 3,
            "total_context": 10,
            "max_frames": 18,
            "input_dim": 40,
            "ivector_dim": 24,
            "total_right": 3,
        },
    ),
    CaseSpec(
        "flush_wide_dim",
        "build_batch_with_context_context_flush",
        "flush wide dim",
        205,
        {
            "slot_cfgs": (
                {"channel": 1, "n_frames_already_in_context": 7, "n_new_frames": 0},
            ),
            "num_channels": 2,
            "total_context": 12,
            "max_frames": 20,
            "input_dim": 256,
            "ivector_dim": 48,
            "total_right": 2,
        },
    ),
    CaseSpec(
        "save_basic",
        "save_context_from_batch",
        "save basic",
        301,
        {
            "slot_cfgs": (
                {"channel": 0, "n_frames_already_in_context": 0, "n_new_frames": 5},
                {"channel": 1, "n_frames_already_in_context": 3, "n_new_frames": 4},
            ),
            "num_channels": 2,
            "total_context": 7,
            "max_frames": 16,
            "input_dim": 32,
            "total_left": 4,
            "total_right": 3,
        },
    ),
    CaseSpec(
        "save_clipped",
        "save_context_from_batch",
        "save clipped",
        302,
        {
            "slot_cfgs": (
                {"channel": 0, "n_frames_already_in_context": 6, "n_new_frames": 6},
            ),
            "num_channels": 1,
            "total_context": 8,
            "max_frames": 18,
            "input_dim": 64,
            "total_left": 4,
            "total_right": 4,
        },
    ),
    CaseSpec(
        "save_first_chunk",
        "save_context_from_batch",
        "save first chunk",
        303,
        {
            "slot_cfgs": (
                {"channel": 0, "n_frames_already_in_context": 0, "n_new_frames": 3},
            ),
            "num_channels": 1,
            "total_context": 6,
            "max_frames": 12,
            "input_dim": 48,
            "total_left": 2,
            "total_right": 4,
        },
    ),
    CaseSpec(
        "save_multi_slot",
        "save_context_from_batch",
        "save multi-slot",
        304,
        {
            "slot_cfgs": (
                {"channel": 0, "n_frames_already_in_context": 0, "n_new_frames": 4},
                {"channel": 1, "n_frames_already_in_context": 2, "n_new_frames": 5},
                {"channel": 2, "n_frames_already_in_context": 4, "n_new_frames": 1},
            ),
            "num_channels": 3,
            "total_context": 7,
            "max_frames": 16,
            "input_dim": 40,
            "total_left": 3,
            "total_right": 4,
        },
    ),
    CaseSpec(
        "save_wide_dim",
        "save_context_from_batch",
        "save wide dim",
        305,
        {
            "slot_cfgs": (
                {"channel": 0, "n_frames_already_in_context": 5, "n_new_frames": 2},
            ),
            "num_channels": 1,
            "total_context": 9,
            "max_frames": 18,
            "input_dim": 256,
            "total_left": 4,
            "total_right": 5,
        },
    ),
)


def make_case_tensors(spec: CaseSpec) -> dict[str, torch.Tensor]:
    torch.manual_seed(spec.seed)
    params = spec.params
    device = TORCH_DEVICE
    tensors: dict[str, torch.Tensor] = {}

    if spec.op in {"build_batch_with_context", "build_batch_with_context_context_flush"}:
        tensors["contexts"] = torch.randn(
            int(params["num_channels"]),
            int(params["total_context"]),
            int(params["input_dim"]),
            device=device,
            dtype=torch.float32,
        )

    if spec.op == "build_batch_with_context":
        for index, cfg in enumerate(params["slot_cfgs"]):
            tensors[f"features_{index}"] = torch.randn(
                int(cfg["n_new_frames"]),
                int(params["input_dim"]),
                device=device,
                dtype=torch.float32,
            )
            if bool(cfg.get("has_ivector", True)):
                tensors[f"ivector_{index}"] = torch.randn(
                    int(params["ivector_dim"]),
                    device=device,
                    dtype=torch.float32,
                )
        return tensors

    if spec.op == "build_batch_with_context_context_flush":
        for index, cfg in enumerate(params["slot_cfgs"]):
            if bool(cfg.get("has_ivector", True)):
                tensors[f"ivector_{index}"] = torch.randn(
                    int(params["ivector_dim"]),
                    device=device,
                    dtype=torch.float32,
                )
        return tensors

    if spec.op == "save_context_from_batch":
        batch = len(params["slot_cfgs"])
        tensors["batch_with_context"] = torch.randn(
            batch,
            int(params["max_frames"]),
            int(params["input_dim"]),
            device=device,
            dtype=torch.float32,
        )
        return tensors

    raise ValueError(f"Unsupported op: {spec.op}")


def run_operator(backend: str, **kwargs) -> torch.Tensor:
    if backend == "cuda":
        return _run_cuda(**kwargs)
    if backend == "triton":
        return _run_triton(**kwargs)
    raise ValueError(f"Unsupported backend: {backend}")


def make_l1_workspace(backend: str, **kwargs) -> dict[str, torch.Tensor]:
    """Preallocate direct-L1 outputs and ABI descriptors outside event time."""
    op = str(kwargs["op"])
    params = dict(kwargs["params"])
    slot_cfgs = tuple(dict(item) for item in params["slot_cfgs"])
    device = kwargs["contexts"].device if "contexts" in kwargs else kwargs["batch_with_context"].device
    input_dim = int(params["input_dim"])
    max_frames = int(params["max_frames"])
    batch_size = len(slot_cfgs)
    if op in {"build_batch_with_context", "build_batch_with_context_context_flush"}:
        ivector_dim = int(params["ivector_dim"])
        if op == "build_batch_with_context":
            features = _collect_feature_tensors(slot_cfgs, kwargs, device=device, input_dim=input_dim)
        else:
            features = _placeholder_features(slot_cfgs, device=device, input_dim=input_dim)
        ivectors = _collect_ivector_tensors(slot_cfgs, kwargs, device=device, ivector_dim=ivector_dim)
        assignments = (
            _pack_cuda_assignments(slot_cfgs, features, ivectors, device=device)
            if backend == "cuda"
            else _pack_assignments(slot_cfgs, features, ivectors, device=device)
        )
        return {
            "assignments": assignments,
            "out": torch.zeros(batch_size, max_frames, input_dim, device=device, dtype=torch.float32),
            "out_ivectors": torch.zeros(batch_size, ivector_dim, device=device, dtype=torch.float32),
        }
    placeholders = _placeholder_features(slot_cfgs, device=device, input_dim=input_dim)
    assignments = (
        _pack_cuda_assignments(slot_cfgs, placeholders, [None] * batch_size, device=device)
        if backend == "cuda"
        else _pack_assignments(slot_cfgs, placeholders, [None] * batch_size, device=device)
    )
    return {
        "assignments": assignments,
        "contexts": torch.zeros(int(params["num_channels"]), int(params["total_context"]), input_dim, device=device, dtype=torch.float32),
    }


def _run_cuda(**kwargs) -> torch.Tensor:
    lib = _load_cuda_library()
    op = str(kwargs["op"])
    params = dict(kwargs["params"])
    slot_cfgs = tuple(dict(item) for item in params["slot_cfgs"])
    device = kwargs["contexts"].device if "contexts" in kwargs else kwargs["batch_with_context"].device
    input_dim = int(params["input_dim"])
    max_frames = int(params["max_frames"])
    batch_size = len(slot_cfgs)
    workspace = kwargs.get("_l1_workspace")

    if op == "build_batch_with_context":
        ivector_dim = int(params["ivector_dim"])
        contexts = kwargs["contexts"].contiguous()
        if workspace is None:
            features = _collect_feature_tensors(slot_cfgs, kwargs, device=device, input_dim=input_dim)
            ivectors = _collect_ivector_tensors(slot_cfgs, kwargs, device=device, ivector_dim=ivector_dim)
            assignments = _pack_cuda_assignments(slot_cfgs, features, ivectors, device=device)
            out = torch.zeros(batch_size, max_frames, input_dim, device=device, dtype=torch.float32)
            out_ivectors = torch.zeros(batch_size, ivector_dim, device=device, dtype=torch.float32)
        else:
            assignments, out, out_ivectors = workspace["assignments"], workspace["out"], workspace["out_ivectors"]
        lib.build(_ptr(assignments), _ptr(contexts), _ptr(out), _ptr(out_ivectors), batch_size, input_dim, ivector_dim,
                  int(params["total_left"]), int(params["total_context"]) * input_dim, input_dim,
                  max_frames * input_dim, input_dim, input_dim, ivector_dim, max_frames)
        _synchronize_if_requested(kwargs, device.type)
        return out if workspace is not None else _flatten_outputs(out, out_ivectors)

    if op == "build_batch_with_context_context_flush":
        ivector_dim = int(params["ivector_dim"])
        contexts = kwargs["contexts"].contiguous()
        if workspace is None:
            ivectors = _collect_ivector_tensors(slot_cfgs, kwargs, device=device, ivector_dim=ivector_dim)
            features = _placeholder_features(slot_cfgs, device=device, input_dim=input_dim)
            assignments = _pack_cuda_assignments(slot_cfgs, features, ivectors, device=device)
            out = torch.zeros(batch_size, max_frames, input_dim, device=device, dtype=torch.float32)
            out_ivectors = torch.zeros(batch_size, ivector_dim, device=device, dtype=torch.float32)
        else:
            assignments, out, out_ivectors = workspace["assignments"], workspace["out"], workspace["out_ivectors"]
        lib.flush(_ptr(assignments), _ptr(contexts), _ptr(out), _ptr(out_ivectors), batch_size, input_dim, ivector_dim,
                  int(params["total_right"]), int(params["total_context"]) * input_dim, input_dim,
                  max_frames * input_dim, input_dim, ivector_dim, max_frames)
        _synchronize_if_requested(kwargs, device.type)
        return out if workspace is not None else _flatten_outputs(out, out_ivectors)

    if op == "save_context_from_batch":
        batch_with_context = kwargs["batch_with_context"].contiguous()
        if workspace is None:
            contexts = torch.zeros(int(params["num_channels"]), int(params["total_context"]), input_dim, device=device, dtype=torch.float32)
            placeholders = _placeholder_features(slot_cfgs, device=device, input_dim=input_dim)
            assignments = _pack_cuda_assignments(slot_cfgs, placeholders, [None] * batch_size, device=device)
        else:
            contexts, assignments = workspace["contexts"], workspace["assignments"]
        lib.save(_ptr(assignments), _ptr(contexts), _ptr(batch_with_context), batch_size, input_dim,
                 int(params["total_left"]), int(params["total_right"]), int(params["total_context"]),
                 int(params["total_context"]) * input_dim, input_dim, max_frames * input_dim, input_dim, max_frames)
        _synchronize_if_requested(kwargs, device.type)
        return contexts.reshape(-1).contiguous()

    raise ValueError(f"Unsupported batched_nnet3 op: {op}")


def _run_triton(**kwargs) -> torch.Tensor:
    if str(SRC_ROOT) not in __import__("sys").path:
        __import__("sys").path.insert(0, str(SRC_ROOT))

    from kernels.cudadecoder.batched_nnet3 import (
        build_batch_with_context,
        build_batch_with_context_context_flush,
        save_context_from_batch,
    )

    op = str(kwargs["op"])
    params = dict(kwargs["params"])
    slot_cfgs = tuple(dict(item) for item in params["slot_cfgs"])
    device = kwargs["contexts"].device if "contexts" in kwargs else kwargs["batch_with_context"].device
    input_dim = int(params["input_dim"])
    max_frames = int(params["max_frames"])
    batch_size = len(slot_cfgs)
    workspace = kwargs.get("_l1_workspace")

    if op == "build_batch_with_context":
        ivector_dim = int(params["ivector_dim"])
        contexts = kwargs["contexts"].contiguous()
        if workspace is None:
            features = _collect_feature_tensors(slot_cfgs, kwargs, device=device, input_dim=input_dim)
            ivectors = _collect_ivector_tensors(slot_cfgs, kwargs, device=device, ivector_dim=ivector_dim)
            assign = _pack_assignments(slot_cfgs, features, ivectors, device=device)
            out = torch.zeros(batch_size, max_frames, input_dim, device=device, dtype=torch.float32)
            out_ivectors = torch.zeros(batch_size, ivector_dim, device=device, dtype=torch.float32)
        else:
            assign, out, out_ivectors = workspace["assignments"], workspace["out"], workspace["out_ivectors"]
        build_batch_with_context(
            assign,
            contexts.reshape(-1),
            out.reshape(-1),
            out_ivectors.reshape(-1),
            batch_size,
            input_dim,
            ivector_dim,
            int(params["total_left"]),
            int(params["total_context"]) * input_dim,
            input_dim,
            max_frames * input_dim,
            input_dim,
            input_dim,
            ivector_dim,
            max_frames,
        )
        _synchronize_if_requested(kwargs, device.type)
        return out if workspace is not None else _flatten_outputs(out, out_ivectors)

    if op == "build_batch_with_context_context_flush":
        ivector_dim = int(params["ivector_dim"])
        contexts = kwargs["contexts"].contiguous()
        if workspace is None:
            ivectors = _collect_ivector_tensors(slot_cfgs, kwargs, device=device, ivector_dim=ivector_dim)
            features = _placeholder_features(slot_cfgs, device=device, input_dim=input_dim)
            assign = _pack_assignments(slot_cfgs, features, ivectors, device=device)
            out = torch.zeros(batch_size, max_frames, input_dim, device=device, dtype=torch.float32)
            out_ivectors = torch.zeros(batch_size, ivector_dim, device=device, dtype=torch.float32)
        else:
            assign, out, out_ivectors = workspace["assignments"], workspace["out"], workspace["out_ivectors"]
        build_batch_with_context_context_flush(
            assign,
            contexts.reshape(-1),
            out.reshape(-1),
            out_ivectors.reshape(-1),
            batch_size,
            input_dim,
            ivector_dim,
            int(params["total_right"]),
            int(params["total_context"]) * input_dim,
            input_dim,
            max_frames * input_dim,
            input_dim,
            ivector_dim,
            max_frames,
        )
        _synchronize_if_requested(kwargs, device.type)
        return out if workspace is not None else _flatten_outputs(out, out_ivectors)

    if op == "save_context_from_batch":
        batch_with_context = kwargs["batch_with_context"].contiguous()
        if workspace is None:
            contexts = torch.zeros(
                int(params["num_channels"]), int(params["total_context"]), input_dim,
                device=device, dtype=torch.float32,
            )
            placeholders = _placeholder_features(slot_cfgs, device=device, input_dim=input_dim)
            assign = _pack_assignments(slot_cfgs, placeholders, [None] * batch_size, device=device)
        else:
            contexts, assign = workspace["contexts"], workspace["assignments"]
        save_context_from_batch(
            assign,
            contexts.reshape(-1),
            batch_with_context.reshape(-1),
            batch_size,
            input_dim,
            int(params["total_left"]),
            int(params["total_right"]),
            int(params["total_context"]),
            int(params["total_context"]) * input_dim,
            input_dim,
            max_frames * input_dim,
            input_dim,
            int(params["total_context"]),
        )
        _synchronize_if_requested(kwargs, device.type)
        return contexts.reshape(-1).contiguous()

    raise ValueError(f"Unsupported batched_nnet3 op: {op}")


def _run_reference(**kwargs) -> torch.Tensor:
    op = str(kwargs["op"])
    params = dict(kwargs["params"])
    slot_cfgs = tuple(dict(item) for item in params["slot_cfgs"])
    input_dim = int(params["input_dim"])
    max_frames = int(params["max_frames"])
    device = kwargs["contexts"].device if "contexts" in kwargs else kwargs["batch_with_context"].device

    if op == "build_batch_with_context":
        ivector_dim = int(params["ivector_dim"])
        contexts = kwargs["contexts"].cpu()
        features = [kwargs[f"features_{index}"].cpu() for index in range(len(slot_cfgs))]
        ivectors = [
            kwargs[f"ivector_{index}"].cpu() if f"ivector_{index}" in kwargs else None
            for index in range(len(slot_cfgs))
        ]
        out, out_ivectors = _ref_build(
            slot_cfgs,
            contexts,
            features,
            ivectors,
            max_frames,
            input_dim,
            ivector_dim,
            int(params["total_left"]),
        )
        return _flatten_outputs(out.to(device), out_ivectors.to(device))

    if op == "build_batch_with_context_context_flush":
        ivector_dim = int(params["ivector_dim"])
        contexts = kwargs["contexts"].cpu()
        ivectors = [
            kwargs[f"ivector_{index}"].cpu() if f"ivector_{index}" in kwargs else None
            for index in range(len(slot_cfgs))
        ]
        out, out_ivectors = _ref_flush(
            slot_cfgs,
            contexts,
            ivectors,
            max_frames,
            input_dim,
            ivector_dim,
            int(params["total_right"]),
        )
        return _flatten_outputs(out.to(device), out_ivectors.to(device))

    if op == "save_context_from_batch":
        batch_with_context = kwargs["batch_with_context"].cpu()
        out = _ref_save(
            slot_cfgs,
            batch_with_context,
            int(params["num_channels"]),
            int(params["total_context"]),
            input_dim,
            int(params["total_left"]),
        )
        return out.to(device).reshape(-1).contiguous()

    raise ValueError(f"Unsupported batched_nnet3 op: {op}")


@dataclass(frozen=True)
class _CudaBatchedFunctions:
    build: ctypes._CFuncPtr
    flush: ctypes._CFuncPtr
    save: ctypes._CFuncPtr


_CUDA_FUNCTIONS: _CudaBatchedFunctions | None = None


def _load_cuda_library() -> _CudaBatchedFunctions:
    global _CUDA_FUNCTIONS
    if _CUDA_FUNCTIONS is not None:
        return _CUDA_FUNCTIONS
    lib = load_public_library("public.cudadecoder")
    argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p] + [ctypes.c_int] * 11
    build = lib.kaldi_cuda_build_batch_with_context_direct
    build.argtypes = argtypes
    build.restype = None
    flush = lib.kaldi_cuda_build_batch_with_context_flush_direct
    flush.argtypes = argtypes[:-1]
    flush.restype = None
    save = lib.kaldi_cuda_save_context_from_batch_direct
    save.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p] + [ctypes.c_int] * 10
    save.restype = None
    _CUDA_FUNCTIONS = _CudaBatchedFunctions(build=build, flush=flush, save=save)
    return _CUDA_FUNCTIONS


def _ptr(tensor: torch.Tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(tensor.data_ptr())


def _synchronize_if_requested(kwargs: dict[str, Any], device_type: str) -> None:
    if kwargs.get("synchronize", True):
        synchronize_runtime_device(device_type)


def _pack_cuda_assignments(
    slot_cfgs: tuple[dict[str, Any], ...],
    feature_tensors: list[torch.Tensor],
    ivector_tensors: list[torch.Tensor | None],
    *,
    device: torch.device,
) -> torch.Tensor:
    """Encode ``BatchSlotAssignment`` using its native 32-byte ABI layout."""

    words: list[int] = []
    for index, cfg in enumerate(slot_cfgs):
        channel = int(cfg["channel"])
        old_frames = int(cfg["n_frames_already_in_context"])
        new_frames = int(cfg["n_new_frames"])
        feature_ptr = int(feature_tensors[index].data_ptr()) if feature_tensors[index].numel() else 0
        ivector = ivector_tensors[index]
        ivector_ptr = int(ivector.data_ptr()) if ivector is not None else 0
        words.extend([feature_ptr, ivector_ptr, channel | (old_frames << 32), new_frames])
    return torch.tensor(words, dtype=torch.int64, device=device)


def _pack_assignments(
    slot_cfgs: tuple[dict[str, Any], ...],
    feature_tensors: list[torch.Tensor],
    ivector_tensors: list[torch.Tensor | None],
    *,
    device: torch.device,
) -> torch.Tensor:
    flat: list[int] = []
    for index, cfg in enumerate(slot_cfgs):
        flat.extend(
            [
                int(cfg["channel"]),
                int(cfg["n_frames_already_in_context"]),
                int(cfg["n_new_frames"]),
                int(feature_tensors[index].data_ptr()) if feature_tensors[index].numel() > 0 else 0,
                int(ivector_tensors[index].data_ptr()) if ivector_tensors[index] is not None else 0,
                0,
            ]
        )
    return torch.tensor(flat, dtype=torch.int64, device=device)


def _collect_feature_tensors(
    slot_cfgs: tuple[dict[str, Any], ...],
    kwargs: dict[str, Any],
    *,
    device: torch.device,
    input_dim: int,
) -> list[torch.Tensor]:
    return [
        kwargs[f"features_{index}"].to(device).contiguous()
        if f"features_{index}" in kwargs
        else torch.empty(int(max(1, cfg["n_new_frames"])), input_dim, device=device, dtype=torch.float32)
        for index, cfg in enumerate(slot_cfgs)
    ]


def _collect_ivector_tensors(
    slot_cfgs: tuple[dict[str, Any], ...],
    kwargs: dict[str, Any],
    *,
    device: torch.device,
    ivector_dim: int,
) -> list[torch.Tensor | None]:
    tensors: list[torch.Tensor | None] = []
    for index, cfg in enumerate(slot_cfgs):
        key = f"ivector_{index}"
        if key in kwargs and bool(cfg.get("has_ivector", True)):
            tensors.append(kwargs[key].to(device).contiguous())
        elif bool(cfg.get("has_ivector", True)) and ivector_dim > 0:
            tensors.append(torch.zeros(ivector_dim, device=device, dtype=torch.float32))
        else:
            tensors.append(None)
    return tensors


def _placeholder_features(
    slot_cfgs: tuple[dict[str, Any], ...],
    *,
    device: torch.device,
    input_dim: int,
) -> list[torch.Tensor]:
    return [
        torch.empty(max(1, int(cfg.get("n_new_frames", 0))), input_dim, device=device, dtype=torch.float32)
        for cfg in slot_cfgs
    ]


def _flatten_outputs(out: torch.Tensor, out_ivectors: torch.Tensor) -> torch.Tensor:
    return torch.cat([out.reshape(-1), out_ivectors.reshape(-1)])


def _ref_build(
    slot_cfgs: tuple[dict[str, Any], ...],
    contexts: torch.Tensor,
    features: list[torch.Tensor],
    ivectors: list[torch.Tensor | None],
    max_frames: int,
    input_dim: int,
    ivector_dim: int,
    total_left: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch = len(slot_cfgs)
    out = torch.zeros(batch, max_frames, input_dim, dtype=torch.float32)
    out_ivectors = torch.zeros(batch, ivector_dim, dtype=torch.float32)
    for batch_index, cfg in enumerate(slot_cfgs):
        channel = int(cfg["channel"])
        n_ctx = int(cfg["n_frames_already_in_context"])
        n_new = int(cfg["n_new_frames"])
        left_dup = total_left if n_ctx == 0 else 0
        n_frames_to_set = left_dup + n_ctx + n_new
        for iframe in range(n_frames_to_set):
            if iframe < left_dup:
                out[batch_index, iframe] = features[batch_index][0]
            elif iframe < left_dup + n_ctx:
                out[batch_index, iframe] = contexts[channel, iframe - left_dup]
            else:
                out[batch_index, iframe] = features[batch_index][iframe - left_dup - n_ctx]
        if ivectors[batch_index] is not None:
            out_ivectors[batch_index] = ivectors[batch_index]
    return out, out_ivectors


def _ref_flush(
    slot_cfgs: tuple[dict[str, Any], ...],
    contexts: torch.Tensor,
    ivectors: list[torch.Tensor | None],
    max_frames: int,
    input_dim: int,
    ivector_dim: int,
    total_right: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch = len(slot_cfgs)
    out = torch.zeros(batch, max_frames, input_dim, dtype=torch.float32)
    out_ivectors = torch.zeros(batch, ivector_dim, dtype=torch.float32)
    for batch_index, cfg in enumerate(slot_cfgs):
        channel = int(cfg["channel"])
        n_ctx = int(cfg["n_frames_already_in_context"])
        n_frames_to_set = n_ctx + total_right
        last_frame = contexts[channel, n_ctx - 1]
        for iframe in range(n_frames_to_set):
            out[batch_index, iframe] = contexts[channel, iframe] if iframe < n_ctx else last_frame
        if ivectors[batch_index] is not None:
            out_ivectors[batch_index] = ivectors[batch_index]
    return out, out_ivectors


def _ref_save(
    slot_cfgs: tuple[dict[str, Any], ...],
    batch_with_context: torch.Tensor,
    num_channels: int,
    total_context: int,
    input_dim: int,
    total_left: int,
) -> torch.Tensor:
    out = torch.zeros(num_channels, total_context, input_dim, dtype=torch.float32)
    for batch_index, cfg in enumerate(slot_cfgs):
        channel = int(cfg["channel"])
        n_ctx = int(cfg["n_frames_already_in_context"])
        n_new = int(cfg["n_new_frames"])
        total_frames = n_ctx + n_new + (total_left if n_ctx == 0 else 0)
        n_to_copy = min(total_frames, total_context)
        copy_from = total_frames - n_to_copy
        out[channel, :n_to_copy] = batch_with_context[batch_index, copy_from:copy_from + n_to_copy]
    return out
