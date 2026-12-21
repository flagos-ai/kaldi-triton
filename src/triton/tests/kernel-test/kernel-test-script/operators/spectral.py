"""Shared spectral logical operators with backend switch."""

from __future__ import annotations

import ctypes
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from operators._shared_cuda import ensure_cuda, ensure_triton_runtime_symlinks, synchronize_runtime_device, TORCH_DEVICE
from runtime.artifact_loader import load_public_library, preload_manifest_shared_libraries


REPO_ROOT = Path(__file__).resolve().parents[6]
SRC_ROOT = REPO_ROOT / "src" / "triton"


@dataclass(frozen=True)
class CaseSpec:
    case_id: str
    op: str
    description: str
    params: dict[str, Any] = field(default_factory=dict)
    atol: float = 1e-4
    rtol: float = 1e-4


DEFAULT_CASE_SPECS = (
    CaseSpec(
        "power_spectrum_small",
        "power_spectrum",
        "power spectrum basic",
        {"num_rows": 8, "row_length": 256, "ldi": 258, "ldo": 129, "use_power": True},
    ),
    CaseSpec(
        "power_spectrum_irregular",
        "power_spectrum",
        "power spectrum irregular length",
        {"num_rows": 7, "row_length": 160, "ldi": 162, "ldo": 81, "use_power": True},
    ),
    CaseSpec(
        "dot_log_small",
        "dot_log",
        "dot-log basic",
        {"num_frames": 8, "frame_length": 80, "lds": 96},
    ),
    CaseSpec(
        "apply_lifter_energy",
        "apply_lifter_and_floor_energy",
        "apply lifter and floor energy",
        {
            "num_frames": 8,
            "num_cols": 13,
            "ldf": 16,
            "cepstral_lifter": 22.0,
            "use_energy": True,
            "energy_floor": 1e-6,
        },
    ),
    CaseSpec(
        "process_window_direct",
        "process_window",
        "process spectral window direct",
        {
            "num_frames": 8,
            "frame_length": 32,
            "ldw": 40,
            "ldt": 40,
            "dither": 0.0,
            "energy_floor": 1e-6,
            "remove_dc_offset": True,
            "preemph_coeff": 0.97,
            "need_raw_log_energy": True,
        },
        # The CUDA implementation uses CUB reductions while the shared
        # Triton kernel accumulates tiles sequentially.  Both implement the
        # same float32 operation; allow their expected reduction-order error.
        atol=5e-3,
        rtol=5e-4,
    ),
    CaseSpec(
        "extract_window_direct",
        "extract_window",
        "extract spectral window direct",
        {
            "wave_dim": 256,
            "num_frames": 8,
            "frame_shift": 16,
            "frame_length": 32,
            "frame_length_padded": 32,
            "window_size": 32,
            "snip_edges": True,
            "sample_offset": 0,
            "wlda": 40,
            "ldw": 256,
        },
    ),
    CaseSpec(
        "mel_banks_compute_direct",
        "mel_banks_compute",
        "flat mel-filter bank reduction",
        {
            "num_frames": 8,
            "num_bins": 4,
            "ldf": 16,
            "ldm": 8,
            "energy_floor": 1e-6,
            "use_log": True,
        },
        atol=2e-4,
        rtol=2e-4,
    ),
)


class LaneDesc(ctypes.Structure):
    _fields_ = [
        ("channel", ctypes.c_int32),
        ("num_chunk_samples", ctypes.c_int32),
        ("current_sample", ctypes.c_int32),
        ("num_chunk_frames", ctypes.c_int32),
        ("current_frame", ctypes.c_int32),
        ("last", ctypes.c_int32),
        ("first", ctypes.c_int32),
    ]


def make_case_tensors(spec: CaseSpec) -> dict[str, torch.Tensor]:
    p = spec.params
    op = spec.op

    if op == "power_spectrum":
        return {
            "A_in": torch.randn(int(p["num_rows"]), int(p["ldi"]), device=TORCH_DEVICE, dtype=torch.float32),
            "A_out": torch.zeros(int(p["num_rows"]), int(p["ldo"]), device=TORCH_DEVICE, dtype=torch.float32),
        }

    if op == "dot_log":
        return {
            "signal_frame": _make_matrix(int(p["num_frames"]), int(p["frame_length"]), int(p["lds"])),
            "signal_log_energy": torch.zeros(int(p["num_frames"]), device=TORCH_DEVICE, dtype=torch.float32),
        }

    if op == "apply_lifter_and_floor_energy":
        return {
            "features": _make_matrix(int(p["num_frames"]), int(p["num_cols"]), int(p["ldf"])),
            "lifter_coeffs": torch.randn(int(p["num_cols"]), device=TORCH_DEVICE, dtype=torch.float32),
            "log_energy": torch.randn(int(p["num_frames"]), device=TORCH_DEVICE, dtype=torch.float32),
        }

    if op == "process_window":
        num_frames = int(p["num_frames"])
        frame_length = int(p["frame_length"])
        ldw = int(p["ldw"])
        ldt = int(p["ldt"])
        return {
            "windows": _make_matrix(num_frames, frame_length, ldw),
            "tmp_windows": torch.randn(num_frames, ldt, device=TORCH_DEVICE, dtype=torch.float32),
            "windowing": torch.hann_window(frame_length, periodic=False, device=TORCH_DEVICE, dtype=torch.float32),
            "log_energy": torch.zeros(num_frames, device=TORCH_DEVICE, dtype=torch.float32),
        }

    if op == "extract_window":
        wave_dim = int(p["wave_dim"])
        ldw = int(p["ldw"])
        wave = _make_matrix(1, wave_dim, ldw).squeeze(0).contiguous()
        return {
            "wave": wave,
            # CUDA receives the batched ABI while the common Triton launcher
            # receives a vector; both must reference equivalent samples.
            "wave_batched": wave.unsqueeze(0).contiguous(),
            "windows": torch.zeros(int(p["num_frames"]), int(p["wlda"]), device=TORCH_DEVICE, dtype=torch.float32),
            "stash": torch.zeros(1, int(p["frame_length"]), device=TORCH_DEVICE, dtype=torch.float32),
        }

    if op == "mel_banks_compute":
        # Four heterogeneous filters whose source spans stay within eight
        # power-spectrum bins.  ``vec_offsets`` is the common flat ABI.
        offsets = torch.tensor([0, 1, 2, 4], device=TORCH_DEVICE, dtype=torch.int32)
        sizes = torch.tensor([4, 4, 3, 4], device=TORCH_DEVICE, dtype=torch.int32)
        vec_offsets = torch.tensor([0, 4, 8, 11], device=TORCH_DEVICE, dtype=torch.int32)
        return {
            "feats": torch.rand(int(p["num_frames"]), int(p["ldf"]), device=TORCH_DEVICE, dtype=torch.float32) + 0.01,
            "mels": torch.zeros(int(p["num_frames"]), int(p["ldm"]), device=TORCH_DEVICE, dtype=torch.float32),
            "offsets": offsets,
            "sizes": sizes,
            "vecs_flat": torch.rand(15, device=TORCH_DEVICE, dtype=torch.float32),
            "vec_offsets": vec_offsets,
        }

    raise ValueError(f"Unsupported op: {op}")


def run_operator(backend: str, **kwargs) -> torch.Tensor:
    if backend == "cuda":
        return _run_cuda(**kwargs)
    if backend == "triton":
        return _run_triton(**kwargs)
    raise ValueError(f"Unsupported backend: {backend}")


def _run_triton(**kwargs) -> torch.Tensor:
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))
    from kernels.cudafeat.spectral import (
        apply_lifter_and_floor_energy,
        dot_log,
        extract_window,
        mel_banks_compute,
        power_spectrum,
        process_window,
    )

    op = kwargs["op"]
    if op == "power_spectrum":
        out = kwargs["A_out"].clone()
        power_spectrum(
            kwargs["A_in"],
            out,
            int(kwargs["row_length"]),
            int(kwargs["ldi"]),
            int(kwargs["ldo"]),
            bool(kwargs["use_power"]),
        )
        synchronize_runtime_device()
        return out.contiguous()

    if op == "dot_log":
        out = kwargs["signal_log_energy"].clone()
        dot_log(
            kwargs["signal_frame"],
            out,
            int(kwargs["num_frames"]),
            int(kwargs["frame_length"]),
            int(kwargs["lds"]),
        )
        synchronize_runtime_device()
        return out.contiguous()

    if op == "apply_lifter_and_floor_energy":
        out = _clone_with_layout(kwargs["features"])
        apply_lifter_and_floor_energy(
            out,
            kwargs["lifter_coeffs"],
            kwargs["log_energy"],
            int(kwargs["num_cols"]),
            float(kwargs["cepstral_lifter"]),
            bool(kwargs["use_energy"]),
            float(kwargs["energy_floor"]),
            int(kwargs["ldf"]),
        )
        synchronize_runtime_device()
        return out.contiguous()

    if op == "process_window":
        out_windows = _clone_with_layout(kwargs["windows"])
        out_log = kwargs["log_energy"].clone()
        process_window(
            out_windows,
            kwargs["tmp_windows"],
            kwargs["windowing"],
            out_log,
            int(kwargs["frame_length"]),
            float(kwargs["dither"]),
            float(kwargs["energy_floor"]),
            bool(kwargs["remove_dc_offset"]),
            float(kwargs["preemph_coeff"]),
            bool(kwargs["need_raw_log_energy"]),
            int(kwargs["ldt"]),
            int(kwargs["ldw"]),
        )
        synchronize_runtime_device()
        return torch.cat([out_windows.flatten(), out_log.flatten()])

    if op == "extract_window":
        out = kwargs["windows"].clone()
        extract_window(
            kwargs["wave"],
            out,
            int(kwargs["frame_shift"]),
            int(kwargs["frame_length"]),
            int(kwargs["frame_length_padded"]),
            int(kwargs["window_size"]),
            bool(kwargs["snip_edges"]),
            int(kwargs["sample_offset"]),
            int(kwargs["wlda"]),
        )
        synchronize_runtime_device()
        return out.contiguous()

    if op == "mel_banks_compute":
        out = kwargs["mels"].clone()
        mel_banks_compute(
            kwargs["feats"], out, kwargs["offsets"], kwargs["sizes"],
            kwargs["vecs_flat"], kwargs["vec_offsets"],
            int(kwargs["num_frames"]), int(kwargs["num_bins"]),
            float(kwargs["energy_floor"]), int(kwargs["ldf"]), int(kwargs["ldm"]),
            bool(kwargs["use_log"]),
        )
        synchronize_runtime_device()
        return out.contiguous()

    raise ValueError(f"Unsupported Triton op: {op}")


def _run_cuda(**kwargs) -> torch.Tensor:
    funcs = _load_cuda_funcs()
    op = kwargs["op"]

    if op == "power_spectrum":
        out = kwargs["A_out"].clone()
        funcs["power_spectrum"](
            ctypes.c_int(int(kwargs["num_rows"])),
            ctypes.c_int(1),
            ctypes.c_int(int(kwargs["row_length"])),
            _ptr(kwargs["A_in"]),
            ctypes.c_int(int(kwargs["ldi"])),
            _ptr(out),
            ctypes.c_int(int(kwargs["ldo"])),
            ctypes.c_bool(bool(kwargs["use_power"])),
        )
        synchronize_runtime_device()
        return out.contiguous()

    if op == "dot_log":
        out = kwargs["signal_log_energy"].clone()
        out_mat = out.view(1, int(kwargs["num_frames"]))
        funcs["dot_log"](
            ctypes.c_int(int(kwargs["num_frames"])),
            ctypes.c_int(1),
            ctypes.c_int(int(kwargs["frame_length"])),
            _ptr(kwargs["signal_frame"]),
            ctypes.c_int(int(kwargs["lds"])),
            _ptr(out_mat),
            ctypes.c_int(int(kwargs["num_frames"])),
        )
        synchronize_runtime_device()
        return out.contiguous()

    if op == "apply_lifter_and_floor_energy":
        out = _clone_with_layout(kwargs["features"])
        log_e = kwargs["log_energy"].view(1, int(kwargs["num_frames"])).clone()
        lane = _make_lane(
            num_chunk_samples=int(kwargs["frame_length"]),
            num_chunk_frames=int(kwargs["num_frames"]),
            first=1,
            last=0,
        )
        funcs["apply_lifter_and_floor_energy"](
            _ptr(lane),
            ctypes.c_int(1),
            ctypes.c_int(int(kwargs["num_frames"])),
            ctypes.c_int(int(kwargs["num_cols"])),
            ctypes.c_float(float(kwargs["cepstral_lifter"])),
            ctypes.c_bool(bool(kwargs["use_energy"])),
            ctypes.c_float(float(kwargs["energy_floor"])),
            _ptr(log_e),
            ctypes.c_int(int(kwargs["num_frames"])),
            _ptr(kwargs["lifter_coeffs"]),
            _ptr(out),
            ctypes.c_int(int(kwargs["ldf"])),
        )
        synchronize_runtime_device()
        return out.contiguous()

    if op == "process_window":
        out_windows = _clone_with_layout(kwargs["windows"])
        out_log = kwargs["log_energy"].view(1, int(kwargs["num_frames"])).clone()
        lane = _make_lane(
            num_chunk_samples=int(kwargs["frame_length"]),
            num_chunk_frames=int(kwargs["num_frames"]),
            first=1,
            last=0,
        )
        funcs["process_window"](
            _ptr(lane),
            ctypes.c_int(1),
            ctypes.c_int(int(kwargs["num_frames"])),
            ctypes.c_int(int(kwargs["frame_length"])),
            ctypes.c_float(float(kwargs["dither"])),
            ctypes.c_float(float(kwargs["energy_floor"])),
            ctypes.c_bool(bool(kwargs["remove_dc_offset"])),
            ctypes.c_float(float(kwargs["preemph_coeff"])),
            ctypes.c_bool(bool(kwargs["need_raw_log_energy"])),
            _ptr(out_log),
            ctypes.c_int(int(kwargs["num_frames"])),
            _ptr(kwargs["windowing"]),
            _ptr(kwargs["tmp_windows"]),
            ctypes.c_int(int(kwargs["ldt"])),
            _ptr(out_windows),
            ctypes.c_int(int(kwargs["ldw"])),
        )
        synchronize_runtime_device()
        return torch.cat([out_windows.flatten(), out_log.flatten()])

    if op == "extract_window":
        out = kwargs["windows"].clone()
        stash = kwargs["stash"].clone()
        lane = _make_lane(
            num_chunk_samples=int(kwargs["wave_dim"]),
            num_chunk_frames=int(kwargs["num_frames"]),
            current_sample=int(kwargs["sample_offset"]),
            first=1,
            last=0,
        )
        funcs["extract_window"](
            _ptr(lane),
            ctypes.c_int(1),
            ctypes.c_int(int(kwargs["num_frames"])),
            ctypes.c_int(int(kwargs["frame_shift"])),
            ctypes.c_int(int(kwargs["frame_length"])),
            ctypes.c_int(int(kwargs["frame_length_padded"])),
            ctypes.c_bool(bool(kwargs["snip_edges"])),
            _ptr(kwargs["wave_batched"]),
            ctypes.c_int(int(kwargs["ldw"])),
            _ptr(out),
            ctypes.c_int(int(kwargs["window_size"])),
            ctypes.c_int(int(kwargs["wlda"])),
            _ptr(stash),
            ctypes.c_int(int(kwargs["frame_length"])),
            ctypes.c_int(int(kwargs["frame_length"])),
        )
        synchronize_runtime_device()
        return out.contiguous()

    if op == "mel_banks_compute":
        out = kwargs["mels"].clone()
        funcs["mel_banks_compute"](
            _ptr(kwargs["feats"]), _ptr(out), _ptr(kwargs["offsets"]), _ptr(kwargs["sizes"]),
            _ptr(kwargs["vecs_flat"]), _ptr(kwargs["vec_offsets"]),
            ctypes.c_int32(int(kwargs["num_frames"])), ctypes.c_int32(int(kwargs["num_bins"])),
            ctypes.c_float(float(kwargs["energy_floor"])), ctypes.c_int32(int(kwargs["ldf"])),
            ctypes.c_int32(int(kwargs["ldm"])), ctypes.c_bool(bool(kwargs["use_log"])),
        )
        synchronize_runtime_device()
        return out.contiguous()

    raise ValueError(f"Unsupported CUDA op: {op}")


def reconstruct_strided_matrix(logical_tensor: torch.Tensor, *, rows: int, cols: int, stride: int) -> torch.Tensor:
    if stride == cols:
        return logical_tensor.contiguous()
    storage = torch.zeros(rows * stride, device=logical_tensor.device, dtype=logical_tensor.dtype)
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
    view.copy_(logical_tensor)
    return view


def _make_matrix(rows: int, cols: int, stride: int) -> torch.Tensor:
    if stride < cols:
        raise ValueError(f"stride ({stride}) must be >= cols ({cols})")
    storage = torch.zeros(rows * stride, device=TORCH_DEVICE, dtype=torch.float32)
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
    view.copy_(torch.randn(rows, cols, device=TORCH_DEVICE, dtype=torch.float32))
    return view


def _clone_with_layout(tensor: torch.Tensor) -> torch.Tensor:
    """Clone a CUDA view without compacting its physical leading dimension."""
    storage = torch.empty(
        tensor.untyped_storage().nbytes() // tensor.element_size(),
        device=tensor.device,
        dtype=tensor.dtype,
    )
    clone = torch.as_strided(storage, tensor.size(), tensor.stride(), tensor.storage_offset())
    clone.copy_(tensor)
    return clone


def _make_lane(
    *,
    channel: int = 0,
    num_chunk_samples: int,
    num_chunk_frames: int,
    current_sample: int = 0,
    current_frame: int = 0,
    first: int = 1,
    last: int = 0,
) -> torch.Tensor:
    return torch.tensor(
        [channel, num_chunk_samples, current_sample, num_chunk_frames, current_frame, last, first],
        device=TORCH_DEVICE,
        dtype=torch.int32,
    )


def _ptr(tensor: torch.Tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(tensor.data_ptr())


def _load_cuda_funcs() -> dict[str, ctypes._CFuncPtr]:
    global _CUDA_FUNCS
    if _CUDA_FUNCS is not None:
        return _CUDA_FUNCS

    ensure_triton_runtime_symlinks()
    preload_manifest_shared_libraries()
    lib = load_public_library("public.cudafeat")

    _CUDA_FUNCS = {
        "power_spectrum": _bind(
            getattr(lib, "_ZN5kaldi19cuda_power_spectrumEiiiPKfiPfib"),
            [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_bool],
        ),
        "dot_log": _bind(
            getattr(lib, "_ZN5kaldi12cuda_dot_logEiiiPfiS0_i"),
            [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int],
        ),
        "apply_lifter_and_floor_energy": _bind(
            getattr(lib, "_ZN5kaldi34cuda_apply_lifter_and_floor_energyEPKNS_8LaneDescEiiifbfPfiS3_S3_i"),
            [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_bool, ctypes.c_float, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int],
        ),
        "process_window": _bind(
            getattr(lib, "_ZN5kaldi19cuda_process_windowEPKNS_8LaneDescEiiiffbfbPfiPKfS3_iS3_i"),
            [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_bool, ctypes.c_float, ctypes.c_bool, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int],
        ),
        "extract_window": _bind(
            getattr(lib, "_ZN5kaldi19cuda_extract_windowEPKNS_8LaneDescEiiiiibPKfiPfiiS5_ii"),
            [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_bool, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int],
        ),
        "mel_banks_compute": _bind(
            lib.kaldi_l1_cuda_mel_banks_compute_flat_f32,
            [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
             ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32,
             ctypes.c_float, ctypes.c_int32, ctypes.c_int32, ctypes.c_bool],
        ),
    }
    return _CUDA_FUNCS


def _bind(func: ctypes._CFuncPtr, argtypes: list[object]) -> ctypes._CFuncPtr:
    func.argtypes = argtypes
    func.restype = None
    return func


_CUDA_FUNCS: dict[str, ctypes._CFuncPtr] | None = None


__all__ = [
    "CaseSpec",
    "DEFAULT_CASE_SPECS",
    "ensure_cuda",
    "make_case_tensors",
    "reconstruct_strided_matrix",
    "run_operator",
]
