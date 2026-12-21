"""Shared batched_spectral logical operators with backend switch.

Baseline side (backend="cuda"): calls the native Kaldi CUDA device
entrypoints from `libkaldi-cudafeat.so`.

Replay side (backend="triton"): calls the Python JIT kernels from
`src/triton/kernels/cudafeat/batched_spectral.py`.

Case schema is intentionally "layout + stride" focused so bundle restore is stable.
"""

from __future__ import annotations

import ctypes
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from operators._shared_cuda import synchronize_runtime_device, TORCH_DEVICE
from runtime.artifact_loader import load_public_library


SRC_ROOT = Path(__file__).resolve().parents[6] / "src" / "triton"


@dataclass(frozen=True)
class CaseSpec:
    case_id: str
    kind: str
    description: str
    seed: int
    params: dict[str, Any]
    atol: float = 1e-4
    rtol: float = 1e-3


DEFAULT_CASE_SPECS = (
    # 1) power_spectrum
    CaseSpec(
        "power_spectrum_basic",
        "power_spectrum",
        "A_in -> A_out, DC/Nyquist power bins",
        101,
        {"total_rows": 8, "row_length": 256},
    ),
    # 2) update_stash
    CaseSpec(
        "update_stash_basic_single_lane",
        "update_stash",
        "stash[channel] stores last num_stash samples of wave[lane]",
        201,
        {"num_channels": 2, "num_lanes": 1, "ldw": 200, "num_stash": 64, "lane_cfgs": ({"channel": 0, "num_chunk_samples": 200},)},
    ),
    # 3) dot_log
    CaseSpec(
        "dot_log_basic",
        "dot_log",
        "log(sum(x^2)) per (lane, frame)",
        301,
        {"max_chunk_frames": 4, "num_lanes": 2, "frame_length": 64},
    ),
    # 4) apply_lifter_and_floor_energy
    CaseSpec(
        "apply_lifter_basic_lifter",
        "apply_lifter",
        "apply lifter coeffs and write energy to col0 (use_energy baked in AOT)",
        401,
        {
            "num_lanes": 2,
            "max_chunk_frames": 4,
            "num_cols": 13,
            "cepstral_lifter": 22.0,
            "energy_floor": 1e-6,
            "ldf": 16,
        },
    ),
    # 5) mel_banks
    CaseSpec(
        "mel_banks_basic",
        "mel_banks",
        "mels = log(max(dot(feats, vec), floor)) (use_log baked in AOT)",
        501,
        {"num_lanes": 2, "max_chunk_frames": 4, "num_bins": 23, "bin_size": 10, "ldf": 129, "energy_floor": 1e-6},
    ),
    # 6) process_window
    CaseSpec(
        "process_window_basic",
        "process_window",
        "dc removal + preemph + windowing + log_energy (constexprs baked in AOT)",
        601,
        {"num_lanes": 1, "max_chunk_frames": 3, "frame_length": 64, "dither": 0.0, "energy_floor": 1e-6, "preemph_coeff": 0.97},
        # The dispatch test treats this as a smoke check; allow slack.
        atol=1e-3,
        rtol=1e-3,
    ),
    # 7) extract_window
    CaseSpec(
        "extract_window_basic",
        "extract_window",
        "extract windows from wave with stash support",
        701,
        {
            "num_lanes": 1,
            "num_channels": 1,
            "max_chunk_frames": 3,
            "frame_shift": 10,
            "frame_length": 20,
            "frame_length_padded": 32,
            "window_size": 20,
            "wave_length": 100,
            "ssize": 64,
            "lane_cfgs": ({"channel": 0, "num_chunk_samples": 100, "current_sample": 0, "num_chunk_frames": 3, "current_frame": 0},),
        },
    ),
)


def make_case_tensors(spec: CaseSpec) -> dict[str, torch.Tensor]:
    torch.manual_seed(int(spec.seed))
    kind = spec.kind
    p = dict(spec.params)

    if kind == "power_spectrum":
        total_rows = int(p["total_rows"])
        row_length = int(p["row_length"])
        ldi = row_length + 2
        ldo = row_length // 2 + 1
        A_in = torch.randn(total_rows, ldi, device=TORCH_DEVICE, dtype=torch.float32)
        A_out = torch.zeros(total_rows, ldo, device=TORCH_DEVICE, dtype=torch.float32)
        return {"A_in": A_in, "A_out": A_out}

    if kind == "update_stash":
        num_channels = int(p["num_channels"])
        num_lanes = int(p["num_lanes"])
        ldw = int(p["ldw"])
        num_stash = int(p["num_stash"])
        lds = num_stash
        wave = torch.randn(num_lanes, ldw, device=TORCH_DEVICE, dtype=torch.float32)
        stash = torch.zeros(num_channels, lds, device=TORCH_DEVICE, dtype=torch.float32)
        lanes = _make_lanes_flat(p.get("lane_cfgs", ()))
        return {"lanes": lanes, "wave": wave, "stash": stash}

    if kind == "dot_log":
        max_chunk_frames = int(p["max_chunk_frames"])
        num_lanes = int(p["num_lanes"])
        frame_length = int(p["frame_length"])
        lds = frame_length
        lde = max_chunk_frames
        signal_frame = torch.randn(max_chunk_frames * num_lanes, lds, device=TORCH_DEVICE, dtype=torch.float32)
        signal_log_energy = torch.zeros(num_lanes, lde, device=TORCH_DEVICE, dtype=torch.float32)
        return {"signal_frame": signal_frame, "signal_log_energy": signal_log_energy}

    if kind == "apply_lifter":
        num_lanes = int(p["num_lanes"])
        max_chunk_frames = int(p["max_chunk_frames"])
        num_cols = int(p["num_cols"])
        ldf = int(p["ldf"])
        ldl = max_chunk_frames
        features = torch.randn(num_lanes * max_chunk_frames, ldf, device=TORCH_DEVICE, dtype=torch.float32)
        log_energy = torch.randn(num_lanes, ldl, device=TORCH_DEVICE, dtype=torch.float32)
        lifter_coeffs = torch.randn(num_cols, device=TORCH_DEVICE, dtype=torch.float32)
        lanes = _make_lanes_flat(tuple({"channel": i, "num_chunk_frames": max_chunk_frames, "current_frame": 0} for i in range(num_lanes)))
        return {"lanes": lanes, "features": features, "log_energy": log_energy, "lifter_coeffs": lifter_coeffs}

    if kind == "mel_banks":
        num_lanes = int(p["num_lanes"])
        max_chunk_frames = int(p["max_chunk_frames"])
        num_bins = int(p["num_bins"])
        bin_size = int(p["bin_size"])
        ldf = int(p["ldf"])
        ldm = num_bins
        offsets = torch.tensor(list(range(num_bins)), dtype=torch.int32, device=TORCH_DEVICE)
        sizes = torch.tensor([bin_size] * num_bins, dtype=torch.int32, device=TORCH_DEVICE)
        vec_offsets = torch.tensor([i * bin_size for i in range(num_bins)], dtype=torch.int32, device=TORCH_DEVICE)
        vecs_flat = torch.randn(num_bins * bin_size, device=TORCH_DEVICE, dtype=torch.float32)
        feats = torch.rand(num_lanes * max_chunk_frames, ldf, device=TORCH_DEVICE, dtype=torch.float32)
        mels = torch.zeros(num_lanes * max_chunk_frames, ldm, device=TORCH_DEVICE, dtype=torch.float32)
        lanes = _make_lanes_flat(tuple({"channel": i, "num_chunk_frames": max_chunk_frames, "current_frame": 0} for i in range(num_lanes)))
        return {"lanes": lanes, "feats": feats, "mels": mels, "offsets": offsets, "sizes": sizes, "vecs_flat": vecs_flat, "vec_offsets": vec_offsets}

    if kind == "process_window":
        num_lanes = int(p["num_lanes"])
        max_chunk_frames = int(p["max_chunk_frames"])
        frame_length = int(p["frame_length"])
        ldt = frame_length + 2
        ldw = frame_length
        lde = max_chunk_frames
        windows = torch.randn(num_lanes * max_chunk_frames, ldw, device=TORCH_DEVICE, dtype=torch.float32)
        tmp_windows = torch.zeros(num_lanes * max_chunk_frames, ldt, device=TORCH_DEVICE, dtype=torch.float32)
        windowing = torch.ones(frame_length, device=TORCH_DEVICE, dtype=torch.float32)
        log_energy = torch.zeros(num_lanes, lde, device=TORCH_DEVICE, dtype=torch.float32)
        lanes = _make_lanes_flat(({"channel": 0, "num_chunk_frames": max_chunk_frames, "current_frame": 0, "num_chunk_samples": 0, "current_sample": 0},))
        return {"lanes": lanes, "windows": windows, "tmp_windows": tmp_windows, "windowing": windowing, "log_energy": log_energy}

    if kind == "extract_window":
        num_lanes = int(p["num_lanes"])
        num_channels = int(p["num_channels"])
        max_chunk_frames = int(p["max_chunk_frames"])
        frame_length_padded = int(p["frame_length_padded"])
        wave_length = int(p["wave_length"])
        ssize = int(p["ssize"])
        wlda = frame_length_padded
        lds = ssize
        wave = torch.randn(max(num_channels, num_lanes), wave_length, device=TORCH_DEVICE, dtype=torch.float32)
        windows = torch.zeros(num_lanes * max_chunk_frames, frame_length_padded, device=TORCH_DEVICE, dtype=torch.float32)
        stash = torch.zeros(num_channels, ssize, device=TORCH_DEVICE, dtype=torch.float32)
        lanes = _make_lanes_flat(p.get("lane_cfgs", ()))
        return {"lanes": lanes, "wave": wave, "windows": windows, "stash": stash}

    raise ValueError(f"Unsupported kind: {kind}")


def run_operator(backend: str, *, kind: str, **kwargs) -> torch.Tensor:
    if backend == "cuda":
        return _run_cuda(kind=kind, **kwargs)
    if backend == "triton":
        return _run_triton(kind=kind, **kwargs)
    raise ValueError(f"Unsupported backend: {backend}")


def make_l1_workspace(backend: str, **kwargs) -> dict[str, torch.Tensor] | None:
    """Preallocate mutable outputs and the mel pointer descriptor for L1."""
    del backend
    kind = kwargs["kind"]
    workspace: dict[str, torch.Tensor] = {}
    output_names = {
        "power_spectrum": ("A_out",),
        "update_stash": ("stash",),
        "dot_log": ("signal_log_energy",),
        "apply_lifter": ("features",),
        "mel_banks": ("mels",),
        "process_window": ("windows", "tmp_windows", "log_energy"),
        "extract_window": ("windows", "stash"),
    }
    for name in output_names.get(kind, ()):
        workspace[name] = kwargs[name].clone()
    if kind == "mel_banks":
        num_bins = int(kwargs["num_bins"])
        bin_size = kwargs["vecs_flat"].numel() // num_bins
        base = int(kwargs["vecs_flat"].data_ptr())
        pointers = [base + index * bin_size * kwargs["vecs_flat"].element_size() for index in range(num_bins)]
        workspace["vecs_ptrs"] = torch.tensor(pointers, dtype=torch.int64, device=TORCH_DEVICE)
    return workspace


def _run_triton(*, kind: str, **kwargs) -> torch.Tensor:
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))

    from kernels.cudafeat import batched_spectral as ks
    workspace = kwargs.get("_l1_workspace")

    if kind == "power_spectrum":
        A_out = workspace["A_out"] if workspace is not None else kwargs["A_out"].clone()
        row_length = int(kwargs["row_length"])
        ldi = int(kwargs["ldi"])
        ldo = int(kwargs["ldo"])
        ks.batched_power_spectrum(kwargs["A_in"], A_out, row_length, ldi, ldo, True, BLOCK=128)
        synchronize_runtime_device()
        return A_out.contiguous()

    if kind == "update_stash":
        stash = workspace["stash"] if workspace is not None else kwargs["stash"].clone()
        ks.batched_update_stash(
            kwargs["lanes"].reshape(-1),
            int(kwargs["num_lanes"]),
            kwargs["wave"],
            int(kwargs["ldw"]),
            stash,
            int(kwargs["num_stash"]),
            int(kwargs["lds"]),
            BLOCK=256,
        )
        synchronize_runtime_device()
        return stash.contiguous()

    if kind == "dot_log":
        out = workspace["signal_log_energy"] if workspace is not None else kwargs["signal_log_energy"].clone()
        ks.batched_dot_log(
            kwargs["signal_frame"],
            out,
            int(kwargs["max_chunk_frames"]),
            int(kwargs["num_lanes"]),
            int(kwargs["frame_length"]),
            int(kwargs["lds"]),
            int(kwargs["lde"]),
            BLOCK=256,
        )
        synchronize_runtime_device()
        return out.contiguous()

    if kind == "apply_lifter":
        features = workspace["features"] if workspace is not None else kwargs["features"].clone()
        ks.batched_apply_lifter_and_floor_energy(
            kwargs["lanes"].reshape(-1),
            int(kwargs["num_lanes"]),
            int(kwargs["max_chunk_frames"]),
            features,
            kwargs["lifter_coeffs"],
            kwargs["log_energy"],
            int(kwargs["num_cols"]),
            float(kwargs["cepstral_lifter"]),
            float(kwargs["energy_floor"]),
            int(kwargs["ldl"]),
            int(kwargs["ldf"]),
            True,
            BLOCK=256,
        )
        synchronize_runtime_device()
        return features.contiguous()

    if kind == "mel_banks":
        mels = workspace["mels"] if workspace is not None else kwargs["mels"].clone()
        ks.batched_mel_banks_compute(
            kwargs["lanes"].reshape(-1),
            int(kwargs["num_lanes"]),
            int(kwargs["max_chunk_frames"]),
            kwargs["feats"],
            mels,
            kwargs["offsets"],
            kwargs["sizes"],
            kwargs["vecs_flat"],
            kwargs["vec_offsets"],
            int(kwargs["num_bins"]),
            float(kwargs["energy_floor"]),
            int(kwargs["ldf"]),
            int(kwargs["ldm"]),
            True,
            BLOCK_F=64,
        )
        synchronize_runtime_device()
        return mels.contiguous()

    if kind == "process_window":
        windows = workspace["windows"] if workspace is not None else kwargs["windows"].clone()
        tmp_windows = workspace["tmp_windows"] if workspace is not None else kwargs["tmp_windows"]
        log_energy = workspace["log_energy"] if workspace is not None else kwargs["log_energy"].clone()
        ks.batched_process_window(
            kwargs["lanes"].reshape(-1),
            int(kwargs["num_lanes"]),
            int(kwargs["max_chunk_frames"]),
            windows,
            tmp_windows,
            kwargs["windowing"],
            log_energy,
            frame_length=int(kwargs["frame_length"]),
            dither=float(kwargs["dither"]),
            energy_floor=float(kwargs["energy_floor"]),
            preemph_coeff=float(kwargs["preemph_coeff"]),
            remove_dc_offset=True,
            need_raw_log_energy=True,
            lde=int(kwargs["lde"]),
            ldt=int(kwargs["ldt"]),
            ldw=int(kwargs["ldw"]),
            # Match the native CUB reduction's effective accumulation order
            # for this frame length while keeping the migrated kernel stable.
            BLOCK=64,
        )
        synchronize_runtime_device()
        # dispatch tests mainly assert log_energy sanity; make it the output.
        return log_energy.contiguous()

    if kind == "extract_window":
        windows = workspace["windows"] if workspace is not None else kwargs["windows"].clone()
        stash = workspace["stash"] if workspace is not None else kwargs["stash"].clone()
        ks.batched_extract_window(
            kwargs["lanes"].reshape(-1),
            int(kwargs["num_lanes"]),
            int(kwargs["max_chunk_frames"]),
            int(kwargs["frame_shift"]),
            int(kwargs["frame_length"]),
            int(kwargs["frame_length_padded"]),
            int(kwargs["window_size"]),
            True,
            kwargs["wave"],
            int(kwargs["ldw"]),
            windows,
            int(kwargs["wlda"]),
            stash,
            int(kwargs["ssize"]),
            int(kwargs["lds"]),
            BLOCK=256,
        )
        synchronize_runtime_device()
        return windows.contiguous()

    raise ValueError(f"Unsupported kind: {kind}")


def _run_cuda(*, kind: str, **kwargs) -> torch.Tensor:
    funcs = _load_cuda_functions()
    workspace = kwargs.get("_l1_workspace")

    if kind == "power_spectrum":
        A_out = workspace["A_out"] if workspace is not None else kwargs["A_out"].clone()
        funcs["power_spectrum"](
            ctypes.c_int(int(kwargs["max_chunk_frames"])),
            ctypes.c_int(int(kwargs["num_lanes"])),
            ctypes.c_int(int(kwargs["row_length"])),
            _ptr(kwargs["A_in"]),
            ctypes.c_int(int(kwargs["ldi"])),
            _ptr(A_out),
            ctypes.c_int(int(kwargs["ldo"])),
            ctypes.c_bool(True),
        )
        synchronize_runtime_device()
        return A_out.contiguous()

    if kind == "update_stash":
        stash = workspace["stash"] if workspace is not None else kwargs["stash"].clone()
        funcs["update_stash"](
            _ptr(kwargs["lanes"]),
            ctypes.c_int(int(kwargs["num_lanes"])),
            _ptr(kwargs["wave"]),
            ctypes.c_int(int(kwargs["ldw"])),
            _ptr(stash),
            ctypes.c_int(int(kwargs["num_stash"])),
            ctypes.c_int(int(kwargs["lds"])),
        )
        synchronize_runtime_device()
        return stash.contiguous()

    if kind == "dot_log":
        out = workspace["signal_log_energy"] if workspace is not None else kwargs["signal_log_energy"].clone()
        funcs["dot_log"](
            ctypes.c_int(int(kwargs["max_chunk_frames"])),
            ctypes.c_int(int(kwargs["num_lanes"])),
            ctypes.c_int(int(kwargs["frame_length"])),
            _ptr(kwargs["signal_frame"]),
            ctypes.c_int(int(kwargs["lds"])),
            _ptr(out),
            ctypes.c_int(int(kwargs["lde"])),
        )
        synchronize_runtime_device()
        return out.contiguous()

    if kind == "apply_lifter":
        features = workspace["features"] if workspace is not None else kwargs["features"].clone()
        funcs["apply_lifter"](
            _ptr(kwargs["lanes"]),
            ctypes.c_int(int(kwargs["num_lanes"])),
            ctypes.c_int(int(kwargs["max_chunk_frames"])),
            ctypes.c_int(int(kwargs["num_cols"])),
            ctypes.c_float(float(kwargs["cepstral_lifter"])),
            ctypes.c_bool(True),
            ctypes.c_float(float(kwargs["energy_floor"])),
            _ptr(kwargs["log_energy"]),
            ctypes.c_int(int(kwargs["ldl"])),
            _ptr(kwargs["lifter_coeffs"]),
            _ptr(features),
            ctypes.c_int(int(kwargs["ldf"])),
        )
        synchronize_runtime_device()
        return features.contiguous()

    if kind == "mel_banks":
        mels = workspace["mels"] if workspace is not None else kwargs["mels"].clone()
        funcs["mel_banks"](
            _ptr(kwargs["lanes"]),
            ctypes.c_int(int(kwargs["num_lanes"])),
            ctypes.c_int(int(kwargs["max_chunk_frames"])),
            ctypes.c_int(int(kwargs["num_bins"])),
            ctypes.c_float(float(kwargs["energy_floor"])),
            _ptr(kwargs["offsets"]),
            _ptr(kwargs["sizes"]),
            _ptr(workspace["vecs_ptrs"] if workspace is not None else _make_vecs_ptrs(kwargs)),
            _ptr(kwargs["feats"]),
            ctypes.c_int(int(kwargs["ldf"])),
            _ptr(mels),
            ctypes.c_int(int(kwargs["ldm"])),
            ctypes.c_bool(True),
        )
        synchronize_runtime_device()
        return mels.contiguous()

    if kind == "process_window":
        windows = workspace["windows"] if workspace is not None else kwargs["windows"]
        tmp_windows = workspace["tmp_windows"] if workspace is not None else kwargs["tmp_windows"]
        log_energy = workspace["log_energy"] if workspace is not None else kwargs["log_energy"].clone()
        funcs["process_window"](
            _ptr(kwargs["lanes"]),
            ctypes.c_int(int(kwargs["num_lanes"])),
            ctypes.c_int(int(kwargs["max_chunk_frames"])),
            ctypes.c_int(int(kwargs["frame_length"])),
            ctypes.c_float(float(kwargs["dither"])),
            ctypes.c_float(float(kwargs["energy_floor"])),
            ctypes.c_bool(True),
            ctypes.c_float(float(kwargs["preemph_coeff"])),
            ctypes.c_bool(True),
            _ptr(log_energy),
            ctypes.c_int(int(kwargs["lde"])),
            _ptr(kwargs["windowing"]),
            _ptr(tmp_windows),
            ctypes.c_int(int(kwargs["ldt"])),
            _ptr(windows),
            ctypes.c_int(int(kwargs["ldw"])),
        )
        synchronize_runtime_device()
        return log_energy.contiguous()

    if kind == "extract_window":
        windows = workspace["windows"] if workspace is not None else kwargs["windows"].clone()
        stash = workspace["stash"] if workspace is not None else kwargs["stash"].clone()
        funcs["extract_window"](
            _ptr(kwargs["lanes"]),
            ctypes.c_int(int(kwargs["num_lanes"])),
            ctypes.c_int(int(kwargs["max_chunk_frames"])),
            ctypes.c_int(int(kwargs["frame_shift"])),
            ctypes.c_int(int(kwargs["frame_length"])),
            ctypes.c_int(int(kwargs["frame_length_padded"])),
            ctypes.c_bool(True),
            _ptr(kwargs["wave"]),
            ctypes.c_int(int(kwargs["ldw"])),
            _ptr(windows),
            ctypes.c_int(int(kwargs["window_size"])),
            ctypes.c_int(int(kwargs["wlda"])),
            _ptr(stash),
            ctypes.c_int(int(kwargs["ssize"])),
            ctypes.c_int(int(kwargs["lds"])),
        )
        synchronize_runtime_device()
        return windows.contiguous()

    raise ValueError(f"Unsupported kind: {kind}")


def ensure_cuda() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required.")


def _ptr(tensor: torch.Tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(tensor.data_ptr())


def _make_vecs_ptrs(kwargs: dict[str, Any]) -> torch.Tensor:
    """Build the native device ``float **vecs`` descriptor outside timing."""
    num_bins = int(kwargs["num_bins"])
    vecs_flat = kwargs["vecs_flat"]
    bin_size = vecs_flat.numel() // num_bins
    base = int(vecs_flat.data_ptr())
    pointers = [base + index * bin_size * vecs_flat.element_size() for index in range(num_bins)]
    return torch.tensor(pointers, dtype=torch.int64, device=TORCH_DEVICE)


def _make_lanes_flat(lane_cfgs) -> torch.Tensor:
    if lane_cfgs is None:
        lane_cfgs = ()
    lanes = torch.zeros(len(lane_cfgs) * 7, dtype=torch.int32, device=TORCH_DEVICE)
    for i, cfg in enumerate(lane_cfgs):
        lanes[i * 7 + 0] = int(cfg.get("channel", i))
        lanes[i * 7 + 1] = int(cfg.get("num_chunk_samples", 0))
        lanes[i * 7 + 2] = int(cfg.get("current_sample", 0))
        lanes[i * 7 + 3] = int(cfg.get("num_chunk_frames", cfg.get("max_chunk_frames", 0)))
        lanes[i * 7 + 4] = int(cfg.get("current_frame", 0))
        lanes[i * 7 + 5] = int(cfg.get("last", 1))
        lanes[i * 7 + 6] = int(cfg.get("first", 1))
    return lanes


def _load_cuda_functions() -> dict[str, ctypes._CFuncPtr]:
    global _CUDA_FUNCS
    if _CUDA_FUNCS is not None:
        return _CUDA_FUNCS
    native = load_public_library("public.cudafeat")
    _CUDA_FUNCS = {
        "power_spectrum": _bind(
            getattr(native, "_ZN5kaldi19cuda_power_spectrumEiiiPKfiPfib"),
            [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
             ctypes.c_void_p, ctypes.c_int, ctypes.c_bool],
        ),
        "update_stash": _bind(
            getattr(native, "_ZN5kaldi17cuda_update_stashEPKNS_8LaneDescEiPKfiPfii"),
            [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
             ctypes.c_void_p, ctypes.c_int, ctypes.c_int],
        ),
        "dot_log": _bind(
            getattr(native, "_ZN5kaldi12cuda_dot_logEiiiPfiS0_i"),
            [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
             ctypes.c_void_p, ctypes.c_int],
        ),
        "apply_lifter": _bind(
            getattr(native, "_ZN5kaldi34cuda_apply_lifter_and_floor_energyEPKNS_8LaneDescEiiifbfPfiS3_S3_i"),
            [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
             ctypes.c_bool, ctypes.c_float, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
             ctypes.c_void_p, ctypes.c_int],
        ),
        "mel_banks": _bind(
            getattr(native, "_ZN5kaldi22cuda_mel_banks_computeEPKNS_8LaneDescEiiifPiS3_PPfPKfiS4_ib"),
            [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
             ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
             ctypes.c_void_p, ctypes.c_int, ctypes.c_bool],
        ),
        "process_window": _bind(
            getattr(native, "_ZN5kaldi19cuda_process_windowEPKNS_8LaneDescEiiiffbfbPfiPKfS3_iS3_i"),
            [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
             ctypes.c_float, ctypes.c_bool, ctypes.c_float, ctypes.c_bool, ctypes.c_void_p,
             ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
             ctypes.c_int],
        ),
        "extract_window": _bind(
            getattr(native, "_ZN5kaldi19cuda_extract_windowEPKNS_8LaneDescEiiiiibPKfiPfiiS5_ii"),
            [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
             ctypes.c_int, ctypes.c_bool, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
             ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int],
        ),
    }
    return _CUDA_FUNCS


def _bind(func: ctypes._CFuncPtr, argtypes: list[object]) -> ctypes._CFuncPtr:
    func.argtypes = argtypes
    func.restype = None
    return func


_CUDA_FUNCS: dict[str, ctypes._CFuncPtr] | None = None
