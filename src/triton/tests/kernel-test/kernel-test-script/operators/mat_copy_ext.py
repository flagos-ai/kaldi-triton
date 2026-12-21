"""Shared mat_copy_ext logical operators with backend switch."""

from __future__ import annotations

import ctypes
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from operators._shared_cuda import MatrixDim, dim3, ensure_cuda, synchronize_runtime_device, TORCH_DEVICE
from runtime.artifact_loader import load_public_library


SRC_ROOT = Path(__file__).resolve().parents[6] / "src" / "triton"


class CuBlockMatrixData(ctypes.Structure):
    """Binary ABI of ``kaldi::CuBlockMatrixData`` for a single device block."""

    _fields_ = [
        ("row_offset", ctypes.c_int32),
        ("col_offset", ctypes.c_int32),
        ("matrix_dim", MatrixDim),
        ("matrix_data", ctypes.c_void_p),
    ]


def _single_block_descriptor(matrix: torch.Tensor, rows: int, cols: int, stride: int) -> torch.Tensor:
    descriptor = CuBlockMatrixData(0, 0, MatrixDim(rows, cols, stride), ctypes.c_void_p(matrix.data_ptr()))
    raw = ctypes.string_at(ctypes.byref(descriptor), ctypes.sizeof(descriptor))
    return torch.tensor(list(raw), device=TORCH_DEVICE, dtype=torch.uint8)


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
        "copy_from_mat_padded",
        "copy_from_mat",
        "copy between differently-strided matrices",
        {"rows": 17, "cols": 23, "dst_stride": 32, "src_stride": 28},
    ),
    CaseSpec(
        "copy_from_mat_transposed",
        "copy_from_mat_trans",
        "transpose copy with padded strides",
        {"src_rows": 13, "src_cols": 19, "dst_stride": 24, "src_stride": 21},
    ),
    CaseSpec(
        "add_mat_trans",
        "add_mat_trans",
        "add transposed matrix with alpha",
        {"rows": 15, "cols": 11, "dst_stride": 20, "src_stride": 18, "alpha": 0.75},
    ),
    CaseSpec(
        "add_mat_blocks_2x2_8x8",
        "add_mat_blocks",
        "add blocks 2x2 on 8x8 dst",
        {"rows": 8, "cols": 8, "dst_stride": 8, "src_stride": 16, "num_row_blocks": 2, "num_col_blocks": 2, "alpha": 1.0},
    ),
    CaseSpec(
        "add_mat_blocks_3x2_4x6",
        "add_mat_blocks",
        "add blocks 3x2 on 4x6 dst",
        {"rows": 4, "cols": 6, "dst_stride": 6, "src_stride": 12, "num_row_blocks": 3, "num_col_blocks": 2, "alpha": 0.5},
    ),
    CaseSpec(
        "add_mat_blocks_1x1_16x16",
        "add_mat_blocks",
        "add blocks 1x1 identity",
        {"rows": 16, "cols": 16, "dst_stride": 16, "src_stride": 16, "num_row_blocks": 1, "num_col_blocks": 1, "alpha": 2.0},
    ),
    CaseSpec(
        "add_mat_blocks_2x3_8x8",
        "add_mat_blocks",
        "add blocks 2x3 negative alpha",
        {"rows": 8, "cols": 8, "dst_stride": 8, "src_stride": 24, "num_row_blocks": 2, "num_col_blocks": 3, "alpha": -1.0},
    ),
    CaseSpec(
        "add_mat_blocks_2x2_7x11",
        "add_mat_blocks",
        "add blocks 2x2 non power-of-2",
        {"rows": 7, "cols": 11, "dst_stride": 11, "src_stride": 22, "num_row_blocks": 2, "num_col_blocks": 2, "alpha": 1.0},
    ),
    CaseSpec(
        "add_mat_blocks_trans_2x2_4x4",
        "add_mat_blocks_trans",
        "add blocks transposed 2x2 on 4x4 dst",
        {"rows": 4, "cols": 4, "dst_stride": 4, "src_stride": 8, "num_row_blocks": 2, "num_col_blocks": 2, "alpha": 1.0},
    ),
    CaseSpec(
        "add_mat_blocks_trans_1x1_8x8",
        "add_mat_blocks_trans",
        "add blocks transposed 1x1 on 8x8 dst",
        {"rows": 8, "cols": 8, "dst_stride": 8, "src_stride": 8, "num_row_blocks": 1, "num_col_blocks": 1, "alpha": 1.0},
    ),
    CaseSpec(
        "add_mat_blocks_trans_2x1_4x6",
        "add_mat_blocks_trans",
        "add blocks transposed 2x1 alpha=2",
        {"rows": 4, "cols": 6, "dst_stride": 6, "src_stride": 12, "num_row_blocks": 2, "num_col_blocks": 1, "alpha": 2.0},
    ),
    CaseSpec(
        "add_mat_blocks_trans_1x2_6x4",
        "add_mat_blocks_trans",
        "add blocks transposed 1x2 negative alpha",
        {"rows": 6, "cols": 4, "dst_stride": 4, "src_stride": 4, "num_row_blocks": 1, "num_col_blocks": 2, "alpha": -0.5},
    ),
    CaseSpec(
        "add_mat_blocks_trans_1x1_5x7",
        "add_mat_blocks_trans",
        "add blocks transposed 1x1 non power-of-2",
        {"rows": 5, "cols": 7, "dst_stride": 7, "src_stride": 7, "num_row_blocks": 1, "num_col_blocks": 1, "alpha": 1.0},
    ),
    CaseSpec(
        "add_mat_repeated",
        "add_mat_repeated",
        "add repeated source tiles",
        {
            "dst_rows": 18,
            "dst_cols": 14,
            "dst_stride": 20,
            "src_rows": 5,
            "src_cols": 4,
            "src_stride": 6,
            "alpha": 1.25,
        },
    ),
    CaseSpec(
        "mat_copy_range_clamped",
        "mat_copy_range_clamped",
        "clamped row-range copy",
        {
            "row_start": -2,
            "row_end": 7,
            "num_cols": 10,
            "dst_stride": 12,
            "src_stride": 13,
            "clamp_low": 0,
            "clamp_high": 6,
        },
    ),
    # ``tl.dot`` may use TF32 tensor cores on NVIDIA while the native CUDA
    # kernels accumulate float32.  This is a reduction-order/precision gate,
    # not a host/reference comparison.
    CaseSpec("add_mat_blockmat_direct", "add_mat_blockmat", "native block-matrix multiply-add", {"rows": 8, "inner": 16, "cols": 16, "stride": 16, "alpha": 0.75, "beta": 0.25}, atol=1e-2, rtol=2e-3),
    CaseSpec("add_mat_blockmat_trans_direct", "add_mat_blockmat_trans", "native transposed block-matrix multiply-add", {"rows": 8, "inner": 16, "cols": 8, "stride": 8, "alpha": 0.75, "beta": 0.25}, atol=1e-2, rtol=2e-3),
    CaseSpec("block_add_mat_mat_direct", "block_add_mat_mat", "native block output matrix multiply-add", {"rows": 16, "inner": 16, "cols": 16, "stride": 16, "alpha": 0.75, "beta": 0.25}, atol=1e-2, rtol=2e-3),
    CaseSpec("batch_copy_mats_direct", "batch_copy_mats", "native heterogeneous batched matrix copy", {"batch_count": 2}),
)


def make_case_tensors(spec: CaseSpec) -> dict[str, torch.Tensor]:
    p = spec.params
    op = spec.op
    if op == "copy_from_mat":
        return {
            "dst": _make_matrix(int(p["rows"]), int(p["cols"]), int(p["dst_stride"]), fill_zero=True),
            "src": _make_matrix(int(p["rows"]), int(p["cols"]), int(p["src_stride"])),
        }
    if op == "copy_from_mat_trans":
        return {
            "dst": _make_matrix(int(p["src_cols"]), int(p["src_rows"]), int(p["dst_stride"]), fill_zero=True),
            "src": _make_matrix(int(p["src_rows"]), int(p["src_cols"]), int(p["src_stride"])),
        }
    if op == "add_mat_trans":
        return {
            "dst": _make_matrix(int(p["rows"]), int(p["cols"]), int(p["dst_stride"])),
            "src": _make_matrix(int(p["cols"]), int(p["rows"]), int(p["src_stride"])),
        }
    if op == "add_mat_blocks":
        return {
            "dst": _make_matrix(int(p["rows"]), int(p["cols"]), int(p["dst_stride"])),
            "src": _make_matrix(
                int(p["rows"]) * int(p["num_row_blocks"]),
                int(p["cols"]) * int(p["num_col_blocks"]),
                int(p["src_stride"]),
            ),
        }
    if op == "add_mat_blocks_trans":
        rows = int(p["rows"])
        cols = int(p["cols"])
        src_stride = int(p["src_stride"])
        num_row_blocks = int(p["num_row_blocks"])
        num_col_blocks = int(p["num_col_blocks"])
        src_size = (
            rows
            + (cols - 1) * src_stride
            + (num_row_blocks - 1) * src_stride * cols
            + (num_col_blocks - 1) * rows
        )
        return {
            "dst": _make_matrix(rows, cols, int(p["dst_stride"])),
            "src": _make_flat_buffer(src_size),
        }
    if op == "add_mat_repeated":
        return {
            "dst": _make_matrix(int(p["dst_rows"]), int(p["dst_cols"]), int(p["dst_stride"])),
            "src": _make_matrix(int(p["src_rows"]), int(p["src_cols"]), int(p["src_stride"])),
        }
    if op == "mat_copy_range_clamped":
        rows = int(p["clamp_high"]) + 1
        return {
            "dst": _make_matrix(int(p["row_end"] - p["row_start"]), int(p["num_cols"]), int(p["dst_stride"]), fill_zero=True),
            "src": _make_matrix(rows, int(p["num_cols"]), int(p["src_stride"])),
        }
    if op == "add_mat_blockmat":
        return {"data": _make_matrix(int(p["rows"]), int(p["cols"]), int(p["stride"])), "A": _make_matrix(int(p["rows"]), int(p["inner"]), int(p["inner"])), "B": _make_matrix(int(p["inner"]), int(p["cols"]), int(p["stride"]))}
    if op == "add_mat_blockmat_trans":
        return {"data": _make_matrix(int(p["rows"]), int(p["cols"]), int(p["stride"])), "A": _make_matrix(int(p["rows"]), int(p["inner"]), int(p["inner"])), "B": _make_matrix(int(p["cols"]), int(p["inner"]), int(p["inner"]))}
    if op == "block_add_mat_mat":
        return {"B": _make_matrix(int(p["rows"]), int(p["cols"]), int(p["stride"])), "C": _make_matrix(int(p["rows"]), int(p["inner"]), int(p["inner"])), "D": _make_matrix(int(p["inner"]), int(p["cols"]), int(p["cols"]))}
    if op == "batch_copy_mats":
        return {"src0": _make_matrix(4, 5, 5), "src1": _make_matrix(3, 7, 7), "dst0": _make_matrix(4, 5, 5, fill_zero=True), "dst1": _make_matrix(3, 7, 7, fill_zero=True)}
    raise ValueError(f"Unsupported op: {op}")


def run_operator(backend: str, **kwargs) -> torch.Tensor:
    if backend == "cuda":
        return _run_cuda(**kwargs)
    if backend == "triton":
        return _run_triton(**kwargs)
    raise ValueError(f"Unsupported backend: {backend}")


def make_l1_workspace(backend: str, **kwargs) -> dict[str, torch.Tensor] | None:
    """Keep batch-copy destinations out of the direct CUDA-event interval."""
    del backend
    if kwargs["op"] != "batch_copy_mats":
        return None
    return {"dst0": kwargs["dst0"].clone(), "dst1": kwargs["dst1"].clone()}


def _run_triton(**kwargs) -> torch.Tensor:
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))

    from kernels.cudamatrix.mat_copy_ext import (
        add_mat_blockmat_kernel_f32,
        add_mat_blockmat_trans_kernel_f32,
        add_mat_blocks_triton,
        add_mat_blocks_trans_triton,
        add_mat_repeated_triton,
        add_mat_trans_triton,
        copy_from_mat_trans_triton,
        copy_from_mat_triton,
        mat_copy_range_clamped_triton,
        block_add_mat_mat_kernel_f32,
        copy_from_mat_kernel_f32,
        batch_copy_two_mats_triton,
    )

    op = kwargs["op"]
    workspace = kwargs.get("_l1_workspace")
    if op == "copy_from_mat":
        out = kwargs["dst"].clone()
        copy_from_mat_triton(out, kwargs["src"], int(kwargs["rows"]), int(kwargs["cols"]), int(kwargs["dst_stride"]), int(kwargs["src_stride"]))
        synchronize_runtime_device()
        return out.contiguous()
    if op == "copy_from_mat_trans":
        out = kwargs["dst"].clone()
        copy_from_mat_trans_triton(out, kwargs["src"], int(kwargs["src_rows"]), int(kwargs["src_cols"]), int(kwargs["dst_stride"]), int(kwargs["src_stride"]))
        synchronize_runtime_device()
        return out.contiguous()
    if op == "add_mat_trans":
        out = kwargs["dst"].clone()
        add_mat_trans_triton(out, kwargs["src"], int(kwargs["rows"]), int(kwargs["cols"]), int(kwargs["dst_stride"]), int(kwargs["src_stride"]), float(kwargs["alpha"]))
        synchronize_runtime_device()
        return out.contiguous()
    if op == "add_mat_blocks":
        out = kwargs["dst"].clone()
        add_mat_blocks_triton(
            out,
            kwargs["src"],
            int(kwargs["rows"]),
            int(kwargs["cols"]),
            int(kwargs["dst_stride"]),
            int(kwargs["src_stride"]),
            int(kwargs["num_row_blocks"]),
            int(kwargs["num_col_blocks"]),
            float(kwargs["alpha"]),
        )
        synchronize_runtime_device()
        return out.contiguous()
    if op == "add_mat_blocks_trans":
        out = kwargs["dst"].clone()
        add_mat_blocks_trans_triton(
            out,
            kwargs["src"],
            int(kwargs["rows"]),
            int(kwargs["cols"]),
            int(kwargs["dst_stride"]),
            int(kwargs["src_stride"]),
            int(kwargs["num_row_blocks"]),
            int(kwargs["num_col_blocks"]),
            float(kwargs["alpha"]),
        )
        synchronize_runtime_device()
        return out.contiguous()
    if op == "add_mat_repeated":
        out = kwargs["dst"].clone()
        add_mat_repeated_triton(
            out,
            kwargs["src"],
            int(kwargs["dst_rows"]),
            int(kwargs["dst_cols"]),
            int(kwargs["dst_stride"]),
            int(kwargs["src_rows"]),
            int(kwargs["src_cols"]),
            int(kwargs["src_stride"]),
            float(kwargs["alpha"]),
        )
        synchronize_runtime_device()
        return out.contiguous()
    if op == "mat_copy_range_clamped":
        out = kwargs["dst"].clone()
        mat_copy_range_clamped_triton(
            out,
            kwargs["src"],
            int(kwargs["row_start"]),
            int(kwargs["row_end"]),
            int(kwargs["num_cols"]),
            int(kwargs["dst_stride"]),
            int(kwargs["src_stride"]),
            int(kwargs["clamp_low"]),
            int(kwargs["clamp_high"]),
        )
        synchronize_runtime_device()
        return out.contiguous()
    if op == "add_mat_blockmat":
        out = kwargs["data"].clone()
        add_mat_blockmat_kernel_f32[(1, 1)](out, kwargs["A"], kwargs["B"], int(kwargs["rows"]), int(kwargs["cols"]), int(kwargs["stride"]), int(kwargs["inner"]), 1, int(kwargs["inner"]), int(kwargs["cols"]), int(kwargs["stride"]), float(kwargs["alpha"]), float(kwargs["beta"]), BLOCK_M=16, BLOCK_K=16, BLOCK_N=16)
        synchronize_runtime_device(); return out.contiguous()
    if op == "add_mat_blockmat_trans":
        out = kwargs["data"].clone()
        add_mat_blockmat_trans_kernel_f32[(1, 1)](out, kwargs["A"], kwargs["B"], int(kwargs["rows"]), int(kwargs["cols"]), int(kwargs["stride"]), int(kwargs["inner"]), 1, int(kwargs["cols"]), int(kwargs["inner"]), int(kwargs["inner"]), float(kwargs["alpha"]), float(kwargs["beta"]), BLOCK_M=16, BLOCK_K=16, BLOCK_N=16)
        synchronize_runtime_device(); return out.contiguous()
    if op == "block_add_mat_mat":
        out = kwargs["B"].clone()
        block_add_mat_mat_kernel_f32[(1, 1)](out, kwargs["C"], kwargs["D"], int(kwargs["rows"]), int(kwargs["cols"]), int(kwargs["stride"]), int(kwargs["inner"]), 1, int(kwargs["cols"]), 1, int(kwargs["inner"]), float(kwargs["alpha"]), float(kwargs["beta"]), BLOCK_M=16, BLOCK_K=16, BLOCK_N=16)
        synchronize_runtime_device(); return out.contiguous()
    if op == "batch_copy_mats":
        out0 = workspace["dst0"] if workspace is not None else kwargs["dst0"].clone()
        out1 = workspace["dst1"] if workspace is not None else kwargs["dst1"].clone()
        batch_copy_two_mats_triton(out0, kwargs["src0"], out1, kwargs["src1"])
        synchronize_runtime_device(); return torch.cat([out0.flatten(), out1.flatten()])
    raise ValueError(f"Unsupported Triton op: {op}")


def _run_cuda(**kwargs) -> torch.Tensor:
    funcs = _load_cuda_functions()
    op = kwargs["op"]
    workspace = kwargs.get("_l1_workspace")
    stream = ctypes.c_void_p(0)
    if op == "copy_from_mat":
        out = kwargs["dst"].clone()
        funcs["copy_from_mat"](
            dim3((int(kwargs["cols"]) + 31) // 32, (int(kwargs["rows"]) + 31) // 32, 1), dim3(32, 32, 1),
            _ptr(out), _ptr(kwargs["src"]), MatrixDim(int(kwargs["rows"]), int(kwargs["cols"]), int(kwargs["dst_stride"])),
            MatrixDim(int(kwargs["rows"]), int(kwargs["cols"]), int(kwargs["src_stride"])),
        )
        synchronize_runtime_device()
        return out.contiguous()
    if op == "copy_from_mat_trans":
        out = kwargs["dst"].clone()
        funcs["copy_from_mat_trans"](
            dim3((int(kwargs["src_rows"]) + 31) // 32, (int(kwargs["src_cols"]) + 31) // 32, 1), dim3(32, 32, 1),
            _ptr(out), _ptr(kwargs["src"]), MatrixDim(int(kwargs["src_cols"]), int(kwargs["src_rows"]), int(kwargs["dst_stride"])),
            MatrixDim(int(kwargs["src_rows"]), int(kwargs["src_cols"]), int(kwargs["src_stride"])),
        )
        synchronize_runtime_device()
        return out.contiguous()
    if op == "add_mat_trans":
        out = kwargs["dst"].clone()
        funcs["add_mat_trans"](
            dim3((int(kwargs["cols"]) + 31) // 32, (int(kwargs["rows"]) + 31) // 32, 1), dim3(32, 32, 1),
            float(kwargs["alpha"]), _ptr(kwargs["src"]), _ptr(out),
            MatrixDim(int(kwargs["rows"]), int(kwargs["cols"]), int(kwargs["dst_stride"])), int(kwargs["src_stride"]), 1,
        )
        synchronize_runtime_device()
        return out.contiguous()
    if op == "add_mat_blocks":
        out = kwargs["dst"].clone()
        funcs["add_mat_blocks"](
            dim3((int(kwargs["cols"]) + 31) // 32, (int(kwargs["rows"]) + 31) // 32, 1), dim3(32, 32, 1),
            float(kwargs["alpha"]), _ptr(kwargs["src"]), int(kwargs["num_row_blocks"]), int(kwargs["num_col_blocks"]),
            _ptr(out), MatrixDim(int(kwargs["rows"]), int(kwargs["cols"]), int(kwargs["dst_stride"])), int(kwargs["src_stride"]), 0,
        )
        synchronize_runtime_device()
        return out.contiguous()
    if op == "add_mat_blocks_trans":
        out = kwargs["dst"].clone()
        funcs["add_mat_blocks_trans"](
            dim3((int(kwargs["cols"]) + 31) // 32, (int(kwargs["rows"]) + 31) // 32, 1), dim3(32, 32, 1),
            float(kwargs["alpha"]), _ptr(kwargs["src"]), int(kwargs["num_row_blocks"]), int(kwargs["num_col_blocks"]),
            _ptr(out), MatrixDim(int(kwargs["rows"]), int(kwargs["cols"]), int(kwargs["dst_stride"])), int(kwargs["src_stride"]), 1,
        )
        synchronize_runtime_device()
        return out.contiguous()
    if op == "add_mat_repeated":
        out = kwargs["dst"].clone()
        funcs["add_mat_repeated"](
            dim3((int(kwargs["dst_cols"]) + 31) // 32, (int(kwargs["dst_rows"]) + 31) // 32, 1), dim3(32, 32, 1),
            float(kwargs["alpha"]), _ptr(kwargs["src"]), MatrixDim(int(kwargs["src_rows"]), int(kwargs["src_cols"]), int(kwargs["src_stride"])),
            _ptr(out), MatrixDim(int(kwargs["dst_rows"]), int(kwargs["dst_cols"]), int(kwargs["dst_stride"])),
        )
        synchronize_runtime_device()
        return out.contiguous()
    if op == "mat_copy_range_clamped":
        out = kwargs["dst"].clone()
        funcs["mat_copy_range_clamped"](
            int(kwargs["row_start"]),
            int(kwargs["row_end"]),
            int(kwargs["num_cols"]),
            _ptr(kwargs["src"]),
            int(kwargs["src_stride"]),
            int(kwargs["clamp_low"]),
            int(kwargs["clamp_high"]),
            _ptr(out),
            int(kwargs["dst_stride"]),
        )
        synchronize_runtime_device()
        return out.contiguous()
    if op in {"add_mat_blockmat", "add_mat_blockmat_trans"}:
        out = kwargs["data"].clone()
        b_rows, b_cols, b_stride = (
            (int(kwargs["inner"]), int(kwargs["cols"]), int(kwargs["stride"]))
            if op == "add_mat_blockmat"
            else (int(kwargs["cols"]), int(kwargs["inner"]), int(kwargs["inner"]))
        )
        desc = _single_block_descriptor(kwargs["B"], b_rows, b_cols, b_stride)
        funcs["add_mat_blockmat"](
            dim3((int(kwargs["rows"]) + 15) // 16, 1, 1), dim3(16, 1, 1),
            _ptr(out), MatrixDim(int(kwargs["rows"]), int(kwargs["cols"]), int(kwargs["stride"])),
            _ptr(kwargs["A"]), ctypes.c_int(int(kwargs["rows"])), ctypes.c_int(int(kwargs["inner"])),
            ctypes.c_int(int(kwargs["inner"])), ctypes.c_int(1), _ptr(desc), ctypes.c_int(1),
            ctypes.c_float(float(kwargs["alpha"])), ctypes.c_float(float(kwargs["beta"])),
            ctypes.c_int(op == "add_mat_blockmat_trans"),
        )
        synchronize_runtime_device()
        return out.contiguous()
    if op == "block_add_mat_mat":
        out = kwargs["B"].clone()
        # The descriptor must point at this clone, because the kernel writes B in-place.
        desc = _single_block_descriptor(out, int(kwargs["rows"]), int(kwargs["cols"]), int(kwargs["stride"]))
        funcs["block_add_mat_mat"](
            dim3(1, 1, 1), dim3(1, 16, 16), _ptr(desc), ctypes.c_int(1),
            _ptr(kwargs["C"]), ctypes.c_int(int(kwargs["inner"])), ctypes.c_int(int(kwargs["inner"])), ctypes.c_int(1),
            _ptr(kwargs["D"]), ctypes.c_int(int(kwargs["cols"])), ctypes.c_int(1),
            ctypes.c_float(float(kwargs["alpha"])), ctypes.c_float(float(kwargs["beta"])),
        )
        synchronize_runtime_device()
        return out.contiguous()
    if op == "batch_copy_mats":
        out0 = workspace["dst0"] if workspace is not None else kwargs["dst0"].clone()
        out1 = workspace["dst1"] if workspace is not None else kwargs["dst1"].clone()
        rows = (ctypes.c_int32 * 2)(4, 3)
        cols = (ctypes.c_int32 * 2)(5, 7)
        ldi = (ctypes.c_int32 * 2)(5, 7)
        ldo = (ctypes.c_int32 * 2)(5, 7)
        inputs = (ctypes.c_void_p * 2)(kwargs["src0"].data_ptr(), kwargs["src1"].data_ptr())
        outputs = (ctypes.c_void_p * 2)(out0.data_ptr(), out1.data_ptr())
        funcs["batch_copy_mats"](ctypes.c_int32(2), rows, cols, inputs, ldi, outputs, ldo)
        synchronize_runtime_device()
        return torch.cat([out0.flatten(), out1.flatten()])
    raise ValueError(f"Unsupported CUDA op: {op}")


def _make_matrix(rows: int, cols: int, stride: int, *, fill_zero: bool = False) -> torch.Tensor:
    if stride < cols:
        raise ValueError(f"stride ({stride}) must be >= cols ({cols})")
    storage = torch.zeros(rows * stride, device=TORCH_DEVICE, dtype=torch.float32)
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
    if not fill_zero:
        view.copy_(torch.randn(rows, cols, device=TORCH_DEVICE, dtype=torch.float32))
    return view


def _make_flat_buffer(size: int) -> torch.Tensor:
    return torch.randn(size, device=TORCH_DEVICE, dtype=torch.float32)


def reconstruct_strided_matrix(logical_tensor: torch.Tensor, *, rows: int, cols: int, stride: int) -> torch.Tensor:
    if stride == cols:
        return logical_tensor.contiguous()
    storage = torch.zeros(rows * stride, device=logical_tensor.device, dtype=logical_tensor.dtype)
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
    view.copy_(logical_tensor)
    return view


def _ptr(tensor: torch.Tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(tensor.data_ptr())


_CUDA_FUNCS = None


def _load_cuda_functions() -> dict[str, ctypes._CFuncPtr]:
    global _CUDA_FUNCS
    if _CUDA_FUNCS is not None:
        return _CUDA_FUNCS
    ensure_cuda()
    public_lib = load_public_library("public.cudamatrix")
    _CUDA_FUNCS = {
        "copy_from_mat": _bind(public_lib.cuda_copy_from_mat_ff, [dim3, dim3, ctypes.c_void_p, ctypes.c_void_p, MatrixDim, MatrixDim]),
        "copy_from_mat_trans": _bind(public_lib.cuda_copy_from_mat_ff_trans, [dim3, dim3, ctypes.c_void_p, ctypes.c_void_p, MatrixDim, MatrixDim]),
        "add_mat_trans": _bind(public_lib.cudaF_add_mat, [dim3, dim3, ctypes.c_float, ctypes.c_void_p, ctypes.c_void_p, MatrixDim, ctypes.c_int, ctypes.c_int]),
        "add_mat_blocks": _bind(public_lib.cudaF_add_mat_blocks, [dim3, dim3, ctypes.c_float, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, MatrixDim, ctypes.c_int, ctypes.c_int]),
        "add_mat_blocks_trans": _bind(public_lib.cudaF_add_mat_blocks, [dim3, dim3, ctypes.c_float, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, MatrixDim, ctypes.c_int, ctypes.c_int]),
        "add_mat_repeated": _bind(public_lib.cudaF_add_mat_repeated, [dim3, dim3, ctypes.c_float, ctypes.c_void_p, MatrixDim, ctypes.c_void_p, MatrixDim]),
        "mat_copy_range_clamped": _bind(public_lib.cudaF_mat_copy_range_clamped, [ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_int32]),
        "add_mat_blockmat": _bind(public_lib.cudaF_add_mat_blockmat, [dim3, dim3, ctypes.c_void_p, MatrixDim, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_int]),
        "block_add_mat_mat": _bind(public_lib.cudaF_block_add_mat_mat, [dim3, dim3, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float]),
        "batch_copy_mats": _bind(public_lib.cudaF_batched_copy_mats, [ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]),
    }
    return _CUDA_FUNCS


def _bind(func: ctypes._CFuncPtr, argtypes: list[object]) -> ctypes._CFuncPtr:
    func.argtypes = argtypes
    func.restype = None
    return func
