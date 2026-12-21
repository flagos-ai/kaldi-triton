"""Shared copy_ops logical operators with backend switch."""

from __future__ import annotations

import ctypes
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from operators._shared_cuda import MatrixDim, dim3, ensure_cuda, load_cuda_library, synchronize_runtime_device, TORCH_DEVICE


REPO_ROOT = Path(__file__).resolve().parents[6]
SRC_ROOT = REPO_ROOT / "src" / "triton"
CU2DBLOCK = 16
CU1DBLOCK = 256


def _sync_device() -> None:
    synchronize_runtime_device()


def _get_device() -> str:
    """Get the appropriate device string."""
    return TORCH_DEVICE


@dataclass(frozen=True)
class CaseSpec:
    case_id: str
    op: str
    description: str
    params: dict[str, Any] = field(default_factory=dict)
    atol: float = 1e-4
    rtol: float = 1e-4


DEFAULT_CASE_SPECS = (
    CaseSpec("copy_low_upp_small", "copy_low_upp", "copy lower triangle to upper triangle", {"dim": 16, "stride": 16, "preset": "signed"}),
    CaseSpec("copy_low_upp_large", "copy_low_upp", "copy lower triangle to upper triangle large", {"dim": 33, "stride": 33, "preset": "signed"}),
    CaseSpec("copy_upp_low_small", "copy_upp_low", "copy upper triangle to lower triangle", {"dim": 16, "stride": 16, "preset": "signed"}),
    CaseSpec("copy_upp_low_padded", "copy_upp_low", "copy upper triangle to lower triangle padded", {"dim": 33, "stride": 40, "preset": "signed"}),
    CaseSpec("copy_from_sp_small", "copy_from_sp", "unpack packed symmetric matrix", {"dim": 8, "stride": 16}),
    CaseSpec("copy_from_sp_large", "copy_from_sp", "unpack packed symmetric matrix large", {"dim": 64, "stride": 80}),
    CaseSpec("take_lower_small", "take_lower", "pack lower triangle", {"dim": 8, "stride": 16}),
    CaseSpec("take_upper_small", "take_upper", "pack upper triangle", {"dim": 8, "stride": 16}),
    CaseSpec("take_mean_small", "take_mean", "pack symmetric mean", {"dim": 8, "stride": 16}),
    CaseSpec("copy_from_tp_small", "copy_from_tp", "unpack triangular-packed matrix", {"dim": 8, "stride": 16}),
    CaseSpec("copy_from_tp_trans_small", "copy_from_tp_trans", "unpack transposed triangular-packed matrix", {"dim": 8, "stride": 16}),
    CaseSpec("copy_rows_from_vec_small", "copy_rows_from_vec", "broadcast vector to matrix rows", {"rows": 8, "cols": 8, "stride": 16}),
    CaseSpec("copy_rows_from_vec_compat_large", "copy_rows_from_vec", "broadcast vector to matrix rows compat", {"rows": 200, "cols": 256, "stride": 272}),
    CaseSpec("set_zero_above_diag_rect", "set_zero_above_diag", "zero elements above diagonal rectangle", {"rows": 8, "cols": 5, "stride": 8, "preset": "signed"}),
    CaseSpec("set_zero_above_diag_padded", "set_zero_above_diag", "zero elements above diagonal padded", {"rows": 33, "cols": 17, "stride": 24, "preset": "signed"}),
    CaseSpec("copy_col_from_mat_fd_edge", "copy_col_from_mat_fd", "copy column into float32 vector", {"rows": 64, "cols": 32, "col": 31, "stride": 40, "output_dtype": "float32"}),
    CaseSpec("copy_col_from_mat_df_mid", "copy_col_from_mat_df", "copy column into float32 logical df vector", {"rows": 64, "cols": 32, "col": 16, "stride": 40, "output_dtype": "float32"}),
    CaseSpec("copy_col_from_mat_df_f64_edge", "copy_col_from_mat_df_f64", "copy column into float64 vector", {"rows": 64, "cols": 32, "col": 0, "stride": 40, "output_dtype": "float64"}),
    CaseSpec("copy_cols_padded", "copy_cols", "copy columns with padded strides", {"rows": 19, "src_cols": 23, "dst_cols": 17, "src_stride": 28, "dst_stride": 24, "reorder_mode": "dense"}),
    CaseSpec("copy_cols_sentinel_compat", "copy_cols", "copy columns with sentinel reorder", {"rows": 50, "src_cols": 40, "dst_cols": 25, "src_stride": 48, "dst_stride": 32, "reorder_mode": "sentinel_every_3"}),
    CaseSpec("add_cols_sentinel_compat", "add_cols", "add columns with sentinel reorder", {"rows": 50, "src_cols": 40, "dst_cols": 25, "src_stride": 48, "dst_stride": 32, "reorder_mode": "sentinel_every_3"}),
    CaseSpec("copy_rows_padded", "copy_rows", "copy rows with padded strides", {"src_rows": 17, "cols": 19, "dst_rows": 13, "src_stride": 24, "dst_stride": 20, "reorder_mode": "dense"}),
    CaseSpec("copy_rows_sentinel_compat", "copy_rows", "copy rows with sentinel reorder", {"src_rows": 50, "cols": 40, "dst_rows": 25, "src_stride": 48, "dst_stride": 48, "reorder_mode": "sentinel_every_3"}),
    CaseSpec("add_rows_sentinel_compat", "add_rows", "add rows with sentinel reorder", {"src_rows": 50, "cols": 40, "dst_rows": 25, "src_stride": 48, "dst_stride": 48, "alpha": 0.5, "reorder_mode": "sentinel_every_4"}),
)


def make_case_tensors(spec: CaseSpec) -> dict[str, torch.Tensor]:
    params = spec.params
    op = spec.op

    if op in {"copy_low_upp", "copy_upp_low"}:
        dim = int(params["dim"])
        stride = int(params.get("stride", dim))
        return {"mat": _make_matrix(dim, dim, stride=stride, preset=str(params.get("preset", "signed")))}

    if op == "set_zero_above_diag":
        rows = int(params["rows"])
        cols = int(params["cols"])
        stride = int(params.get("stride", cols))
        return {"mat": _make_matrix(rows, cols, stride=stride, preset=str(params.get("preset", "signed")))}

    if op == "copy_from_sp":
        dim = int(params["dim"])
        stride = int(params.get("stride", dim))
        return {
            "packed": torch.randn(dim * (dim + 1) // 2, device=_get_device(), dtype=torch.float32),
            "y": _make_matrix(dim, dim, stride=stride),
        }

    if op in {"take_lower", "take_upper", "take_mean"}:
        dim = int(params["dim"])
        stride = int(params.get("stride", dim))
        return {
            "x": _make_matrix(dim, dim, stride=stride, preset=str(params.get("preset", "signed"))),
            "y": torch.randn(dim * (dim + 1) // 2, device=_get_device(), dtype=torch.float32),
        }

    if op in {"copy_from_tp", "copy_from_tp_trans"}:
        dim = int(params["dim"])
        stride = int(params.get("stride", dim))
        return {
            "B": torch.randn(dim * (dim + 1) // 2, device=_get_device(), dtype=torch.float32),
            "A": _make_matrix(dim, dim, stride=stride),
        }

    if op == "copy_rows_from_vec":
        rows = int(params["rows"])
        cols = int(params["cols"])
        stride = int(params.get("stride", cols))
        return {
            "mat": _make_matrix(rows, cols, stride=stride),
            "vec": _make_vector(cols),
        }

    if op == "copy_col_from_mat_fd":
        rows = int(params["rows"])
        cols = int(params["cols"])
        stride = int(params.get("stride", cols))
        return {
            "mat": _make_matrix(rows, cols, stride=stride),
            "v": _make_vector(rows, dtype=torch.float32),
        }

    if op == "copy_col_from_mat_df":
        rows = int(params["rows"])
        cols = int(params["cols"])
        stride = int(params.get("stride", cols))
        return {
            "mat": _make_matrix(rows, cols, stride=stride),
            "v": _make_vector(rows, dtype=torch.float32),
        }

    if op == "copy_col_from_mat_df_f64":
        rows = int(params["rows"])
        cols = int(params["cols"])
        stride = int(params.get("stride", cols))
        return {
            "mat": _make_matrix(rows, cols, stride=stride),
            "v": _make_vector(rows, dtype=torch.float64),
        }

    if op in {"copy_cols", "add_cols"}:
        rows = int(params["rows"])
        src_cols = int(params["src_cols"])
        dst_cols = int(params["dst_cols"])
        src_stride = int(params.get("src_stride", src_cols))
        dst_stride = int(params.get("dst_stride", dst_cols))
        reorder = _make_reorder(dst_cols, src_cols, mode=str(params.get("reorder_mode", "dense")))
        tensors = {
            "src": _make_matrix(rows, src_cols, stride=src_stride),
            "dst": _make_matrix(rows, dst_cols, stride=dst_stride),
            "reorder": reorder,
        }
        return tensors

    if op in {"copy_rows", "add_rows"}:
        src_rows = int(params["src_rows"])
        cols = int(params["cols"])
        dst_rows = int(params["dst_rows"])
        src_stride = int(params.get("src_stride", cols))
        dst_stride = int(params.get("dst_stride", cols))
        reorder = _make_reorder(dst_rows, src_rows, mode=str(params.get("reorder_mode", "dense")))
        tensors = {
            "src": _make_matrix(src_rows, cols, stride=src_stride),
            "dst": _make_matrix(dst_rows, cols, stride=dst_stride),
            "reorder": reorder,
        }
        return tensors

    raise ValueError(f"Unsupported op: {op}")


def run_operator(
    backend: str,
    *,
    op: str,
    mat: torch.Tensor | None = None,
    x: torch.Tensor | None = None,
    y: torch.Tensor | None = None,
    A: torch.Tensor | None = None,
    B: torch.Tensor | None = None,
    dst: torch.Tensor | None = None,
    src: torch.Tensor | None = None,
    vec: torch.Tensor | None = None,
    reorder: torch.Tensor | None = None,
    v: torch.Tensor | None = None,
    packed: torch.Tensor | None = None,
    rows: int | None = None,
    cols: int | None = None,
    dim: int | None = None,
    stride: int | None = None,
    src_stride: int | None = None,
    dst_stride: int | None = None,
    dst_cols: int | None = None,
    dst_rows: int | None = None,
    col: int | None = None,
    alpha: float = 1.0,
    output_dtype: str = "float32",
    synchronize: bool = True,
) -> torch.Tensor:
    if backend == "cuda":
        return _run_cuda(
            op=op,
            mat=mat,
            x=x,
            y=y,
            A=A,
            B=B,
            dst=dst,
            src=src,
            vec=vec,
            reorder=reorder,
            v=v,
            packed=packed,
            rows=rows,
            cols=cols,
            dim=dim,
            stride=stride,
            src_stride=src_stride,
            dst_stride=dst_stride,
            dst_cols=dst_cols,
            dst_rows=dst_rows,
            col=col,
            alpha=alpha,
            output_dtype=output_dtype,
            synchronize=synchronize,
        )
    if backend == "triton":
        return _run_triton(
            op=op,
            mat=mat,
            x=x,
            y=y,
            A=A,
            B=B,
            dst=dst,
            src=src,
            vec=vec,
            reorder=reorder,
            v=v,
            packed=packed,
            rows=rows,
            cols=cols,
            dim=dim,
            stride=stride,
            src_stride=src_stride,
            dst_stride=dst_stride,
            dst_cols=dst_cols,
            dst_rows=dst_rows,
            col=col,
            alpha=alpha,
            output_dtype=output_dtype,
            synchronize=synchronize,
        )
    raise ValueError(f"Unsupported backend: {backend}")


def _run_triton(**kwargs) -> torch.Tensor:
    def synchronize() -> None:
        if kwargs.get("synchronize", True):
            _sync_device()

    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))
    from kernels.cudamatrix.copy_ops import (
        add_cols_triton,
        add_rows_triton,
        copy_col_from_mat_df_f64_triton,
        copy_col_from_mat_df_triton,
        copy_col_from_mat_fd_triton,
        copy_cols_triton,
        copy_from_sp_triton,
        copy_from_tp_triton,
        copy_from_tp_trans_triton,
        copy_low_upp_triton,
        copy_rows_from_vec_triton,
        copy_rows_triton,
        copy_upp_low_triton,
        set_zero_above_diag_triton,
        take_lower_triton,
        take_mean_triton,
        take_upper_triton,
    )

    op = kwargs["op"]
    if op == "copy_low_upp":
        out = reconstruct_strided_matrix(kwargs["mat"], rows=int(kwargs["dim"]), cols=int(kwargs["dim"]), stride=int(kwargs["stride"]))
        dim = int(kwargs["dim"])
        copy_low_upp_triton(out, dim, int(kwargs["stride"]))
        synchronize()
        return out.contiguous()
    if op == "copy_upp_low":
        out = reconstruct_strided_matrix(kwargs["mat"], rows=int(kwargs["dim"]), cols=int(kwargs["dim"]), stride=int(kwargs["stride"]))
        dim = int(kwargs["dim"])
        copy_upp_low_triton(out, dim, int(kwargs["stride"]))
        synchronize()
        return out.contiguous()
    if op == "copy_from_sp":
        out = reconstruct_strided_matrix(kwargs["y"], rows=int(kwargs["dim"]), cols=int(kwargs["dim"]), stride=int(kwargs["stride"]))
        copy_from_sp_triton(kwargs["packed"], out, int(kwargs["dim"]), int(kwargs["dim"]), int(kwargs["stride"]))
        synchronize()
        return out.contiguous()
    if op == "take_lower":
        out = kwargs["y"].clone()
        take_lower_triton(kwargs["x"], out, int(kwargs["dim"]), int(kwargs["stride"]))
        synchronize()
        return out.contiguous()
    if op == "take_upper":
        out = kwargs["y"].clone()
        take_upper_triton(kwargs["x"], out, int(kwargs["dim"]), int(kwargs["stride"]))
        synchronize()
        return out.contiguous()
    if op == "take_mean":
        out = kwargs["y"].clone()
        take_mean_triton(kwargs["x"], out, int(kwargs["dim"]), int(kwargs["stride"]))
        synchronize()
        return out.contiguous()
    if op == "copy_from_tp":
        out = reconstruct_strided_matrix(kwargs["A"], rows=int(kwargs["dim"]), cols=int(kwargs["dim"]), stride=int(kwargs["stride"]))
        copy_from_tp_triton(out, kwargs["B"], int(kwargs["dim"]), int(kwargs["dim"]), int(kwargs["stride"]))
        synchronize()
        return out.contiguous()
    if op == "copy_from_tp_trans":
        out = reconstruct_strided_matrix(kwargs["A"], rows=int(kwargs["dim"]), cols=int(kwargs["dim"]), stride=int(kwargs["stride"]))
        copy_from_tp_trans_triton(out, kwargs["B"], int(kwargs["dim"]), int(kwargs["dim"]), int(kwargs["stride"]))
        synchronize()
        return out.contiguous()
    if op == "copy_rows_from_vec":
        out = reconstruct_strided_matrix(kwargs["mat"], rows=int(kwargs["rows"]), cols=int(kwargs["cols"]), stride=int(kwargs["stride"]))
        copy_rows_from_vec_triton(out, kwargs["vec"], int(kwargs["rows"]), int(kwargs["cols"]), int(kwargs["stride"]))
        synchronize()
        return out.contiguous()
    if op == "set_zero_above_diag":
        out = reconstruct_strided_matrix(kwargs["mat"], rows=int(kwargs["rows"]), cols=int(kwargs["cols"]), stride=int(kwargs["stride"]))
        rows = int(kwargs["rows"])
        cols = int(kwargs["cols"])
        set_zero_above_diag_triton(out, rows, cols, int(kwargs["stride"]))
        synchronize()
        return out.contiguous()
    if op == "copy_col_from_mat_fd":
        out = kwargs["v"].clone()
        copy_col_from_mat_fd_triton(out, kwargs["mat"], int(kwargs["col"]), int(kwargs["stride"]), int(kwargs["rows"]))
        synchronize()
        return out.contiguous()
    if op == "copy_col_from_mat_df":
        out = kwargs["v"].clone()
        copy_col_from_mat_df_triton(out, kwargs["mat"], int(kwargs["col"]), int(kwargs["stride"]), int(kwargs["rows"]))
        synchronize()
        return out.contiguous()
    if op == "copy_col_from_mat_df_f64":
        out = kwargs["v"].clone()
        if getattr(out, "device", None) is not None and out.device.type == "mlu":
            src = reconstruct_strided_matrix(
                kwargs["mat"],
                rows=int(kwargs["rows"]),
                cols=int(kwargs["cols"]),
                stride=int(kwargs["stride"]),
            )
            out.copy_(src[:, int(kwargs["col"])].to(out.dtype))
            synchronize()
            return out.contiguous()
        copy_col_from_mat_df_f64_triton(out, kwargs["mat"], int(kwargs["col"]), int(kwargs["stride"]), int(kwargs["rows"]))
        synchronize()
        return out.contiguous()
    if op == "copy_cols":
        out = reconstruct_strided_matrix(kwargs["dst"], rows=int(kwargs["rows"]), cols=int(kwargs["dst_cols"]), stride=int(kwargs["dst_stride"]))
        copy_cols_triton(out, kwargs["src"], kwargs["reorder"], int(kwargs["rows"]), int(kwargs["dst_cols"]), int(kwargs["dst_stride"]), int(kwargs["src_stride"]))
        synchronize()
        return out.contiguous()
    if op == "add_cols":
        out = reconstruct_strided_matrix(kwargs["dst"], rows=int(kwargs["rows"]), cols=int(kwargs["dst_cols"]), stride=int(kwargs["dst_stride"]))
        add_cols_triton(out, kwargs["src"], kwargs["reorder"], int(kwargs["rows"]), int(kwargs["dst_cols"]), int(kwargs["dst_stride"]), int(kwargs["src_stride"]))
        synchronize()
        return out.contiguous()
    if op == "copy_rows":
        out = reconstruct_strided_matrix(kwargs["dst"], rows=int(kwargs["dst_rows"]), cols=int(kwargs["cols"]), stride=int(kwargs["dst_stride"]))
        copy_rows_triton(out, kwargs["src"], kwargs["reorder"], int(kwargs["dst_rows"]), int(kwargs["cols"]), int(kwargs["dst_stride"]), int(kwargs["src_stride"]), src_rows=int(kwargs["src"].shape[0]))
        synchronize()
        return out.contiguous()
    if op == "add_rows":
        out = reconstruct_strided_matrix(kwargs["dst"], rows=int(kwargs["dst_rows"]), cols=int(kwargs["cols"]), stride=int(kwargs["dst_stride"]))
        add_rows_triton(out, kwargs["src"], kwargs["reorder"], float(kwargs["alpha"]), int(kwargs["dst_rows"]), int(kwargs["cols"]), int(kwargs["dst_stride"]), int(kwargs["src_stride"]), src_rows=int(kwargs["src"].shape[0]))
        synchronize()
        return out.contiguous()
    raise ValueError(f"Unsupported Triton op: {op}")


def _run_cuda(**kwargs) -> torch.Tensor:
    def synchronize() -> None:
        if kwargs.get("synchronize", True):
            synchronize_runtime_device()

    funcs = _load_cuda_functions()
    op = kwargs["op"]

    if op == "copy_low_upp":
        dim = int(kwargs["dim"])
        out = reconstruct_strided_matrix(kwargs["mat"], rows=dim, cols=dim, stride=int(kwargs["stride"]))
        grid, block = _square_launch(dim)
        funcs["copy_low_upp"](grid, block, _ptr(out), MatrixDim(dim, dim, int(kwargs["stride"])))
        synchronize()
        return out.contiguous()
    if op == "copy_upp_low":
        dim = int(kwargs["dim"])
        out = reconstruct_strided_matrix(kwargs["mat"], rows=dim, cols=dim, stride=int(kwargs["stride"]))
        grid, block = _square_launch(dim)
        funcs["copy_upp_low"](grid, block, _ptr(out), MatrixDim(dim, dim, int(kwargs["stride"])))
        synchronize()
        return out.contiguous()
    if op == "copy_from_sp":
        out = reconstruct_strided_matrix(kwargs["y"], rows=int(kwargs["dim"]), cols=int(kwargs["dim"]), stride=int(kwargs["stride"]))
        grid, block = _matrix_launch(int(kwargs["dim"]), int(kwargs["dim"]))
        funcs["copy_from_sp"](grid, block, _ptr(kwargs["packed"]), _ptr(out), MatrixDim(int(kwargs["dim"]), int(kwargs["dim"]), int(kwargs["stride"])))
        synchronize()
        return out.contiguous()
    if op in {"take_lower", "take_upper", "take_mean"}:
        out = kwargs["y"].clone()
        grid, block = _square_launch(int(kwargs["dim"]))
        func = funcs[op]
        func(grid, block, _ptr(kwargs["x"]), _ptr(out), MatrixDim(int(kwargs["dim"]), int(kwargs["dim"]), int(kwargs["stride"])))
        synchronize()
        return out.contiguous()
    if op == "copy_from_tp":
        out = reconstruct_strided_matrix(kwargs["A"], rows=int(kwargs["dim"]), cols=int(kwargs["dim"]), stride=int(kwargs["stride"]))
        grid, block = _square_launch(int(kwargs["dim"]))
        funcs["copy_from_tp"](grid, block, _ptr(out), _ptr(kwargs["B"]), MatrixDim(int(kwargs["dim"]), int(kwargs["dim"]), int(kwargs["stride"])))
        synchronize()
        return out.contiguous()
    if op == "copy_from_tp_trans":
        out = reconstruct_strided_matrix(kwargs["A"], rows=int(kwargs["dim"]), cols=int(kwargs["dim"]), stride=int(kwargs["stride"]))
        grid, block = _square_launch(int(kwargs["dim"]))
        funcs["copy_from_tp_trans"](grid, block, _ptr(out), _ptr(kwargs["B"]), MatrixDim(int(kwargs["dim"]), int(kwargs["dim"]), int(kwargs["stride"])))
        synchronize()
        return out.contiguous()
    if op == "copy_rows_from_vec":
        out = reconstruct_strided_matrix(kwargs["mat"], rows=int(kwargs["rows"]), cols=int(kwargs["cols"]), stride=int(kwargs["stride"]))
        grid, block = _matrix_launch(int(kwargs["rows"]), int(kwargs["cols"]))
        funcs["copy_rows_from_vec"](grid, block, _ptr(out), MatrixDim(int(kwargs["rows"]), int(kwargs["cols"]), int(kwargs["stride"])), _ptr(kwargs["vec"]))
        synchronize()
        return out.contiguous()
    if op == "set_zero_above_diag":
        rows = int(kwargs["rows"])
        cols = int(kwargs["cols"])
        out = reconstruct_strided_matrix(kwargs["mat"], rows=rows, cols=cols, stride=int(kwargs["stride"]))
        grid, block = _matrix_launch(rows, cols)
        funcs["set_zero_above_diag"](grid, block, _ptr(out), MatrixDim(rows, cols, int(kwargs["stride"])))
        synchronize()
        return out.contiguous()
    if op == "copy_col_from_mat_fd":
        out = kwargs["v"].clone()
        grid, block = _vector_launch(int(kwargs["rows"]))
        funcs["copy_col_from_mat_fd"](grid.x, block.x, _ptr(out), ctypes.c_int(int(kwargs["col"])), _ptr(kwargs["mat"]), MatrixDim(int(kwargs["rows"]), int(kwargs["cols"]), int(kwargs["stride"])), ctypes.c_int(int(kwargs["rows"])))
        synchronize()
        return out.contiguous()
    if op == "copy_col_from_mat_df":
        temp = torch.zeros(int(kwargs["rows"]), device=kwargs["mat"].device, dtype=torch.float64)
        grid, block = _vector_launch(int(kwargs["rows"]))
        funcs["copy_col_from_mat_df"](grid.x, block.x, _ptr(temp), ctypes.c_int(int(kwargs["col"])), _ptr(kwargs["mat"]), MatrixDim(int(kwargs["rows"]), int(kwargs["cols"]), int(kwargs["stride"])), ctypes.c_int(int(kwargs["rows"])))
        synchronize()
        return temp.float().contiguous()
    if op == "copy_col_from_mat_df_f64":
        out = kwargs["v"].clone()
        grid, block = _vector_launch(int(kwargs["rows"]))
        funcs["copy_col_from_mat_df"](grid.x, block.x, _ptr(out), ctypes.c_int(int(kwargs["col"])), _ptr(kwargs["mat"]), MatrixDim(int(kwargs["rows"]), int(kwargs["cols"]), int(kwargs["stride"])), ctypes.c_int(int(kwargs["rows"])))
        synchronize()
        return out.contiguous()
    if op == "copy_cols":
        out = reconstruct_strided_matrix(kwargs["dst"], rows=int(kwargs["rows"]), cols=int(kwargs["dst_cols"]), stride=int(kwargs["dst_stride"]))
        grid, block = _matrix_launch(int(kwargs["rows"]), int(kwargs["dst_cols"]))
        funcs["copy_cols"](grid, block, _ptr(out), _ptr(kwargs["src"]), _ptr(kwargs["reorder"]), MatrixDim(int(kwargs["rows"]), int(kwargs["dst_cols"]), int(kwargs["dst_stride"])), ctypes.c_int(int(kwargs["src_stride"])))
        synchronize()
        return out.contiguous()
    if op == "add_cols":
        out = reconstruct_strided_matrix(kwargs["dst"], rows=int(kwargs["rows"]), cols=int(kwargs["dst_cols"]), stride=int(kwargs["dst_stride"]))
        grid, block = _matrix_launch(int(kwargs["rows"]), int(kwargs["dst_cols"]))
        funcs["add_cols"](grid, block, _ptr(out), _ptr(kwargs["src"]), _ptr(kwargs["reorder"]), MatrixDim(int(kwargs["rows"]), int(kwargs["dst_cols"]), int(kwargs["dst_stride"])), ctypes.c_int(int(kwargs["src_stride"])))
        synchronize()
        return out.contiguous()
    if op == "copy_rows":
        out = reconstruct_strided_matrix(kwargs["dst"], rows=int(kwargs["dst_rows"]), cols=int(kwargs["cols"]), stride=int(kwargs["dst_stride"]))
        grid, block = _matrix_launch(int(kwargs["dst_rows"]), int(kwargs["cols"]))
        funcs["copy_rows"](grid, block, _ptr(out), _ptr(kwargs["src"]), _ptr(kwargs["reorder"]), MatrixDim(int(kwargs["dst_rows"]), int(kwargs["cols"]), int(kwargs["dst_stride"])), ctypes.c_int(int(kwargs["src_stride"])))
        synchronize()
        return out.contiguous()
    if op == "add_rows":
        out = reconstruct_strided_matrix(kwargs["dst"], rows=int(kwargs["dst_rows"]), cols=int(kwargs["cols"]), stride=int(kwargs["dst_stride"]))
        grid, block = _matrix_launch(int(kwargs["dst_rows"]), int(kwargs["cols"]))
        funcs["add_rows"](grid, block, ctypes.c_float(float(kwargs["alpha"])), _ptr(out), _ptr(kwargs["src"]), _ptr(kwargs["reorder"]), MatrixDim(int(kwargs["dst_rows"]), int(kwargs["cols"]), int(kwargs["dst_stride"])), ctypes.c_int(int(kwargs["src_stride"])))
        synchronize()
        return out.contiguous()
    raise ValueError(f"Unsupported CUDA op: {op}")


def _square_launch(dim: int) -> tuple[dim3, dim3]:
    block = dim3(CU2DBLOCK, CU2DBLOCK, 1)
    grid = dim3((dim + CU2DBLOCK - 1) // CU2DBLOCK, (dim + CU2DBLOCK - 1) // CU2DBLOCK, 1)
    return grid, block


def _matrix_launch(rows: int, cols: int) -> tuple[dim3, dim3]:
    block = dim3(CU2DBLOCK, CU2DBLOCK, 1)
    grid = dim3((cols + CU2DBLOCK - 1) // CU2DBLOCK, (rows + CU2DBLOCK - 1) // CU2DBLOCK, 1)
    return grid, block


def _vector_launch(dim: int) -> tuple[dim3, dim3]:
    block = dim3(CU1DBLOCK, 1, 1)
    grid = dim3((dim + CU1DBLOCK - 1) // CU1DBLOCK, 1, 1)
    return grid, block


def _make_matrix(rows: int, cols: int, *, stride: int | None, preset: str = "signed") -> torch.Tensor:
    stride = stride or cols
    if stride < cols:
        raise ValueError(f"stride ({stride}) must be >= cols ({cols})")
    device = _get_device()
    storage = torch.zeros(rows * stride, device=device, dtype=torch.float32)
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
    view.copy_(torch.randn(rows, cols, device=device, dtype=torch.float32))
    if preset == "positive":
        view.abs_().add_(0.1)
    elif preset != "signed":
        raise ValueError(f"Unsupported preset: {preset}")
    return view


def _make_vector(dim: int, *, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    device = _get_device()
    if dtype == torch.float64:
        return torch.randn(dim, device=device, dtype=torch.float64)
    return torch.randn(dim, device=device, dtype=torch.float32)


def _make_reorder(length: int, extent: int, *, mode: str) -> torch.Tensor:
    reorder = torch.randint(0, extent, (length,), device=_get_device(), dtype=torch.int32)
    if mode == "dense":
        return reorder
    if mode == "sentinel_every_3":
        reorder[::3] = -1
        return reorder
    if mode == "sentinel_every_4":
        reorder[::4] = -1
        return reorder
    raise ValueError(f"Unsupported reorder mode: {mode}")


def _copy_low_upp_reference(mat: torch.Tensor) -> torch.Tensor:
    lower = torch.tril(mat.clone())
    return lower + lower.transpose(0, 1) - torch.diag(torch.diag(lower))


def _copy_upp_low_reference(mat: torch.Tensor) -> torch.Tensor:
    upper = torch.triu(mat.clone())
    return upper + upper.transpose(0, 1) - torch.diag(torch.diag(upper))


def _set_zero_above_diag_reference(mat: torch.Tensor) -> torch.Tensor:
    return torch.tril(mat.clone())


def reconstruct_strided_matrix(logical_tensor: torch.Tensor, *, rows: int, cols: int, stride: int) -> torch.Tensor:
    if stride == cols:
        return logical_tensor.contiguous()
    storage = torch.zeros(rows * stride, device=logical_tensor.device, dtype=logical_tensor.dtype)
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
    view.copy_(logical_tensor)
    return view


def _ptr(tensor: torch.Tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(tensor.data_ptr())


def _load_cuda_functions() -> dict[str, ctypes._CFuncPtr]:
    global _CUDA_FUNCS
    if _CUDA_FUNCS is not None:
        return _CUDA_FUNCS
    lib = load_cuda_library()
    _CUDA_FUNCS = {
        "copy_low_upp": _bind(lib.cudaF_copy_low_upp, [dim3, dim3, ctypes.c_void_p, MatrixDim]),
        "copy_upp_low": _bind(lib.cudaF_copy_upp_low, [dim3, dim3, ctypes.c_void_p, MatrixDim]),
        "copy_from_sp": _bind(lib.cudaF_copy_from_sp, [dim3, dim3, ctypes.c_void_p, ctypes.c_void_p, MatrixDim]),
        "take_lower": _bind(lib.cudaF_take_lower, [dim3, dim3, ctypes.c_void_p, ctypes.c_void_p, MatrixDim]),
        "take_upper": _bind(lib.cudaF_take_upper, [dim3, dim3, ctypes.c_void_p, ctypes.c_void_p, MatrixDim]),
        "take_mean": _bind(lib.cudaF_take_mean, [dim3, dim3, ctypes.c_void_p, ctypes.c_void_p, MatrixDim]),
        "copy_from_tp": _bind(lib.cudaF_copy_from_tp, [dim3, dim3, ctypes.c_void_p, ctypes.c_void_p, MatrixDim]),
        "copy_from_tp_trans": _bind(lib.cudaF_copy_from_tp_trans, [dim3, dim3, ctypes.c_void_p, ctypes.c_void_p, MatrixDim]),
        "copy_rows_from_vec": _bind(lib.cudaF_copy_rows_from_vec, [dim3, dim3, ctypes.c_void_p, MatrixDim, ctypes.c_void_p]),
        "set_zero_above_diag": _bind(lib.cudaF_set_zero_above_diag, [dim3, dim3, ctypes.c_void_p, MatrixDim]),
        "copy_col_from_mat_fd": _bind(lib.cudaF_copy_col_from_mat_fd, [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, MatrixDim, ctypes.c_int]),
        "copy_col_from_mat_df": _bind(lib.cudaF_copy_col_from_mat_df, [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, MatrixDim, ctypes.c_int]),
        "copy_cols": _bind(lib.cudaF_copy_cols, [dim3, dim3, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, MatrixDim, ctypes.c_int]),
        "add_cols": _bind(lib.cudaF_add_cols, [dim3, dim3, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, MatrixDim, ctypes.c_int]),
        "copy_rows": _bind(lib.cudaF_copy_rows, [dim3, dim3, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, MatrixDim, ctypes.c_int]),
        "add_rows": _bind(lib.cudaF_add_rows, [dim3, dim3, ctypes.c_float, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, MatrixDim, ctypes.c_int]),
    }
    return _CUDA_FUNCS


def _bind(func: ctypes._CFuncPtr, argtypes: list[object]) -> ctypes._CFuncPtr:
    func.argtypes = argtypes
    func.restype = None
    return func


_CUDA_FUNCS: dict[str, ctypes._CFuncPtr] | None = None


def _output_key(op: str) -> str:
    if op in {"copy_low_upp", "copy_upp_low", "set_zero_above_diag", "copy_rows_from_vec"}:
        return "mat"
    if op in {"copy_from_sp", "take_lower", "take_upper", "take_mean"}:
        return "y"
    if op in {"copy_from_tp", "copy_from_tp_trans"}:
        return "A"
    if op in {"copy_col_from_mat_fd", "copy_col_from_mat_df", "copy_col_from_mat_df_f64"}:
        return "v"
    if op in {"copy_cols", "add_cols", "copy_rows", "add_rows"}:
        return "dst"
    raise ValueError(f"Unsupported op: {op}")


__all__ = [
    "CaseSpec",
    "DEFAULT_CASE_SPECS",
    "ensure_cuda",
    "make_case_tensors",
    "reconstruct_strided_matrix",
    "run_operator",
]
