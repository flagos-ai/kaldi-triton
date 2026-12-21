"""Shared vec_seq_ops logical operators with backend switch."""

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


@dataclass(frozen=True)
class CaseSpec:
    case_id: str
    op: str
    description: str
    params: dict[str, Any] = field(default_factory=dict)
    atol: float = 1e-4
    rtol: float = 1e-4


DEFAULT_CASE_SPECS = (
    CaseSpec("vec_set_one_basic", "vec_set_one", "fill vector with ones", {"n": 257}),
    CaseSpec("sequence_basic", "sequence", "write arithmetic sequence", {"n": 173, "base": -1.25}),
    CaseSpec(
        "splice_basic",
        "splice",
        "splice with offsets",
        {"out_rows": 9, "in_rows": 7, "in_cols": 5, "size": 3, "in_stride": 8, "out_stride": 16},
    ),
    CaseSpec(
        "randomize_basic",
        "randomize",
        "row permutation copy",
        {"out_rows": 8, "out_cols": 11, "out_stride": 16, "in_rows": 8, "in_cols": 11, "in_stride": 14},
    ),
    CaseSpec(
        "vec_apply_ceiling_basic",
        "vec_apply_ceiling",
        "apply ceiling and count",
        {"dim": 33, "ceiling_val": 0.5},
    ),
    CaseSpec("vec_apply_floor_direct", "vec_apply_floor", "apply floor and count", {"dim": 33, "floor_val": -0.5}),
    CaseSpec("add_row_ranges_direct", "add_row_ranges", "add source row ranges", {"rows": 4, "cols": 5, "stride": 5, "src_rows": 6, "src_cols": 5, "src_stride": 5}),
    CaseSpec("add_to_rows_direct", "add_to_rows", "scatter-add source rows", {"rows": 4, "cols": 5, "src_stride": 5, "dst_stride": 5, "alpha": 0.75}),
    CaseSpec("copy_to_rows_direct", "copy_to_rows", "copy to contiguous output rows", {"rows": 4, "cols": 5, "src_stride": 5, "dst_stride": 5}),
    CaseSpec("equal_element_mask_direct", "equal_element_mask", "elementwise equality mask", {"rows": 4, "cols": 5, "mat1_stride": 5, "mat2_stride": 5, "mask_stride": 5}),
    CaseSpec("mul_rows_direct", "mul_rows", "multiply rows through reorder", {"rows": 4, "cols": 5, "dst_stride": 5, "src_stride": 5}),
    CaseSpec("set_mat_mat_div_mat_direct", "set_mat_mat_div_mat", "conditional elementwise multiply-divide", {"rows": 4, "cols": 5, "dst_stride": 5, "a_stride": 5, "b_stride": 5, "c_stride": 5}),
    CaseSpec(
        "apply_mask_basic",
        "apply_mask",
        "apply binary mask",
        {"rows": 17, "cols": 9, "stride": 12},
    ),
    CaseSpec(
        "sum_column_ranges_basic",
        "sum_column_ranges",
        "sum ranges from source columns",
        {"rows": 6, "cols": 5, "stride": 8, "src_rows": 6, "src_cols": 9, "src_stride": 12},
    ),
)


def make_case_tensors(spec: CaseSpec) -> dict[str, torch.Tensor]:
    p = spec.params
    op = spec.op
    if op == "vec_set_one":
        return {"data": torch.randn(int(p["n"]), device=TORCH_DEVICE, dtype=torch.float32)}
    if op == "sequence":
        return {"data": torch.zeros(int(p["n"]), device=TORCH_DEVICE, dtype=torch.float32)}
    if op == "splice":
        out_rows = int(p["out_rows"])
        in_rows = int(p["in_rows"])
        in_cols = int(p["in_cols"])
        size = int(p["size"])
        out_cols = in_cols * size
        return {
            "y": _make_matrix(out_rows, out_cols, int(p["out_stride"]), fill_zero=True),
            "x": _make_matrix(in_rows, in_cols, int(p["in_stride"])),
            "off": torch.tensor([0, 1, -1], device=TORCH_DEVICE, dtype=torch.int32),
        }
    if op == "randomize":
        return {
            "y": _make_matrix(int(p["out_rows"]), int(p["out_cols"]), int(p["out_stride"]), fill_zero=True),
            "x": _make_matrix(int(p["in_rows"]), int(p["in_cols"]), int(p["in_stride"])),
            "copy_from": torch.tensor(list(reversed(range(int(p["out_rows"])))), device=TORCH_DEVICE, dtype=torch.int32),
        }
    if op == "vec_apply_ceiling":
        return {
            "v": torch.randn(int(p["dim"]), device=TORCH_DEVICE, dtype=torch.float32),
            "count": torch.zeros(int(p["dim"]), device=TORCH_DEVICE, dtype=torch.float32),
        }
    if op == "vec_apply_floor":
        return {"v": torch.randn(int(p["dim"]), device=TORCH_DEVICE, dtype=torch.float32), "count": torch.zeros(int(p["dim"]), device=TORCH_DEVICE, dtype=torch.float32)}
    if op == "add_row_ranges":
        indices = torch.tensor([0, 2, 1, 4, 2, 6, 0, 6], device=TORCH_DEVICE, dtype=torch.int32)
        return {"data": _make_matrix(int(p["rows"]), int(p["cols"]), int(p["stride"]), fill_zero=True), "src": _make_matrix(int(p["src_rows"]), int(p["src_cols"]), int(p["src_stride"])), "indices": indices}
    if op in {"add_to_rows", "copy_to_rows", "mul_rows"}:
        rows, cols = int(p["rows"]), int(p["cols"])
        src_stride = int(p["src_stride"])
        dst_stride = int(p.get("dst_stride", cols))
        tensors = {"src": _make_matrix(rows, cols, src_stride), "dst": _make_matrix(rows, cols, dst_stride, fill_zero=(op == "copy_to_rows"))}
        if op != "copy_to_rows":
            tensors["reorder"] = torch.tensor([2, 0, 3, 1], device=TORCH_DEVICE, dtype=torch.int32)
        return tensors
    if op == "equal_element_mask":
        rows, cols = int(p["rows"]), int(p["cols"])
        mat1 = _make_matrix(rows, cols, int(p["mat1_stride"]))
        mat2 = mat1.clone()
        mat2[1, 2] += 1.0
        return {"mat1": mat1, "mat2": mat2, "mask": _make_matrix(rows, cols, int(p["mask_stride"]), fill_zero=True)}
    if op == "set_mat_mat_div_mat":
        rows, cols = int(p["rows"]), int(p["cols"])
        c = _make_matrix(rows, cols, int(p["c_stride"]))
        c[0, 0] = 0.0
        return {"A": _make_matrix(rows, cols, int(p["a_stride"])), "B": _make_matrix(rows, cols, int(p["b_stride"])), "C": c, "dst": _make_matrix(rows, cols, int(p["dst_stride"]), fill_zero=True)}
    if op == "apply_mask":
        rows = int(p["rows"])
        cols = int(p["cols"])
        stride = int(p["stride"])
        return {
            "mat": _make_matrix(rows, cols, stride),
            "mask": torch.randint(0, 2, (rows, cols), device=TORCH_DEVICE, dtype=torch.int8),
        }
    if op == "sum_column_ranges":
        rows = int(p["rows"])
        cols = int(p["cols"])
        stride = int(p["stride"])
        src_rows = int(p["src_rows"])
        src_cols = int(p["src_cols"])
        src_stride = int(p["src_stride"])
        indices = torch.tensor([0, 3, 2, 5, 1, 7, 4, 9, 0, 6], device=TORCH_DEVICE, dtype=torch.int32)
        return {
            "data": _make_matrix(rows, cols, stride, fill_zero=True),
            "src": _make_matrix(src_rows, src_cols, src_stride),
            "indices": indices,
        }
    raise ValueError(f"Unsupported op: {op}")


def run_operator(backend: str, **kwargs) -> torch.Tensor:
    if kwargs.get("op") == "splice" and "out_cols" not in kwargs:
        kwargs["out_cols"] = int(kwargs["in_cols"]) * int(kwargs["size"])
    if backend == "cuda":
        return _run_cuda(**kwargs)
    if backend == "triton":
        return _run_triton(**kwargs)
    raise ValueError(f"Unsupported backend: {backend}")


def make_l1_workspace(backend: str, **kwargs) -> dict[str, torch.Tensor]:
    """Keep output storage and native row-pointer ABI outside CUDA events."""
    del backend
    op = kwargs["op"]
    workspace: dict[str, torch.Tensor] = {}
    if op in {"vec_set_one", "sequence"}:
        workspace["out"] = kwargs["data"].clone()
    elif op in {"splice", "randomize"}:
        workspace["out"] = kwargs["y"].clone()
    elif op in {"vec_apply_ceiling", "vec_apply_floor"}:
        workspace["v"] = kwargs["v"].clone()
        workspace["count"] = kwargs["count"].clone()
    elif op in {"add_row_ranges", "add_to_rows", "copy_to_rows", "mul_rows"}:
        workspace["out"] = kwargs["data" if op == "add_row_ranges" else "dst"].clone()
    elif op == "equal_element_mask":
        workspace["out"] = kwargs["mask"].clone()
    elif op == "set_mat_mat_div_mat":
        workspace["out"] = kwargs["dst"].clone()
    elif op in {"apply_mask", "sum_column_ranges"}:
        workspace["out"] = kwargs["mat" if op == "apply_mask" else "data"].clone()

    if op == "copy_to_rows":
        output = workspace["out"]
        workspace["row_ptrs"] = torch.tensor(
            [int(output[j].data_ptr()) for j in range(int(kwargs["rows"]))],
            dtype=torch.int64,
            device=output.device,
        )
    return workspace


def _workspace(kwargs: dict[str, Any], name: str, fallback: torch.Tensor) -> torch.Tensor:
    workspace = kwargs.get("_l1_workspace")
    if isinstance(workspace, dict) and name in workspace:
        return workspace[name]
    return fallback.clone()


def _run_triton(**kwargs) -> torch.Tensor:
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))

    from kernels.cudamatrix.vec_seq_ops import (
        apply_mask_triton,
        add_to_rows_triton,
        copy_to_rows_triton,
        equal_element_mask_triton,
        mul_rows_triton,
        randomize_triton,
        sequence_triton,
        set_mat_mat_div_mat_triton,
        splice_triton,
        sum_column_ranges_triton,
        vec_apply_ceiling_triton,
        vec_apply_floor_triton,
        add_row_ranges_triton,
        vec_set_one_triton,
    )

    op = kwargs["op"]
    if op == "vec_set_one":
        out = _workspace(kwargs, "out", kwargs["data"])
        vec_set_one_triton(out, int(kwargs["n"]))
        synchronize_runtime_device()
        return out.contiguous()
    if op == "sequence":
        out = _workspace(kwargs, "out", kwargs["data"])
        sequence_triton(out, int(kwargs["n"]), float(kwargs["base"]))
        synchronize_runtime_device()
        return out.contiguous()
    if op == "splice":
        out = _workspace(kwargs, "out", kwargs["y"])
        splice_triton(
            out,
            kwargs["x"],
            kwargs["off"],
            int(kwargs["out_rows"]),
            int(kwargs["out_cols"]),
            int(kwargs["out_stride"]),
            int(kwargs["in_rows"]),
            int(kwargs["in_cols"]),
            int(kwargs["in_stride"]),
        )
        synchronize_runtime_device()
        return out.contiguous()
    if op == "randomize":
        out = _workspace(kwargs, "out", kwargs["y"])
        randomize_triton(
            out,
            kwargs["x"],
            kwargs["copy_from"],
            int(kwargs["out_rows"]),
            int(kwargs["out_cols"]),
            int(kwargs["out_stride"]),
            int(kwargs["in_rows"]),
            int(kwargs["in_cols"]),
            int(kwargs["in_stride"]),
        )
        synchronize_runtime_device()
        return out.contiguous()
    if op == "vec_apply_ceiling":
        v = _workspace(kwargs, "v", kwargs["v"])
        count = _workspace(kwargs, "count", kwargs["count"])
        vec_apply_ceiling_triton(v, float(kwargs["ceiling_val"]), count, int(kwargs["dim"]))
        synchronize_runtime_device()
        return torch.cat([v.flatten(), count.flatten()])
    if op == "vec_apply_floor":
        v = _workspace(kwargs, "v", kwargs["v"])
        count = _workspace(kwargs, "count", kwargs["count"])
        vec_apply_floor_triton(v, float(kwargs["floor_val"]), count, int(kwargs["dim"]))
        synchronize_runtime_device()
        return torch.cat([v, count])
    if op == "add_row_ranges":
        out = _workspace(kwargs, "out", kwargs["data"])
        add_row_ranges_triton(out, int(kwargs["rows"]), int(kwargs["cols"]), int(kwargs["stride"]), kwargs["src"], int(kwargs["src_rows"]), int(kwargs["src_cols"]), int(kwargs["src_stride"]), kwargs["indices"])
        synchronize_runtime_device(); return out.contiguous()
    if op == "add_to_rows":
        out = _workspace(kwargs, "out", kwargs["dst"]); add_to_rows_triton(float(kwargs["alpha"]), out, kwargs["src"], kwargs["reorder"], int(kwargs["rows"]), int(kwargs["cols"]), int(kwargs["src_stride"]), int(kwargs["dst_stride"])); synchronize_runtime_device(); return out.contiguous()
    if op == "copy_to_rows":
        out = _workspace(kwargs, "out", kwargs["dst"]); copy_to_rows_triton(out, kwargs["src"], int(kwargs["rows"]), int(kwargs["cols"]), int(kwargs["src_stride"]), int(kwargs["dst_stride"])); synchronize_runtime_device(); return out.contiguous()
    if op == "equal_element_mask":
        out = _workspace(kwargs, "out", kwargs["mask"]); equal_element_mask_triton(kwargs["mat1"], kwargs["mat2"], out, int(kwargs["rows"]), int(kwargs["cols"]), int(kwargs["mat1_stride"]), int(kwargs["mat2_stride"]), int(kwargs["mask_stride"])); synchronize_runtime_device(); return out.contiguous()
    if op == "mul_rows":
        out = _workspace(kwargs, "out", kwargs["dst"]); mul_rows_triton(out, kwargs["src"], kwargs["reorder"], int(kwargs["rows"]), int(kwargs["cols"]), int(kwargs["dst_stride"]), int(kwargs["src_stride"])); synchronize_runtime_device(); return out.contiguous()
    if op == "set_mat_mat_div_mat":
        out = _workspace(kwargs, "out", kwargs["dst"]); set_mat_mat_div_mat_triton(kwargs["A"], kwargs["B"], kwargs["C"], out, int(kwargs["rows"]), int(kwargs["cols"]), int(kwargs["dst_stride"]), int(kwargs["a_stride"]), int(kwargs["b_stride"]), int(kwargs["c_stride"])); synchronize_runtime_device(); return out.contiguous()
    if op == "apply_mask":
        out = _workspace(kwargs, "out", kwargs["mat"])
        apply_mask_triton(out, kwargs["mask"], int(kwargs["rows"]), int(kwargs["cols"]), int(kwargs["stride"]), int(kwargs["stride"]))
        synchronize_runtime_device()
        return out.contiguous()
    if op == "sum_column_ranges":
        out = _workspace(kwargs, "out", kwargs["data"])
        sum_column_ranges_triton(
            out,
            int(kwargs["rows"]),
            int(kwargs["cols"]),
            int(kwargs["stride"]),
            kwargs["src"],
            int(kwargs["src_rows"]),
            int(kwargs["src_cols"]),
            int(kwargs["src_stride"]),
            kwargs["indices"],
        )
        synchronize_runtime_device()
        return out.contiguous()
    raise ValueError(f"Unsupported Triton op: {op}")


def _run_cuda(**kwargs) -> torch.Tensor:
    funcs = _load_cuda_functions()
    op = kwargs["op"]
    if op == "vec_set_one":
        out = _workspace(kwargs, "out", kwargs["data"])
        funcs["vec_set_one"]((int(kwargs["n"]) + 255) // 256, 256, _ptr(out), int(kwargs["n"]))
        synchronize_runtime_device()
        return out.contiguous()
    if op == "sequence":
        out = _workspace(kwargs, "out", kwargs["data"])
        funcs["sequence"](
            dim3((int(kwargs["n"]) + 255) // 256, 1, 1),
            dim3(256, 1, 1),
            _ptr(out),
            int(kwargs["n"]),
            float(kwargs["base"]),
        )
        synchronize_runtime_device()
        return out.contiguous()
    if op == "splice":
        out = _workspace(kwargs, "out", kwargs["y"])
        funcs["splice"](
            dim3((int(kwargs["out_cols"]) + 31) // 32, (int(kwargs["out_rows"]) + 31) // 32, 1),
            dim3(32, 32, 1),
            _ptr(out),
            _ptr(kwargs["x"]),
            _ptr(kwargs["off"]),
            MatrixDim(int(kwargs["out_rows"]), int(kwargs["out_cols"]), int(kwargs["out_stride"])),
            MatrixDim(int(kwargs["in_rows"]), int(kwargs["in_cols"]), int(kwargs["in_stride"])),
        )
        synchronize_runtime_device()
        return out.contiguous()
    if op == "randomize":
        out = _workspace(kwargs, "out", kwargs["y"])
        funcs["randomize"](
            dim3((int(kwargs["out_cols"]) + 31) // 32, (int(kwargs["out_rows"]) + 31) // 32, 1),
            dim3(32, 32, 1),
            _ptr(out),
            _ptr(kwargs["x"]),
            _ptr(kwargs["copy_from"]),
            MatrixDim(int(kwargs["out_rows"]), int(kwargs["out_cols"]), int(kwargs["out_stride"])),
            MatrixDim(int(kwargs["in_rows"]), int(kwargs["in_cols"]), int(kwargs["in_stride"])),
        )
        synchronize_runtime_device()
        return out.contiguous()
    if op == "vec_apply_ceiling":
        v = _workspace(kwargs, "v", kwargs["v"])
        count = _workspace(kwargs, "count", kwargs["count"])
        funcs["vec_apply_ceiling"](1, 256, _ptr(v), float(kwargs["ceiling_val"]), _ptr(count), int(kwargs["dim"]),)
        synchronize_runtime_device()
        return torch.cat([v.flatten(), count.flatten()])
    if op == "vec_apply_floor":
        v = _workspace(kwargs, "v", kwargs["v"])
        count = _workspace(kwargs, "count", kwargs["count"])
        funcs["vec_apply_floor"](1, 256, _ptr(v), float(kwargs["floor_val"]), _ptr(count), int(kwargs["dim"]))
        synchronize_runtime_device(); return torch.cat([v, count])
    if op == "add_row_ranges":
        out = _workspace(kwargs, "out", kwargs["data"])
        funcs["add_row_ranges"](
            dim3((int(kwargs["cols"]) + 31) // 32, (int(kwargs["rows"]) + 31) // 32, 1), dim3(32, 32, 1),
            _ptr(out), MatrixDim(int(kwargs["rows"]), int(kwargs["cols"]), int(kwargs["stride"])),
            _ptr(kwargs["src"]), MatrixDim(int(kwargs["src_rows"]), int(kwargs["src_cols"]), int(kwargs["src_stride"])),
            _ptr(kwargs["indices"]),
        )
        synchronize_runtime_device(); return out.contiguous()
    if op == "add_to_rows":
        out = _workspace(kwargs, "out", kwargs["dst"])
        funcs["add_to_rows"](
            dim3((int(kwargs["cols"]) + 31) // 32, (int(kwargs["rows"]) + 31) // 32, 1), dim3(32, 32, 1),
            float(kwargs["alpha"]), _ptr(out), _ptr(kwargs["src"]), _ptr(kwargs["reorder"]),
            MatrixDim(int(kwargs["rows"]), int(kwargs["cols"]), int(kwargs["src_stride"])), int(kwargs["dst_stride"]),
        )
        synchronize_runtime_device(); return out.contiguous()
    if op == "copy_to_rows":
        out = _workspace(kwargs, "out", kwargs["dst"])
        funcs["copy_to_rows"](
            dim3((int(kwargs["cols"]) + 31) // 32, (int(kwargs["rows"]) + 31) // 32, 1), dim3(32, 32, 1),
            _ptr(kwargs["_l1_workspace"]["row_ptrs"] if "_l1_workspace" in kwargs else _row_pointer_array(out)),
            _ptr(kwargs["src"]), MatrixDim(int(kwargs["rows"]), int(kwargs["cols"]), int(kwargs["src_stride"])),
        )
        synchronize_runtime_device(); return out.contiguous()
    if op == "equal_element_mask":
        out = _workspace(kwargs, "out", kwargs["mask"])
        funcs["equal_element_mask"](
            dim3((int(kwargs["cols"]) + 31) // 32, (int(kwargs["rows"]) + 31) // 32, 1), dim3(32, 32, 1),
            _ptr(kwargs["mat1"]), _ptr(kwargs["mat2"]), _ptr(out),
            MatrixDim(int(kwargs["rows"]), int(kwargs["cols"]), int(kwargs["mat1_stride"])),
            int(kwargs["mat2_stride"]), int(kwargs["mask_stride"]),
        )
        synchronize_runtime_device(); return out.contiguous()
    if op == "mul_rows":
        out = _workspace(kwargs, "out", kwargs["dst"])
        funcs["mul_rows"](
            dim3((int(kwargs["cols"]) + 31) // 32, (int(kwargs["rows"]) + 31) // 32, 1), dim3(32, 32, 1),
            _ptr(out), _ptr(kwargs["src"]), _ptr(kwargs["reorder"]),
            MatrixDim(int(kwargs["rows"]), int(kwargs["cols"]), int(kwargs["dst_stride"])), int(kwargs["src_stride"]),
        )
        synchronize_runtime_device(); return out.contiguous()
    if op == "set_mat_mat_div_mat":
        out = _workspace(kwargs, "out", kwargs["dst"])
        funcs["set_mat_mat_div_mat"](
            dim3((int(kwargs["cols"]) + 31) // 32, (int(kwargs["rows"]) + 31) // 32, 1), dim3(32, 32, 1),
            _ptr(kwargs["A"]), _ptr(kwargs["B"]), _ptr(kwargs["C"]), _ptr(out),
            MatrixDim(int(kwargs["rows"]), int(kwargs["cols"]), int(kwargs["dst_stride"])),
            int(kwargs["a_stride"]), int(kwargs["b_stride"]), int(kwargs["c_stride"]),
        )
        synchronize_runtime_device(); return out.contiguous()
    if op == "apply_mask":
        out = _workspace(kwargs, "out", kwargs["mat"])
        funcs["apply_mask"](
            dim3((int(kwargs["cols"]) + 31) // 32, (int(kwargs["rows"]) + 31) // 32, 1), dim3(32, 32, 1),
            _ptr(out), _ptr(kwargs["mask"]),
            MatrixDim(int(kwargs["rows"]), int(kwargs["cols"]), int(kwargs["stride"])),
            MatrixDim(int(kwargs["rows"]), int(kwargs["cols"]), int(kwargs["stride"])),
        )
        synchronize_runtime_device()
        return out.contiguous()
    if op == "sum_column_ranges":
        out = _workspace(kwargs, "out", kwargs["data"])
        funcs["sum_column_ranges"](
            dim3((int(kwargs["cols"]) + 31) // 32, (int(kwargs["rows"]) + 31) // 32, 1), dim3(32, 32, 1),
            _ptr(out),
            MatrixDim(int(kwargs["rows"]), int(kwargs["cols"]), int(kwargs["stride"])),
            _ptr(kwargs["src"]),
            MatrixDim(int(kwargs["src_rows"]), int(kwargs["src_cols"]), int(kwargs["src_stride"])),
            _ptr(kwargs["indices"]),
        )
        synchronize_runtime_device()
        return out.contiguous()
    raise ValueError(f"Unsupported CUDA op: {op}")


def _make_matrix(rows: int, cols: int, stride: int, *, fill_zero: bool = False) -> torch.Tensor:
    if stride < cols:
        raise ValueError(f"stride ({stride}) must be >= cols ({cols})")
    storage = torch.zeros(rows * stride, device=TORCH_DEVICE, dtype=torch.float32)
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
    if not fill_zero:
        view.copy_(torch.randn(rows, cols, device=TORCH_DEVICE, dtype=torch.float32))
    return view


def _ptr(tensor: torch.Tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(tensor.data_ptr())


def _row_pointer_array(matrix: torch.Tensor) -> torch.Tensor:
    return torch.tensor(
        [int(matrix[j].data_ptr()) for j in range(matrix.shape[0])],
        dtype=torch.int64,
        device=matrix.device,
    )


_CUDA_FUNCS = None


def _load_cuda_functions() -> dict[str, ctypes._CFuncPtr]:
    global _CUDA_FUNCS
    if _CUDA_FUNCS is not None:
        return _CUDA_FUNCS
    ensure_cuda()
    lib = load_public_library("public.cudamatrix")
    _CUDA_FUNCS = {
        "vec_set_one": _bind(lib.cudaF_one, [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int]),
        "sequence": _bind(lib.cuda_float_sequence, [dim3, dim3, ctypes.c_void_p, ctypes.c_int, ctypes.c_float]),
        "splice": _bind(lib.cudaF_splice, [dim3, dim3, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, MatrixDim, MatrixDim]),
        "randomize": _bind(lib.cudaF_randomize, [dim3, dim3, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, MatrixDim, MatrixDim]),
        "vec_apply_ceiling": _bind(lib.cudaF_vec_apply_ceiling, [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_float, ctypes.c_void_p, ctypes.c_int]),
        "vec_apply_floor": _bind(lib.cudaF_vec_apply_floor, [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_float, ctypes.c_void_p, ctypes.c_int]),
        "add_row_ranges": _bind(lib.cudaF_add_row_ranges, [dim3, dim3, ctypes.c_void_p, MatrixDim, ctypes.c_void_p, MatrixDim, ctypes.c_void_p]),
        "add_to_rows": _bind(lib.cudaF_add_to_rows, [dim3, dim3, ctypes.c_float, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, MatrixDim, ctypes.c_int]),
        "copy_to_rows": _bind(lib.cudaF_copy_to_rows_direct, [dim3, dim3, ctypes.c_void_p, ctypes.c_void_p, MatrixDim]),
        "equal_element_mask": _bind(lib.cudaF_equal_element_mask, [dim3, dim3, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, MatrixDim, ctypes.c_int, ctypes.c_int]),
        "mul_rows": _bind(lib.cudaF_mul_rows, [dim3, dim3, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, MatrixDim, ctypes.c_int]),
        "set_mat_mat_div_mat": _bind(lib.cudaF_set_mat_mat_div_mat, [dim3, dim3, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, MatrixDim, ctypes.c_int, ctypes.c_int, ctypes.c_int]),
        # This legacy definition was emitted with C++ linkage even though its
        # declaration is in the C ABI header.
        "apply_mask": _bind(getattr(lib, "_Z16cudaF_apply_mask4dim3S_PfPKc10MatrixDim_S3_"), [dim3, dim3, ctypes.c_void_p, ctypes.c_void_p, MatrixDim, MatrixDim]),
        "sum_column_ranges": _bind(lib.cudaF_sum_column_ranges, [dim3, dim3, ctypes.c_void_p, MatrixDim, ctypes.c_void_p, MatrixDim, ctypes.c_void_p]),
    }
    return _CUDA_FUNCS


def _bind(func: ctypes._CFuncPtr, argtypes: list[object]) -> ctypes._CFuncPtr:
    func.argtypes = argtypes
    func.restype = None
    return func
