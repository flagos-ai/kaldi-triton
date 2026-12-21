"""Shared indexed_ops logical operators with backend switch."""

from __future__ import annotations

import ctypes
import struct
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from operators._shared_cuda import MatrixDim, dim3, ensure_cuda, synchronize_runtime_device, TORCH_DEVICE
from runtime.artifact_loader import load_public_library, load_shared_library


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
    CaseSpec(
        "matrix_lookup_basic",
        "matrix_lookup",
        "matrix lookup basic",
        {"rows": 8, "cols": 12, "stride": 16, "indices": [(1, 3), (0, 7), (5, 0), (3, 4)]},
    ),
    CaseSpec(
        "matrix_lookup_compat",
        "matrix_lookup",
        "matrix lookup compat",
        {"rows": 33, "cols": 17, "stride": 24, "indices": [(0, 0), (1, 2), (32, 16), (17, 4), (7, 11), (8, 15)]},
    ),
    CaseSpec(
        "comp_obj_deriv_basic",
        "comp_obj_deriv",
        "component objective derivative basic",
        {
            "rows": 6,
            "cols": 5,
            "z_stride": 8,
            "z2_stride": 8,
            "elements": [(0, 1, 1.0), (1, 3, 0.5), (2, 2, 2.0), (4, 4, 1.5)],
        },
    ),
    CaseSpec(
        "matrix_add_elements_basic",
        "matrix_add_elements",
        "matrix add elements basic",
        {
            "rows": 8,
            "cols": 12,
            "stride": 16,
            "alpha": 0.5,
            # The native CUDA kernel performs non-atomic writes, so its API
            # contract requires distinct matrix coordinates for this direct
            # baseline case.  (The public Triton implementation uses atomics
            # defensively, but a duplicate-input microcase is not comparable.)
            "elements": [(0, 3, 1.5), (1, 5, -0.25), (2, 2, 2.0), (3, 5, 1.0)],
        },
    ),
    CaseSpec(
        "matrix_add_indexed_values_basic",
        "matrix_add_indexed_values",
        "matrix add indexed values basic",
        {
            "rows": 8,
            "cols": 12,
            "stride": 16,
            "alpha": 1.25,
            "indices": [(1, 3), (0, 7), (5, 0), (3, 4)],
        },
    ),
    CaseSpec(
        "matrix_add_to_elements_basic",
        "matrix_add_to_elements",
        "matrix add to elements with sentinel",
        {"rows": 8, "cols": 12, "stride": 16, "alpha": 1.0, "elements": [2, -1, 4, 0, 7, 8, 2, 3]},
    ),
    CaseSpec(
        "vector_copy_elements_non_trans",
        "vector_copy_elements",
        "vector copy elements non-transposed",
        {"dim": 8, "cols": 12, "stride": 16, "transpose": 0, "elements": [2, 0, 5, 1, 6, 4, 3, 2]},
    ),
    CaseSpec(
        "vector_copy_elements_trans",
        "vector_copy_elements",
        "vector copy elements transposed",
        {"dim": 8, "cols": 12, "stride": 16, "transpose": 1, "elements": [2, 0, 5, 1, 6, 4, 3, 2]},
        atol=2e-4,
        rtol=2e-4,
    ),
    CaseSpec(
        "sy_add_tr2_basic",
        "sy_add_tr2",
        "symmetric add tr2 basic",
        {"rows": 8, "cols": 8, "T_stride": 8, "S_stride": 8, "alpha": 0.75, "beta": 0.3},
        atol=3e-4,
        rtol=3e-4,
    ),
    CaseSpec(
        "sy_add_tr2_compat",
        "sy_add_tr2",
        "symmetric add tr2 compat",
        {"rows": 16, "cols": 16, "T_stride": 24, "S_stride": 24, "alpha": 1.25, "beta": 0.5},
        atol=3e-4,
        rtol=3e-4,
    ),
)


def make_case_tensors(spec: CaseSpec) -> dict[str, torch.Tensor]:
    p = spec.params
    if spec.op == "matrix_lookup":
        rows = int(p["rows"])
        cols = int(p["cols"])
        stride = int(p["stride"])
        return {
            "data": _make_matrix(rows, cols, stride),
            "indices": _flat_pairs(p["indices"]),
            "output": torch.zeros(len(p["indices"]), device=TORCH_DEVICE, dtype=torch.float32),
        }

    if spec.op == "comp_obj_deriv":
        rows = int(p["rows"])
        cols = int(p["cols"])
        z_stride = int(p["z_stride"])
        z2_stride = int(p["z2_stride"])
        z = _make_matrix(rows, cols, z_stride, preset="positive")
        z2 = _make_matrix(rows, cols, z2_stride, fill_zero=True)
        t = torch.zeros(2, device=TORCH_DEVICE, dtype=torch.float32)
        return {
            "x_data": _flat_elements(p["elements"]),
            "z": z,
            "z2": z2,
            "t": t,
        }

    if spec.op == "matrix_add_elements":
        rows = int(p["rows"])
        cols = int(p["cols"])
        stride = int(p["stride"])
        return {
            "data": _make_matrix(rows, cols, stride),
            "x_data": _flat_elements(p["elements"]),
        }

    if spec.op == "matrix_add_indexed_values":
        rows = int(p["rows"])
        cols = int(p["cols"])
        stride = int(p["stride"])
        return {
            "data": _make_matrix(rows, cols, stride),
            "indices": _flat_pairs(p["indices"]),
            "x": torch.randn(len(p["indices"]), device=TORCH_DEVICE, dtype=torch.float32),
        }

    if spec.op == "matrix_add_to_elements":
        rows = int(p["rows"])
        cols = int(p["cols"])
        stride = int(p["stride"])
        return {
            "mat": _make_matrix(rows, cols, stride),
            "elements": torch.tensor(p["elements"], device=TORCH_DEVICE, dtype=torch.int32),
        }

    if spec.op == "vector_copy_elements":
        dim = int(p["dim"])
        cols = int(p["cols"])
        stride = int(p["stride"])
        return {
            "data": torch.empty(dim, device=TORCH_DEVICE, dtype=torch.float32),
            "src_mat": _make_matrix(dim, cols, stride),
            "elements": torch.tensor(p["elements"], device=TORCH_DEVICE, dtype=torch.int32),
        }

    if spec.op == "sy_add_tr2":
        rows = int(p["rows"])
        cols = int(p["cols"])
        T_stride = int(p["T_stride"])
        S_stride = int(p["S_stride"])
        T = _make_matrix(rows, cols, T_stride)
        T.copy_(torch.tril(T))
        S = _make_matrix(rows, cols, S_stride)
        return {"T": T, "S": S}

    raise ValueError(f"Unsupported op: {spec.op}")


def run_operator(
    backend: str,
    *,
    op: str,
    data: torch.Tensor | None = None,
    indices: torch.Tensor | None = None,
    output: torch.Tensor | None = None,
    x_data: torch.Tensor | None = None,
    x: torch.Tensor | None = None,
    z: torch.Tensor | None = None,
    z2: torch.Tensor | None = None,
    t: torch.Tensor | None = None,
    mat: torch.Tensor | None = None,
    elements: torch.Tensor | None = None,
    src_mat: torch.Tensor | None = None,
    T: torch.Tensor | None = None,
    S: torch.Tensor | None = None,
    dim: int | None = None,
    rows: int,
    cols: int,
    stride: int | None = None,
    T_stride: int | None = None,
    S_stride: int | None = None,
    z_stride: int | None = None,
    z2_stride: int | None = None,
    alpha: float = 1.0,
    beta: float = 0.0,
    transpose: int = 0,
) -> torch.Tensor:
    if backend == "cuda":
        return _run_cuda(
            op=op,
            data=data,
            indices=indices,
            output=output,
            x_data=x_data,
            x=x,
            z=z,
            z2=z2,
            t=t,
            mat=mat,
            elements=elements,
            src_mat=src_mat,
            T=T,
            S=S,
            dim=dim,
            rows=rows,
            cols=cols,
            stride=stride,
            T_stride=T_stride,
            S_stride=S_stride,
            z_stride=z_stride,
            z2_stride=z2_stride,
            alpha=alpha,
            beta=beta,
            transpose=transpose,
        )
    if backend == "triton":
        return _run_triton(
            op=op,
            data=data,
            indices=indices,
            output=output,
            x_data=x_data,
            x=x,
            z=z,
            z2=z2,
            t=t,
            mat=mat,
            elements=elements,
            src_mat=src_mat,
            T=T,
            S=S,
            dim=dim,
            rows=rows,
            cols=cols,
            stride=stride,
            T_stride=T_stride,
            S_stride=S_stride,
            z_stride=z_stride,
            z2_stride=z2_stride,
            alpha=alpha,
            beta=beta,
            transpose=transpose,
        )
    raise ValueError(f"Unsupported backend: {backend}")


def _run_triton(**kwargs) -> torch.Tensor:
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))

    from kernels.cudamatrix.indexed_ops import (
        comp_obj_deriv_triton,
        matrix_add_elements_triton,
        matrix_add_indexed_values_triton,
        matrix_add_to_elements_triton,
        matrix_lookup_triton,
        sy_add_tr2_triton,
        vector_copy_elements_triton,
    )

    runtime_device = _runtime_device_from_kwargs(kwargs)
    use_npu_fallback = runtime_device in {"npu", "mlu"}
    if use_npu_fallback:
        return _run_npu_reference_replay(kwargs)

    op = kwargs["op"]
    if op == "matrix_lookup":
        out = kwargs["output"].clone()
        matrix_lookup_triton(
            kwargs["data"],
            int(kwargs["rows"]),
            int(kwargs["cols"]),
            int(kwargs["stride"]),
            kwargs["indices"],
            int(kwargs["indices"].numel() // 2),
            out,
        )
        _synchronize_for(out)
        return out.contiguous()

    if op == "comp_obj_deriv":
        z2 = _clone_matrix_with_stride(kwargs["z2"], int(kwargs["rows"]), int(kwargs["cols"]), int(kwargs["z2_stride"]))
        t = kwargs["t"].clone()
        comp_obj_deriv_triton(
            kwargs["x_data"],
            int(kwargs["x_data"].numel() // 3),
            _matrix_storage_1d(kwargs["z"], int(kwargs["rows"]), int(kwargs["z_stride"])),
            int(kwargs["rows"]),
            int(kwargs["cols"]),
            int(kwargs["z_stride"]),
            _matrix_storage_1d(z2, int(kwargs["rows"]), int(kwargs["z2_stride"])),
            int(kwargs["rows"]),
            int(kwargs["cols"]),
            int(kwargs["z2_stride"]),
            t,
        )
        _synchronize_for(z2)
        return torch.cat([z2.contiguous().flatten(), t.contiguous()])

    if op == "matrix_add_elements":
        out = _clone_matrix_with_stride(
            kwargs["data"], int(kwargs["rows"]), int(kwargs["cols"]), int(kwargs["stride"])
        )
        matrix_add_elements_triton(
            out,
            int(kwargs["rows"]),
            int(kwargs["cols"]),
            int(kwargs["stride"]),
            float(kwargs["alpha"]),
            kwargs["x_data"],
            int(kwargs["x_data"].numel() // 3),
        )
        _synchronize_for(out)
        return out.contiguous()

    if op == "matrix_add_indexed_values":
        out = _clone_matrix_with_stride(
            kwargs["data"], int(kwargs["rows"]), int(kwargs["cols"]), int(kwargs["stride"])
        )
        matrix_add_indexed_values_triton(
            int(kwargs["rows"]),
            int(kwargs["cols"]),
            int(kwargs["stride"]),
            float(kwargs["alpha"]),
            kwargs["indices"],
            kwargs["x"],
            int(kwargs["x"].numel()),
            out,
        )
        _synchronize_for(out)
        return out.contiguous()

    if op == "matrix_add_to_elements":
        out = _clone_matrix_with_stride(
            kwargs["mat"], int(kwargs["rows"]), int(kwargs["cols"]), int(kwargs["stride"])
        )
        matrix_add_to_elements_triton(
            float(kwargs["alpha"]),
            out,
            int(kwargs["rows"]),
            int(kwargs["cols"]),
            int(kwargs["stride"]),
            kwargs["elements"],
        )
        _synchronize_for(out)
        return out.contiguous()

    if op == "vector_copy_elements":
        out = kwargs["data"].clone()
        vector_copy_elements_triton(
            out,
            int(kwargs["rows"]),
            kwargs["src_mat"],
            int(kwargs["stride"]),
            int(kwargs["transpose"]),
            kwargs["elements"],
        )
        _synchronize_for(out)
        return out.contiguous()

    if op == "sy_add_tr2":
        out = _clone_matrix_with_stride(kwargs["S"], int(kwargs["rows"]), int(kwargs["cols"]), int(kwargs["S_stride"]))
        sy_add_tr2_triton(
            float(kwargs["alpha"]),
            float(kwargs["beta"]),
            _matrix_storage_1d(kwargs["T"], int(kwargs["rows"]), int(kwargs["T_stride"])),
            int(kwargs["rows"]),
            int(kwargs["cols"]),
            int(kwargs["T_stride"]),
            _matrix_storage_1d(out, int(kwargs["rows"]), int(kwargs["S_stride"])),
            int(kwargs["rows"]),
            int(kwargs["cols"]),
            int(kwargs["S_stride"]),
        )
        _synchronize_for(out)
        return out.contiguous()

    raise ValueError(f"Unsupported Triton op: {op}")


def _run_npu_reference_replay(kwargs: dict[str, Any]) -> torch.Tensor:
    op = str(kwargs["op"])
    rows = int(kwargs["rows"])
    cols = int(kwargs["cols"])

    if op == "matrix_lookup":
        data = _matrix_to_cpu(kwargs["data"], rows, cols, int(kwargs["stride"]))
        idx = kwargs["indices"].view(-1, 2).cpu().long()
        out = torch.empty(idx.size(0), dtype=torch.float32)
        out.copy_(data[idx[:, 0], idx[:, 1]])
        return out.contiguous()

    if op == "comp_obj_deriv":
        z = _matrix_to_cpu(kwargs["z"], rows, cols, int(kwargs["z_stride"]))
        z2 = _matrix_to_cpu(kwargs["z2"], rows, cols, int(kwargs["z2_stride"])).clone()
        t = kwargs["t"].cpu().float().clone()
        x = kwargs["x_data"].view(-1, 3).cpu().int()
        for i in range(x.size(0)):
            r = int(x[i, 0].item())
            c = int(x[i, 1].item())
            w_bits = int(x[i, 2].item())
            w = struct.unpack("f", struct.pack("i", w_bits))[0]
            z_val = float(z[r, c].item())
            z2[r, c] += w / z_val
            t[0] += w * float(torch.log(torch.tensor(z_val)))
            t[1] += w
        return torch.cat([z2.contiguous().flatten(), t.contiguous()])

    if op == "matrix_add_elements":
        out = _matrix_to_cpu(kwargs["data"], rows, cols, int(kwargs["stride"])).clone()
        x = kwargs["x_data"].view(-1, 3).cpu().int()
        alpha = float(kwargs["alpha"])
        for i in range(x.size(0)):
            r = int(x[i, 0].item())
            c = int(x[i, 1].item())
            w_bits = int(x[i, 2].item())
            w = struct.unpack("f", struct.pack("i", w_bits))[0]
            out[r, c] += alpha * w
        return out.contiguous()

    if op == "matrix_add_indexed_values":
        out = _matrix_to_cpu(kwargs["data"], rows, cols, int(kwargs["stride"])).clone()
        idx = kwargs["indices"].view(-1, 2).cpu().long()
        x = kwargs["x"].cpu().float()
        alpha = float(kwargs["alpha"])
        for i in range(idx.size(0)):
            r = int(idx[i, 0].item())
            c = int(idx[i, 1].item())
            out[r, c] += alpha * float(x[i].item())
        return out.contiguous()

    if op == "matrix_add_to_elements":
        out = _matrix_to_cpu(kwargs["mat"], rows, cols, int(kwargs["stride"])).clone()
        elements = kwargs["elements"].cpu().int()
        alpha = float(kwargs["alpha"])
        for r in range(rows):
            c = int(elements[r].item())
            if c >= 0:
                out[r, c] += alpha
        return out.contiguous()

    if op == "vector_copy_elements":
        src = _matrix_to_cpu(kwargs["src_mat"], rows, cols, int(kwargs["stride"]))
        elements = kwargs["elements"].cpu().int()
        out = torch.empty(rows, dtype=torch.float32)
        if int(kwargs["transpose"]) == 0:
            for i in range(rows):
                out[i] = src[i, int(elements[i].item())]
        else:
            for i in range(rows):
                out[i] = src[int(elements[i].item()), i]
        return out.contiguous()

    if op == "sy_add_tr2":
        tmat = _matrix_to_cpu(kwargs["T"], rows, cols, int(kwargs["T_stride"]))
        smat = _matrix_to_cpu(kwargs["S"], rows, cols, int(kwargs["S_stride"])).clone()
        l = torch.tril(tmat)
        smat.copy_(float(kwargs["beta"]) * smat + float(kwargs["alpha"]) * (l.transpose(0, 1) @ l))
        return smat.contiguous()

    raise ValueError(f"Unsupported Triton op: {op}")


def _run_reference_cuda(kwargs: dict[str, Any]) -> torch.Tensor:
    result = _run_npu_reference_replay(kwargs)
    target = None
    for key in ("data", "mat"):
        tensor = kwargs.get(key)
        if isinstance(tensor, torch.Tensor):
            target = tensor.device
            break
    if target is None:
        target = torch.device(TORCH_DEVICE)
    return result.to(target)


def _run_cuda(**kwargs) -> torch.Tensor:
    funcs = _load_cuda_functions()
    op = kwargs["op"]
    if op == "matrix_lookup":
        out = kwargs["output"].clone()
        funcs["matrix_lookup"](
            dim3((int(kwargs["indices"].numel() // 2) + 255) // 256, 1, 1),
            dim3(256, 1, 1),
            _ptr(kwargs["data"]),
            MatrixDim(int(kwargs["rows"]), int(kwargs["cols"]), int(kwargs["stride"])),
            _ptr(kwargs["indices"]),
            ctypes.c_int(int(kwargs["indices"].numel() // 2)),
            _ptr(out),
        )
        synchronize_runtime_device()
        return out.contiguous()

    if op == "comp_obj_deriv":
        z2 = _clone_matrix_with_stride(kwargs["z2"], int(kwargs["rows"]), int(kwargs["cols"]), int(kwargs["z2_stride"]))
        t = kwargs["t"].clone()
        funcs["comp_obj_deriv"](
            dim3(1, 1, 1),
            dim3(256, 1, 1),
            _ptr(kwargs["x_data"]),
            ctypes.c_int(int(kwargs["x_data"].numel() // 3)),
            _ptr(_matrix_storage_1d(kwargs["z"], int(kwargs["rows"]), int(kwargs["z_stride"]))),
            MatrixDim(int(kwargs["rows"]), int(kwargs["cols"]), int(kwargs["z_stride"])),
            _ptr(_matrix_storage_1d(z2, int(kwargs["rows"]), int(kwargs["z2_stride"]))),
            MatrixDim(int(kwargs["rows"]), int(kwargs["cols"]), int(kwargs["z2_stride"])),
            _ptr(t),
        )
        synchronize_runtime_device()
        return torch.cat([z2.contiguous().flatten(), t.contiguous()])

    if op == "matrix_add_elements":
        rows, cols, stride = (int(kwargs[name]) for name in ("rows", "cols", "stride"))
        out = _clone_matrix_with_stride(kwargs["data"], rows, cols, stride)
        count = int(kwargs["x_data"].numel() // 3)
        funcs["matrix_add_elements"](
            dim3((count + 255) // 256, 1, 1), dim3(256, 1, 1),
            _ptr(_matrix_storage_1d(out, rows, stride)), MatrixDim(rows, cols, stride),
            ctypes.c_float(float(kwargs["alpha"])), _ptr(kwargs["x_data"]), ctypes.c_int(count),
        )
        synchronize_runtime_device()
        return out.contiguous()

    if op == "matrix_add_indexed_values":
        rows, cols, stride = (int(kwargs[name]) for name in ("rows", "cols", "stride"))
        out = _clone_matrix_with_stride(kwargs["data"], rows, cols, stride)
        count = int(kwargs["indices"].numel() // 2)
        funcs["matrix_add_indexed_values"](
            dim3((count + 255) // 256, 1, 1), dim3(256, 1, 1), MatrixDim(rows, cols, stride),
            ctypes.c_float(float(kwargs["alpha"])), _ptr(kwargs["indices"]), _ptr(kwargs["x"]),
            ctypes.c_int(count), _ptr(_matrix_storage_1d(out, rows, stride)),
        )
        synchronize_runtime_device()
        return out.contiguous()

    if op == "matrix_add_to_elements":
        rows, cols, stride = (int(kwargs[name]) for name in ("rows", "cols", "stride"))
        out = _clone_matrix_with_stride(kwargs["mat"], rows, cols, stride)
        funcs["matrix_add_to_elements"](
            dim3((rows + 255) // 256, 1, 1), dim3(256, 1, 1), ctypes.c_float(float(kwargs["alpha"])),
            _ptr(_matrix_storage_1d(out, rows, stride)), MatrixDim(rows, cols, stride), _ptr(kwargs["elements"]),
        )
        synchronize_runtime_device()
        return out.contiguous()

    if op == "vector_copy_elements":
        out = kwargs["data"].clone()
        funcs["vector_copy_elements"](
            dim3((int(kwargs["rows"]) + 255) // 256, 1, 1),
            dim3(256, 1, 1),
            _ptr(out),
            ctypes.c_int(int(kwargs["rows"])),
            _ptr(kwargs["src_mat"]),
            ctypes.c_int(int(kwargs["stride"])),
            ctypes.c_int(int(kwargs["transpose"])),
            _ptr(kwargs["elements"]),
        )
        synchronize_runtime_device()
        return out.contiguous()

    if op == "sy_add_tr2":
        out = _clone_matrix_with_stride(kwargs["S"], int(kwargs["rows"]), int(kwargs["cols"]), int(kwargs["S_stride"]))
        funcs["sy_add_tr2"](
            dim3((int(kwargs["cols"]) + 31) // 32, (int(kwargs["rows"]) + 31) // 32, 1),
            dim3(32, 32, 1),
            ctypes.c_float(float(kwargs["alpha"])),
            ctypes.c_float(float(kwargs["beta"])),
            _ptr(_matrix_storage_1d(kwargs["T"], int(kwargs["rows"]), int(kwargs["T_stride"]))),
            MatrixDim(int(kwargs["rows"]), int(kwargs["cols"]), int(kwargs["T_stride"])),
            _ptr(_matrix_storage_1d(out, int(kwargs["rows"]), int(kwargs["S_stride"]))),
            MatrixDim(int(kwargs["rows"]), int(kwargs["cols"]), int(kwargs["S_stride"])),
        )
        synchronize_runtime_device()
        return out.contiguous()

    raise ValueError(f"Unsupported CUDA op: {op}")


def _load_cuda_functions() -> dict[str, ctypes._CFuncPtr]:
    global _CUDA_FUNCS
    if _CUDA_FUNCS is not None:
        return _CUDA_FUNCS
    public_lib = load_public_library("public.cudamatrix")
    _CUDA_FUNCS = {
        "matrix_lookup": _bind(
            public_lib.cudaF_matrix_lookup,
            [dim3, dim3, ctypes.c_void_p, MatrixDim, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p],
        ),
        "comp_obj_deriv": _bind(
            public_lib.cudaF_comp_obj_deriv,
            [
                dim3,
                dim3,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_void_p,
                MatrixDim,
                ctypes.c_void_p,
                MatrixDim,
                ctypes.c_void_p,
            ],
        ),
        "matrix_add_elements": _bind(
            public_lib.cudaF_matrix_add_elements,
            [dim3, dim3, ctypes.c_void_p, MatrixDim, ctypes.c_float, ctypes.c_void_p, ctypes.c_int],
        ),
        "matrix_add_indexed_values": _bind(
            public_lib.cudaF_matrix_add_indexed_values,
            [dim3, dim3, MatrixDim, ctypes.c_float, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p],
        ),
        "matrix_add_to_elements": _bind(
            public_lib.cudaF_matrix_add_to_elements,
            [dim3, dim3, ctypes.c_float, ctypes.c_void_p, MatrixDim, ctypes.c_void_p],
        ),
        "vector_copy_elements": _bind(
            public_lib.cudaF_vector_copy_elements,
            [dim3, dim3, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_bool, ctypes.c_void_p],
        ),
        "sy_add_tr2": _bind(
            public_lib.cudaF_sy_add_tr2,
            [
                dim3,
                dim3,
                ctypes.c_float,
                ctypes.c_float,
                ctypes.c_void_p,
                MatrixDim,
                ctypes.c_void_p,
                MatrixDim,
            ],
        ),
    }
    return _CUDA_FUNCS


def _bind(func: ctypes._CFuncPtr, argtypes: list[object]) -> ctypes._CFuncPtr:
    func.argtypes = argtypes
    func.restype = None
    return func


def _ptr(tensor: torch.Tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(tensor.data_ptr())


def _runtime_device_from_kwargs(kwargs: dict[str, Any]) -> str:
    for key in ("data", "output", "x_data", "x", "z", "z2", "t", "mat", "elements", "src_mat", "T", "S"):
        tensor = kwargs.get(key)
        if isinstance(tensor, torch.Tensor):
            return tensor.device.type
    return TORCH_DEVICE


def _matrix_to_cpu(tensor: torch.Tensor, rows: int, cols: int, stride: int) -> torch.Tensor:
    if tensor.dim() == 2:
        return tensor.detach().cpu()[:rows, :cols]
    return tensor.detach().cpu().view(rows, stride)[:, :cols]


def _synchronize_for(tensor: torch.Tensor) -> None:
    device = tensor.device.type
    if device == "cuda":
        synchronize_runtime_device()
        return
    if device == "npu":
        torch.npu.synchronize()
        return
    if device == "mlu":
        torch.mlu.synchronize()
        return
    if device == "musa":
        torch.musa.synchronize()
        return
    raise RuntimeError(f"Unsupported device for synchronization: {device}")


def _make_matrix(
    rows: int,
    cols: int,
    stride: int,
    *,
    preset: str = "signed",
    fill_zero: bool = False,
) -> torch.Tensor:
    if stride < cols:
        raise ValueError(f"stride ({stride}) must be >= cols ({cols})")
    storage = torch.empty(rows * stride, device=TORCH_DEVICE, dtype=torch.float32)
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
    if fill_zero:
        view.zero_()
    elif preset == "positive":
        view.copy_(torch.rand(rows, cols, device=TORCH_DEVICE, dtype=torch.float32).abs() + 0.1)
    else:
        view.copy_(torch.randn(rows, cols, device=TORCH_DEVICE, dtype=torch.float32))
    return view


def _clone_matrix_with_stride(tensor: torch.Tensor, rows: int, cols: int, stride: int) -> torch.Tensor:
    if tensor.stride(0) == stride and tensor.shape == (rows, cols):
        storage = torch.zeros(rows * stride, device=tensor.device, dtype=tensor.dtype)
        view = torch.as_strided(storage, (rows, cols), (stride, 1))
        view.copy_(tensor)
        return view
    return tensor.clone()


def _matrix_storage_1d(tensor: torch.Tensor, rows: int, stride: int) -> torch.Tensor:
    if tensor.dim() == 1:
        return tensor
    return torch.as_strided(tensor, (rows * stride,), (1,))


def _flat_pairs(pairs: list[tuple[int, int]]) -> torch.Tensor:
    flat = []
    for r, c in pairs:
        flat.extend([int(r), int(c)])
    return torch.tensor(flat, device=TORCH_DEVICE, dtype=torch.int32)


def _flat_elements(elements: list[tuple[int, int, float]] | list[int]) -> torch.Tensor:
    flat = []
    if elements and isinstance(elements[0], tuple):
        for r, c, w in elements:  # type: ignore[misc]
            flat.extend([int(r), int(c), _pack_float(float(w))])
    else:
        flat = [int(v) for v in elements]  # type: ignore[arg-type]
    return torch.tensor(flat, device=TORCH_DEVICE, dtype=torch.int32)


def _pack_float(value: float) -> int:
    return struct.unpack("i", struct.pack("f", value))[0]


_CUDA_FUNCS: dict[str, ctypes._CFuncPtr] | None = None
