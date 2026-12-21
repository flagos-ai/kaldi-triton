"""Shared LSTM logical operators with backend switch."""

from __future__ import annotations

import ctypes
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from operators._shared_cuda import dim3, ensure_cuda, load_cuda_library, synchronize_runtime_device, TORCH_DEVICE
from runtime.artifact_loader import load_shared_library


REPO_ROOT = Path(__file__).resolve().parents[6]


@dataclass(frozen=True)
class CaseSpec:
    case_id: str
    op: str
    dtype: str
    rows: int
    cell_dim: int
    dropout_dim: int
    description: str
    count: float = 3.5
    input_stride: int | None = None
    params_stride: int | None = None
    out_stride: int | None = None
    output_deriv_stride: int | None = None
    deriv_sum_in_stride: int | None = None
    input_deriv_stride: int | None = None
    params_deriv_stride: int | None = None
    value_sum_out_stride: int | None = None
    deriv_sum_out_stride: int | None = None
    self_repair_sum_out_stride: int | None = None
    atol: float = 1e-4
    rtol: float = 1e-4


DEFAULT_CASE_SPECS = (
    CaseSpec(
        "forward_f32_basic",
        "forward",
        "float32",
        rows=5,
        cell_dim=7,
        dropout_dim=0,
        description="forward float32 without dropout mask",
        atol=2e-4,
        rtol=2e-4,
    ),
    CaseSpec(
        "forward_f32_dropout",
        "forward",
        "float32",
        rows=9,
        cell_dim=17,
        dropout_dim=3,
        description="forward float32 with dropout mask",
        atol=2e-4,
        rtol=2e-4,
    ),
    CaseSpec(
        "forward_f64_irregular",
        "forward",
        "float64",
        rows=3,
        cell_dim=65,
        dropout_dim=3,
        description="forward float64 irregular cell_dim",
        input_stride=5 * 65 + 5,
        params_stride=72,
        out_stride=2 * 65 + 7,
        atol=1e-8,
        rtol=1e-8,
    ),
    CaseSpec(
        "backward_f32_basic",
        "backward",
        "float32",
        rows=6,
        cell_dim=11,
        dropout_dim=0,
        description="backward float32 without dropout mask",
        atol=2e-4,
        rtol=2e-4,
    ),
    CaseSpec(
        "backward_f32_dropout",
        "backward",
        "float32",
        rows=7,
        cell_dim=19,
        dropout_dim=3,
        description="backward float32 with dropout mask",
        atol=3e-4,
        rtol=3e-4,
    ),
    CaseSpec(
        "backward_f64_irregular",
        "backward",
        "float64",
        rows=5,
        cell_dim=13,
        dropout_dim=3,
        description="backward float64 irregular strides",
        input_stride=5 * 13 + 4,
        params_stride=16,
        output_deriv_stride=2 * 13 + 3,
        deriv_sum_in_stride=17,
        input_deriv_stride=5 * 13 + 6,
        params_deriv_stride=18,
        value_sum_out_stride=19,
        deriv_sum_out_stride=19,
        self_repair_sum_out_stride=15,
        atol=1e-8,
        rtol=1e-8,
    ),
    # MGB2 chain decode uses 150 frames per chunk and cell_dim=1024.  Keep
    # this explicit rather than relying on --perf-sizes, which cannot resize
    # cell_dim or the packed LSTM ABI.
    CaseSpec(
        "forward_f32_mgb2",
        "forward",
        "float32",
        rows=150,
        cell_dim=1024,
        dropout_dim=0,
        description="forward float32 with MGB2 rows/cell dimension",
        atol=2e-4,
        rtol=2e-4,
    ),
)


def make_case_tensors(spec: CaseSpec) -> dict[str, torch.Tensor]:
    ensure_cuda()
    dtype = _dtype_from_name(spec.dtype)
    input_cols = 5 * spec.cell_dim + spec.dropout_dim
    input_stride = int(spec.input_stride or input_cols)
    params_stride = int(spec.params_stride or spec.cell_dim)

    input_tensor = _make_strided_matrix(spec.rows, input_cols, input_stride, dtype)
    params = _make_strided_matrix(3, spec.cell_dim, params_stride, dtype)
    tensors: dict[str, torch.Tensor] = {
        "input": input_tensor,
        "params": params,
    }

    if spec.op == "forward":
        return tensors

    output_cols = 2 * spec.cell_dim
    output_deriv_stride = int(spec.output_deriv_stride or output_cols)
    deriv_sum_in_stride = int(spec.deriv_sum_in_stride or spec.cell_dim)
    input_deriv_stride = int(spec.input_deriv_stride or input_cols)
    params_deriv_stride = int(spec.params_deriv_stride or spec.cell_dim)
    value_sum_out_stride = int(spec.value_sum_out_stride or spec.cell_dim)
    deriv_sum_out_stride = int(spec.deriv_sum_out_stride or spec.cell_dim)
    self_repair_sum_out_stride = int(spec.self_repair_sum_out_stride or spec.cell_dim)

    tensors.update(
        {
            "output_deriv": _make_strided_matrix(spec.rows, output_cols, output_deriv_stride, dtype),
            "deriv_sum_in": _make_strided_matrix(5, spec.cell_dim, deriv_sum_in_stride, torch.float64),
            "self_repair_config": torch.randn(10, device=TORCH_DEVICE, dtype=dtype),
            "input_deriv_seed": _make_strided_matrix(spec.rows, input_cols, input_deriv_stride, dtype),
            "params_deriv_seed": _make_strided_matrix(3, spec.cell_dim, params_deriv_stride, dtype),
            "value_sum_out_seed": _make_strided_matrix(5, spec.cell_dim, value_sum_out_stride, torch.float64),
            "deriv_sum_out_seed": _make_strided_matrix(5, spec.cell_dim, deriv_sum_out_stride, torch.float64),
            "self_repair_sum_out_seed": _make_strided_matrix(5, spec.cell_dim, self_repair_sum_out_stride, dtype),
        }
    )
    return tensors


def run_operator(backend: str, **kwargs: Any):
    if backend == "cuda":
        return _run_cuda(**kwargs)
    if backend == "triton":
        return _run_triton(**kwargs)
    raise ValueError(f"Unsupported backend: {backend}")


def make_l1_workspace(backend: str, **kwargs: Any) -> dict[str, torch.Tensor]:
    """Preallocate LSTM outputs so L1 events contain only the device call."""
    del backend
    spec = kwargs["spec"]
    if spec.op == "forward":
        out_cols = 2 * spec.cell_dim
        out_stride = int(spec.out_stride or out_cols)
        return {"out": torch.empty_strided((spec.rows, out_cols), (out_stride, 1), device=kwargs["input"].device, dtype=kwargs["input"].dtype)}
    return {
        "input_deriv": torch.empty_like(kwargs["input_deriv_seed"]),
        "params_deriv": torch.zeros_like(kwargs["params_deriv_seed"]),
        "value_sum_out": torch.zeros_like(kwargs["value_sum_out_seed"]),
        "deriv_sum_out": torch.zeros_like(kwargs["deriv_sum_out_seed"]),
        "self_repair_sum_out": torch.empty_like(kwargs["self_repair_sum_out_seed"]),
    }


def _run_cuda(**kwargs: Any):
    lib = _load_cuda_library()
    spec = kwargs["spec"]
    if spec.op == "forward":
        return _run_forward(lib, backend="cuda", **kwargs)
    return _run_backward(lib, backend="cuda", **kwargs)


def _run_triton(**kwargs: Any):
    spec = kwargs["spec"]
    if kwargs["input"].device.type == "npu":
        # The NPU adapter allocates its output internally; discard the generic
        # CUDA L1 workspace hint rather than forwarding an unsupported keyword
        # into the strict NPU function signatures.
        kwargs.pop("_l1_workspace", None)
        if spec.dtype != "float32":
            raise NotImplementedError("Ascend LSTM Triton path supports float32 only")
        if spec.op == "forward":
            return _run_forward_npu(**kwargs)
        return _run_backward_npu(**kwargs)

    lib = _load_triton_library()
    if spec.op == "forward":
        return _run_forward(lib, backend="triton", **kwargs)
    return _run_backward(lib, backend="triton", **kwargs)


def _run_forward_npu(*, spec: CaseSpec, input: torch.Tensor, params: torch.Tensor):
    lstm_kernel, _ = _load_npu_kernels()
    out_cols = 2 * spec.cell_dim
    out_stride = int(spec.out_stride or out_cols)
    out = _make_strided_matrix(spec.rows, out_cols, out_stride, input.dtype, device=input.device)
    block_m = 4
    block_n = 128
    grid = (
        (spec.rows + block_m - 1) // block_m,
        (spec.cell_dim + block_n - 1) // block_n,
    )
    lstm_kernel[grid](
        input,
        params,
        out,
        spec.rows,
        spec.cell_dim,
        input.stride(0),
        params.stride(0),
        out.stride(0),
        1 if spec.dropout_dim else 0,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
    )
    synchronize_runtime_device(input.device.type)
    return out[:, :out_cols].contiguous()


def _run_backward_npu(
    *,
    spec: CaseSpec,
    input: torch.Tensor,
    params: torch.Tensor,
    output_deriv: torch.Tensor,
    deriv_sum_in: torch.Tensor,
    self_repair_config: torch.Tensor,
    input_deriv_seed: torch.Tensor,
    params_deriv_seed: torch.Tensor,
    value_sum_out_seed: torch.Tensor,
    deriv_sum_out_seed: torch.Tensor,
    self_repair_sum_out_seed: torch.Tensor,
):
    _, diff_kernel = _load_npu_kernels()
    input_deriv = input_deriv_seed.clone()
    params_deriv = params_deriv_seed.clone()
    params_deriv.zero_()
    deriv_sum_in_f32 = deriv_sum_in.to(torch.float32)
    value_sum_out = value_sum_out_seed.to(torch.float32).clone()
    deriv_sum_out = deriv_sum_out_seed.to(torch.float32).clone()
    self_repair_sum_out = self_repair_sum_out_seed.clone()
    block_m = 8
    block_n = 64
    grid = (
        (spec.cell_dim + block_n - 1) // block_n,
        (spec.rows + block_m - 1) // block_m,
    )
    diff_kernel[grid](
        input,
        params,
        output_deriv,
        deriv_sum_in_f32,
        self_repair_config,
        input_deriv,
        params_deriv,
        value_sum_out,
        deriv_sum_out,
        self_repair_sum_out,
        spec.cell_dim,
        1 if spec.dropout_dim else 0,
        spec.rows,
        input.stride(0),
        params.stride(0),
        output_deriv.stride(0),
        deriv_sum_in_f32.stride(0),
        input_deriv.stride(0),
        params_deriv.stride(0),
        value_sum_out.stride(0),
        deriv_sum_out.stride(0),
        self_repair_sum_out.stride(0),
        float(spec.count),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
    )
    synchronize_runtime_device(input.device.type)
    input_cols = 5 * spec.cell_dim + spec.dropout_dim
    return {
        "input_deriv": input_deriv[:, :input_cols].contiguous(),
        "params_deriv": params_deriv[:, :spec.cell_dim].contiguous(),
        "value_sum_out": value_sum_out[:, :spec.cell_dim].to(torch.float64).contiguous(),
        "deriv_sum_out": deriv_sum_out[:, :spec.cell_dim].to(torch.float64).contiguous(),
        "self_repair_sum_out": self_repair_sum_out[:, :spec.cell_dim].contiguous(),
    }


def _run_forward(lib: ctypes.CDLL, *, backend: str, spec: CaseSpec, input: torch.Tensor, params: torch.Tensor, _l1_workspace=None):
    out_cols = 2 * spec.cell_dim
    out_stride = int(spec.out_stride or out_cols)
    out = _l1_workspace["out"] if _l1_workspace is not None else _make_strided_matrix(spec.rows, out_cols, out_stride, input.dtype, device=input.device)
    have_dropout_mask = 1 if spec.dropout_dim else 0

    if backend == "cuda":
        fn = _cuda_forward_fn(lib, input.dtype)
        fn(
            dim3(spec.rows, 1, 1),
            dim3(256, 1, 1),
            ctypes.c_void_p(input.data_ptr()),
            ctypes.c_int(input.stride(0)),
            ctypes.c_void_p(params.data_ptr()),
            ctypes.c_int(params.stride(0)),
            ctypes.c_int(out.stride(0)),
            ctypes.c_int(spec.cell_dim),
            ctypes.c_int(have_dropout_mask),
            ctypes.c_int(spec.rows),
            ctypes.c_void_p(out.data_ptr()),
        )
    else:
        fn = _triton_forward_fn(lib, input.dtype)
        fn(
            ctypes.c_void_p(input.data_ptr()),
            ctypes.c_int(input.stride(0)),
            ctypes.c_void_p(params.data_ptr()),
            ctypes.c_int(params.stride(0)),
            ctypes.c_int(out.stride(0)),
            ctypes.c_int(spec.cell_dim),
            ctypes.c_int(have_dropout_mask),
            ctypes.c_int(spec.rows),
            ctypes.c_void_p(out.data_ptr()),
            None,
        )

    synchronize_runtime_device(input.device.type)
    return out if _l1_workspace is not None else out[:, :out_cols].contiguous()


def _run_backward(
    lib: ctypes.CDLL,
    *,
    backend: str,
    spec: CaseSpec,
    input: torch.Tensor,
    params: torch.Tensor,
    output_deriv: torch.Tensor,
    deriv_sum_in: torch.Tensor,
    self_repair_config: torch.Tensor,
    input_deriv_seed: torch.Tensor,
    params_deriv_seed: torch.Tensor,
    value_sum_out_seed: torch.Tensor,
    deriv_sum_out_seed: torch.Tensor,
    self_repair_sum_out_seed: torch.Tensor,
    _l1_workspace=None,
):
    have_dropout_mask = 1 if spec.dropout_dim else 0
    if _l1_workspace is None:
        input_deriv = input_deriv_seed.clone()
        params_deriv = params_deriv_seed.clone()
        value_sum_out = value_sum_out_seed.clone()
        deriv_sum_out = deriv_sum_out_seed.clone()
        self_repair_sum_out = self_repair_sum_out_seed.clone()
    else:
        input_deriv = _l1_workspace["input_deriv"]
        params_deriv = _l1_workspace["params_deriv"]
        value_sum_out = _l1_workspace["value_sum_out"]
        deriv_sum_out = _l1_workspace["deriv_sum_out"]
        self_repair_sum_out = _l1_workspace["self_repair_sum_out"]

    if backend == "cuda":
        fn = _cuda_backward_fn(lib, input.dtype)
        fn(
            dim3((spec.cell_dim + 31) // 32, 1, 1),
            dim3(32, 8, 1),
            ctypes.c_int(spec.cell_dim),
            ctypes.c_int(have_dropout_mask),
            ctypes.c_int(spec.rows),
            ctypes.c_void_p(input.data_ptr()),
            ctypes.c_int(input.stride(0)),
            ctypes.c_void_p(params.data_ptr()),
            ctypes.c_int(params.stride(0)),
            ctypes.c_void_p(output_deriv.data_ptr()),
            ctypes.c_int(output_deriv.stride(0)),
            ctypes.c_void_p(deriv_sum_in.data_ptr()),
            ctypes.c_int(deriv_sum_in.stride(0)),
            ctypes.c_void_p(self_repair_config.data_ptr()),
            ctypes.c_double(spec.count),
            ctypes.c_void_p(input_deriv.data_ptr()),
            ctypes.c_int(input_deriv.stride(0)),
            ctypes.c_void_p(params_deriv.data_ptr()),
            ctypes.c_int(params_deriv.stride(0)),
            ctypes.c_void_p(value_sum_out.data_ptr()),
            ctypes.c_int(value_sum_out.stride(0)),
            ctypes.c_void_p(deriv_sum_out.data_ptr()),
            ctypes.c_int(deriv_sum_out.stride(0)),
            ctypes.c_void_p(self_repair_sum_out.data_ptr()),
            ctypes.c_int(self_repair_sum_out.stride(0)),
        )
    else:
        fn = _triton_backward_fn(lib, input.dtype)
        fn(
            ctypes.c_int(spec.cell_dim),
            ctypes.c_int(have_dropout_mask),
            ctypes.c_int(spec.rows),
            ctypes.c_void_p(input.data_ptr()),
            ctypes.c_int(input.stride(0)),
            ctypes.c_void_p(params.data_ptr()),
            ctypes.c_int(params.stride(0)),
            ctypes.c_void_p(output_deriv.data_ptr()),
            ctypes.c_int(output_deriv.stride(0)),
            ctypes.c_void_p(deriv_sum_in.data_ptr()),
            ctypes.c_int(deriv_sum_in.stride(0)),
            ctypes.c_void_p(self_repair_config.data_ptr()),
            ctypes.c_double(spec.count),
            ctypes.c_void_p(input_deriv.data_ptr()),
            ctypes.c_int(input_deriv.stride(0)),
            ctypes.c_void_p(params_deriv.data_ptr()),
            ctypes.c_int(params_deriv.stride(0)),
            ctypes.c_void_p(value_sum_out.data_ptr()),
            ctypes.c_int(value_sum_out.stride(0)),
            ctypes.c_void_p(deriv_sum_out.data_ptr()),
            ctypes.c_int(deriv_sum_out.stride(0)),
            ctypes.c_void_p(self_repair_sum_out.data_ptr()),
            ctypes.c_int(self_repair_sum_out.stride(0)),
            None,
        )

    synchronize_runtime_device(input.device.type)
    if _l1_workspace is not None:
        return {"input_deriv": input_deriv}
    input_cols = 5 * spec.cell_dim + spec.dropout_dim
    return {
        "input_deriv": input_deriv[:, :input_cols].contiguous(),
        "params_deriv": params_deriv[:, :spec.cell_dim].contiguous(),
        "value_sum_out": value_sum_out[:, :spec.cell_dim].contiguous(),
        "deriv_sum_out": deriv_sum_out[:, :spec.cell_dim].contiguous(),
        "self_repair_sum_out": self_repair_sum_out[:, :spec.cell_dim].contiguous(),
    }


def _make_strided_matrix(
    rows: int,
    cols: int,
    stride: int,
    dtype: torch.dtype,
    *,
    device: torch.device | str = TORCH_DEVICE,
) -> torch.Tensor:
    storage = torch.randn(rows * stride, device=device, dtype=dtype)
    return torch.as_strided(storage, (rows, cols), (stride, 1))


def _dtype_from_name(name: str) -> torch.dtype:
    if name == "float32":
        return torch.float32
    if name == "float64":
        return torch.float64
    raise ValueError(f"Unsupported dtype: {name}")


def _cuda_forward_fn(lib: ctypes.CDLL, dtype: torch.dtype):
    symbol = "cudaF_lstm_nonlinearity" if dtype == torch.float32 else "cudaD_lstm_nonlinearity"
    fn = getattr(lib, symbol)
    fn.argtypes = [
        dim3,
        dim3,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    fn.restype = None
    return fn


def _cuda_backward_fn(lib: ctypes.CDLL, dtype: torch.dtype):
    symbol = "cudaF_diff_lstm_nonlinearity" if dtype == torch.float32 else "cudaD_diff_lstm_nonlinearity"
    fn = getattr(lib, symbol)
    fn.argtypes = [
        dim3,
        dim3,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_double,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
    ]
    fn.restype = None
    return fn


def _triton_forward_fn(lib: ctypes.CDLL, dtype: torch.dtype):
    symbol = "triton_lstm_nonlinearity_f32" if dtype == torch.float32 else "triton_lstm_nonlinearity_f64"
    fn = getattr(lib, symbol)
    fn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    fn.restype = None
    return fn


def _triton_backward_fn(lib: ctypes.CDLL, dtype: torch.dtype):
    symbol = "triton_diff_lstm_nonlinearity_f32" if dtype == torch.float32 else "triton_diff_lstm_nonlinearity_f64"
    fn = getattr(lib, symbol)
    fn.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_double,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    fn.restype = None
    return fn


_CUDA_LIB: ctypes.CDLL | None = None
_TRITON_LIB: ctypes.CDLL | None = None
_NPU_KERNELS: tuple[Any, Any] | None = None


def _load_cuda_library() -> ctypes.CDLL:
    global _CUDA_LIB
    if _CUDA_LIB is None:
        prev_cwd = Path.cwd()
        try:
            os.chdir(REPO_ROOT / "src" / "cudamatrix")
            _CUDA_LIB = load_cuda_library()
        finally:
            os.chdir(prev_cwd)
    return _CUDA_LIB


def _load_triton_library() -> ctypes.CDLL:
    global _TRITON_LIB
    if _TRITON_LIB is None:
        _TRITON_LIB = load_shared_library("module.lstm")
    return _TRITON_LIB


def _load_npu_kernels() -> tuple[Any, Any]:
    global _NPU_KERNELS
    if _NPU_KERNELS is None:
        triton_root = REPO_ROOT / "src" / "triton"
        if str(triton_root) not in sys.path:
            sys.path.insert(0, str(triton_root))
        from kernels.cudamatrix.lstm import (  # noqa: WPS433
            diff_lstm_nonlinearity_kernel_f32_stats_f32,
            lstm_nonlinearity_kernel_f32,
        )

        _NPU_KERNELS = (lstm_nonlinearity_kernel_f32, diff_lstm_nonlinearity_kernel_f32_stats_f32)
    return _NPU_KERNELS


__all__ = [
    "CaseSpec",
    "DEFAULT_CASE_SPECS",
    "ensure_cuda",
    "make_case_tensors",
    "run_operator",
]
