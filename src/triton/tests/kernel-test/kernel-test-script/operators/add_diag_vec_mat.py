"""Shared add_diag_vec_mat logical operator with backend switch."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from pathlib import Path

import torch

from operators._shared_cuda import synchronize_runtime_device, TORCH_DEVICE
from runtime.artifact_loader import (
    ensure_runtime_shared_library_aliases,
    load_public_library,
    preload_manifest_shared_libraries,
)


REPO_ROOT = Path(__file__).resolve().parents[6]
SRC_ROOT = REPO_ROOT / "src" / "triton"


@dataclass(frozen=True)
class CaseSpec:
    case_id: str
    rows: int
    cols: int
    alpha: float
    beta: float
    stride: int | None
    transposed: bool
    description: str
    preset: str = "random"


DEFAULT_CASE_SPECS = (
    CaseSpec("small_square", 8, 8, 1.0, 0.0, None, False, "small square"),
    CaseSpec("medium_square", 64, 64, 1.0, 0.0, None, False, "medium square"),
    CaseSpec("large_square", 512, 512, 1.0, 0.0, None, False, "large square"),
    CaseSpec("non_square_tall", 128, 64, 1.0, 0.0, None, False, "non-square tall"),
    CaseSpec("non_square_wide", 32, 256, 1.0, 0.0, None, False, "non-square wide"),
    CaseSpec("alpha_beta_mixed", 64, 64, 2.5, 0.7, None, False, "alpha=2.5 beta=0.7"),
    CaseSpec("alpha_zero", 64, 64, 0.0, 1.0, None, False, "alpha=0"),
    CaseSpec("beta_zero", 64, 64, 1.0, 0.0, None, False, "beta=0"),
    CaseSpec("beta_one", 64, 64, 1.0, 1.0, None, False, "beta=1"),
    CaseSpec("negative_alpha", 64, 64, -1.5, 0.5, None, False, "negative alpha"),
    CaseSpec("padded_stride", 64, 60, 1.0, 0.5, 64, False, "padded stride"),
    CaseSpec("stride_equals_cols", 64, 64, 1.0, 0.0, 64, False, "stride equals cols"),
    CaseSpec("transposed_square", 32, 32, 1.0, 0.0, None, True, "transposed mat2"),
    CaseSpec("transposed_non_square", 48, 32, 0.5, 0.5, None, True, "transposed non-square"),
    CaseSpec("single_row", 1, 64, 1.0, 0.0, None, False, "single row"),
    CaseSpec("single_col", 64, 1, 1.0, 0.0, None, False, "single col"),
    CaseSpec("block_boundary", 33, 33, 1.0, 0.5, None, False, "non-block-multiple"),
    CaseSpec("block_boundary_large", 100, 70, 2.0, 0.3, None, False, "irregular size"),
    CaseSpec("kaldi_compat_alpha_beta", 150, 150, 0.43243, 1.423, None, False, "kaldi compat square"),
    CaseSpec("kaldi_compat_tall", 200, 100, 0.43243, 1.423, None, False, "kaldi compat tall"),
    CaseSpec("kaldi_compat_wide", 100, 255, 0.43243, 1.423, None, False, "kaldi compat wide"),
    CaseSpec("kaldi_compat_large", 300, 200, 0.43243, 1.423, None, False, "kaldi compat large"),
    CaseSpec("kaldi_compat_transposed", 150, 150, 0.43243, 1.423, None, True, "kaldi compat transposed"),
    CaseSpec("large_values", 64, 64, 1.5, 0.8, None, False, "large values", preset="large_values"),
)


class dim3(ctypes.Structure):
    _fields_ = [("x", ctypes.c_uint), ("y", ctypes.c_uint), ("z", ctypes.c_uint)]


class MatrixDim(ctypes.Structure):
    _fields_ = [("rows", ctypes.c_int32), ("cols", ctypes.c_int32), ("stride", ctypes.c_int32)]


def _clone_strided(mat: torch.Tensor) -> torch.Tensor:
    """Clone a padded-stride view without compacting its layout.

    ``Tensor.clone()`` compacts an ``as_strided`` view to a contiguous
    tensor, but the in-place kernel is then launched with the *original*
    stride and addresses beyond the compacted storage.  On NVIDIA the
    out-of-bounds writes are silently absorbed by the allocator pool; on
    T-Head PPU they fault the device.  Preserve the physical stride and
    backing storage exactly instead.
    """
    if mat.stride(0) == mat.stride(1) * mat.shape[1] and mat.storage_offset() == 0:
        return mat.clone()
    storage_elements = mat.untyped_storage().nbytes() // mat.element_size()
    storage = torch.empty(storage_elements, dtype=mat.dtype, device=mat.device)
    clone = torch.as_strided(storage, mat.size(), mat.stride(), mat.storage_offset())
    clone.copy_(mat)
    return clone


def make_case_tensors(spec: CaseSpec) -> dict:
    stride = spec.stride or spec.cols
    if spec.preset == "large_values":
        mat = torch.full((spec.rows, spec.cols), 100.0, device=TORCH_DEVICE, dtype=torch.float32)
        vec = torch.full((spec.rows,), 2.0, device=TORCH_DEVICE, dtype=torch.float32)
        mat2 = torch.full((spec.rows, spec.cols), 50.0, device=TORCH_DEVICE, dtype=torch.float32)
        return {
            "mat": mat,
            "vec": vec,
            "mat2": mat2,
            "mat2_row_stride": int(mat2.stride(0)),
            "mat2_col_stride": 1,
        }

    mat_storage = torch.randn(spec.rows * stride, device=TORCH_DEVICE, dtype=torch.float32)
    mat = torch.as_strided(mat_storage, (spec.rows, spec.cols), (stride, 1))
    vec = torch.randn(spec.rows, device=TORCH_DEVICE, dtype=torch.float32)

    if spec.transposed:
        mat2 = torch.randn(spec.cols * spec.rows, device=TORCH_DEVICE, dtype=torch.float32)
        mat2_row_stride = 1
        mat2_col_stride = spec.rows
    else:
        mat2_storage = torch.randn(spec.rows * stride, device=TORCH_DEVICE, dtype=torch.float32)
        mat2 = torch.as_strided(mat2_storage, (spec.rows, spec.cols), (stride, 1))
        mat2_row_stride = stride
        mat2_col_stride = 1

    return {
        "mat": mat,
        "vec": vec,
        "mat2": mat2,
        "mat2_row_stride": mat2_row_stride,
        "mat2_col_stride": mat2_col_stride,
    }


def run_operator(
    backend: str,
    *,
    alpha: float,
    mat: torch.Tensor,
    rows: int,
    cols: int,
    mat_stride: int,
    vec: torch.Tensor,
    mat2: torch.Tensor,
    mat2_row_stride: int,
    mat2_col_stride: int,
    beta: float,
    synchronize: bool = True,
) -> torch.Tensor:
    if backend == "cuda":
        return _run_cuda(
            alpha=alpha,
            mat=mat,
            rows=rows,
            cols=cols,
            mat_stride=mat_stride,
            vec=vec,
            mat2=mat2,
            mat2_row_stride=mat2_row_stride,
            mat2_col_stride=mat2_col_stride,
            beta=beta,
            synchronize=synchronize,
        )
    if backend == "triton":
        return _run_triton(
            alpha=alpha,
            mat=mat,
            rows=rows,
            cols=cols,
            mat_stride=mat_stride,
            vec=vec,
            mat2=mat2,
            mat2_row_stride=mat2_row_stride,
            mat2_col_stride=mat2_col_stride,
            beta=beta,
            synchronize=synchronize,
        )
    raise ValueError(f"Unsupported backend: {backend}")


def _run_triton(**kwargs) -> torch.Tensor:
    device_type = kwargs["mat"].device.type
    if device_type == "npu":
        return _run_npu(**kwargs)
    import sys
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))
    from kernels.cudamatrix.add_diag_vec_mat import add_diag_vec_mat_triton

    out = _clone_strided(kwargs["mat"])
    add_diag_vec_mat_triton(
        alpha=kwargs["alpha"],
        mat=out,
        mat_dim_rows=kwargs["rows"],
        mat_dim_cols=kwargs["cols"],
        mat_stride=kwargs["mat_stride"],
        vec=kwargs["vec"],
        mat2=kwargs["mat2"],
        mat2_row_stride=kwargs["mat2_row_stride"],
        mat2_col_stride=kwargs["mat2_col_stride"],
        beta=kwargs["beta"],
    )
    if kwargs.get("synchronize", True):
        _synchronize_for_device(device_type)
    return out.contiguous()


def _run_cuda(**kwargs) -> torch.Tensor:
    lib = _load_cuda_library()
    cuda_add_diag_vec_mat = lib.cudaF_add_diag_vec_mat
    cuda_add_diag_vec_mat.argtypes = [
        dim3, dim3, ctypes.c_float, ctypes.c_void_p, MatrixDim,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_float,
    ]
    cuda_add_diag_vec_mat.restype = None

    out = _clone_strided(kwargs["mat"])
    grid = dim3((kwargs["cols"] + 15) // 16, (kwargs["rows"] + 15) // 16, 1)
    block = dim3(16, 16, 1)
    cuda_add_diag_vec_mat(
        grid,
        block,
        ctypes.c_float(kwargs["alpha"]),
        ctypes.c_void_p(out.data_ptr()),
        MatrixDim(kwargs["rows"], kwargs["cols"], kwargs["mat_stride"]),
        ctypes.c_void_p(kwargs["vec"].data_ptr()),
        ctypes.c_void_p(kwargs["mat2"].data_ptr()),
        ctypes.c_int(kwargs["mat2_row_stride"]),
        ctypes.c_int(kwargs["mat2_col_stride"]),
        ctypes.c_float(kwargs["beta"]),
    )
    if kwargs.get("synchronize", True):
        synchronize_runtime_device()
    return out.contiguous()


def _run_npu(**kwargs) -> torch.Tensor:
    import sys

    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))
    from kernels.cudamatrix.add_diag_vec_mat import add_diag_vec_mat_npu

    out = _clone_strided(kwargs["mat"])
    add_diag_vec_mat_npu(
        alpha=kwargs["alpha"],
        mat=out,
        mat_dim_rows=kwargs["rows"],
        mat_dim_cols=kwargs["cols"],
        mat_stride=kwargs["mat_stride"],
        vec=kwargs["vec"],
        mat2=kwargs["mat2"],
        mat2_row_stride=kwargs["mat2_row_stride"],
        mat2_col_stride=kwargs["mat2_col_stride"],
        beta=kwargs["beta"],
    )
    if kwargs.get("synchronize", True):
        _synchronize_for_device(out.device.type)
    return out.contiguous()


def _synchronize_for_device(device_type: str) -> None:
    if device_type == "cuda":
        synchronize_runtime_device()
        return
    if device_type == "npu" and hasattr(torch, "npu"):
        torch.npu.synchronize()
        return
    if device_type == "mlu" and hasattr(torch, "mlu"):
        torch.mlu.synchronize()
        return
    if device_type == "musa" and hasattr(torch, "musa"):
        torch.musa.synchronize()
        return
    raise RuntimeError(f"Unsupported device for synchronization: {device_type}")


def ensure_cuda() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required.")


def ensure_triton_runtime_symlinks() -> None:
    ensure_runtime_shared_library_aliases()


def load_cuda_library():
    ensure_triton_runtime_symlinks()
    preload_manifest_shared_libraries()
    return load_public_library("public.cudamatrix")


_CUDA_LIB = None


def _load_cuda_library():
    global _CUDA_LIB
    if _CUDA_LIB is None:
        _CUDA_LIB = load_cuda_library()
    return _CUDA_LIB
