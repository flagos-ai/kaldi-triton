"""Shared fused_ops logical operators with backend switch.

fused_ops has no original CUDA kernel counterpart in cu-kernels.cu (it is an
accel-only Triton module consumed by the HAVE_TRITON_FUSED_OPS dispatch in
cu-matrix.cc), so the "cuda" backend here is a torch GPU reference
computation (cuBLAS-backed matmul, broadcasting, gather) used to build the
shared baseline bundle on an NVIDIA host.  The "triton" backend replays the
shared JIT kernels exactly as the platform AOT launchers drive them.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from operators._shared_cuda import TORCH_DEVICE, ensure_cuda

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
    CaseSpec("matmul_bias_relu_odd", "matmul_bias_relu",
             "fused GEMM + bias + relu, odd sizes", {"M": 19, "N": 23, "K": 17, "relu": 1},
             atol=1e-3, rtol=1e-3),
    CaseSpec("matmul_bias_relu_padded", "matmul_bias_relu",
             "fused GEMM + bias, padded strides, no relu", {"M": 32, "N": 48, "K": 40, "relu": 0},
             atol=1e-3, rtol=1e-3),
    CaseSpec("matmul_bias_relu_small", "matmul_bias_relu",
             "fused GEMM + bias + relu, tall K", {"M": 8, "N": 8, "K": 64, "relu": 1},
             atol=1e-3, rtol=1e-3),
    CaseSpec("scale_bias_padded", "scale_bias",
             "per-column scale + bias with padded strides", {"rows": 21, "cols": 37, "stride": 40}),
    CaseSpec("scale_bias_dense", "scale_bias",
             "per-column scale + bias, dense", {"rows": 8, "cols": 16, "stride": 16}),
    CaseSpec("scale_bias_odd", "scale_bias",
             "per-column scale + bias, odd sizes", {"rows": 33, "cols": 17, "stride": 20}),
    CaseSpec("residual_add_relu_padded", "residual_add_relu",
             "relu(x + residual) with padded strides", {"rows": 15, "cols": 29, "stride": 32}),
    CaseSpec("residual_add_relu_dense", "residual_add_relu",
             "relu(x + residual), dense", {"rows": 8, "cols": 8, "stride": 8}),
    CaseSpec("residual_add_relu_wide", "residual_add_relu",
             "relu(x + residual), wide odd sizes", {"rows": 33, "cols": 41, "stride": 44}),
    CaseSpec("reorder_matmul_small", "reorder_matmul",
             "gather rows then GEMM, odd sizes", {"M": 13, "N": 11, "K": 19},
             atol=1e-3, rtol=1e-3),
    CaseSpec("reorder_matmul_padded", "reorder_matmul",
             "gather rows then GEMM, larger", {"M": 24, "N": 32, "K": 40},
             atol=1e-3, rtol=1e-3),
    CaseSpec("reorder_matmul_tall_k", "reorder_matmul",
             "gather rows then GEMM, tall K", {"M": 5, "N": 7, "K": 33},
             atol=1e-3, rtol=1e-3),
)


def _view(storage: torch.Tensor, rows: int, cols: int, stride: int) -> torch.Tensor:
    return torch.as_strided(storage, (rows, cols), (stride, 1))


def _matrix(rows: int, cols: int, stride: int, *, seed: int, scale: float = 1.0) -> torch.Tensor:
    torch.manual_seed(seed)
    storage = torch.randn(rows * stride, dtype=torch.float32, device=TORCH_DEVICE) * scale
    return _view(storage, rows, cols, stride)


def _zeros(rows: int, cols: int, stride: int) -> torch.Tensor:
    storage = torch.zeros(rows * stride, dtype=torch.float32, device=TORCH_DEVICE)
    return _view(storage, rows, cols, stride)


def make_case_tensors(spec: CaseSpec) -> dict[str, torch.Tensor]:
    params = spec.params
    op = spec.op
    seed = abs(hash(spec.case_id)) % 10000

    if op == "matmul_bias_relu":
        m, n, k = int(params["M"]), int(params["N"]), int(params["K"])
        lda, ldb, ldc = k, k, n
        return {
            "a": _matrix(m, k, lda, seed=seed, scale=0.1),
            "b": _matrix(n, k, ldb, seed=seed + 10, scale=0.1),
            "bias": (torch.randn(n, dtype=torch.float32, device=TORCH_DEVICE) * 0.1),
            "c": _zeros(m, n, ldc),
        }
    if op == "scale_bias":
        rows, cols, stride = int(params["rows"]), int(params["cols"]), int(params["stride"])
        cols_ar = torch.arange(cols, dtype=torch.float32, device=TORCH_DEVICE)
        return {
            "x": _matrix(rows, cols, stride, seed=seed),
            "scale": 0.5 + 0.01 * cols_ar,
            "bias": -0.2 + 0.005 * cols_ar,
            "y": _zeros(rows, cols, stride),
        }
    if op == "residual_add_relu":
        rows, cols, stride = int(params["rows"]), int(params["cols"]), int(params["stride"])
        return {
            "x": _matrix(rows, cols, stride, seed=seed),
            "r": _matrix(rows, cols, stride, seed=seed + 10),
            "y": _zeros(rows, cols, stride),
        }
    if op == "reorder_matmul":
        m, n, k = int(params["M"]), int(params["N"]), int(params["K"])
        lda, ldb, ldc, lorder = k, k, n, 1
        order = torch.as_tensor([(i * 7 + 3) % m for i in range(m)],
                                dtype=torch.int32, device=TORCH_DEVICE)
        return {
            "a": _matrix(m, k, lda, seed=seed, scale=0.1),
            "b": _matrix(n, k, ldb, seed=seed + 10, scale=0.1),
            "order": order,
            "c": _zeros(m, n, ldc),
        }
    raise ValueError(f"Unknown fused_ops op: {op}")


def run_operator(backend: str, **kwargs) -> torch.Tensor:
    if backend == "cuda":
        return _run_cuda(**kwargs)
    if backend == "triton":
        return _run_triton(**kwargs)
    raise ValueError(f"Unsupported backend: {backend}")


def _run_cuda(**kwargs) -> torch.Tensor:
    """torch GPU reference (independent of the Triton implementation)."""
    ensure_cuda()
    op = kwargs["op"]

    if op == "matmul_bias_relu":
        a, b, bias, c = kwargs["a"], kwargs["b"], kwargs["bias"], kwargs["c"]
        m, n, k = int(kwargs["M"]), int(kwargs["N"]), int(kwargs["K"])
        lda, ldb, ldc = int(kwargs["lda"]), int(kwargs["ldb"]), int(kwargs["ldc"])
        relu = int(kwargs["relu"])
        a_dense = torch.as_strided(a, (m, k), (lda, 1))
        b_dense = torch.as_strided(b, (n, k), (ldb, 1))
        ref = a_dense @ b_dense.t() + bias
        if relu:
            ref = torch.relu(ref)
        out = torch.as_strided(c, (m, n), (ldc, 1))
        out.copy_(ref)
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        return out.contiguous()

    if op == "scale_bias":
        x, scale, bias, y = kwargs["x"], kwargs["scale"], kwargs["bias"], kwargs["y"]
        rows, cols = int(kwargs["rows"]), int(kwargs["cols"])
        xs, ys = int(kwargs["x_stride"]), int(kwargs["y_stride"])
        x_dense = torch.as_strided(x, (rows, cols), (xs, 1))
        ref = x_dense * scale + bias
        out = torch.as_strided(y, (rows, cols), (ys, 1))
        out.copy_(ref)
        return out.contiguous()

    if op == "residual_add_relu":
        x, r, y = kwargs["x"], kwargs["r"], kwargs["y"]
        rows, cols = int(kwargs["rows"]), int(kwargs["cols"])
        xs, rs, ys = int(kwargs["x_stride"]), int(kwargs["residual_stride"]), int(kwargs["y_stride"])
        ref = torch.relu(torch.as_strided(x, (rows, cols), (xs, 1)) +
                         torch.as_strided(r, (rows, cols), (rs, 1)))
        out = torch.as_strided(y, (rows, cols), (ys, 1))
        out.copy_(ref)
        return out.contiguous()

    if op == "reorder_matmul":
        a, b, order, c = kwargs["a"], kwargs["b"], kwargs["order"], kwargs["c"]
        m, n, k = int(kwargs["M"]), int(kwargs["N"]), int(kwargs["K"])
        lda, ldb, ldc, lorder = int(kwargs["lda"]), int(kwargs["ldb"]), int(kwargs["ldc"]), int(kwargs["lorder"])
        order_dense = torch.as_strided(order, (m,), (lorder,))
        a_dense = torch.as_strided(a, (m, k), (lda, 1))
        b_dense = torch.as_strided(b, (n, k), (ldb, 1))
        ref = a_dense[order_dense.long()] @ b_dense.t()
        out = torch.as_strided(c, (m, n), (ldc, 1))
        out.copy_(ref)
        return out.contiguous()

    raise ValueError(f"Unknown fused_ops op: {op}")


def _sync_device() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elif hasattr(torch, "mlu") and torch.mlu.is_available():
        torch.mlu.synchronize()


def _run_triton(**kwargs) -> torch.Tensor:
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))

    from kernels.cudamatrix.fused_ops import (
        matmul_bias_relu_kernel_f32,
        reorder_matmul_kernel_f32,
        residual_add_relu_kernel_f32,
        scale_bias_kernel_f32,
    )

    op = kwargs["op"]

    if op == "matmul_bias_relu":
        m, n, k = int(kwargs["M"]), int(kwargs["N"]), int(kwargs["K"])
        lda, ldb, ldc = int(kwargs["lda"]), int(kwargs["ldb"]), int(kwargs["ldc"])
        grid = ((m + 15) // 16, (n + 15) // 16)
        matmul_bias_relu_kernel_f32[grid](kwargs["a"], kwargs["b"], kwargs["bias"], kwargs["c"],
                                          m, n, k, lda, ldb, ldc, int(kwargs["relu"]),
                                          BLOCK_M=16, BLOCK_N=16, BLOCK_K=16)
        _sync_device()
        return torch.as_strided(kwargs["c"], (m, n), (ldc, 1)).contiguous()

    if op == "scale_bias":
        rows, cols = int(kwargs["rows"]), int(kwargs["cols"])
        grid = ((rows + 15) // 16, (cols + 15) // 16)
        scale_bias_kernel_f32[grid](kwargs["x"], kwargs["scale"], kwargs["bias"], kwargs["y"],
                                    rows, cols, int(kwargs["x_stride"]), int(kwargs["y_stride"]),
                                    int(kwargs["vec_stride"]),
                                    BLOCK_M=16, BLOCK_N=16)
        _sync_device()
        return torch.as_strided(kwargs["y"], (rows, cols), (int(kwargs["y_stride"]), 1)).contiguous()

    if op == "residual_add_relu":
        rows, cols = int(kwargs["rows"]), int(kwargs["cols"])
        grid = ((rows + 15) // 16, (cols + 15) // 16)
        residual_add_relu_kernel_f32[grid](kwargs["x"], kwargs["r"], kwargs["y"],
                                           rows, cols, int(kwargs["x_stride"]),
                                           int(kwargs["residual_stride"]), int(kwargs["y_stride"]),
                                           BLOCK_M=16, BLOCK_N=16)
        _sync_device()
        return torch.as_strided(kwargs["y"], (rows, cols), (int(kwargs["y_stride"]), 1)).contiguous()

    if op == "reorder_matmul":
        m, n, k = int(kwargs["M"]), int(kwargs["N"]), int(kwargs["K"])
        grid = ((m + 31) // 32, (n + 31) // 32)
        reorder_matmul_kernel_f32[grid](kwargs["a"], kwargs["order"], kwargs["b"], kwargs["c"],
                                        m, n, k, int(kwargs["lda"]), int(kwargs["lorder"]),
                                        int(kwargs["ldb"]), int(kwargs["ldc"]),
                                        BLOCK_M=32, BLOCK_N=32, BLOCK_K=32)
        _sync_device()
        return torch.as_strided(kwargs["c"], (m, n), (int(kwargs["ldc"]), 1)).contiguous()

    raise ValueError(f"Unknown fused_ops op: {op}")


__all__ = [
    "DEFAULT_CASE_SPECS",
    "CaseSpec",
    "ensure_cuda",
    "make_case_tensors",
    "run_operator",
]
