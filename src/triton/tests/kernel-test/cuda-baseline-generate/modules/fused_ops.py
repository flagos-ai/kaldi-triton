"""CUDA baseline generation for fused_ops.

The fused kernels have no CUDA counterpart in cu-kernels.cu, so the baseline
is the torch GPU reference from operators.fused_ops (cuBLAS matmul,
broadcasting, gather) computed on an NVIDIA host with a fixed seed.
"""

from __future__ import annotations

from baseline_compare.fused_ops import generate_cuda_baseline_bundle

__all__ = ["generate_cuda_baseline_bundle"]
