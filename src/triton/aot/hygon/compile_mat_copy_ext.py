#!/usr/bin/env python3
"""AOT compiler for cudamatrix/mat_copy_ext on the Hygon DTK/HIP platform."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

TRITON_ROOT = Path(__file__).resolve().parents[2]
ROOT = TRITON_ROOT
sys.path.insert(0, str(TRITON_ROOT))

import torch
import triton
from triton.backends import backends
from triton.backends.compiler import GPUTarget
from triton.compiler.compiler import ASTSource

from kernels.cudamatrix.mat_copy_ext import (
    add_mat_blocks_kernel_f32,
    add_mat_blocks_trans_kernel_f32,
    add_mat_blockmat_kernel_f32,
    add_mat_blockmat_trans_kernel_f32,
    add_mat_repeated_kernel_f32,
    add_mat_trans_kernel_f32,
    block_add_mat_mat_kernel_f32,
    copy_from_mat_kernel_f32,
    copy_from_mat_trans_kernel_f32,
    mat_copy_range_clamped_kernel_f32,
)

try:
    from triton.compiler.compiler import AttrsDescriptor
except Exception:  # pragma: no cover - Triton version dependent
    AttrsDescriptor = None


OUTPUT_DIR = ROOT / "generated" / "cudamatrix"
DEFAULT_ARCH = "gfx936"
BLOCK_M = 16
BLOCK_N = 16
BLOCK_K = 16


@dataclass(frozen=True)
class KernelSpec:
    c_name: str
    jit_fn: Any
    signature: dict[str, str]
    constants: dict[str, int]
    ptr_indices: tuple[int, ...]
    params: tuple[tuple[str, str], ...]
    args: tuple[str, ...]
    grid: tuple[str, str, str]
    decl: str
    warmup: Any

    @property
    def kernel_name(self) -> str:
        return self.c_name.removeprefix("triton_")

    @property
    def macro(self) -> str:
        return self.c_name.upper()

    @property
    def symbol(self) -> str:
        return "".join(part.title() for part in self.c_name.removeprefix("triton_").split("_"))


WRAPPER_ONLY_KERNELS = {"triton_add_mat_blockmat_trans_f32"}


def _attrs_descriptor(ptr_indices: tuple[int, ...]):
    if AttrsDescriptor is None:
        return None
    if hasattr(AttrsDescriptor, "from_hints"):
        return AttrsDescriptor.from_hints({idx: 16 for idx in ptr_indices})
    return AttrsDescriptor(divisible_by_16=set(ptr_indices), equal_to_1=set())


def _build_warmup_inputs() -> dict[str, torch.Tensor]:
    rows = 32
    cols = 32
    return {
        "src": torch.randn(rows, cols, device="cuda", dtype=torch.float32),
        "dst": torch.zeros(rows, cols, device="cuda", dtype=torch.float32),
        "src_blocks": torch.randn(rows * 2, cols * 2, device="cuda", dtype=torch.float32),
        "src_small": torch.randn(rows // 2, cols // 2, device="cuda", dtype=torch.float32),
        "src_big": torch.randn(rows * 2, cols, device="cuda", dtype=torch.float32),
    }


def build_kernel_specs() -> tuple[KernelSpec, ...]:
    inputs = _build_warmup_inputs()
    rows = 32
    cols = 32
    src = inputs["src"]
    dst = inputs["dst"]
    src_blocks = inputs["src_blocks"]
    src_small = inputs["src_small"]
    src_big = inputs["src_big"]

    rect_grid = (f"(rows + {BLOCK_M - 1}) / {BLOCK_M}", f"(cols + {BLOCK_N - 1}) / {BLOCK_N}", "1")
    trans_grid = (f"(src_cols + {BLOCK_M - 1}) / {BLOCK_M}", f"(src_rows + {BLOCK_N - 1}) / {BLOCK_N}", "1")
    repeated_grid = (f"(dst_rows + {BLOCK_M - 1}) / {BLOCK_M}", f"(dst_cols + {BLOCK_N - 1}) / {BLOCK_N}", "1")
    clamped_grid = (f"(row_end - row_start + {BLOCK_M - 1}) / {BLOCK_M}", f"(num_cols + {BLOCK_N - 1}) / {BLOCK_N}", "1")
    gemm_grid = (f"(C_rows + {BLOCK_M - 1}) / {BLOCK_M}", f"(C_cols + {BLOCK_N - 1}) / {BLOCK_N}", "1")
    block_gemm_grid = (f"(B_rows + {BLOCK_M - 1}) / {BLOCK_M}", f"(B_cols + {BLOCK_N - 1}) / {BLOCK_N}", "1")

    return (
        KernelSpec(
            "triton_copy_from_mat_f32",
            copy_from_mat_kernel_f32,
            {
                "dst_ptr": "*fp32",
                "src_ptr": "*fp32",
                "rows": "i32",
                "cols": "i32",
                "dst_stride": "i32",
                "src_stride": "i32",
                "BLOCK_M": "constexpr",
                "BLOCK_N": "constexpr",
            },
            {"BLOCK_M": BLOCK_M, "BLOCK_N": BLOCK_N},
            (0, 1),
            (
                ("float*", "dst"),
                ("const float*", "src"),
                ("int", "rows"),
                ("int", "cols"),
                ("int", "dst_stride"),
                ("int", "src_stride"),
            ),
            ("dst", "src", "rows", "cols", "dst_stride", "src_stride"),
            rect_grid,
            "void triton_copy_from_mat_f32_init(void);\n"
            "void triton_copy_from_mat_f32(float* dst, const float* src,\n"
            "                              int rows, int cols,\n"
            "                              int dst_stride, int src_stride,\n"
            "                              CUstream stream);",
            lambda: copy_from_mat_kernel_f32[((rows + BLOCK_M - 1) // BLOCK_M, (cols + BLOCK_N - 1) // BLOCK_N)](
                dst.clone(), src, rows, cols, cols, cols, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N
            ),
        ),
        KernelSpec(
            "triton_copy_from_mat_trans_f32",
            copy_from_mat_trans_kernel_f32,
            {
                "dst_ptr": "*fp32",
                "src_ptr": "*fp32",
                "src_rows": "i32",
                "src_cols": "i32",
                "dst_stride": "i32",
                "src_stride": "i32",
                "BLOCK_M": "constexpr",
                "BLOCK_N": "constexpr",
            },
            {"BLOCK_M": BLOCK_M, "BLOCK_N": BLOCK_N},
            (0, 1),
            (
                ("float*", "dst"),
                ("const float*", "src"),
                ("int", "src_rows"),
                ("int", "src_cols"),
                ("int", "dst_stride"),
                ("int", "src_stride"),
            ),
            ("dst", "src", "src_rows", "src_cols", "dst_stride", "src_stride"),
            trans_grid,
            "void triton_copy_from_mat_trans_f32_init(void);\n"
            "void triton_copy_from_mat_trans_f32(float* dst, const float* src,\n"
            "                                    int src_rows, int src_cols,\n"
            "                                    int dst_stride, int src_stride,\n"
            "                                    CUstream stream);",
            lambda: copy_from_mat_trans_kernel_f32[((cols + BLOCK_M - 1) // BLOCK_M, (rows + BLOCK_N - 1) // BLOCK_N)](
                dst.clone(), src, rows, cols, rows, cols, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N
            ),
        ),
        KernelSpec(
            "triton_add_mat_trans_f32",
            add_mat_trans_kernel_f32,
            {
                "dst_ptr": "*fp32",
                "src_ptr": "*fp32",
                "rows": "i32",
                "cols": "i32",
                "dst_stride": "i32",
                "src_stride": "i32",
                "alpha": "fp32",
                "BLOCK_M": "constexpr",
                "BLOCK_N": "constexpr",
            },
            {"BLOCK_M": BLOCK_M, "BLOCK_N": BLOCK_N},
            (0, 1),
            (
                ("float*", "dst"),
                ("const float*", "src"),
                ("int", "rows"),
                ("int", "cols"),
                ("int", "dst_stride"),
                ("int", "src_stride"),
                ("float", "alpha"),
            ),
            ("dst", "src", "rows", "cols", "dst_stride", "src_stride", "alpha"),
            rect_grid,
            "void triton_add_mat_trans_f32_init(void);\n"
            "void triton_add_mat_trans_f32(float* dst, const float* src,\n"
            "                              int rows, int cols,\n"
            "                              int dst_stride, int src_stride,\n"
            "                              float alpha, CUstream stream);",
            lambda: add_mat_trans_kernel_f32[((rows + BLOCK_M - 1) // BLOCK_M, (cols + BLOCK_N - 1) // BLOCK_N)](
                dst.clone(), src, rows, cols, cols, rows, 1.0, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N
            ),
        ),
        KernelSpec(
            "triton_add_mat_blocks_f32",
            add_mat_blocks_kernel_f32,
            {
                "dst_ptr": "*fp32",
                "src_ptr": "*fp32",
                "rows": "i32",
                "cols": "i32",
                "dst_stride": "i32",
                "src_stride": "i32",
                "num_row_blocks": "i32",
                "num_col_blocks": "i32",
                "alpha": "fp32",
                "BLOCK_M": "constexpr",
                "BLOCK_N": "constexpr",
            },
            {"BLOCK_M": BLOCK_M, "BLOCK_N": BLOCK_N},
            (0, 1),
            (
                ("float*", "dst"),
                ("const float*", "src"),
                ("int", "rows"),
                ("int", "cols"),
                ("int", "dst_stride"),
                ("int", "src_stride"),
                ("int", "num_row_blocks"),
                ("int", "num_col_blocks"),
                ("float", "alpha"),
            ),
            ("dst", "src", "rows", "cols", "dst_stride", "src_stride", "num_row_blocks", "num_col_blocks", "alpha"),
            rect_grid,
            "void triton_add_mat_blocks_f32_init(void);\n"
            "void triton_add_mat_blocks_f32(float* dst, const float* src,\n"
            "                               int rows, int cols,\n"
            "                               int dst_stride, int src_stride,\n"
            "                               int num_row_blocks, int num_col_blocks,\n"
            "                               float alpha, CUstream stream);",
            lambda: add_mat_blocks_kernel_f32[((rows + BLOCK_M - 1) // BLOCK_M, (cols + BLOCK_N - 1) // BLOCK_N)](
                dst.clone(), src_blocks, rows, cols, cols, cols * 2, 2, 2, 1.0, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N
            ),
        ),
        KernelSpec(
            "triton_add_mat_blocks_trans_f32",
            add_mat_blocks_trans_kernel_f32,
            {
                "dst_ptr": "*fp32",
                "src_ptr": "*fp32",
                "rows": "i32",
                "cols": "i32",
                "dst_stride": "i32",
                "src_stride": "i32",
                "num_row_blocks": "i32",
                "num_col_blocks": "i32",
                "alpha": "fp32",
                "BLOCK_M": "constexpr",
                "BLOCK_N": "constexpr",
            },
            {"BLOCK_M": BLOCK_M, "BLOCK_N": BLOCK_N},
            (0, 1),
            (
                ("float*", "dst"),
                ("const float*", "src"),
                ("int", "rows"),
                ("int", "cols"),
                ("int", "dst_stride"),
                ("int", "src_stride"),
                ("int", "num_row_blocks"),
                ("int", "num_col_blocks"),
                ("float", "alpha"),
            ),
            ("dst", "src", "rows", "cols", "dst_stride", "src_stride", "num_row_blocks", "num_col_blocks", "alpha"),
            rect_grid,
            "void triton_add_mat_blocks_trans_f32_init(void);\n"
            "void triton_add_mat_blocks_trans_f32(float* dst, const float* src,\n"
            "                                     int rows, int cols,\n"
            "                                     int dst_stride, int src_stride,\n"
            "                                     int num_row_blocks, int num_col_blocks,\n"
            "                                     float alpha, CUstream stream);",
            lambda: add_mat_blocks_trans_kernel_f32[((rows + BLOCK_M - 1) // BLOCK_M, (cols + BLOCK_N - 1) // BLOCK_N)](
                dst.clone(), src_blocks, rows, cols, cols, rows * 2, 2, 2, 1.0, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N
            ),
        ),
        KernelSpec(
            "triton_add_mat_repeated_f32",
            add_mat_repeated_kernel_f32,
            {
                "dst_ptr": "*fp32",
                "src_ptr": "*fp32",
                "dst_rows": "i32",
                "dst_cols": "i32",
                "dst_stride": "i32",
                "src_rows": "i32",
                "src_cols": "i32",
                "src_stride": "i32",
                "alpha": "fp32",
                "BLOCK_M": "constexpr",
                "BLOCK_N": "constexpr",
            },
            {"BLOCK_M": BLOCK_M, "BLOCK_N": BLOCK_N},
            (0, 1),
            (
                ("float*", "dst"),
                ("const float*", "src"),
                ("int", "dst_rows"),
                ("int", "dst_cols"),
                ("int", "dst_stride"),
                ("int", "src_rows"),
                ("int", "src_cols"),
                ("int", "src_stride"),
                ("float", "alpha"),
            ),
            ("dst", "src", "dst_rows", "dst_cols", "dst_stride", "src_rows", "src_cols", "src_stride", "alpha"),
            repeated_grid,
            "void triton_add_mat_repeated_f32_init(void);\n"
            "void triton_add_mat_repeated_f32(float* dst, const float* src,\n"
            "                                 int dst_rows, int dst_cols, int dst_stride,\n"
            "                                 int src_rows, int src_cols, int src_stride,\n"
            "                                 float alpha, CUstream stream);",
            lambda: add_mat_repeated_kernel_f32[((rows + BLOCK_M - 1) // BLOCK_M, (cols + BLOCK_N - 1) // BLOCK_N)](
                dst.clone(), src_small, rows, cols, cols, rows // 2, cols // 2, cols // 2, 1.0, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N
            ),
        ),
        KernelSpec(
            "triton_mat_copy_range_clamped_f32",
            mat_copy_range_clamped_kernel_f32,
            {
                "dst_ptr": "*fp32",
                "src_ptr": "*fp32",
                "row_start": "i32",
                "row_end": "i32",
                "num_cols": "i32",
                "dst_stride": "i32",
                "src_stride": "i32",
                "clamp_low": "i32",
                "clamp_high": "i32",
                "BLOCK_M": "constexpr",
                "BLOCK_N": "constexpr",
            },
            {"BLOCK_M": BLOCK_M, "BLOCK_N": BLOCK_N},
            (0, 1),
            (
                ("float*", "dst"),
                ("const float*", "src"),
                ("int", "row_start"),
                ("int", "row_end"),
                ("int", "num_cols"),
                ("int", "dst_stride"),
                ("int", "src_stride"),
                ("int", "clamp_low"),
                ("int", "clamp_high"),
            ),
            ("dst", "src", "row_start", "row_end", "num_cols", "dst_stride", "src_stride", "clamp_low", "clamp_high"),
            clamped_grid,
            "void triton_mat_copy_range_clamped_f32_init(void);\n"
            "void triton_mat_copy_range_clamped_f32(float* dst, const float* src,\n"
            "                                       int row_start, int row_end, int num_cols,\n"
            "                                       int dst_stride, int src_stride,\n"
            "                                       int clamp_low, int clamp_high,\n"
            "                                       CUstream stream);",
            lambda: mat_copy_range_clamped_kernel_f32[((rows + BLOCK_M - 1) // BLOCK_M, (cols + BLOCK_N - 1) // BLOCK_N)](
                dst.clone(), src_big, 0, rows, cols, cols, cols, 0, rows * 2 - 1, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N
            ),
        ),
        KernelSpec(
            "triton_add_mat_blockmat_f32",
            add_mat_blockmat_kernel_f32,
            {
                "C_ptr": "*fp32",
                "A_ptr": "*fp32",
                "B_ptr": "*fp32",
                "C_rows": "i32",
                "C_cols": "i32",
                "C_stride": "i32",
                "A_row_stride": "i32",
                "A_col_stride": "i32",
                "B_rows": "i32",
                "B_cols": "i32",
                "B_stride": "i32",
                "alpha": "fp32",
                "beta": "fp32",
                "BLOCK_M": "constexpr",
                "BLOCK_K": "constexpr",
                "BLOCK_N": "constexpr",
            },
            {"BLOCK_M": BLOCK_M, "BLOCK_K": BLOCK_K, "BLOCK_N": BLOCK_N},
            (0, 1, 2),
            (
                ("float*", "C"),
                ("const float*", "A"),
                ("const float*", "B"),
                ("int", "C_rows"),
                ("int", "C_cols"),
                ("int", "C_stride"),
                ("int", "A_row_stride"),
                ("int", "A_col_stride"),
                ("int", "B_rows"),
                ("int", "B_cols"),
                ("int", "B_stride"),
                ("float", "alpha"),
                ("float", "beta"),
            ),
            ("C", "A", "B", "C_rows", "C_cols", "C_stride", "A_row_stride", "A_col_stride", "B_rows", "B_cols", "B_stride", "alpha", "beta"),
            gemm_grid,
            "void triton_add_mat_blockmat_f32_init(void);\n"
            "void triton_add_mat_blockmat_f32(float* C, const float* A, const float* B,\n"
            "                                 int C_rows, int C_cols, int C_stride,\n"
            "                                 int A_row_stride, int A_col_stride,\n"
            "                                 int B_rows, int B_cols, int B_stride,\n"
            "                                 float alpha, float beta, CUstream stream);",
            lambda: add_mat_blockmat_kernel_f32[((rows + BLOCK_M - 1) // BLOCK_M, (cols // 2 + BLOCK_N - 1) // BLOCK_N)](
                dst.clone(), src, src_small, rows, cols // 2, cols, cols, 1, rows // 2, cols // 2, cols // 2, 1.0, 1.0,
                BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K, BLOCK_N=BLOCK_N
            ),
        ),
        KernelSpec(
            "triton_add_mat_blockmat_trans_f32",
            add_mat_blockmat_trans_kernel_f32,
            {
                "C_ptr": "*fp32",
                "A_ptr": "*fp32",
                "B_ptr": "*fp32",
                "C_rows": "i32",
                "C_cols": "i32",
                "C_stride": "i32",
                "A_row_stride": "i32",
                "A_col_stride": "i32",
                "B_rows": "i32",
                "B_cols": "i32",
                "B_stride": "i32",
                "alpha": "fp32",
                "beta": "fp32",
                "BLOCK_M": "constexpr",
                "BLOCK_K": "constexpr",
                "BLOCK_N": "constexpr",
            },
            {"BLOCK_M": BLOCK_M, "BLOCK_K": BLOCK_K, "BLOCK_N": BLOCK_N},
            (0, 1, 2),
            (
                ("float*", "C"),
                ("const float*", "A"),
                ("const float*", "B"),
                ("int", "C_rows"),
                ("int", "C_cols"),
                ("int", "C_stride"),
                ("int", "A_row_stride"),
                ("int", "A_col_stride"),
                ("int", "B_rows"),
                ("int", "B_cols"),
                ("int", "B_stride"),
                ("float", "alpha"),
                ("float", "beta"),
            ),
            ("C", "A", "B", "C_rows", "C_cols", "C_stride", "A_row_stride", "A_col_stride", "B_rows", "B_cols", "B_stride", "alpha", "beta"),
            gemm_grid,
            "void triton_add_mat_blockmat_trans_f32_init(void);\n"
            "void triton_add_mat_blockmat_trans_f32(float* C, const float* A, const float* B,\n"
            "                                       int C_rows, int C_cols, int C_stride,\n"
            "                                       int A_row_stride, int A_col_stride,\n"
            "                                       int B_rows, int B_cols, int B_stride,\n"
            "                                       float alpha, float beta, CUstream stream);",
            lambda: add_mat_blockmat_trans_kernel_f32[((rows + BLOCK_M - 1) // BLOCK_M, (rows // 2 + BLOCK_N - 1) // BLOCK_N)](
                dst.clone(), src, src_small, rows, rows // 2, cols, cols, 1, rows // 2, cols // 2, cols // 2, 1.0, 1.0,
                BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K, BLOCK_N=BLOCK_N
            ),
        ),
        KernelSpec(
            "triton_block_add_mat_mat_f32",
            block_add_mat_mat_kernel_f32,
            {
                "B_ptr": "*fp32",
                "C_ptr": "*fp32",
                "D_ptr": "*fp32",
                "B_rows": "i32",
                "B_cols": "i32",
                "B_stride": "i32",
                "C_row_stride": "i32",
                "C_col_stride": "i32",
                "D_row_stride": "i32",
                "D_col_stride": "i32",
                "K": "i32",
                "alpha": "fp32",
                "beta": "fp32",
                "BLOCK_M": "constexpr",
                "BLOCK_K": "constexpr",
                "BLOCK_N": "constexpr",
            },
            {"BLOCK_M": BLOCK_M, "BLOCK_K": BLOCK_K, "BLOCK_N": BLOCK_N},
            (0, 1, 2),
            (
                ("float*", "B"),
                ("const float*", "C"),
                ("const float*", "D"),
                ("int", "B_rows"),
                ("int", "B_cols"),
                ("int", "B_stride"),
                ("int", "C_row_stride"),
                ("int", "C_col_stride"),
                ("int", "D_row_stride"),
                ("int", "D_col_stride"),
                ("int", "K"),
                ("float", "alpha"),
                ("float", "beta"),
            ),
            ("B", "C", "D", "B_rows", "B_cols", "B_stride", "C_row_stride", "C_col_stride", "D_row_stride", "D_col_stride", "K", "alpha", "beta"),
            block_gemm_grid,
            "void triton_block_add_mat_mat_f32_init(void);\n"
            "void triton_block_add_mat_mat_f32(float* B, const float* C, const float* D,\n"
            "                                  int B_rows, int B_cols, int B_stride,\n"
            "                                  int C_row_stride, int C_col_stride,\n"
            "                                  int D_row_stride, int D_col_stride,\n"
            "                                  int K, float alpha, float beta, CUstream stream);",
            lambda: block_add_mat_mat_kernel_f32[((rows + BLOCK_M - 1) // BLOCK_M, (cols + BLOCK_N - 1) // BLOCK_N)](
                dst.clone(), src, src, rows, cols, cols, cols, 1, cols, 1, cols // 2, 1.0, 1.0,
                BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K, BLOCK_N=BLOCK_N
            ),
        ),
    )


def compile_kernel(spec: KernelSpec, arch: str):
    target = GPUTarget("hip", arch, 0)
    backend = backends["amd"].compiler(target)
    options = backend.parse_options({"num_warps": 4, "num_stages": 0, "kernel_name": spec.kernel_name, "opt_level": "O1"})
    source = ASTSource(fn=spec.jit_fn, signature=spec.signature, constants=spec.constants, attrs=_attrs_descriptor(spec.ptr_indices))
    compiled = triton.compile(source, target=target, options=options.__dict__)
    kernel_name = getattr(compiled.metadata, "name", None)
    if not kernel_name:
        raise RuntimeError(f"{spec.c_name}: Triton metadata did not expose a kernel name")
    hsaco = compiled.asm.get("hsaco")
    if not isinstance(hsaco, (bytes, bytearray)):
        raise RuntimeError(f"{spec.c_name}: Triton compile did not emit hsaco; asm keys={sorted(compiled.asm)}")
    num_warps = getattr(compiled.metadata, "num_warps", 4)
    shared_mem = getattr(compiled.metadata, "shared", 0)
    return compiled, bytes(hsaco), str(kernel_name), int(num_warps) * 64, int(shared_mem)


def _write_stage_files(spec: KernelSpec, compiled, stage_dir: Path) -> list[str]:
    kernel_stage_dir = stage_dir / spec.kernel_name
    kernel_stage_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    for stage_name, payload in compiled.asm.items():
        path = kernel_stage_dir / f"{spec.kernel_name}.{stage_name}"
        if isinstance(payload, bytes):
            path.write_bytes(payload)
        else:
            path.write_text(str(payload), encoding="utf-8")
        written.append(str(path))
    return written


def _write_bytes_header(spec: KernelSpec, hsaco: bytes, kernel_name: str, arch: str, num_threads: int, shared_mem: int) -> Path:
    out_path = OUTPUT_DIR / f"{spec.c_name}_hsaco.h"
    chunks = (len(hsaco) + 15) // 16
    hex_lines = []
    for idx, offset in enumerate(range(0, len(hsaco), 16)):
        chunk = hsaco[offset : offset + 16]
        values = ", ".join(f"0x{byte:02x}" for byte in chunk)
        comma = "," if idx < chunks - 1 else ""
        hex_lines.append(f"    {values}{comma}")
    out_path.write_text(
        f"""\
// AUTO-GENERATED by aot/hygon/compile_mat_copy_ext.py -- DO NOT EDIT
// arch={arch}, threads_per_block={num_threads}, shared={shared_mem}
#pragma once

#include <stddef.h>

#define {spec.macro}_KERNEL_NAME  "{kernel_name}"
#define {spec.macro}_ARCH         "{arch}"
#define {spec.macro}_NUM_THREADS  {num_threads}
#define {spec.macro}_SHARED       {shared_mem}

static const unsigned char k{spec.symbol}Hsaco[] = {{
{chr(10).join(hex_lines)}
}};

static const size_t k{spec.symbol}HsacoSize = sizeof(k{spec.symbol}Hsaco);
""",
        encoding="utf-8",
    )
    return out_path


def _write_combined_header(specs: tuple[KernelSpec, ...]) -> Path:
    out_path = OUTPUT_DIR / "triton_mat_copy_ext.h"
    out_path.write_text(
        "// AUTO-GENERATED by aot/hygon/compile_mat_copy_ext.py -- DO NOT EDIT\n"
        "// C/C++ callable interface for Triton mat_copy_ext kernels.\n"
        "#pragma once\n\n"
        "#if defined(HAVE_CUDA) && HAVE_CUDA == 1 && !defined(__IS_HIP_COMPILE__) && !defined(__HIP_PLATFORM_AMD__)\n"
        "#include <cuda.h>\n"
        "#else\n"
        "#ifndef CUstream\n"
        "typedef void* CUstream;\n"
        "#endif\n"
        "#endif\n"
        "#include <stdint.h>\n\n"
        "#ifdef __cplusplus\n"
        "extern \"C\" {\n"
        "#endif\n\n"
        + "\n\n".join(spec.decl for spec in specs)
        + "\n\n#ifdef __cplusplus\n"
        "}  // extern \"C\"\n"
        "#endif\n",
        encoding="utf-8",
    )
    return out_path


def _make_launcher(spec: KernelSpec, shared_mem: int) -> str:
    param_str = ",\n    ".join(f"{ctype} {name}" for ctype, name in spec.params)
    arg_lines = "\n  ".join(f"void* _a{idx} = (void*)&{name};" for idx, name in enumerate(spec.args))
    arg_array = ", ".join(f"_a{idx}" for idx in range(len(spec.args)))
    gx, gy, gz = spec.grid
    symbol = spec.c_name
    return f"""\
static hipModule_t g_{symbol}_module = nullptr;
static hipFunction_t g_{symbol}_function = nullptr;
static std::once_flag g_{symbol}_once;

extern "C" void {spec.c_name}_init(void) {{
  std::call_once(g_{symbol}_once, []() {{
    TRITON_HIP_CHECK(hipInit(0));
    TRITON_HIP_CHECK(hipModuleLoadData(&g_{symbol}_module, k{spec.symbol}Hsaco));
    TRITON_HIP_CHECK(hipModuleGetFunction(&g_{symbol}_function,
                                          g_{symbol}_module,
                                          {spec.macro}_KERNEL_NAME));
  }});
  return;
}}

extern "C" void {spec.c_name}(
    {param_str},
    CUstream stream) {{
  {spec.c_name}_init();
  {arg_lines}
  void* _args[] = {{ {arg_array} }};
  TRITON_HIP_CHECK(hipModuleLaunchKernel(
      g_{symbol}_function,
      (unsigned)({gx}), (unsigned)({gy}), (unsigned)({gz}),
      {spec.macro}_NUM_THREADS, 1, 1,
      {shared_mem},
      reinterpret_cast<hipStream_t>(stream),
      _args,
      nullptr));
  return;
}}
"""


def _make_blockmat_trans_wrapper() -> str:
    return """\
extern "C" void triton_add_mat_blockmat_trans_f32_init(void) {
  triton_block_add_mat_mat_f32_init();
  return;
}

extern "C" void triton_add_mat_blockmat_trans_f32(
    float* C, const float* A, const float* B,
    int C_rows, int C_cols, int C_stride,
    int A_row_stride, int A_col_stride,
    int B_rows, int B_cols, int B_stride,
    float alpha, float beta, CUstream stream) {
  triton_block_add_mat_mat_f32_init();
  triton_block_add_mat_mat_f32(
      C, A, B,
      C_rows, C_cols, C_stride,
      A_row_stride, A_col_stride,
      1, B_stride,
      B_cols, alpha, beta, stream);
  return;
}
"""


def _write_combined_launcher(headers: list[Path], specs: tuple[KernelSpec, ...], shared_mem: dict[str, int]) -> Path:
    out_path = OUTPUT_DIR / "triton_mat_copy_ext.cc"
    includes = "\n".join(f'#include "{path.name}"' for path in headers)
    bodies = []
    for spec in specs:
        if spec.c_name in WRAPPER_ONLY_KERNELS:
            bodies.append(_make_blockmat_trans_wrapper())
        else:
            bodies.append(_make_launcher(spec, shared_mem[spec.c_name]))
    out_path.write_text(
        "// AUTO-GENERATED by aot/hygon/compile_mat_copy_ext.py -- DO NOT EDIT\n"
        "// HIP module launchers for Triton mat_copy_ext kernels.\n\n"
        "#include \"triton_mat_copy_ext.h\"\n"
        f"{includes}\n\n"
        "#include <hip/hip_runtime_api.h>\n\n"
        "#include <cstdio>\n"
        "#include <cstdlib>\n"
        "#include <mutex>\n"
        "#include <stdint.h>\n\n"
        "#define TRITON_HIP_CHECK(call)                                                    \\\n"
        "  do {                                                                            \\\n"
        "    hipError_t _err = (call);                                                     \\\n"
        "    if (_err != hipSuccess) {                                                     \\\n"
        "      fprintf(stderr, \"[triton_mat_copy_ext] HIP error %d: %s at %s:%d\\n\",     \\\n"
        "              (int)_err, hipGetErrorString(_err), __FILE__, __LINE__);           \\\n"
        "      abort();                                                                   \\\n"
        "    }                                                                             \\\n"
        "  } while (0)\n\n"
        + "\n\n".join(bodies),
        encoding="utf-8",
    )
    return out_path


def build_shared_object(source: Path, output_so: Path) -> dict[str, object]:
    dtk_root = Path(os.environ.get("DTKROOT", "/opt/dtk-25.04.2"))
    hipcc = Path(os.environ.get("HIPCC", str(dtk_root / "bin" / "hipcc")))
    if output_so.exists():
        output_so.unlink()
    command = [
        str(hipcc),
        "-shared",
        "-fPIC",
        "-std=c++17",
        "-I",
        str(source.parent),
        "-I",
        str(dtk_root / "hip" / "include"),
        "-I",
        str(dtk_root / "include"),
        str(source),
        "-o",
        str(output_so),
    ]
    output_so.parent.mkdir(parents=True, exist_ok=True)
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    return {
        "command": shlex.join(command),
        "returncode": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
        "output_so": str(output_so),
        "output_exists": output_so.exists(),
    }


def _resolve_output_so(arg_output_so: Path | None) -> Path:
    if arg_output_so is not None:
        return arg_output_so
    expected = os.environ.get("KERNEL_TEST_EXPECTED_ARTIFACT")
    if expected:
        return Path(expected)
    return OUTPUT_DIR / "triton_mat_copy_ext.so"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AOT compile mat_copy_ext for Hygon DTK/HIP")
    parser.add_argument("--arch", default=DEFAULT_ARCH, help=f"Target HIP arch (default: {DEFAULT_ARCH})")
    parser.add_argument("--sm", type=int, default=None, help="Accepted for shared runner compatibility; ignored for HIP")
    parser.add_argument("--kernel", default=None, help="Optional C ABI function name to compile")
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--stage-dir", type=Path, default=None)
    parser.add_argument("--output-so", type=Path, default=None)
    args = parser.parse_args(argv)

    if not torch.cuda.is_available():
        raise SystemExit("Hygon DTK torch.cuda device is required for mat_copy_ext AOT warm-up")

    specs = build_kernel_specs()
    selected = [spec for spec in specs if args.kernel in {None, "all", spec.c_name, spec.kernel_name}]
    if not selected:
        raise SystemExit(f"Unknown mat_copy_ext kernel: {args.kernel}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stage_dir = args.stage_dir or OUTPUT_DIR
    output_so = _resolve_output_so(args.output_so)
    compiled_records: list[dict[str, Any]] = []
    stage_files: list[str] = []
    hsaco_headers: list[Path] = []
    shared_mem: dict[str, int] = {}
    failed: list[str] = []

    for spec in selected:
        try:
            if spec.c_name in WRAPPER_ONLY_KERNELS:
                compiled_records.append(
                    {
                        "c_name": spec.c_name,
                        "kernel_name": "wrapper:triton_block_add_mat_mat_f32",
                        "status": "ready",
                        "note": "HIP wrapper reuses triton_block_add_mat_mat_f32 with transposed stride mapping",
                    }
                )
            else:
                spec.warmup()
                torch.cuda.synchronize()
                compiled, hsaco, kernel_name, num_threads, kernel_shared = compile_kernel(spec, args.arch)
                stage_files.extend(_write_stage_files(spec, compiled, stage_dir))
                hsaco_headers.append(_write_bytes_header(spec, hsaco, kernel_name, args.arch, num_threads, kernel_shared))
                shared_mem[spec.c_name] = kernel_shared
                compiled_records.append(
                    {
                        "c_name": spec.c_name,
                        "kernel_name": kernel_name,
                        "hsaco_header": str(hsaco_headers[-1]),
                        "num_threads": num_threads,
                        "shared_mem": kernel_shared,
                        "status": "ready",
                    }
                )
        except Exception as exc:
            failed.append(spec.c_name)
            compiled_records.append({"c_name": spec.c_name, "status": "failed", "error": repr(exc)})

    build: dict[str, object] = {"status": "skipped", "reason": "compile failures present"}
    c_header = None
    cc_launcher = None
    if not failed and len(selected) == len(specs):
        c_header = _write_combined_header(specs)
        cc_launcher = _write_combined_launcher(hsaco_headers, specs, shared_mem)
        build = build_shared_object(cc_launcher, output_so)
    elif not failed:
        build = {"status": "ready", "reason": "single-kernel compile requested; module launcher not rebuilt"}

    generated_paths = [*hsaco_headers]
    if c_header:
        generated_paths.append(c_header)
    if cc_launcher:
        generated_paths.append(cc_launcher)
    if output_so.exists():
        generated_paths.append(output_so)
    generated_files = [str(path) for path in generated_paths]
    status = "ready" if not failed and (len(selected) != len(specs) or (build.get("returncode") == 0 and build.get("output_exists"))) else "failed"
    manifest = {
        "schema_version": "1.0",
        "platform": "hygon",
        "module": "mat_copy_ext",
        "backend": "amd",
        "target_backend": "hip",
        "arch": args.arch,
        "kernel_count": len(specs),
        "selected_count": len(selected),
        "compiled_count": len([record for record in compiled_records if record.get("status") == "ready"]),
        "failed_count": len(failed),
        "status": status,
        "stage_dir": str(stage_dir),
        "kernels": compiled_records,
        "stage_files": stage_files,
        "headers": [str(path) for path in hsaco_headers] + ([str(c_header)] if c_header else []),
        "launcher": str(cc_launcher) if cc_launcher else "",
        "output_so": str(output_so),
        "generated_files": generated_files,
        "build": build,
        "triton_version": getattr(triton, "__version__", "unknown"),
    }
    if args.manifest:
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0 if status == "ready" else 1


if __name__ == "__main__":
    raise SystemExit(main())
