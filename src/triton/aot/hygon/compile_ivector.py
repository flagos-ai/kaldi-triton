#!/usr/bin/env python3
"""AOT compiler for cudafeat/ivector on the Hygon DTK/HIP platform."""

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

import triton
from triton.backends import backends
from triton.backends.compiler import GPUTarget
from triton.compiler.compiler import ASTSource

from kernels.cudafeat.ivector import (
    MATMUL_NT_T_TUNED_CONFIGS,
    batched_gemv_reduce_kernel,
    get_matrix_sum_double_buffer_kernel,
    matmul_nt_t_grouped_kernel,
    matmul_nt_t_kernel,
    matmul_t_nt_kernel,
    matvec_t_kernel,
    splice_features_kernel,
    square_matrix_kernel,
    update_linear_and_quadratic_terms_kernel,
)

try:
    from triton.compiler.compiler import AttrsDescriptor
except Exception:  # pragma: no cover - Triton version dependent
    AttrsDescriptor = None


OUTPUT_DIR = ROOT / "generated" / "cudafeat"
DEFAULT_ARCH = "gfx936"
BLOCK_M = 32
BLOCK_N = 32
BLOCK = 128
BLOCK_COL = 64
BLOCK_ROW = 32
BLOCK_DB_R = 4
BLOCK_DB_C = 32
BLOCK_ULQ = 1024
BLOCK_K = 32


@dataclass(frozen=True)
class KernelSpec:
    c_name: str
    jit_fn: Any
    signature: dict[str, str]
    constants: dict[str, Any]
    ptr_indices: tuple[int, ...]
    params: tuple[tuple[str, str], ...]
    args: tuple[str, ...]
    grid: tuple[str, str, str]
    decl: str

    @property
    def kernel_name(self) -> str:
        return self.c_name.removeprefix("triton_")

    @property
    def macro(self) -> str:
        return self.c_name.upper()

    @property
    def symbol(self) -> str:
        return "".join(part.title() for part in self.c_name.removeprefix("triton_").split("_"))


def _attrs_descriptor(ptr_indices: tuple[int, ...]):
    if AttrsDescriptor is None:
        return None
    if hasattr(AttrsDescriptor, "from_hints"):
        return AttrsDescriptor.from_hints({idx: 16 for idx in ptr_indices})
    return AttrsDescriptor(divisible_by_16=set(ptr_indices), equal_to_1=set())


KERNEL_SPECS: tuple[KernelSpec, ...] = (
    KernelSpec(
        "triton_square_matrix_f32",
        square_matrix_kernel,
        {
            "feats_ptr": "*fp32",
            "feats_sq_ptr": "*fp32",
            "num_rows": "i32",
            "num_cols": "i32",
            "ldf": "i32",
            "lds": "i32",
            "BLOCK_M": "constexpr",
            "BLOCK_N": "constexpr",
        },
        {"BLOCK_M": BLOCK_M, "BLOCK_N": BLOCK_N},
        (0, 1),
        (
            ("const float*", "feats"),
            ("float*", "feats_sq"),
            ("int", "num_rows"),
            ("int", "num_cols"),
            ("int", "ldf"),
            ("int", "lds"),
        ),
        ("feats", "feats_sq", "num_rows", "num_cols", "ldf", "lds"),
        (f"(num_rows + {BLOCK_M - 1}) / {BLOCK_M}", f"(num_cols + {BLOCK_N - 1}) / {BLOCK_N}", "1"),
        "void triton_square_matrix_f32_init(void);\n"
        "void triton_square_matrix_f32(const float* feats, float* feats_sq, int num_rows, int num_cols, int ldf, int lds, CUstream stream);",
    ),
    KernelSpec(
        "triton_splice_features_f32",
        splice_features_kernel,
        {
            "feats_ptr": "*fp32",
            "sfeats_ptr": "*fp32",
            "num_frames": "i32",
            "feat_dim": "i32",
            "left": "i32",
            "size": "i32",
            "ldf": "i32",
            "lds": "i32",
            "BLOCK": "constexpr",
        },
        {"BLOCK": BLOCK},
        (0, 1),
        (
            ("const float*", "feats"),
            ("float*", "sfeats"),
            ("int", "num_frames"),
            ("int", "feat_dim"),
            ("int", "left"),
            ("int", "size"),
            ("int", "ldf"),
            ("int", "lds"),
        ),
        ("feats", "sfeats", "num_frames", "feat_dim", "left", "size", "ldf", "lds"),
        ("num_frames", "1", "1"),
        "void triton_splice_features_f32_init(void);\n"
        "void triton_splice_features_f32(const float* feats, float* sfeats, int num_frames, int feat_dim, int left, int size, int ldf, int lds, CUstream stream);",
    ),
    KernelSpec(
        "triton_batched_gemv_reduce_f32",
        batched_gemv_reduce_kernel,
        {
            "A_ptr": "*fp32",
            "X_ptr": "*fp32",
            "C_ptr": "*fp32",
            "rows": "i32",
            "cols": "i32",
            "lda": "i32",
            "ldx": "i32",
            "batch_size": "i32",
            "BLOCK_COL": "constexpr",
            "BLOCK_ROW": "constexpr",
        },
        {"BLOCK_COL": BLOCK_COL, "BLOCK_ROW": BLOCK_ROW},
        (0, 1, 2),
        (
            ("const float*", "A"),
            ("const float*", "X"),
            ("float*", "C"),
            ("int", "rows"),
            ("int", "cols"),
            ("int", "lda"),
            ("int", "ldx"),
            ("int", "batch_size"),
        ),
        ("A", "X", "C", "rows", "cols", "lda", "ldx", "batch_size"),
        (f"(cols + {BLOCK_COL - 1}) / {BLOCK_COL}", "1", "1"),
        "void triton_batched_gemv_reduce_f32_init(void);\n"
        "void triton_batched_gemv_reduce_f32(const float* A, const float* X, float* C, int rows, int cols, int lda, int ldx, int batch_size, CUstream stream);",
    ),
    KernelSpec(
        "triton_get_matrix_sum_double_buffer_f32",
        get_matrix_sum_double_buffer_kernel,
        {
            "A_ptr": "*fp32",
            "retval_ptr": "*fp32",
            "b": "i32",
            "num_rows": "i32",
            "num_cols": "i32",
            "lda": "i32",
            "scale": "fp32",
            "BLOCK_ROW": "constexpr",
            "BLOCK_COL": "constexpr",
        },
        {"BLOCK_ROW": BLOCK_DB_R, "BLOCK_COL": BLOCK_DB_C},
        (0, 1),
        (
            ("float*", "A"),
            ("float*", "retval"),
            ("int", "b"),
            ("int", "num_rows"),
            ("int", "num_cols"),
            ("int", "lda"),
            ("float", "scale"),
        ),
        ("A", "retval", "b", "num_rows", "num_cols", "lda", "scale"),
        (f"(num_rows + {BLOCK_DB_R - 1}) / {BLOCK_DB_R}", f"(num_cols + {BLOCK_DB_C - 1}) / {BLOCK_DB_C}", "1"),
        "void triton_get_matrix_sum_double_buffer_f32_init(void);\n"
        "void triton_get_matrix_sum_double_buffer_f32(float* A, float* retval, int b, int num_rows, int num_cols, int lda, float scale, CUstream stream);",
    ),
    KernelSpec(
        "triton_update_linear_and_quadratic_terms_f32",
        update_linear_and_quadratic_terms_kernel,
        {
            "n": "i32",
            "old_num_frames": "fp32",
            "prior_offset": "fp32",
            "cur_tot_weight_ptr": "*fp32",
            "max_count": "i32",
            "quadratic_ptr": "*fp32",
            "linear_ptr": "*fp32",
            "BLOCK": "constexpr",
        },
        {"BLOCK": BLOCK_ULQ},
        (3, 5, 6),
        (
            ("int", "n"),
            ("float", "old_num_frames"),
            ("float", "prior_offset"),
            ("float*", "cur_tot_weight"),
            ("int", "max_count"),
            ("float*", "quadratic"),
            ("float*", "linear"),
        ),
        ("n", "old_num_frames", "prior_offset", "cur_tot_weight", "max_count", "quadratic", "linear"),
        ("1", "1", "1"),
        "void triton_update_linear_and_quadratic_terms_f32_init(void);\n"
        "void triton_update_linear_and_quadratic_terms_f32(int n, float old_num_frames, float prior_offset, float* cur_tot_weight, int max_count, float* quadratic, float* linear, CUstream stream);",
    ),
    KernelSpec(
        "triton_matmul_nt_t_f32",
        matmul_nt_t_kernel,
        {
            "A_ptr": "*fp32",
            "B_ptr": "*fp32",
            "C_ptr": "*fp32",
            "M": "i32",
            "N": "i32",
            "K": "i32",
            "lda": "i32",
            "ldb": "i32",
            "ldc": "i32",
            "alpha": "fp32",
            "beta": "fp32",
            "BLOCK_M": "constexpr",
            "BLOCK_N": "constexpr",
            "BLOCK_K": "constexpr",
        },
        {"BLOCK_M": BLOCK_M, "BLOCK_N": BLOCK_N, "BLOCK_K": BLOCK_K},
        (0, 1, 2),
        (
            ("const float*", "A"),
            ("const float*", "B"),
            ("float*", "C"),
            ("int", "M"),
            ("int", "N"),
            ("int", "K"),
            ("int", "lda"),
            ("int", "ldb"),
            ("int", "ldc"),
            ("float", "alpha"),
            ("float", "beta"),
        ),
        ("A", "B", "C", "M", "N", "K", "lda", "ldb", "ldc", "alpha", "beta"),
        (f"(M + {BLOCK_M - 1}) / {BLOCK_M}", f"(N + {BLOCK_N - 1}) / {BLOCK_N}", "1"),
        "void triton_matmul_nt_t_f32_init(void);\n"
        "void triton_matmul_nt_t_f32(const float* A, const float* B, float* C, int M, int N, int K, int lda, int ldb, int ldc, float alpha, float beta, CUstream stream);",
    ),
    KernelSpec(
        "triton_matmul_t_nt_f32",
        matmul_t_nt_kernel,
        {
            "A_ptr": "*fp32",
            "B_ptr": "*fp32",
            "C_ptr": "*fp32",
            "M": "i32",
            "N": "i32",
            "K": "i32",
            "lda": "i32",
            "ldb": "i32",
            "ldc": "i32",
            "alpha": "fp32",
            "beta": "fp32",
            "BLOCK_M": "constexpr",
            "BLOCK_N": "constexpr",
            "BLOCK_K": "constexpr",
        },
        {"BLOCK_M": BLOCK_M, "BLOCK_N": BLOCK_N, "BLOCK_K": BLOCK_K},
        (0, 1, 2),
        (
            ("const float*", "A"),
            ("const float*", "B"),
            ("float*", "C"),
            ("int", "M"),
            ("int", "N"),
            ("int", "K"),
            ("int", "lda"),
            ("int", "ldb"),
            ("int", "ldc"),
            ("float", "alpha"),
            ("float", "beta"),
        ),
        ("A", "B", "C", "M", "N", "K", "lda", "ldb", "ldc", "alpha", "beta"),
        (f"(M + {BLOCK_M - 1}) / {BLOCK_M}", f"(N + {BLOCK_N - 1}) / {BLOCK_N}", "1"),
        "void triton_matmul_t_nt_f32_init(void);\n"
        "void triton_matmul_t_nt_f32(const float* A, const float* B, float* C, int M, int N, int K, int lda, int ldb, int ldc, float alpha, float beta, CUstream stream);",
    ),
    KernelSpec(
        "triton_matvec_t_f32",
        matvec_t_kernel,
        {
            "A_ptr": "*fp32",
            "x_ptr": "*fp32",
            "y_ptr": "*fp32",
            "rows": "i32",
            "cols": "i32",
            "lda": "i32",
            "alpha": "fp32",
            "beta": "fp32",
            "BLOCK_COL": "constexpr",
            "BLOCK_ROW": "constexpr",
        },
        {"BLOCK_COL": BLOCK_COL, "BLOCK_ROW": BLOCK_ROW},
        (0, 1, 2),
        (
            ("const float*", "A"),
            ("const float*", "x"),
            ("float*", "y"),
            ("int", "rows"),
            ("int", "cols"),
            ("int", "lda"),
            ("float", "alpha"),
            ("float", "beta"),
        ),
        ("A", "x", "y", "rows", "cols", "lda", "alpha", "beta"),
        (f"(cols + {BLOCK_COL - 1}) / {BLOCK_COL}", "1", "1"),
        "void triton_matvec_t_f32_init(void);\n"
        "void triton_matvec_t_f32(const float* A, const float* x, float* y, int rows, int cols, int lda, float alpha, float beta, CUstream stream);",
    ),
)


def compile_kernel(spec: KernelSpec, arch: str):
    target = GPUTarget("hip", arch, 0)
    backend = backends["amd"].compiler(target)
    options = backend.parse_options(
        {"num_warps": 4, "num_stages": 0, "kernel_name": spec.kernel_name, "opt_level": "O1"}
    )
    source = ASTSource(
        fn=spec.jit_fn,
        signature=spec.signature,
        constants=spec.constants,
        attrs=_attrs_descriptor(spec.ptr_indices),
    )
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


# ---------------------------------------------------------------------------
# matmul_nt_t shape-specialized grouped variants
# ---------------------------------------------------------------------------
# Mirrors aot/nvidia/compile_ivector.py: each entry in the hip tuned table
# (MATMUL_NT_T_TUNED_CONFIGS["hip"]) becomes one compiled grouped-variant
# hsaco.  Identical geometries are deduplicated so one hsaco serves several
# (N, K) keys.  The C launcher matches the GEMM weight structure (N, K) at
# runtime and falls back to the generic 32x32x32 path otherwise.

_GROUPED_SIGNATURE = {
    "A_ptr": "*fp32",
    "B_ptr": "*fp32",
    "C_ptr": "*fp32",
    "M": "i32",
    "N": "i32",
    "K": "i32",
    "lda": "i32",
    "ldb": "i32",
    "ldc": "i32",
    "alpha": "fp32",
    "beta": "fp32",
    "BLOCK_M": "constexpr",
    "BLOCK_N": "constexpr",
    "BLOCK_K": "constexpr",
    "GROUP_M": "constexpr",
}
_GROUPED_PTR_INDICES = (0, 1, 2)


@dataclass(frozen=True)
class GroupedVariant:
    index: int
    matches: list[tuple[int, int]]
    block_m: int
    block_n: int
    block_k: int
    group_m: int
    num_warps: int
    num_stages: int
    hsaco: bytes
    kernel_name: str
    nthreads: int
    shared_mem: int

    @property
    def suffix(self) -> str:
        return (f"v{self.index}_bm{self.block_m}bn{self.block_n}"
                f"bk{self.block_k}g{self.group_m}")

    @property
    def c_name(self) -> str:
        return f"triton_matmul_nt_t_f32_{self.suffix}"

    @property
    def macro(self) -> str:
        return self.c_name.upper()

    @property
    def symbol(self) -> str:
        return "".join(part.title() for part in self.c_name.removeprefix("triton_").split("_"))


def compile_grouped_variant(arch: str, n_key: int, k_key: int,
                            cfg: dict[str, Any]) -> tuple[bytes, str, int, int]:
    """Compile one grouped-kernel specialization for the (N, K) tuned config."""
    target = GPUTarget("hip", arch, 0)
    backend = backends["amd"].compiler(target)
    num_warps = int(cfg.get("num_warps", 4))
    num_stages = int(cfg.get("num_stages", 0))
    options = backend.parse_options(
        {"num_warps": num_warps, "num_stages": num_stages,
         "kernel_name": "matmul_nt_t_grouped_kernel", "opt_level": "O1"}
    )
    constants = {
        "BLOCK_M": cfg["BLOCK_M"], "BLOCK_N": cfg["BLOCK_N"],
        "BLOCK_K": cfg["BLOCK_K"], "GROUP_M": cfg["GROUP_M"],
    }
    source = ASTSource(
        fn=matmul_nt_t_grouped_kernel,
        signature=_GROUPED_SIGNATURE,
        constants=constants,
        attrs=_attrs_descriptor(_GROUPED_PTR_INDICES),
    )
    compiled = triton.compile(source, target=target, options=options.__dict__)
    kname = getattr(compiled.metadata, "name", None)
    if not kname:
        raise RuntimeError(f"grouped variant (N,K={n_key},{k_key}): no kernel name")
    hsaco = compiled.asm.get("hsaco")
    if not isinstance(hsaco, (bytes, bytearray)):
        raise RuntimeError(
            f"grouped variant (N,K={n_key},{k_key}): no hsaco; asm keys={sorted(compiled.asm)}")
    nw = getattr(compiled.metadata, "num_warps", num_warps)
    sm = getattr(compiled.metadata, "shared", 0)
    return bytes(hsaco), str(kname), int(nw) * 64, int(sm)


def build_grouped_variants(arch: str) -> list[GroupedVariant]:
    """Compile all distinct grouped geometries from the hip tuned table."""
    tuned = dict(MATMUL_NT_T_TUNED_CONFIGS.get("hip", {}))
    if not tuned:
        return []
    geometry_index: dict[tuple, int] = {}
    variants: list[GroupedVariant] = []
    for (n_key, k_key), cfg in sorted(tuned.items()):
        geom = (cfg["BLOCK_M"], cfg["BLOCK_N"], cfg["BLOCK_K"],
                cfg["GROUP_M"], cfg.get("num_warps"), cfg.get("num_stages"))
        if geom in geometry_index:
            idx = geometry_index[geom]
            for v in variants:
                if v.index == idx:
                    v.matches.append((n_key, k_key))
                    break
            continue
        hsaco, kname, nthreads, shared = compile_grouped_variant(arch, n_key, k_key, cfg)
        index = len(variants) + 1
        variants.append(GroupedVariant(
            index=index, matches=[(n_key, k_key)],
            block_m=cfg["BLOCK_M"], block_n=cfg["BLOCK_N"], block_k=cfg["BLOCK_K"],
            group_m=cfg["GROUP_M"], num_warps=int(cfg.get("num_warps", 4)),
            num_stages=int(cfg.get("num_stages", 0)),
            hsaco=hsaco, kernel_name=kname, nthreads=nthreads, shared_mem=shared))
        geometry_index[geom] = index
    return variants


def _write_variant_header(variant: GroupedVariant, arch: str) -> Path:
    out_path = OUTPUT_DIR / f"triton_matmul_nt_t_f32_{variant.suffix}.h"
    hex_lines: list[str] = []
    chunks = (len(variant.hsaco) + 15) // 16
    for idx, start in enumerate(range(0, len(variant.hsaco), 16)):
        chunk = variant.hsaco[start: start + 16]
        values = ", ".join(f"0x{byte:02x}" for byte in chunk)
        comma = "," if idx < chunks - 1 else ""
        hex_lines.append(f"    {values}{comma}")
    out_path.write_text(
        f"""\
// AUTO-GENERATED by aot/hygon/compile_ivector.py -- DO NOT EDIT
// grouped variant {variant.suffix}, arch={arch}, threads_per_block={variant.nthreads}
// matches (N,K) in {variant.matches}
#pragma once

#include <stddef.h>

#define {variant.macro}_KERNEL_NAME  "{variant.kernel_name}"
#define {variant.macro}_ARCH         "{arch}"
#define {variant.macro}_NUM_THREADS  {variant.nthreads}

static const unsigned char k{variant.symbol}Hsaco[] = {{
{chr(10).join(hex_lines)}
}};

static const size_t k{variant.symbol}HsacoSize = sizeof(k{variant.symbol}Hsaco);
""",
        encoding="utf-8",
    )
    return out_path


def _make_variant_launcher(variant: GroupedVariant) -> str:
    """C launcher fragment: module load + the if-branch for this variant.

    The generic launcher (_make_launcher) emits the module init and the
    common arg-pack; the variant branches are spliced into the body.
    """
    sym = variant.c_name
    return f"""\
	static hipModule_t g_{sym}_module = nullptr;
	static hipFunction_t g_{sym}_function = nullptr;
	std::call_once(g_{sym}_once, []() {{
	  TRITON_HIP_CHECK(hipModuleLoadData(&g_{sym}_module, k{variant.symbol}Hsaco));
	  TRITON_HIP_CHECK(hipModuleGetFunction(&g_{sym}_function, g_{sym}_module, {variant.macro}_KERNEL_NAME));
	}});"""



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


def _write_bytes_header(spec: KernelSpec, hsaco: bytes, kernel_name: str, arch: str, num_threads: int) -> Path:
    out_path = OUTPUT_DIR / f"{spec.c_name}.h"
    hex_lines: list[str] = []
    chunks = (len(hsaco) + 15) // 16
    for idx, start in enumerate(range(0, len(hsaco), 16)):
        chunk = hsaco[start : start + 16]
        values = ", ".join(f"0x{byte:02x}" for byte in chunk)
        comma = "," if idx < chunks - 1 else ""
        hex_lines.append(f"    {values}{comma}")
    out_path.write_text(
        f"""\
// AUTO-GENERATED by aot/hygon/compile_ivector.py -- DO NOT EDIT
// arch={arch}, threads_per_block={num_threads}
#pragma once

#include <stddef.h>

#define {spec.macro}_KERNEL_NAME  "{kernel_name}"
#define {spec.macro}_ARCH         "{arch}"
#define {spec.macro}_NUM_THREADS  {num_threads}

static const unsigned char k{spec.symbol}Hsaco[] = {{
{chr(10).join(hex_lines)}
}};

static const size_t k{spec.symbol}HsacoSize = sizeof(k{spec.symbol}Hsaco);
""",
        encoding="utf-8",
    )
    return out_path


def _write_combined_header() -> Path:
    out_path = OUTPUT_DIR / "triton_ivector.h"
    decls = "\n\n".join(spec.decl for spec in KERNEL_SPECS)
    out_path.write_text(
        "// AUTO-GENERATED by aot/hygon/compile_ivector.py -- DO NOT EDIT\n"
        "// C/C++ callable interface for Triton i-vector kernels.\n"
        "#pragma once\n\n"
        "#if defined(HAVE_CUDA) && HAVE_CUDA == 1 && !defined(__IS_HIP_COMPILE__) && !defined(__HIP_PLATFORM_AMD__)\n"
        "#include <cuda.h>\n"
        "#else\n"
        "#ifndef CUstream\n"
        "typedef void* CUstream;\n"
        "#endif\n"
        "#endif\n\n"
        "#ifdef __cplusplus\n"
        "extern \"C\" {\n"
        "#endif\n\n"
        f"{decls}\n\n"
        "#ifdef __cplusplus\n"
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


def _make_matmul_launcher(spec: KernelSpec, shared_mem: int,
                         variants: list[GroupedVariant]) -> str:
    """matmul_nt_t launcher with shape-specialized grouped variants.

    Same C ABI as the generic launcher.  At runtime the entry point matches
    the GEMM weight structure (N, K) against the tuned variant table
    (mirroring kernels/cudafeat/ivector.py MATMUL_NT_T_TUNED_CONFIGS["hip"]);
    a hit with M >= BLOCK_M launches the specialized grouped (L2-swizzled)
    tiling with a 1D grid, anything else falls back to the generic 32x32x32
    path.  M only drives the grid, so any minibatch fill of a matched
    weight structure reuses the variant.
    """
    assert spec.c_name == "triton_matmul_nt_t_f32", spec.c_name
    param_str = ",\n    ".join(f"{ctype} {name}" for ctype, name in spec.params)
    arg_lines = "\n  ".join(f"void* _a{idx} = (void*)&{name};" for idx, name in enumerate(spec.args))
    arg_array = ", ".join(f"_a{idx}" for idx in range(len(spec.args)))
    gx, gy, gz = spec.grid
    symbol = spec.c_name

    variant_decls: list[str] = []
    variant_inits: list[str] = []
    variant_cases: list[str] = []
    for v in variants:
        vsym = v.c_name
        variant_decls.append(
            f"static hipModule_t g_{vsym}_module = nullptr;\n"
            f"static hipFunction_t g_{vsym}_function = nullptr;\n"
            f"static std::once_flag g_{vsym}_once;")
        variant_inits.append(
            f"    std::call_once(g_{vsym}_once, []() {{\n"
            f"      TRITON_HIP_CHECK(hipModuleLoadData(&g_{vsym}_module, k{v.symbol}Hsaco));\n"
            f"      TRITON_HIP_CHECK(hipModuleGetFunction(&g_{vsym}_function, g_{vsym}_module, {v.macro}_KERNEL_NAME));\n"
            f"    }});")
        conds = " || ".join(f"(N == {n} && K == {k})" for (n, k) in v.matches)
        bm, bn, gm = v.block_m, v.block_n, v.group_m
        nt = v.nthreads
        sm = v.shared_mem
        variant_cases.append(
            f"  if (({conds}) && M >= {bm}) {{\n"
            f"    /* 1D grid: ceil(M/{bm}) * ceil(N/{bn}) programs, GROUP_M={gm} swizzle. */\n"
            f"    TRITON_HIP_CHECK(hipModuleLaunchKernel(\n"
            f"        g_{vsym}_function,\n"
            f"        (unsigned)(((M + {bm - 1}) / {bm}) * ((N + {bn - 1}) / {bn})), 1, 1,\n"
            f"        {nt}, 1, 1, {sm},\n"
            f"        reinterpret_cast<hipStream_t>(stream), _args, nullptr));\n"
            f"    return;\n"
            f"  }}")
    variant_decls_str = "\n".join(variant_decls)
    variant_inits_str = "\n".join(variant_inits)
    variant_cases_str = "\n".join(variant_cases)

    return f"""\
{variant_decls_str}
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
{variant_inits_str}
  }});
  return;
}}

extern "C" void {spec.c_name}(
    {param_str},
    CUstream stream) {{
  {spec.c_name}_init();
  {arg_lines}
  void* _args[] = {{ {arg_array} }};
  /* Shape-specialized variants: exact (N, K) match, M >= BLOCK_M. */
{variant_cases_str}
  /* Generic 32x32x32 fallback. */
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


def _write_combined_launcher(headers: list[Path], shared_mem: dict[str, int],
                             variants: list[GroupedVariant] | None = None) -> Path:
    out_path = OUTPUT_DIR / "triton_ivector.cc"
    includes = "\n".join(f'#include "{path.name}"' for path in headers)
    if variants is None:
        variants = []
    variant_includes = "\n".join(
        f'#include "triton_matmul_nt_t_f32_{v.suffix}.h"' for v in variants)
    parts: list[str] = []
    for spec in KERNEL_SPECS:
        if spec.c_name == "triton_matmul_nt_t_f32" and variants:
            parts.append(_make_matmul_launcher(spec, shared_mem[spec.c_name], variants))
        else:
            parts.append(_make_launcher(spec, shared_mem[spec.c_name]))
    bodies = "\n\n".join(parts)
    out_path.write_text(
        "// AUTO-GENERATED by aot/hygon/compile_ivector.py -- DO NOT EDIT\n"
        "// HIP module launchers for Triton i-vector kernels.\n\n"
        "#include \"triton_ivector.h\"\n"
        f"{includes}\n"
        f"{variant_includes}\n\n"
        "#include <hip/hip_runtime_api.h>\n\n"
        "#include <cstdio>\n"
        "#include <cstdlib>\n"
        "#include <mutex>\n\n"
        "#define TRITON_HIP_CHECK(call)                                           \\\n"
        "  do {                                                                   \\\n"
        "    hipError_t _err = (call);                                            \\\n"
        "    if (_err != hipSuccess) {                                            \\\n"
        "      fprintf(stderr, \"[triton_ivector] HIP error %d: %s at %s:%d\\n\", \\\n"
        "              (int)_err, hipGetErrorString(_err), __FILE__, __LINE__);  \\\n"
        "      abort();                                                          \\\n"
        "    }                                                                    \\\n"
        "  } while (0)\n\n"
        f"{bodies}",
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
    return OUTPUT_DIR / "triton_ivector.so"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AOT compile ivector for Hygon DTK/HIP")
    parser.add_argument("--arch", default=DEFAULT_ARCH, help=f"Target HIP arch (default: {DEFAULT_ARCH})")
    parser.add_argument("--sm", type=int, default=None, help="Accepted for shared runner compatibility; ignored for HIP")
    parser.add_argument("--kernel", default=None, help="Optional kernel selector; 'ivector' or 'all' builds the full module")
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--stage-dir", type=Path, default=None)
    parser.add_argument("--output-so", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.kernel in {None, "all", "ivector"}:
        selected = list(KERNEL_SPECS)
    else:
        selected = [spec for spec in KERNEL_SPECS if args.kernel in {spec.c_name, spec.kernel_name}]
    if not selected:
        raise SystemExit(f"Unknown ivector kernel selector: {args.kernel}")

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
            compiled, hsaco, kernel_name, num_threads, kernel_shared = compile_kernel(spec, args.arch)
            stage_files.extend(_write_stage_files(spec, compiled, stage_dir))
            hsaco_headers.append(_write_bytes_header(spec, hsaco, kernel_name, args.arch, num_threads))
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
    variants: list[GroupedVariant] = []
    if not failed and len(selected) == len(KERNEL_SPECS):
        # Compile shape-specialized grouped variants for matmul_nt_t (hip
        # tuned table).  Each distinct geometry becomes one hsaco; the
        # C launcher dispatches by exact (N, K) match at runtime.
        try:
            variants = build_grouped_variants(args.arch)
            for v in variants:
                hdr = _write_variant_header(v, args.arch)
                hsaco_headers.append(hdr)
                print(f"[hygon ivector] matmul_nt_t v{v.index} {v.suffix}: "
                      f"BLOCK {v.block_m}x{v.block_n}x{v.block_k} G{v.group_m} "
                      f"w{v.num_warps} s{v.num_stages}, threads={v.nthreads}, "
                      f"matches (N,K) in {v.matches}")
        except Exception as exc:
            failed.append("matmul_nt_t_grouped_variants")
            print(f"[hygon ivector] grouped variant compile FAILED: {exc!r}")
        c_header = _write_combined_header()
        cc_launcher = _write_combined_launcher(hsaco_headers, shared_mem, variants)
        build = build_shared_object(cc_launcher, output_so)
    elif not failed:
        build = {"status": "ready", "reason": "single-kernel compile requested; module launcher not rebuilt"}

    generated_files = sorted(str(path) for path in OUTPUT_DIR.glob("triton_ivector*"))
    status = "ready" if not failed and (len(selected) != len(KERNEL_SPECS) or (build.get("returncode") == 0 and build.get("output_exists"))) else "failed"
    manifest = {
        "schema_version": "1.0",
        "platform": "hygon",
        "module": "ivector",
        "backend": "amd",
        "target_backend": "hip",
        "arch": args.arch,
        "kernel_count": len(KERNEL_SPECS),
        "selected_count": len(selected),
        "compiled_count": len([record for record in compiled_records if record.get("status") == "ready"]),
        "failed_count": len(failed),
        "status": status,
        "artifact_key": os.environ.get("KERNEL_TEST_ARTIFACT_KEY", "module.ivector"),
        "submodules": ["cudafeat/ivector"],
        "source_files": [str(ROOT / "kernels" / "cudafeat" / "ivector.py")],
        "generated_header": str(c_header) if c_header else "",
        "generated_launcher": str(cc_launcher) if cc_launcher else "",
        "generated_files": generated_files,
        "shared_library": str(output_so),
        "build": build,
        "compiled_kernels": compiled_records,
        "failed_kernels": failed,
        "stage_dir": str(stage_dir),
        "stage_files": stage_files,
    }
    manifest_path = args.manifest or output_so.with_suffix(".json")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if build.get("stdout"):
        print(build["stdout"], end="")
    if build.get("stderr"):
        print(build["stderr"], end="", file=sys.stderr)
    print(f"[hygon ivector] status={status} manifest={manifest_path}")
    return 0 if status == "ready" else 1


if __name__ == "__main__":
    raise SystemExit(main())
