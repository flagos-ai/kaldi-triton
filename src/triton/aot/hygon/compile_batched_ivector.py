#!/usr/bin/env python3
"""AOT compiler for cudafeat/batched_ivector on the Hygon DTK/HIP platform."""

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

from kernels.cudafeat.batched_ivector import (
    batched_apply_and_update_stash_kernel_f32,
    batched_compute_linear_term_kernel_f32,
    batched_convert_sp_to_dense_kernel_f32,
    batched_initialize_channels_kernel_f32,
    batched_shift_feats_kernel_f32,
    batched_splice_features_kernel_f32,
    batched_square_matrix_kernel_f32,
    batched_stash_feats_kernel_f32,
    batched_sum_posteriors_kernel_f32,
    batched_update_linear_quadratic_kernel_f32,
    batched_zero_invalid_posteriors_kernel_f32,
)

try:
    from triton.compiler.compiler import AttrsDescriptor
except Exception:  # pragma: no cover - Triton version dependent
    AttrsDescriptor = None


OUTPUT_DIR = ROOT / "generated" / "cudafeat"
DEFAULT_ARCH = "gfx936"
BLOCK_M = 32
BLOCK_N = 32
BLOCK_C = 32
BLOCK_D = 128
BLOCK_R = 16
BLOCK_SUM = 128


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
        "triton_batched_square_matrix_f32",
        batched_square_matrix_kernel_f32,
        {
            "feats_ptr": "*fp32",
            "ldf": "i32",
            "stridef": "i32",
            "feats_sq_ptr": "*fp32",
            "lds": "i32",
            "strides": "i32",
            "chunk_frames": "i32",
            "num_cols": "i32",
            "num_lanes": "i32",
            "BLOCK_M": "constexpr",
            "BLOCK_N": "constexpr",
        },
        {"BLOCK_M": BLOCK_M, "BLOCK_N": BLOCK_N},
        (0, 3),
        (
            ("const float*", "feats"),
            ("int", "ldf"),
            ("int", "stridef"),
            ("float*", "feats_sq"),
            ("int", "lds"),
            ("int", "strides"),
            ("int", "chunk_frames"),
            ("int", "num_cols"),
            ("int", "num_lanes"),
        ),
        ("feats", "ldf", "stridef", "feats_sq", "lds", "strides", "chunk_frames", "num_cols", "num_lanes"),
        (f"(chunk_frames + {BLOCK_M - 1}) / {BLOCK_M}", f"(num_cols + {BLOCK_N - 1}) / {BLOCK_N}", "num_lanes"),
        "void triton_batched_square_matrix_f32_init(void);\n"
        "void triton_batched_square_matrix_f32(const float* feats, int ldf, int stridef, float* feats_sq, int lds, int strides, int chunk_frames, int num_cols, int num_lanes, CUstream stream);",
    ),
    KernelSpec(
        "triton_batched_zero_invalid_posteriors_f32",
        batched_zero_invalid_posteriors_kernel_f32,
        {
            "lanes_data_ptr": "*i32",
            "posteriors_ptr": "*fp32",
            "ldp": "i32",
            "stridep": "i32",
            "chunk_size": "i32",
            "num_gauss": "i32",
            "right": "i32",
            "num_lanes": "i32",
            "BLOCK_M": "constexpr",
            "BLOCK_N": "constexpr",
        },
        {"BLOCK_M": BLOCK_M, "BLOCK_N": BLOCK_N},
        (0, 1),
        (
            ("const int32_t*", "lanes_data"),
            ("float*", "posteriors"),
            ("int", "ldp"),
            ("int", "stridep"),
            ("int", "chunk_size"),
            ("int", "num_gauss"),
            ("int", "right"),
            ("int", "num_lanes"),
        ),
        ("lanes_data", "posteriors", "ldp", "stridep", "chunk_size", "num_gauss", "right", "num_lanes"),
        (f"(num_gauss + {BLOCK_N - 1}) / {BLOCK_N}", f"(chunk_size + {BLOCK_M - 1}) / {BLOCK_M}", "num_lanes"),
        "void triton_batched_zero_invalid_posteriors_f32_init(void);\n"
        "void triton_batched_zero_invalid_posteriors_f32(const int32_t* lanes_data, float* posteriors, int ldp, int stridep, int chunk_size, int num_gauss, int right, int num_lanes, CUstream stream);",
    ),
    KernelSpec(
        "triton_batched_splice_features_f32",
        batched_splice_features_kernel_f32,
        {
            "lanes_data_ptr": "*i32",
            "feats_in_ptr": "*fp32",
            "ldi": "i32",
            "stridei": "i32",
            "feats_stash_ptr": "*fp32",
            "ldst": "i32",
            "stridest": "i32",
            "feats_out_ptr": "*fp32",
            "ldo": "i32",
            "strideo": "i32",
            "chunk_size": "i32",
            "feat_dim": "i32",
            "left": "i32",
            "right": "i32",
            "num_lanes": "i32",
            "BLOCK_C": "constexpr",
        },
        {"BLOCK_C": BLOCK_C},
        (0, 1, 4, 7),
        (
            ("const int32_t*", "lanes_data"),
            ("const float*", "feats_in"),
            ("int", "ldi"),
            ("int", "stridei"),
            ("const float*", "feats_stash"),
            ("int", "ldst"),
            ("int", "stridest"),
            ("float*", "feats_out"),
            ("int", "ldo"),
            ("int", "strideo"),
            ("int", "chunk_size"),
            ("int", "feat_dim"),
            ("int", "left"),
            ("int", "right"),
            ("int", "num_lanes"),
        ),
        (
            "lanes_data",
            "feats_in",
            "ldi",
            "stridei",
            "feats_stash",
            "ldst",
            "stridest",
            "feats_out",
            "ldo",
            "strideo",
            "chunk_size",
            "feat_dim",
            "left",
            "right",
            "num_lanes",
        ),
        ("chunk_size", "num_lanes", "1"),
        "void triton_batched_splice_features_f32_init(void);\n"
        "void triton_batched_splice_features_f32(const int32_t* lanes_data, const float* feats_in, int ldi, int stridei, const float* feats_stash, int ldst, int stridest, float* feats_out, int ldo, int strideo, int chunk_size, int feat_dim, int left, int right, int num_lanes, CUstream stream);",
    ),
    KernelSpec(
        "triton_batched_shift_feats_f32",
        batched_shift_feats_kernel_f32,
        {
            "lanes_data_ptr": "*i32",
            "src_stash_ptr": "*fp32",
            "ldf": "i32",
            "stridef": "i32",
            "stash_ptr": "*fp32",
            "ssize": "i32",
            "lds": "i32",
            "strides": "i32",
            "chunk_size": "i32",
            "feat_dim": "i32",
            "num_lanes": "i32",
            "BLOCK_C": "constexpr",
        },
        {"BLOCK_C": BLOCK_C},
        (0, 1, 4),
        (
            ("const int32_t*", "lanes_data"),
            ("const float*", "feats"),
            ("int", "ldf"),
            ("int", "stridef"),
            ("float*", "stash"),
            ("int", "ssize"),
            ("int", "lds"),
            ("int", "strides"),
            ("int", "chunk_size"),
            ("int", "feat_dim"),
            ("int", "num_lanes"),
        ),
        ("lanes_data", "feats", "ldf", "stridef", "stash", "ssize", "lds", "strides", "chunk_size", "feat_dim", "num_lanes"),
        ("num_lanes", "ssize", "1"),
        "void triton_batched_shift_feats_f32_init(void);\n"
        "void triton_batched_shift_feats_f32(const int32_t* lanes_data, const float* src_stash, int src_ldstash, int src_strides, float* stash, int ssize, int lds, int strides, int chunk_size, int feat_dim, int num_lanes, CUstream stream);",
    ),
    KernelSpec(
        "triton_batched_stash_feats_f32",
        batched_stash_feats_kernel_f32,
        {
            "lanes_data_ptr": "*i32",
            "feats_ptr": "*fp32",
            "ldf": "i32",
            "stridef": "i32",
            "stash_ptr": "*fp32",
            "ssize": "i32",
            "lds": "i32",
            "strides": "i32",
            "chunk_size": "i32",
            "feat_dim": "i32",
            "num_lanes": "i32",
            "BLOCK_C": "constexpr",
        },
        {"BLOCK_C": BLOCK_C},
        (0, 1, 4),
        (
            ("const int32_t*", "lanes_data"),
            ("const float*", "feats"),
            ("int", "ldf"),
            ("int", "stridef"),
            ("float*", "stash"),
            ("int", "ssize"),
            ("int", "lds"),
            ("int", "strides"),
            ("int", "chunk_size"),
            ("int", "feat_dim"),
            ("int", "num_lanes"),
        ),
        ("lanes_data", "feats", "ldf", "stridef", "stash", "ssize", "lds", "strides", "chunk_size", "feat_dim", "num_lanes"),
        ("ssize", "num_lanes", "1"),
        "void triton_batched_stash_feats_f32_init(void);\n"
        "void triton_batched_stash_feats_f32(const int32_t* lanes_data, const float* feats, int ldf, int stridef, float* stash, int ssize, int lds, int strides, int chunk_size, int feat_dim, int num_lanes, CUstream stream);",
    ),
    KernelSpec(
        "triton_batched_update_linear_quadratic_f32",
        batched_update_linear_quadratic_kernel_f32,
        {
            "lanes_data_ptr": "*i32",
            "quadratic_ptr": "*fp32",
            "ldq": "i32",
            "strideq": "i32",
            "linear_ptr": "*fp32",
            "stridel": "i32",
            "ivector_dim": "i32",
            "prior_offset": "fp32",
            "posterior_scale": "fp32",
            "max_count": "i32",
            "num_lanes": "i32",
            "BLOCK_D": "constexpr",
        },
        {"BLOCK_D": BLOCK_D},
        (0, 1, 4),
        (
            ("const int32_t*", "lanes_data"),
            ("float*", "quadratic"),
            ("int", "ldq"),
            ("int", "strideq"),
            ("float*", "linear"),
            ("int", "stridel"),
            ("int", "ivector_dim"),
            ("float", "prior_offset"),
            ("float", "posterior_scale"),
            ("int", "max_count"),
            ("int", "num_lanes"),
        ),
        ("lanes_data", "quadratic", "ldq", "strideq", "linear", "stridel", "ivector_dim", "prior_offset", "posterior_scale", "max_count", "num_lanes"),
        ("num_lanes", "1", "1"),
        "void triton_batched_update_linear_quadratic_f32_init(void);\n"
        "void triton_batched_update_linear_quadratic_f32(const int32_t* lanes_data, float* quadratic, int ldq, int strideq, float* linear, int stridel, int ivector_dim, float prior_offset, float posterior_scale, int max_count, int num_lanes, CUstream stream);",
    ),
    KernelSpec(
        "triton_batched_compute_linear_term_f32",
        batched_compute_linear_term_kernel_f32,
        {
            "sigma_ptr": "*fp32",
            "lds": "i32",
            "X_ptr": "*fp32",
            "ldx": "i32",
            "stridex": "i32",
            "linear_ptr": "*fp32",
            "stridel": "i32",
            "num_gauss": "i32",
            "feat_dim": "i32",
            "ivector_dim": "i32",
            "num_lanes": "i32",
            "BLOCK_C": "constexpr",
            "BLOCK_R": "constexpr",
        },
        {"BLOCK_C": BLOCK_D, "BLOCK_R": BLOCK_R},
        (0, 2, 5),
        (
            ("const float*", "sigma"),
            ("int", "lds"),
            ("const float*", "X"),
            ("int", "ldx"),
            ("int", "stridex"),
            ("float*", "linear"),
            ("int", "stridel"),
            ("int", "num_gauss"),
            ("int", "feat_dim"),
            ("int", "ivector_dim"),
            ("int", "num_lanes"),
        ),
        ("sigma", "lds", "X", "ldx", "stridex", "linear", "stridel", "num_gauss", "feat_dim", "ivector_dim", "num_lanes"),
        ("num_gauss", "1", "1"),
        "void triton_batched_compute_linear_term_f32_init(void);\n"
        "void triton_batched_compute_linear_term_f32(const float* sigma, int lds, const float* X, int ldx, int stridex, float* linear, int stridel, int num_gauss, int feat_dim, int ivector_dim, int num_lanes, CUstream stream);",
    ),
    KernelSpec(
        "triton_batched_convert_sp_to_dense_f32",
        batched_convert_sp_to_dense_kernel_f32,
        {
            "lanes_data_ptr": "*i32",
            "A_sp_ptr": "*fp32",
            "strides": "i32",
            "A_ptr": "*fp32",
            "lda": "i32",
            "stridea": "i32",
            "n": "i32",
            "num_lanes": "i32",
            "BLOCK_M": "constexpr",
            "BLOCK_N": "constexpr",
        },
        {"BLOCK_M": BLOCK_M, "BLOCK_N": BLOCK_N},
        (0, 1, 3),
        (
            ("const int32_t*", "lanes_data"),
            ("const float*", "A_sp"),
            ("int", "strides"),
            ("float*", "A"),
            ("int", "lda"),
            ("int", "stridea"),
            ("int", "n"),
            ("int", "num_lanes"),
        ),
        ("lanes_data", "A_sp", "strides", "A", "lda", "stridea", "n", "num_lanes"),
        (f"(n + {BLOCK_N - 1}) / {BLOCK_N}", f"(n + {BLOCK_M - 1}) / {BLOCK_M}", "num_lanes"),
        "void triton_batched_convert_sp_to_dense_f32_init(void);\n"
        "void triton_batched_convert_sp_to_dense_f32(const int32_t* lanes_data, const float* A_sp, int strides, float* A, int lda, int stridea, int n, int num_lanes, CUstream stream);",
    ),
    KernelSpec(
        "triton_batched_sum_posteriors_f32",
        batched_sum_posteriors_kernel_f32,
        {
            "lanes_data_ptr": "*i32",
            "posteriors_ptr": "*fp32",
            "ldp": "i32",
            "stridep": "i32",
            "gamma_ptr": "*fp32",
            "strideg": "i32",
            "chunk_size": "i32",
            "num_gauss": "i32",
            "post_scale": "fp32",
            "num_lanes": "i32",
            "BLOCK_N": "constexpr",
        },
        {"BLOCK_N": BLOCK_SUM},
        (0, 1, 4),
        (
            ("const int32_t*", "lanes_data"),
            ("const float*", "posteriors"),
            ("int", "ldp"),
            ("int", "stridep"),
            ("float*", "gamma"),
            ("int", "strideg"),
            ("int", "chunk_size"),
            ("int", "num_gauss"),
            ("float", "post_scale"),
            ("int", "num_lanes"),
        ),
        ("lanes_data", "posteriors", "ldp", "stridep", "gamma", "strideg", "chunk_size", "num_gauss", "post_scale", "num_lanes"),
        (f"(num_gauss + {BLOCK_SUM - 1}) / {BLOCK_SUM}", "num_lanes", "1"),
        "void triton_batched_sum_posteriors_f32_init(void);\n"
        "void triton_batched_sum_posteriors_f32(const int32_t* lanes_data, const float* posteriors, int ldp, int stridep, float* gamma, int strideg, int chunk_size, int num_gauss, float post_scale, int num_lanes, CUstream stream);",
    ),
    KernelSpec(
        "triton_batched_initialize_channels_f32",
        batched_initialize_channels_kernel_f32,
        {
            "lanes_data_ptr": "*i32",
            "gamma_ptr": "*fp32",
            "strideg": "i32",
            "X_ptr": "*fp32",
            "ldx": "i32",
            "stridex": "i32",
            "num_gauss": "i32",
            "feat_dim": "i32",
            "num_lanes": "i32",
            "BLOCK_N": "constexpr",
            "BLOCK_C": "constexpr",
        },
        {"BLOCK_N": BLOCK_C, "BLOCK_C": BLOCK_C},
        (0, 1, 3),
        (
            ("const int32_t*", "lanes_data"),
            ("float*", "gamma"),
            ("int", "strideg"),
            ("float*", "X"),
            ("int", "ldx"),
            ("int", "stridex"),
            ("int", "num_gauss"),
            ("int", "feat_dim"),
            ("int", "num_lanes"),
        ),
        ("lanes_data", "gamma", "strideg", "X", "ldx", "stridex", "num_gauss", "feat_dim", "num_lanes"),
        ("num_lanes", "1", "1"),
        "void triton_batched_initialize_channels_f32_init(void);\n"
        "void triton_batched_initialize_channels_f32(const int32_t* lanes_data, float* gamma, int strideg, float* X, int ldx, int stridex, int num_gauss, int feat_dim, int num_lanes, CUstream stream);",
    ),
    KernelSpec(
        "triton_batched_apply_and_update_stash_f32",
        batched_apply_and_update_stash_kernel_f32,
        {
            "lanes_data_ptr": "*i32",
            "gamma_ptr": "*fp32",
            "gamma_stash_ptr": "*fp32",
            "strideg": "i32",
            "X_ptr": "*fp32",
            "ldx": "i32",
            "stridex": "i32",
            "X_stash_ptr": "*fp32",
            "lds": "i32",
            "strides": "i32",
            "num_gauss": "i32",
            "feat_dim": "i32",
            "num_lanes": "i32",
            "BLOCK_N": "constexpr",
            "BLOCK_C": "constexpr",
        },
        {"BLOCK_N": BLOCK_C, "BLOCK_C": BLOCK_C},
        (0, 1, 2, 4, 7),
        (
            ("const int32_t*", "lanes_data"),
            ("float*", "gamma"),
            ("float*", "gamma_stash"),
            ("int", "strideg"),
            ("float*", "X"),
            ("int", "ldx"),
            ("int", "stridex"),
            ("float*", "X_stash"),
            ("int", "lds"),
            ("int", "strides"),
            ("int", "num_gauss"),
            ("int", "feat_dim"),
            ("int", "num_lanes"),
        ),
        ("lanes_data", "gamma", "gamma_stash", "strideg", "X", "ldx", "stridex", "X_stash", "lds", "strides", "num_gauss", "feat_dim", "num_lanes"),
        ("num_lanes", "1", "1"),
        "void triton_batched_apply_and_update_stash_f32_init(void);\n"
        "void triton_batched_apply_and_update_stash_f32(const int32_t* lanes_data, float* gamma, float* gamma_stash, int strideg, float* X, int ldx, int stridex, float* X_stash, int lds, int strides, int num_gauss, int feat_dim, int num_lanes, CUstream stream);",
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
// AUTO-GENERATED by aot/hygon/compile_batched_ivector.py -- DO NOT EDIT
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


def _write_combined_header() -> Path:
    out_path = OUTPUT_DIR / "triton_batched_ivector.h"
    decls = "\n\n".join(spec.decl for spec in KERNEL_SPECS)
    out_path.write_text(
        "// AUTO-GENERATED by aot/hygon/compile_batched_ivector.py -- DO NOT EDIT\n"
        "// C/C++ callable interface for Triton batched i-vector kernels.\n"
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


def _write_combined_launcher(headers: list[Path], shared_mem: dict[str, int]) -> Path:
    out_path = OUTPUT_DIR / "triton_batched_ivector.cc"
    includes = "\n".join(f'#include "{path.name}"' for path in headers)
    bodies = "\n\n".join(_make_launcher(spec, shared_mem[spec.c_name]) for spec in KERNEL_SPECS)
    out_path.write_text(
        "// AUTO-GENERATED by aot/hygon/compile_batched_ivector.py -- DO NOT EDIT\n"
        "// HIP module launchers for Triton batched i-vector kernels.\n\n"
        "#include \"triton_batched_ivector.h\"\n"
        f"{includes}\n\n"
        "#include <hip/hip_runtime_api.h>\n\n"
        "#include <cstdio>\n"
        "#include <cstdlib>\n"
        "#include <mutex>\n"
        "#include <stdint.h>\n\n"
        "#define TRITON_HIP_CHECK(call)                                                   \\\n"
        "  do {                                                                           \\\n"
        "    hipError_t _err = (call);                                                    \\\n"
        "    if (_err != hipSuccess) {                                                    \\\n"
        "      fprintf(stderr, \"[triton_batched_ivector] HIP error %d: %s at %s:%d\\n\",  \\\n"
        "              (int)_err, hipGetErrorString(_err), __FILE__, __LINE__);          \\\n"
        "      abort();                                                                  \\\n"
        "    }                                                                            \\\n"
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
    return OUTPUT_DIR / "triton_batched_ivector.so"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AOT compile batched_ivector for Hygon DTK/HIP")
    parser.add_argument("--arch", default=DEFAULT_ARCH, help=f"Target HIP arch (default: {DEFAULT_ARCH})")
    parser.add_argument("--sm", type=int, default=None, help="Accepted for shared runner compatibility; ignored for HIP")
    parser.add_argument("--kernel", default=None, help="Optional kernel selector; 'batched_ivector' or 'all' builds the full module")
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--stage-dir", type=Path, default=None)
    parser.add_argument("--output-so", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.kernel in {None, "all", "batched_ivector"}:
        selected = list(KERNEL_SPECS)
    else:
        selected = [spec for spec in KERNEL_SPECS if args.kernel in {spec.c_name, spec.kernel_name}]
    if not selected:
        raise SystemExit(f"Unknown batched_ivector kernel selector: {args.kernel}")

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
    if not failed and len(selected) == len(KERNEL_SPECS):
        c_header = _write_combined_header()
        cc_launcher = _write_combined_launcher(hsaco_headers, shared_mem)
        build = build_shared_object(cc_launcher, output_so)
    elif not failed:
        build = {"status": "ready", "reason": "single-kernel compile requested; module launcher not rebuilt"}

    generated_files = sorted(str(path) for path in OUTPUT_DIR.glob("triton_batched_ivector*"))
    status = "ready" if not failed and (len(selected) != len(KERNEL_SPECS) or (build.get("returncode") == 0 and build.get("output_exists"))) else "failed"
    manifest = {
        "schema_version": "1.0",
        "platform": "hygon",
        "module": "batched_ivector",
        "backend": "amd",
        "target_backend": "hip",
        "arch": args.arch,
        "kernel_count": len(KERNEL_SPECS),
        "selected_count": len(selected),
        "compiled_count": len([record for record in compiled_records if record.get("status") == "ready"]),
        "failed_count": len(failed),
        "status": status,
        "artifact_key": os.environ.get("KERNEL_TEST_ARTIFACT_KEY", "module.batched_ivector"),
        "submodules": ["cudafeat/batched_ivector"],
        "source_files": [str(ROOT / "kernels" / "cudafeat" / "batched_ivector.py")],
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
    print(f"[hygon batched_ivector] status={status} manifest={manifest_path}")
    return 0 if status == "ready" else 1


if __name__ == "__main__":
    raise SystemExit(main())
