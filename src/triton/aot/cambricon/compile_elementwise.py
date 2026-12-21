#!/usr/bin/env python3
"""Cambricon MLU AOT compiler for cudamatrix/elementwise kernels.

The Cambricon Triton toolchain provides a C ABI AOT path:

  python -m triton.tools.mlu_compile --type obj
      -> per-kernel .h + .o
  g++ -shared ... -lcnrt
      -> module-level .so

Kaldi loads the shared library through the generated C ABI. The intermediate
stages returned by `triton.compile()` are useful for compiler diagnostics.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


TRITON_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from native_inference_codegen import attach_mlu, mlu_native_available

OUTPUT_DIR = TRITON_ROOT / "generated" / "cudamatrix"
DEFAULT_STAGE_DIR = OUTPUT_DIR / "triton_elementwise_obj"
DEFAULT_SO = OUTPUT_DIR / "triton_elementwise.so"
DEFAULT_MANIFEST = OUTPUT_DIR / "triton_elementwise_manifest.json"
UNARY_SOURCE = TRITON_ROOT / "kernels" / "cudamatrix" / "elementwise_unary.py"
BINARY_SOURCE = TRITON_ROOT / "kernels" / "cudamatrix" / "elementwise_binary.py"


@dataclass(frozen=True)
class KernelSpec:
    name: str
    device_name: str
    source: Path
    signature: str
    # Optional unique staging/output base name.  Needed when several
    # variants share the same triton kernel name (e.g. the shape-specialized
    # matmul grouped variants compiled with different num_warps/num_stages):
    # each compiled object and its emitted header must land on a distinct
    # path while --kernel-name stays the shared kernel function name.
    out_name: str = ""


KERNEL_SPECS = (
    KernelSpec("sigmoid_kernel_f32", "sigmoid_kernel_f32_dev", UNARY_SOURCE, "*fp32,*fp32,i32,i32,i32,i32,16,16"),
    KernelSpec("tanh_kernel_f32", "tanh_kernel_f32_dev", UNARY_SOURCE, "*fp32,*fp32,i32,i32,i32,i32,16,16"),
    KernelSpec("exp_kernel_f32", "exp_kernel_f32_dev", UNARY_SOURCE, "*fp32,*fp32,i32,i32,i32,i32,16,16"),
    KernelSpec("log_kernel_f32", "log_kernel_f32_dev", UNARY_SOURCE, "*fp32,*fp32,i32,i32,i32,i32,16,16"),
    KernelSpec("pow_kernel_f32", "pow_kernel_f32_dev", UNARY_SOURCE, "*fp32,*fp32,i32,i32,i32,i32,fp32,16,16"),
    KernelSpec("pow_abs_kernel_f32", "pow_abs_kernel_f32_dev", UNARY_SOURCE, "*fp32,*fp32,i32,i32,i32,i32,fp32,i32,16,16"),
    KernelSpec("ceiling_kernel_f32", "ceiling_kernel_f32_dev", UNARY_SOURCE, "*fp32,*fp32,i32,i32,i32,i32,fp32,16,16"),
    KernelSpec("floor_kernel_f32", "floor_kernel_f32_dev", UNARY_SOURCE, "*fp32,*fp32,i32,i32,i32,i32,fp32,16,16"),
    KernelSpec("exp_limited_kernel_f32", "exp_limited_kernel_f32_dev", UNARY_SOURCE, "*fp32,*fp32,i32,i32,i32,i32,fp32,fp32,16,16"),
    KernelSpec("exp_special_kernel_f32", "exp_special_kernel_f32_dev", UNARY_SOURCE, "*fp32,*fp32,i32,i32,i32,i32,16,16"),
    KernelSpec("heaviside_kernel_f32", "heaviside_kernel_f32_dev", UNARY_SOURCE, "*fp32,*fp32,i32,i32,i32,i32,16,16"),
    KernelSpec("soft_hinge_kernel_f32", "soft_hinge_kernel_f32_dev", UNARY_SOURCE, "*fp32,*fp32,i32,i32,i32,i32,16,16"),
    KernelSpec("invert_elements_kernel_f32", "invert_elements_kernel_f32_dev", UNARY_SOURCE, "*fp32,i32,i32,i32,16,16"),
    KernelSpec("vec_apply_exp_kernel_f32", "vec_apply_exp_kernel_f32_dev", UNARY_SOURCE, "*fp32,i32,256"),
    KernelSpec("vec_apply_log_kernel_f32", "vec_apply_log_kernel_f32_dev", UNARY_SOURCE, "*fp32,*fp32,i32,256"),
    KernelSpec("add_scalar_kernel_f32", "add_scalar_kernel_f32_dev", BINARY_SOURCE, "*fp32,i32,i32,i32,fp32,16,16"),
    KernelSpec("scale_kernel_f32", "scale_kernel_f32_dev", BINARY_SOURCE, "*fp32,i32,i32,i32,fp32,16,16"),
    KernelSpec("set_const_kernel_f32", "set_const_kernel_f32_dev", BINARY_SOURCE, "*fp32,i32,i32,i32,fp32,16,16"),
    KernelSpec("mul_elements_kernel_f32", "mul_elements_kernel_f32_dev", BINARY_SOURCE, "*fp32,*fp32,i32,i32,i32,i32,16,16"),
    KernelSpec("div_elements_kernel_f32", "div_elements_kernel_f32_dev", BINARY_SOURCE, "*fp32,*fp32,i32,i32,i32,i32,16,16"),
    KernelSpec("max_elements_kernel_f32", "max_elements_kernel_f32_dev", BINARY_SOURCE, "*fp32,*fp32,i32,i32,i32,i32,16,16"),
    KernelSpec("min_elements_kernel_f32", "min_elements_kernel_f32_dev", BINARY_SOURCE, "*fp32,*fp32,i32,i32,i32,i32,16,16"),
    KernelSpec("add_mat_kernel_f32", "add_mat_kernel_f32_dev", BINARY_SOURCE, "*fp32,*fp32,i32,i32,i32,i32,fp32,i32,16,16"),
    KernelSpec("ensure_nonzero_kernel_f32", "ensure_nonzero_kernel_f32_dev", BINARY_SOURCE, "*fp32,*fp32,i32,i32,i32,i32,fp32,16,16"),
)


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _file_record(path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "exists": path.exists(),
        "bytes": path.stat().st_size if path.exists() else 0,
        "sha256": _hash_file(path) if path.exists() else "",
    }


def _prepend_env_path(env: dict[str, str], key: str, values: list[str]) -> None:
    existing = [item for item in env.get(key, "").split(":") if item]
    merged: list[str] = []
    seen: set[str] = set()
    for item in [*values, *existing]:
        if not item or item in seen:
            continue
        seen.add(item)
        merged.append(item)
    env[key] = ":".join(merged)


def _build_env() -> dict[str, str]:
    env = os.environ.copy()
    neuware_home = env.get("NEUWARE_HOME", "/usr/local/neuware")
    env["NEUWARE_HOME"] = neuware_home
    env["PYTHONNOUSERSITE"] = "1"
    _prepend_env_path(env, "PATH", [str(Path(neuware_home) / "bin")])
    _prepend_env_path(env, "LD_LIBRARY_PATH", [str(Path(neuware_home) / "lib64")])
    _prepend_env_path(env, "PYTHONPATH", [str(TRITON_ROOT)])

    # cncc in the host environment does not always inherit GCC's C++ include
    # search path.  The official container has this already; setting it here
    # keeps host-side probes equivalent.
    _prepend_env_path(
        env,
        "CPLUS_INCLUDE_PATH",
        [
            "/usr/include/c++/11",
            "/usr/include/x86_64-linux-gnu/c++/11",
            "/usr/include/c++/11/backward",
            "/usr/lib/gcc/x86_64-linux-gnu/11/include",
            "/usr/local/include",
            "/usr/include/x86_64-linux-gnu",
            "/usr/include",
        ],
    )
    return env


def _compile_kernel(
    *,
    spec: KernelSpec,
    stage_dir: Path,
    arch: str,
    num_warps: int,
    num_stages: int,
    python_executable: Path,
    env: dict[str, str],
) -> dict[str, Any]:
    out_path = stage_dir / (spec.out_name or spec.name)
    command = [
        str(python_executable),
        "-m",
        "triton.tools.mlu_compile",
        str(spec.source),
        "--kernel-name",
        spec.name,
        "--device-kernel-name",
        spec.device_name,
        "--num-warps",
        str(num_warps),
        "--num-stages",
        str(num_stages),
        "--signature",
        spec.signature,
        "--type",
        "obj",
        "--archs",
        arch,
        "--out-path",
        str(out_path),
    ]
    completed = subprocess.run(command, cwd=TRITON_ROOT, env=env, capture_output=True, text=True, check=False)
    header = out_path.with_suffix(".h")
    obj = out_path.with_suffix(".o")
    return {
        "name": spec.name,
        "device_name": spec.device_name,
        "source_file": str(spec.source),
        "signature": spec.signature,
        "command": shlex.join(command),
        "returncode": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
        "header": _file_record(header),
        "object": _file_record(obj),
        "status": "ready" if completed.returncode == 0 and header.exists() and obj.exists() else "failed",
    }


def _write_combined_header(path: Path, kernel_records: list[dict[str, Any]]) -> None:
    path.write_text(
        "// AUTO-GENERATED -- DO NOT EDIT\n"
        "// Cambricon MLU launcher declarations for cudamatrix/elementwise.\n"
        "#pragma once\n\n"
        "#if defined(HAVE_CUDA) && HAVE_CUDA == 1\n"
        "#include <cuda.h>\n"
        "#else\n"
        "#ifndef CUstream\n"
        "typedef void* CUstream;\n"
        "#endif\n"
        "#endif\n\n"
        "#ifdef __cplusplus\n"
        "extern \"C\" {\n"
        "#endif\n\n"
        "void triton_sigmoid_f32_init(void);\n"
        "void triton_sigmoid_f32(float* y, const float* x, int rows, int cols, int y_stride, int x_stride, CUstream stream);\n"
        "void triton_tanh_f32_init(void);\n"
        "void triton_tanh_f32(float* y, const float* x, int rows, int cols, int y_stride, int x_stride, CUstream stream);\n"
        "void triton_exp_f32_init(void);\n"
        "void triton_exp_f32(float* y, const float* x, int rows, int cols, int y_stride, int x_stride, CUstream stream);\n"
        "void triton_log_f32_init(void);\n"
        "void triton_log_f32(float* y, const float* x, int rows, int cols, int y_stride, int x_stride, CUstream stream);\n"
        "void triton_exp_special_f32_init(void);\n"
        "void triton_exp_special_f32(float* y, const float* x, int rows, int cols, int y_stride, int x_stride, CUstream stream);\n"
        "void triton_heaviside_f32_init(void);\n"
        "void triton_heaviside_f32(float* y, const float* x, int rows, int cols, int y_stride, int x_stride, CUstream stream);\n"
        "void triton_soft_hinge_f32_init(void);\n"
        "void triton_soft_hinge_f32(float* y, const float* x, int rows, int cols, int y_stride, int x_stride, CUstream stream);\n"
        "void triton_invert_elements_f32_init(void);\n"
        "void triton_invert_elements_f32(float* mat, int rows, int cols, int stride, CUstream stream);\n"
        "void triton_add_scalar_f32_init(void);\n"
        "void triton_add_scalar_f32(float* mat, int rows, int cols, int stride, float value, CUstream stream);\n"
        "void triton_scale_f32_init(void);\n"
        "void triton_scale_f32(float* mat, int rows, int cols, int stride, float value, CUstream stream);\n"
        "void triton_set_const_f32_init(void);\n"
        "void triton_set_const_f32(float* mat, int rows, int cols, int stride, float value, CUstream stream);\n"
        "void triton_ceiling_f32_init(void);\n"
        "void triton_ceiling_f32(float* y, const float* x, int rows, int cols, int y_stride, int x_stride, float ceiling_val, CUstream stream);\n"
        "void triton_floor_f32_init(void);\n"
        "void triton_floor_f32(float* y, const float* x, int rows, int cols, int y_stride, int x_stride, float floor_val, CUstream stream);\n"
        "void triton_exp_limited_f32_init(void);\n"
        "void triton_exp_limited_f32(float* y, const float* x, int rows, int cols, int y_stride, int x_stride, float lower_limit, float upper_limit, CUstream stream);\n"
        "void triton_pow_f32_init(void);\n"
        "void triton_pow_f32(float* y, const float* x, int rows, int cols, int y_stride, int x_stride, float power, CUstream stream);\n"
        "void triton_pow_abs_f32_init(void);\n"
        "void triton_pow_abs_f32(float* y, const float* x, int rows, int cols, int y_stride, int x_stride, float power, int include_sign, CUstream stream);\n"
        "void triton_vec_apply_exp_f32_init(void);\n"
        "void triton_vec_apply_exp_f32(float* v, int n, CUstream stream);\n"
        "void triton_vec_apply_log_f32_init(void);\n"
        "void triton_vec_apply_log_f32(float* v, float* flag, int n, CUstream stream);\n"
        "void triton_mul_elements_f32_init(void);\n"
        "void triton_mul_elements_f32(float* mat, const float* src, int rows, int cols, int mat_stride, int src_stride, CUstream stream);\n"
        "void triton_div_elements_f32_init(void);\n"
        "void triton_div_elements_f32(float* mat, const float* src, int rows, int cols, int mat_stride, int src_stride, CUstream stream);\n"
        "void triton_max_elements_f32_init(void);\n"
        "void triton_max_elements_f32(float* mat, const float* src, int rows, int cols, int mat_stride, int src_stride, CUstream stream);\n"
        "void triton_min_elements_f32_init(void);\n"
        "void triton_min_elements_f32(float* mat, const float* src, int rows, int cols, int mat_stride, int src_stride, CUstream stream);\n"
        "void triton_add_mat_f32_init(void);\n"
        "void triton_add_mat_f32(float* dst, const float* src, int rows, int cols, int dst_stride, int src_stride, float alpha, int trans, CUstream stream);\n"
        "void triton_ensure_nonzero_f32_init(void);\n"
        "void triton_ensure_nonzero_f32(float* y, const float* x, int rows, int cols, int y_stride, int x_stride, float epsilon, CUstream stream);\n\n"
        "#ifdef __cplusplus\n"
        "}  // extern \"C\"\n"
        "#endif\n",
        encoding="utf-8",
    )


def _link_shared_object(*, output_so: Path, object_paths: list[Path], env: dict[str, str]) -> dict[str, Any]:
    neuware_home = Path(env.get("NEUWARE_HOME", "/usr/local/neuware"))
    command = [
        os.environ.get("CXX", "g++"),
        "-shared",
        "-fPIC",
        *[str(path) for path in object_paths],
        "-L",
        str(neuware_home / "lib64"),
        "-lcnrt",
        "-Wl,-rpath," + str(neuware_home / "lib64"),
        "-o",
        str(output_so),
    ]
    if mlu_native_available(neuware_home):
        command += ["-lcnnl"]
    completed = subprocess.run(command, cwd=TRITON_ROOT, env=env, capture_output=True, text=True, check=False)
    return {
        "command": shlex.join(command),
        "returncode": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
        "artifact": _file_record(output_so),
        "status": "ready" if completed.returncode == 0 and output_so.exists() else "failed",
    }


def _compile_launcher_object(
    *,
    source_text: str,
    stage_dir: Path,
    object_name: str,
    env: dict[str, str],
) -> dict[str, Any]:
    neuware_home = Path(env.get("NEUWARE_HOME", "/usr/local/neuware"))
    source_path = stage_dir / f"{object_name}.cc"
    object_path = stage_dir / f"{object_name}.o"
    source_path.write_text(source_text, encoding="utf-8")
    command = [
        os.environ.get("CXX", "g++"),
        "-std=c++11",
        "-fPIC",
        "-I",
        str(stage_dir),
        "-I",
        str(neuware_home / "include"),
        "-c",
        str(source_path),
        "-o",
        str(object_path),
    ]
    if mlu_native_available(neuware_home):
        command[1:1] = ["-DKALDI_MLU_NATIVE_INFERENCE=1", "-O2"]
    completed = subprocess.run(command, cwd=TRITON_ROOT, env=env, capture_output=True, text=True, check=False)
    return {
        "command": shlex.join(command),
        "returncode": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
        "source": _file_record(source_path),
        "object": _file_record(object_path),
        "status": "ready" if completed.returncode == 0 and object_path.exists() else "failed",
    }


def _elementwise_launcher_source() -> str:
    return r'''
// AUTO-GENERATED -- DO NOT EDIT
#include <cnrt.h>
#include <stdint.h>

#include "sigmoid_kernel_f32.h"
#include "tanh_kernel_f32.h"
#include "exp_kernel_f32.h"
#include "log_kernel_f32.h"
#include "pow_kernel_f32.h"
#include "pow_abs_kernel_f32.h"
#include "ceiling_kernel_f32.h"
#include "floor_kernel_f32.h"
#include "exp_limited_kernel_f32.h"
#include "exp_special_kernel_f32.h"
#include "heaviside_kernel_f32.h"
#include "soft_hinge_kernel_f32.h"
#include "invert_elements_kernel_f32.h"
#include "vec_apply_exp_kernel_f32.h"
#include "vec_apply_log_kernel_f32.h"
#include "add_scalar_kernel_f32.h"
#include "scale_kernel_f32.h"
#include "set_const_kernel_f32.h"
#include "mul_elements_kernel_f32.h"
#include "div_elements_kernel_f32.h"
#include "max_elements_kernel_f32.h"
#include "min_elements_kernel_f32.h"
#include "add_mat_kernel_f32.h"
#include "ensure_nonzero_kernel_f32.h"

namespace {
inline cnrtQueue_t queue_from_stream(void* stream) {
  return reinterpret_cast<cnrtQueue_t>(stream);
}

inline cnrtDim3_t grid3(int x, int y = 1, int z = 1) {
  cnrtDim3_t dim = {
      static_cast<unsigned int>(x > 0 ? x : 1),
      static_cast<unsigned int>(y > 0 ? y : 1),
      static_cast<unsigned int>(z > 0 ? z : 1)};
  return dim;
}
}  // namespace

extern "C" void triton_sigmoid_f32_init(void) {}
extern "C" void triton_tanh_f32_init(void) {}
extern "C" void triton_exp_f32_init(void) {}
extern "C" void triton_log_f32_init(void) {}
extern "C" void triton_exp_special_f32_init(void) {}
extern "C" void triton_heaviside_f32_init(void) {}
extern "C" void triton_soft_hinge_f32_init(void) {}
extern "C" void triton_invert_elements_f32_init(void) {}
extern "C" void triton_add_scalar_f32_init(void) {}
extern "C" void triton_scale_f32_init(void) {}
extern "C" void triton_set_const_f32_init(void) {}
extern "C" void triton_ceiling_f32_init(void) {}
extern "C" void triton_floor_f32_init(void) {}
extern "C" void triton_exp_limited_f32_init(void) {}
extern "C" void triton_pow_f32_init(void) {}
extern "C" void triton_pow_abs_f32_init(void) {}
extern "C" void triton_vec_apply_exp_f32_init(void) {}
extern "C" void triton_vec_apply_log_f32_init(void) {}
extern "C" void triton_mul_elements_f32_init(void) {}
extern "C" void triton_div_elements_f32_init(void) {}
extern "C" void triton_max_elements_f32_init(void) {}
extern "C" void triton_min_elements_f32_init(void) {}
extern "C" void triton_add_mat_f32_init(void) {}
extern "C" void triton_ensure_nonzero_f32_init(void) {}

#define GRID_2D(rows, cols) grid3(((rows) + 15) / 16, ((cols) + 15) / 16)

extern "C" void triton_sigmoid_f32(float* y, const float* x, int rows, int cols, int y_stride, int x_stride, void* stream) {
  cnrtDim3_t dim = GRID_2D(rows, cols);
  sigmoid_kernel_f32(queue_from_stream(stream), &dim, y, const_cast<float*>(x), rows, cols, y_stride, x_stride);
}
extern "C" void triton_tanh_f32(float* y, const float* x, int rows, int cols, int y_stride, int x_stride, void* stream) {
  cnrtDim3_t dim = GRID_2D(rows, cols);
  tanh_kernel_f32(queue_from_stream(stream), &dim, y, const_cast<float*>(x), rows, cols, y_stride, x_stride);
}
extern "C" void triton_exp_f32(float* y, const float* x, int rows, int cols, int y_stride, int x_stride, void* stream) {
  cnrtDim3_t dim = GRID_2D(rows, cols);
  exp_kernel_f32(queue_from_stream(stream), &dim, y, const_cast<float*>(x), rows, cols, y_stride, x_stride);
}
extern "C" void triton_log_f32(float* y, const float* x, int rows, int cols, int y_stride, int x_stride, void* stream) {
  cnrtDim3_t dim = GRID_2D(rows, cols);
  log_kernel_f32(queue_from_stream(stream), &dim, y, const_cast<float*>(x), rows, cols, y_stride, x_stride);
}
extern "C" void triton_exp_special_f32(float* y, const float* x, int rows, int cols, int y_stride, int x_stride, void* stream) {
  cnrtDim3_t dim = GRID_2D(rows, cols);
  exp_special_kernel_f32(queue_from_stream(stream), &dim, y, const_cast<float*>(x), rows, cols, y_stride, x_stride);
}
extern "C" void triton_heaviside_f32(float* y, const float* x, int rows, int cols, int y_stride, int x_stride, void* stream) {
  cnrtDim3_t dim = GRID_2D(rows, cols);
  heaviside_kernel_f32(queue_from_stream(stream), &dim, y, const_cast<float*>(x), rows, cols, y_stride, x_stride);
}
extern "C" void triton_soft_hinge_f32(float* y, const float* x, int rows, int cols, int y_stride, int x_stride, void* stream) {
  cnrtDim3_t dim = GRID_2D(rows, cols);
  soft_hinge_kernel_f32(queue_from_stream(stream), &dim, y, const_cast<float*>(x), rows, cols, y_stride, x_stride);
}
extern "C" void triton_invert_elements_f32(float* mat, int rows, int cols, int stride, void* stream) {
  cnrtDim3_t dim = GRID_2D(rows, cols);
  invert_elements_kernel_f32(queue_from_stream(stream), &dim, mat, rows, cols, stride);
}
extern "C" void triton_add_scalar_f32(float* mat, int rows, int cols, int stride, float value, void* stream) {
  cnrtDim3_t dim = GRID_2D(rows, cols);
  add_scalar_kernel_f32(queue_from_stream(stream), &dim, mat, rows, cols, stride, value);
}
extern "C" void triton_scale_f32(float* mat, int rows, int cols, int stride, float value, void* stream) {
  cnrtDim3_t dim = GRID_2D(rows, cols);
  scale_kernel_f32(queue_from_stream(stream), &dim, mat, rows, cols, stride, value);
}
extern "C" void triton_set_const_f32(float* mat, int rows, int cols, int stride, float value, void* stream) {
  cnrtDim3_t dim = GRID_2D(rows, cols);
  set_const_kernel_f32(queue_from_stream(stream), &dim, mat, rows, cols, stride, value);
}
extern "C" void triton_ceiling_f32(float* y, const float* x, int rows, int cols, int y_stride, int x_stride, float ceiling_val, void* stream) {
  cnrtDim3_t dim = GRID_2D(rows, cols);
  ceiling_kernel_f32(queue_from_stream(stream), &dim, y, const_cast<float*>(x), rows, cols, y_stride, x_stride, ceiling_val);
}
extern "C" void triton_floor_f32(float* y, const float* x, int rows, int cols, int y_stride, int x_stride, float floor_val, void* stream) {
  cnrtDim3_t dim = GRID_2D(rows, cols);
  floor_kernel_f32(queue_from_stream(stream), &dim, y, const_cast<float*>(x), rows, cols, y_stride, x_stride, floor_val);
}
extern "C" void triton_exp_limited_f32(float* y, const float* x, int rows, int cols, int y_stride, int x_stride, float lower_limit, float upper_limit, void* stream) {
  cnrtDim3_t dim = GRID_2D(rows, cols);
  exp_limited_kernel_f32(queue_from_stream(stream), &dim, y, const_cast<float*>(x), rows, cols, y_stride, x_stride, lower_limit, upper_limit);
}
extern "C" void triton_pow_f32(float* y, const float* x, int rows, int cols, int y_stride, int x_stride, float power, void* stream) {
  cnrtDim3_t dim = GRID_2D(rows, cols);
  pow_kernel_f32(queue_from_stream(stream), &dim, y, const_cast<float*>(x), rows, cols, y_stride, x_stride, power);
}
extern "C" void triton_pow_abs_f32(float* y, const float* x, int rows, int cols, int y_stride, int x_stride, float power, int include_sign, void* stream) {
  cnrtDim3_t dim = GRID_2D(rows, cols);
  pow_abs_kernel_f32(queue_from_stream(stream), &dim, y, const_cast<float*>(x), rows, cols, y_stride, x_stride, power, include_sign);
}
extern "C" void triton_vec_apply_exp_f32(float* v, int n, void* stream) {
  cnrtDim3_t dim = grid3((n + 256 - 1) / 256);
  vec_apply_exp_kernel_f32(queue_from_stream(stream), &dim, v, n);
}
extern "C" void triton_vec_apply_log_f32(float* v, float* flag, int n, void* stream) {
  cnrtDim3_t dim = grid3((n + 256 - 1) / 256);
  vec_apply_log_kernel_f32(queue_from_stream(stream), &dim, v, flag, n);
}
extern "C" void triton_mul_elements_f32(float* mat, const float* src, int rows, int cols, int mat_stride, int src_stride, void* stream) {
  cnrtDim3_t dim = GRID_2D(rows, cols);
  mul_elements_kernel_f32(queue_from_stream(stream), &dim, mat, const_cast<float*>(src), rows, cols, mat_stride, src_stride);
}
extern "C" void triton_div_elements_f32(float* mat, const float* src, int rows, int cols, int mat_stride, int src_stride, void* stream) {
  cnrtDim3_t dim = GRID_2D(rows, cols);
  div_elements_kernel_f32(queue_from_stream(stream), &dim, mat, const_cast<float*>(src), rows, cols, mat_stride, src_stride);
}
extern "C" void triton_max_elements_f32(float* mat, const float* src, int rows, int cols, int mat_stride, int src_stride, void* stream) {
  cnrtDim3_t dim = GRID_2D(rows, cols);
  max_elements_kernel_f32(queue_from_stream(stream), &dim, mat, const_cast<float*>(src), rows, cols, mat_stride, src_stride);
}
extern "C" void triton_min_elements_f32(float* mat, const float* src, int rows, int cols, int mat_stride, int src_stride, void* stream) {
  cnrtDim3_t dim = GRID_2D(rows, cols);
  min_elements_kernel_f32(queue_from_stream(stream), &dim, mat, const_cast<float*>(src), rows, cols, mat_stride, src_stride);
}
extern "C" void triton_add_mat_f32(float* dst, const float* src, int rows, int cols, int dst_stride, int src_stride, float alpha, int trans, void* stream) {
  cnrtDim3_t dim = GRID_2D(rows, cols);
  add_mat_kernel_f32(queue_from_stream(stream), &dim, dst, const_cast<float*>(src), rows, cols, dst_stride, src_stride, alpha, trans);
}
extern "C" void triton_ensure_nonzero_f32(float* y, const float* x, int rows, int cols, int y_stride, int x_stride, float epsilon, void* stream) {
  cnrtDim3_t dim = GRID_2D(rows, cols);
  ensure_nonzero_kernel_f32(queue_from_stream(stream), &dim, y, const_cast<float*>(x), rows, cols, y_stride, x_stride, epsilon);
}
'''


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", default="mtp_592")
    parser.add_argument("--sm", type=int, default=None, help="Accepted for wrapper compatibility; maps to mtp_<sm>")
    parser.add_argument("--num-warps", type=int, default=1)
    parser.add_argument("--num-stages", type=int, default=0)
    parser.add_argument("--kernel", default="all")
    parser.add_argument("--stage-dir", type=Path, default=None)
    parser.add_argument("--output-so", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--python-executable", type=Path, default=Path(sys.executable))
    args = parser.parse_args(argv)

    arch = f"mtp_{args.sm}" if args.sm is not None else args.arch
    stage_dir = args.stage_dir
    if stage_dir is None and os.environ.get("KERNEL_TEST_STAGE_DIR"):
        stage_dir = Path(os.environ["KERNEL_TEST_STAGE_DIR"])
    stage_dir = (stage_dir or DEFAULT_STAGE_DIR).resolve()

    output_so = args.output_so
    if output_so is None and os.environ.get("KERNEL_TEST_EXPECTED_ARTIFACT"):
        output_so = Path(os.environ["KERNEL_TEST_EXPECTED_ARTIFACT"])
    output_so = (output_so or DEFAULT_SO).resolve()

    manifest_path = args.manifest or output_so.with_suffix(".json")
    if args.manifest is None and output_so == DEFAULT_SO:
        manifest_path = DEFAULT_MANIFEST
    manifest_path = manifest_path.resolve()

    selected = list(KERNEL_SPECS)
    if args.kernel != "all":
        selected = [item for item in selected if item.name == args.kernel]
        if not selected:
            raise ValueError(f"Unknown kernel: {args.kernel}")

    stage_dir.mkdir(parents=True, exist_ok=True)
    output_so.parent.mkdir(parents=True, exist_ok=True)
    env = _build_env()

    print(f"[MLU AOT] target={arch} kernels={len(selected)} output={output_so}")
    kernel_records = []
    for spec in selected:
        record = _compile_kernel(
            spec=spec,
            stage_dir=stage_dir,
            arch=arch,
            num_warps=args.num_warps,
            num_stages=args.num_stages,
            python_executable=args.python_executable,
            env=env,
        )
        kernel_records.append(record)
        print(f"[MLU AOT] {record['status'].upper()} {spec.name}: {record['object']['path']}")

    ready_objects = [
        Path(record["object"]["path"])
        for record in kernel_records
        if record["status"] == "ready"
    ]
    combined_header = output_so.with_suffix(".h")
    if len(ready_objects) == len(selected):
        _write_combined_header(combined_header, kernel_records)
        launcher_record = _compile_launcher_object(
            source_text=attach_mlu(_elementwise_launcher_source()),
            stage_dir=stage_dir,
            object_name="triton_elementwise_launcher",
            env=env,
        )
        link_objects = [*ready_objects]
        if launcher_record["status"] == "ready":
            link_objects.append(Path(launcher_record["object"]["path"]))
        link_record = _link_shared_object(output_so=output_so, object_paths=link_objects, env=env)
    else:
        launcher_record = {
            "status": "skipped",
            "reason": "one or more kernel objects failed",
        }
        link_record = {
            "status": "skipped",
            "reason": "one or more kernel objects failed",
            "artifact": _file_record(output_so),
        }

    failures = [record for record in kernel_records if record["status"] != "ready"]
    if launcher_record["status"] != "ready":
        failures.append(
            {
                "name": "launcher",
                "status": launcher_record["status"],
                "stderr": launcher_record.get("stderr", ""),
            }
        )
    if link_record["status"] != "ready":
        failures.append({"name": "link", "status": link_record["status"], "stderr": link_record.get("stderr", "")})

    payload = {
        "schema_version": "1.0",
        "kind": "cambricon-mlu-cabi-shared-lib",
        "platform": "cambricon",
        "runtime_device": "mlu",
        "module": "elementwise",
        "submodules": ["cudamatrix/elementwise_unary", "cudamatrix/elementwise_binary"],
        "artifact_key": os.environ.get("KERNEL_TEST_ARTIFACT_KEY", "module.elementwise"),
        "source_files": [str(UNARY_SOURCE), str(BINARY_SOURCE)],
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(),
        "environment": {
            "NEUWARE_HOME": env.get("NEUWARE_HOME", ""),
            "python_executable": str(args.python_executable),
            "arch": arch,
        },
        "stage_dir": str(stage_dir),
        "combined_header": _file_record(combined_header),
        "shared_library": _file_record(output_so),
        "launcher": launcher_record,
        "link": link_record,
        "kernel_count": len(selected),
        "compiled_count": len([record for record in kernel_records if record["status"] == "ready"]),
        "failed_count": len(failures),
        "kernels": kernel_records,
        "failures": failures,
        "status": "ready" if not failures else "failed",
        "note": "Built with triton.tools.mlu_compile --type obj and linked into a C ABI shared library.",
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[MLU AOT] wrote manifest: {manifest_path}")
    print(f"[MLU AOT] shared library: {output_so}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
