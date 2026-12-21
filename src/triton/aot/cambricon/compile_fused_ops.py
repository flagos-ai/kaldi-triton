#!/usr/bin/env python3
"""Build Cambricon AOT launchers for fused inference operators."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

TRITON_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from compile_elementwise import (  # noqa: E402
    KernelSpec, _build_env, _compile_kernel, _compile_launcher_object,
    _file_record, _link_shared_object,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from native_inference_codegen import attach_mlu, mlu_native_available

OUTPUT_DIR = TRITON_ROOT / "generated" / "cudamatrix"
DEFAULT_STAGE_DIR = OUTPUT_DIR / "triton_fused_ops_obj"
DEFAULT_SO = OUTPUT_DIR / "triton_fused_ops.so"
DEFAULT_MANIFEST = OUTPUT_DIR / "triton_fused_ops_manifest.json"
SOURCE = TRITON_ROOT / "kernels" / "cudamatrix" / "fused_ops.py"

KERNEL_SPECS = (
    KernelSpec("matmul_bias_relu_kernel_f32", "matmul_bias_relu_kernel_f32_dev", SOURCE,
               "*fp32,*fp32,*fp32,*fp32,i32,i32,i32,i32,i32,i32,i32,16,16,16"),
    KernelSpec("scale_bias_kernel_f32", "scale_bias_kernel_f32_dev", SOURCE,
               "*fp32,*fp32,*fp32,*fp32,i32,i32,i32,i32,i32,16,16"),
    KernelSpec("residual_add_relu_kernel_f32", "residual_add_relu_kernel_f32_dev", SOURCE,
               "*fp32,*fp32,*fp32,i32,i32,i32,i32,i32,16,16"),
    KernelSpec("reorder_matmul_kernel_f32", "reorder_matmul_kernel_f32_dev", SOURCE,
               "*fp32,*i32,*fp32,*fp32,i32,i32,i32,i32,i32,i32,i32,32,32,32"),
)


def _write_header(path: Path) -> None:
    path.write_text(r'''// AUTO-GENERATED -- DO NOT EDIT
#pragma once
#if defined(HAVE_CUDA) && HAVE_CUDA == 1
#include <cuda.h>
#else
#ifndef CUstream
typedef void* CUstream;
#endif
#endif
#ifdef __cplusplus
extern "C" {
#endif
void triton_matmul_bias_relu_f32_init(void);
void triton_matmul_bias_relu_f32(const float*, const float*, const float*, float*, int, int, int, int, int, int, int, CUstream);
void triton_scale_bias_f32_init(void);
void triton_scale_bias_f32(const float*, const float*, const float*, float*, int, int, int, int, int, CUstream);
void triton_residual_add_relu_f32_init(void);
void triton_residual_add_relu_f32(const float*, const float*, float*, int, int, int, int, int, CUstream);
void triton_reorder_matmul_f32_init(void);
void triton_reorder_matmul_f32(const float*, const int*, const float*, float*, int, int, int, int, int, int, int, CUstream);
#ifdef __cplusplus
}
#endif
''', encoding="utf-8")


def _launcher_source() -> str:
    return r'''
// AUTO-GENERATED -- DO NOT EDIT
#include <cnrt.h>
#include "matmul_bias_relu_kernel_f32.h"
#include "scale_bias_kernel_f32.h"
#include "residual_add_relu_kernel_f32.h"
#include "reorder_matmul_kernel_f32.h"
namespace {
inline cnrtQueue_t q(void* stream) { return reinterpret_cast<cnrtQueue_t>(stream); }
inline cnrtDim3_t grid(int x, int y = 1) { return {static_cast<unsigned>(x > 0 ? x : 1), static_cast<unsigned>(y > 0 ? y : 1), 1}; }
}
extern "C" void triton_matmul_bias_relu_f32_init(void) {}
extern "C" void triton_scale_bias_f32_init(void) {}
extern "C" void triton_residual_add_relu_f32_init(void) {}
extern "C" void triton_reorder_matmul_f32_init(void) {}
extern "C" void triton_matmul_bias_relu_f32(const float* a,const float* b,const float* bias,float* c,int M,int N,int K,int lda,int ldb,int ldc,int relu,void* stream) {
  cnrtDim3_t d=grid((M+15)/16,(N+15)/16); matmul_bias_relu_kernel_f32(q(stream),&d,const_cast<float*>(a),const_cast<float*>(b),const_cast<float*>(bias),c,M,N,K,lda,ldb,ldc,relu);
}
extern "C" void triton_scale_bias_f32(const float* x,const float* scale,const float* bias,float* y,int rows,int cols,int x_stride,int y_stride,int vec_stride,void* stream) {
  cnrtDim3_t d=grid((rows+15)/16,(cols+15)/16); scale_bias_kernel_f32(q(stream),&d,const_cast<float*>(x),const_cast<float*>(scale),const_cast<float*>(bias),y,rows,cols,x_stride,y_stride,vec_stride);
}
extern "C" void triton_residual_add_relu_f32(const float* x,const float* r,float* y,int rows,int cols,int xs,int rs,int ys,void* stream) {
  cnrtDim3_t d=grid((rows+15)/16,(cols+15)/16); residual_add_relu_kernel_f32(q(stream),&d,const_cast<float*>(x),const_cast<float*>(r),y,rows,cols,xs,rs,ys);
}
extern "C" void triton_reorder_matmul_f32(const float* a,const int* order,const float* b,float* c,int M,int N,int K,int lda,int lo,int ldb,int ldc,void* stream) {
  cnrtDim3_t d=grid((M+31)/32,(N+31)/32); reorder_matmul_kernel_f32(q(stream),&d,const_cast<float*>(a),const_cast<int*>(order),const_cast<float*>(b),c,M,N,K,lda,lo,ldb,ldc);
}
'''


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", default="mtp_592")
    parser.add_argument("--sm", type=int, default=None)
    parser.add_argument("--num-warps", type=int, default=1)
    parser.add_argument("--num-stages", type=int, default=0)
    parser.add_argument("--kernel", default="all")
    parser.add_argument("--stage-dir", type=Path, default=None)
    parser.add_argument("--output-so", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--python-executable", type=Path, default=Path(sys.executable))
    args = parser.parse_args(argv)
    arch = f"mtp_{args.sm}" if args.sm is not None else args.arch
    stage = (args.stage_dir or DEFAULT_STAGE_DIR).resolve()
    output = (args.output_so or DEFAULT_SO).resolve()
    manifest = (args.manifest or DEFAULT_MANIFEST).resolve()
    selected = list(KERNEL_SPECS) if args.kernel == "all" else [s for s in KERNEL_SPECS if s.name == args.kernel]
    if not selected: raise ValueError(f"unknown kernel: {args.kernel}")
    stage.mkdir(parents=True, exist_ok=True); output.parent.mkdir(parents=True, exist_ok=True)
    env = _build_env(); records = []
    for spec in selected:
        records.append(_compile_kernel(spec=spec, stage_dir=stage, arch=arch,
                                       num_warps=args.num_warps, num_stages=args.num_stages,
                                       python_executable=args.python_executable, env=env))
    header = output.with_suffix(".h"); _write_header(header)
    launcher_obj = _compile_launcher_object(source_text=attach_mlu(_launcher_source()), stage_dir=stage,
                                            object_name="triton_fused_ops_launcher", env=env)
    object_paths = [stage / f"{s.name}.o" for s in selected]
    object_paths.append(Path(launcher_obj["object"]["path"]))
    so_status = _link_shared_object(output_so=output, object_paths=object_paths, env=env)
    import json
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps({"platform":"cambricon","runtime_device":"mlu","status":"ready" if so_status.get("returncode",1)==0 else "failed","kernel_count":len(selected),"compiled_count":sum(r.get("returncode")==0 for r in records),"failed_count":sum(r.get("returncode")!=0 for r in records),"kernels":records,"launcher":launcher_obj,"link":so_status,"shared_object":_file_record(output),"stage_dir":str(stage)}, indent=2, sort_keys=True)+"\n", encoding="utf-8")
    return 0 if so_status.get("returncode", 1) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
