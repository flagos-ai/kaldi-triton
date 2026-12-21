#!/usr/bin/env python3
"""Cambricon MLU AOT compiler for cudamatrix/compress kernels."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


TRITON_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from compile_elementwise import (  # noqa: E402
    KernelSpec,
    _build_env,
    _compile_kernel,
    _compile_launcher_object,
    _file_record,
    _link_shared_object,
)


OUTPUT_DIR = TRITON_ROOT / "generated" / "cudamatrix"
DEFAULT_STAGE_DIR = OUTPUT_DIR / "triton_compress_obj"
DEFAULT_SO = OUTPUT_DIR / "triton_compress.so"
DEFAULT_MANIFEST = OUTPUT_DIR / "triton_compress_manifest.json"
SOURCE = TRITON_ROOT / "kernels" / "cudamatrix" / "compress.py"
BLOCK_R = 8
BLOCK_C = 32


@dataclass(frozen=True)
class CompressSpec:
    name: str
    source_kernel: str
    signature: str
    device_name: str


def _ptr_type(dtype_name: str) -> str:
    if dtype_name in {"int8", "uint8"}:
        return "*i8"
    return "*i16"


def _make_specs() -> tuple[CompressSpec, ...]:
    specs: list[CompressSpec] = [
        CompressSpec(
            name="compress_uint8_sign_kernel_uint8",
            source_kernel="compress_uint8_sign_kernel",
            signature=f"*fp32,i32,i32,i32,*i8,i32,{BLOCK_R},{BLOCK_C}",
            device_name="compress_uint8_sign_kernel_uint8_dev",
        )
    ]
    dtype_codes = (("int8", 0), ("uint8", 1), ("int16", 2), ("uint16", 3))
    for prefix in ("triton_compress_bounds_check", "triton_compress_no_bounds_check"):
        source_kernel = "compress_bounds_check_kernel" if prefix == "triton_compress_bounds_check" else "compress_no_bounds_check_kernel"
        for dtype_name, dtype_code in dtype_codes:
            specs.append(
                CompressSpec(
                    name=f"{source_kernel}_{dtype_name}",
                    source_kernel=source_kernel,
                    signature=(
                        f"*fp32,i32,i32,i32,{_ptr_type(dtype_name)},i32,fp32,"
                        f"{dtype_code},{BLOCK_R},{BLOCK_C}"
                    ),
                    device_name=f"{source_kernel}_{dtype_name}_dev",
                )
            )
    for dtype_name, dtype_code in dtype_codes:
        specs.append(
            CompressSpec(
                name=f"uncompress_kernel_{dtype_name}",
                source_kernel="uncompress_kernel",
                signature=(
                    f"*fp32,i32,i32,i32,{_ptr_type(dtype_name)},i32,fp32,"
                    f"{dtype_code},{BLOCK_R},{BLOCK_C}"
                ),
                device_name=f"uncompress_kernel_{dtype_name}_dev",
            )
        )
    return tuple(specs)


COMPRESS_SPECS = _make_specs()


def _write_alias_sources(stage_dir: Path) -> dict[str, Path]:
    alias_dir = stage_dir / "aliases"
    alias_dir.mkdir(parents=True, exist_ok=True)
    alias_paths: dict[str, Path] = {}
    for spec in COMPRESS_SPECS:
        alias_path = alias_dir / f"{spec.name}.py"
        alias_path.write_text(
            "import sys\n"
            "from pathlib import Path\n\n"
            f"sys.path.insert(0, {str(TRITON_ROOT)!r})\n"
            f"from kernels.cudamatrix.compress import {spec.source_kernel} as {spec.name}\n",
            encoding="utf-8",
        )
        alias_paths[spec.name] = alias_path
    return alias_paths


def _write_combined_header(path: Path) -> None:
    path.write_text(
        """// AUTO-GENERATED -- DO NOT EDIT
// Cambricon MLU launcher declarations for cudamatrix/compress.
#pragma once

#if defined(HAVE_CUDA) && HAVE_CUDA == 1
#include <cuda.h>
#else
#ifndef CUstream
typedef void* CUstream;
#endif
#endif
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

void triton_compress_uint8_sign_init(void);
void triton_compress_uint8_sign(
    const float* src, int rows, int cols, int src_stride,
    uint8_t* dest, int dest_stride, CUstream stream);

void triton_compress_bounds_check_int8_init(void);
void triton_compress_bounds_check_int8(
    const float* src, int rows, int cols, int src_stride,
    int8_t* dest, int dest_stride, float inv_scale, CUstream stream);
void triton_compress_bounds_check_uint8_init(void);
void triton_compress_bounds_check_uint8(
    const float* src, int rows, int cols, int src_stride,
    uint8_t* dest, int dest_stride, float inv_scale, CUstream stream);
void triton_compress_bounds_check_int16_init(void);
void triton_compress_bounds_check_int16(
    const float* src, int rows, int cols, int src_stride,
    int16_t* dest, int dest_stride, float inv_scale, CUstream stream);
void triton_compress_bounds_check_uint16_init(void);
void triton_compress_bounds_check_uint16(
    const float* src, int rows, int cols, int src_stride,
    uint16_t* dest, int dest_stride, float inv_scale, CUstream stream);

void triton_compress_no_bounds_check_int8_init(void);
void triton_compress_no_bounds_check_int8(
    const float* src, int rows, int cols, int src_stride,
    int8_t* dest, int dest_stride, float inv_scale, CUstream stream);
void triton_compress_no_bounds_check_uint8_init(void);
void triton_compress_no_bounds_check_uint8(
    const float* src, int rows, int cols, int src_stride,
    uint8_t* dest, int dest_stride, float inv_scale, CUstream stream);
void triton_compress_no_bounds_check_int16_init(void);
void triton_compress_no_bounds_check_int16(
    const float* src, int rows, int cols, int src_stride,
    int16_t* dest, int dest_stride, float inv_scale, CUstream stream);
void triton_compress_no_bounds_check_uint16_init(void);
void triton_compress_no_bounds_check_uint16(
    const float* src, int rows, int cols, int src_stride,
    uint16_t* dest, int dest_stride, float inv_scale, CUstream stream);

void triton_uncompress_int8_init(void);
void triton_uncompress_int8(
    float* dest, int rows, int cols, int dest_stride,
    const int8_t* src, int src_stride, float scale, CUstream stream);
void triton_uncompress_uint8_init(void);
void triton_uncompress_uint8(
    float* dest, int rows, int cols, int dest_stride,
    const uint8_t* src, int src_stride, float scale, CUstream stream);
void triton_uncompress_int16_init(void);
void triton_uncompress_int16(
    float* dest, int rows, int cols, int dest_stride,
    const int16_t* src, int src_stride, float scale, CUstream stream);
void triton_uncompress_uint16_init(void);
void triton_uncompress_uint16(
    float* dest, int rows, int cols, int dest_stride,
    const uint16_t* src, int src_stride, float scale, CUstream stream);

#ifdef __cplusplus
}  // extern "C"
#endif
""",
        encoding="utf-8",
    )


def _launcher_source() -> str:
    includes = "\n".join(f'#include "{spec.name}.h"' for spec in COMPRESS_SPECS)
    return f'''
// AUTO-GENERATED -- DO NOT EDIT
#include <cnrt.h>
#include <stdint.h>

{includes}

namespace {{
inline cnrtQueue_t queue_from_stream(void* stream) {{
  return reinterpret_cast<cnrtQueue_t>(stream);
}}

inline cnrtDim3_t grid3(int x, int y = 1, int z = 1) {{
  cnrtDim3_t dim = {{
      static_cast<unsigned int>(x > 0 ? x : 1),
      static_cast<unsigned int>(y > 0 ? y : 1),
      static_cast<unsigned int>(z > 0 ? z : 1)}};
  return dim;
}}
}}  // namespace

#define GRID_COMPRESS(rows, cols) grid3(((rows) + 7) / 8, ((cols) + 31) / 32)

extern "C" void triton_compress_uint8_sign_init(void) {{}}
extern "C" void triton_compress_bounds_check_int8_init(void) {{}}
extern "C" void triton_compress_bounds_check_uint8_init(void) {{}}
extern "C" void triton_compress_bounds_check_int16_init(void) {{}}
extern "C" void triton_compress_bounds_check_uint16_init(void) {{}}
extern "C" void triton_compress_no_bounds_check_int8_init(void) {{}}
extern "C" void triton_compress_no_bounds_check_uint8_init(void) {{}}
extern "C" void triton_compress_no_bounds_check_int16_init(void) {{}}
extern "C" void triton_compress_no_bounds_check_uint16_init(void) {{}}
extern "C" void triton_uncompress_int8_init(void) {{}}
extern "C" void triton_uncompress_uint8_init(void) {{}}
extern "C" void triton_uncompress_int16_init(void) {{}}
extern "C" void triton_uncompress_uint16_init(void) {{}}

extern "C" void triton_compress_uint8_sign(
    const float* src, int rows, int cols, int src_stride,
    uint8_t* dest, int dest_stride, void* stream) {{
  cnrtDim3_t dim = GRID_COMPRESS(rows, cols);
  compress_uint8_sign_kernel_uint8(
      queue_from_stream(stream), &dim,
      const_cast<float*>(src), rows, cols, src_stride,
      reinterpret_cast<int8_t*>(dest), dest_stride);
}}

#define COMPRESS_BOUNDS(public_name, kernel_name, dtype) \\
extern "C" void public_name( \\
    const float* src, int rows, int cols, int src_stride, \\
    dtype* dest, int dest_stride, float inv_scale, void* stream) {{ \\
  cnrtDim3_t dim = GRID_COMPRESS(rows, cols); \\
  kernel_name(queue_from_stream(stream), &dim, const_cast<float*>(src), rows, cols, src_stride, \\
       reinterpret_cast<void*>(dest), dest_stride, inv_scale); \\
}}

COMPRESS_BOUNDS(triton_compress_bounds_check_int8, compress_bounds_check_kernel_int8, int8_t)
COMPRESS_BOUNDS(triton_compress_bounds_check_uint8, compress_bounds_check_kernel_uint8, uint8_t)
COMPRESS_BOUNDS(triton_compress_bounds_check_int16, compress_bounds_check_kernel_int16, int16_t)
COMPRESS_BOUNDS(triton_compress_bounds_check_uint16, compress_bounds_check_kernel_uint16, uint16_t)
COMPRESS_BOUNDS(triton_compress_no_bounds_check_int8, compress_no_bounds_check_kernel_int8, int8_t)
COMPRESS_BOUNDS(triton_compress_no_bounds_check_uint8, compress_no_bounds_check_kernel_uint8, uint8_t)
COMPRESS_BOUNDS(triton_compress_no_bounds_check_int16, compress_no_bounds_check_kernel_int16, int16_t)
COMPRESS_BOUNDS(triton_compress_no_bounds_check_uint16, compress_no_bounds_check_kernel_uint16, uint16_t)

#define UNCOMPRESS(public_name, kernel_name, dtype) \\
extern "C" void public_name( \\
    float* dest, int rows, int cols, int dest_stride, \\
    const dtype* src, int src_stride, float scale, void* stream) {{ \\
  cnrtDim3_t dim = GRID_COMPRESS(rows, cols); \\
  kernel_name(queue_from_stream(stream), &dim, dest, rows, cols, dest_stride, \\
       const_cast<void*>(reinterpret_cast<const void*>(src)), src_stride, scale); \\
}}

UNCOMPRESS(triton_uncompress_int8, uncompress_kernel_int8, int8_t)
UNCOMPRESS(triton_uncompress_uint8, uncompress_kernel_uint8, uint8_t)
UNCOMPRESS(triton_uncompress_int16, uncompress_kernel_int16, int16_t)
UNCOMPRESS(triton_uncompress_uint16, uncompress_kernel_uint16, uint16_t)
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

    selected_specs = list(COMPRESS_SPECS)
    if args.kernel != "all":
        selected_specs = [item for item in selected_specs if item.name == args.kernel]
        if not selected_specs:
            raise ValueError(f"Unknown kernel: {args.kernel}")

    stage_dir.mkdir(parents=True, exist_ok=True)
    output_so.parent.mkdir(parents=True, exist_ok=True)
    alias_paths = _write_alias_sources(stage_dir)
    env = _build_env()

    print(f"[MLU AOT] target={arch} kernels={len(selected_specs)} output={output_so}")
    kernel_records: list[dict[str, Any]] = []
    for item in selected_specs:
        spec = KernelSpec(
            item.name,
            item.device_name,
            alias_paths[item.name],
            item.signature,
        )
        record = _compile_kernel(
            spec=spec,
            stage_dir=stage_dir,
            arch=arch,
            num_warps=args.num_warps,
            num_stages=args.num_stages,
            python_executable=args.python_executable,
            env=env,
        )
        record["shared_source_file"] = str(SOURCE)
        record["source_kernel"] = item.source_kernel
        kernel_records.append(record)
        print(f"[MLU AOT] {record['status'].upper()} {item.name}: {record['object']['path']}")

    ready_objects = [
        Path(record["object"]["path"])
        for record in kernel_records
        if record["status"] == "ready"
    ]
    combined_header = output_so.with_suffix(".h")
    if len(ready_objects) == len(selected_specs):
        _write_combined_header(combined_header)
        launcher_record = _compile_launcher_object(
            source_text=_launcher_source(),
            stage_dir=stage_dir,
            object_name="triton_compress_launcher",
            env=env,
        )
        link_objects = [*ready_objects]
        if launcher_record["status"] == "ready":
            link_objects.append(Path(launcher_record["object"]["path"]))
        link_record = _link_shared_object(output_so=output_so, object_paths=link_objects, env=env)
    else:
        launcher_record = {"status": "skipped", "reason": "one or more kernel objects failed"}
        link_record = {
            "status": "skipped",
            "reason": "one or more kernel objects failed",
            "artifact": _file_record(output_so),
        }

    failures = [record for record in kernel_records if record["status"] != "ready"]
    if launcher_record["status"] != "ready":
        failures.append({"name": "launcher", "status": launcher_record["status"], "stderr": launcher_record.get("stderr", "")})
    if link_record["status"] != "ready":
        failures.append({"name": "link", "status": link_record["status"], "stderr": link_record.get("stderr", "")})

    payload = {
        "schema_version": "1.0",
        "kind": "cambricon-mlu-cabi-shared-lib",
        "platform": "cambricon",
        "runtime_device": "mlu",
        "module": "compress",
        "submodules": ["cudamatrix/compress"],
        "artifact_key": os.environ.get("KERNEL_TEST_ARTIFACT_KEY", "module.compress"),
        "source_files": [str(SOURCE)],
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(),
        "environment": {
            "NEUWARE_HOME": env.get("NEUWARE_HOME", ""),
            "python_executable": str(args.python_executable),
            "arch": arch,
        },
        "stage_dir": str(stage_dir),
        "combined_header": _file_record(combined_header),
        "launcher": launcher_record,
        "shared_library": _file_record(output_so),
        "link": link_record,
        "kernel_count": len(kernel_records),
        "compiled_count": len([record for record in kernel_records if record["status"] == "ready"]),
        "failed_count": len(failures),
        "kernels": kernel_records,
        "failures": failures,
        "status": "ready" if not failures else "failed",
        "note": "Built from shared compress.py with triton.tools.mlu_compile --type obj; four JIT kernels are expanded into typed C ABI entries.",
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[MLU AOT] manifest={manifest_path} status={payload['status']}")
    return 0 if payload["status"] == "ready" else 1


if __name__ == "__main__":
    raise SystemExit(main())
