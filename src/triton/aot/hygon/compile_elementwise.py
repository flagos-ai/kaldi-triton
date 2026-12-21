#!/usr/bin/env python3
"""AOT compiler for cudamatrix/elementwise on the Hygon DTK/HIP platform."""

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

from kernels.cudamatrix.elementwise_binary import (
    add_mat_kernel_f32,
    add_scalar_kernel_f32,
    div_elements_kernel_f32,
    ensure_nonzero_kernel_f32,
    max_elements_kernel_f32,
    min_elements_kernel_f32,
    mul_elements_kernel_f32,
    scale_kernel_f32,
    set_const_kernel_f32,
)
from kernels.cudamatrix.elementwise_unary import (
    ceiling_kernel_f32,
    exp_kernel_f32,
    exp_limited_kernel_f32,
    exp_special_kernel_f32,
    floor_kernel_f32,
    heaviside_kernel_f32,
    invert_elements_kernel_f32,
    log_kernel_f32,
    pow_abs_kernel_f32,
    pow_kernel_f32,
    sigmoid_kernel_f32,
    soft_hinge_kernel_f32,
    tanh_kernel_f32,
    vec_apply_exp_kernel_f32,
    vec_apply_log_kernel_f32,
)

try:
    from triton.compiler.compiler import AttrsDescriptor
except Exception:  # pragma: no cover - Triton version dependent
    AttrsDescriptor = None


OUTPUT_DIR = ROOT / "generated" / "cudamatrix"
DEFAULT_ARCH = "gfx936"
DEFAULT_BLOCK_M = 16
DEFAULT_BLOCK_N = 16
DEFAULT_BLOCK_1D = 1024


@dataclass(frozen=True)
class KernelSpec:
    c_name: str
    jit_fn: Any
    signature: dict[str, str]
    constants: dict[str, int]
    params: tuple[tuple[str, str], ...]
    args: tuple[str, ...]
    grid: tuple[str, str, str]

    @property
    def kernel_name(self) -> str:
        return self.c_name.removeprefix("triton_")

    @property
    def macro(self) -> str:
        return self.c_name.upper()

    @property
    def symbol(self) -> str:
        return "".join(part.title() for part in self.c_name.removeprefix("triton_").split("_"))


def _attrs_descriptor():
    if AttrsDescriptor is None:
        return None
    if hasattr(AttrsDescriptor, "from_hints"):
        return AttrsDescriptor.from_hints({0: 16, 1: 16})
    return AttrsDescriptor(divisible_by_16={0, 1}, equal_to_1=set())


def _sig_2d(extra: dict[str, str] | None = None) -> dict[str, str]:
    signature = {
        "y_ptr": "*fp32",
        "x_ptr": "*fp32",
        "rows": "i32",
        "cols": "i32",
        "y_stride": "i32",
        "x_stride": "i32",
    }
    if extra:
        signature.update(extra)
    signature.update({"BLOCK_M": "constexpr", "BLOCK_N": "constexpr"})
    return signature


UNARY_PARAMS = (
    ("float*", "y"),
    ("const float*", "x"),
    ("int", "rows"),
    ("int", "cols"),
    ("int", "y_stride"),
    ("int", "x_stride"),
)
UNARY_ARGS = ("y", "x", "rows", "cols", "y_stride", "x_stride")
GRID_2D = ("(rows + 15) / 16", "(cols + 15) / 16", "1")


KERNEL_SPECS: tuple[KernelSpec, ...] = (
    KernelSpec("triton_sigmoid_f32", sigmoid_kernel_f32, _sig_2d(), {"BLOCK_M": 16, "BLOCK_N": 16}, UNARY_PARAMS, UNARY_ARGS, GRID_2D),
    KernelSpec("triton_tanh_f32", tanh_kernel_f32, _sig_2d(), {"BLOCK_M": 16, "BLOCK_N": 16}, UNARY_PARAMS, UNARY_ARGS, GRID_2D),
    KernelSpec("triton_exp_f32", exp_kernel_f32, _sig_2d(), {"BLOCK_M": 16, "BLOCK_N": 16}, UNARY_PARAMS, UNARY_ARGS, GRID_2D),
    KernelSpec("triton_log_f32", log_kernel_f32, _sig_2d(), {"BLOCK_M": 16, "BLOCK_N": 16}, UNARY_PARAMS, UNARY_ARGS, GRID_2D),
    KernelSpec("triton_exp_special_f32", exp_special_kernel_f32, _sig_2d(), {"BLOCK_M": 16, "BLOCK_N": 16}, UNARY_PARAMS, UNARY_ARGS, GRID_2D),
    KernelSpec("triton_heaviside_f32", heaviside_kernel_f32, _sig_2d(), {"BLOCK_M": 16, "BLOCK_N": 16}, UNARY_PARAMS, UNARY_ARGS, GRID_2D),
    KernelSpec("triton_soft_hinge_f32", soft_hinge_kernel_f32, _sig_2d(), {"BLOCK_M": 16, "BLOCK_N": 16}, UNARY_PARAMS, UNARY_ARGS, GRID_2D),
    KernelSpec(
        "triton_invert_elements_f32",
        invert_elements_kernel_f32,
        {"mat_ptr": "*fp32", "rows": "i32", "cols": "i32", "stride": "i32", "BLOCK_M": "constexpr", "BLOCK_N": "constexpr"},
        {"BLOCK_M": 16, "BLOCK_N": 16},
        (("float*", "mat"), ("int", "rows"), ("int", "cols"), ("int", "stride")),
        ("mat", "rows", "cols", "stride"),
        GRID_2D,
    ),
    KernelSpec(
        "triton_add_scalar_f32",
        add_scalar_kernel_f32,
        {"mat_ptr": "*fp32", "rows": "i32", "cols": "i32", "stride": "i32", "value": "fp32", "BLOCK_M": "constexpr", "BLOCK_N": "constexpr"},
        {"BLOCK_M": 16, "BLOCK_N": 16},
        (("float*", "mat"), ("int", "rows"), ("int", "cols"), ("int", "stride"), ("float", "value")),
        ("mat", "rows", "cols", "stride", "value"),
        GRID_2D,
    ),
    KernelSpec(
        "triton_scale_f32",
        scale_kernel_f32,
        {"mat_ptr": "*fp32", "rows": "i32", "cols": "i32", "stride": "i32", "value": "fp32", "BLOCK_M": "constexpr", "BLOCK_N": "constexpr"},
        {"BLOCK_M": 16, "BLOCK_N": 16},
        (("float*", "mat"), ("int", "rows"), ("int", "cols"), ("int", "stride"), ("float", "value")),
        ("mat", "rows", "cols", "stride", "value"),
        GRID_2D,
    ),
    KernelSpec(
        "triton_set_const_f32",
        set_const_kernel_f32,
        {"mat_ptr": "*fp32", "rows": "i32", "cols": "i32", "stride": "i32", "value": "fp32", "BLOCK_M": "constexpr", "BLOCK_N": "constexpr"},
        {"BLOCK_M": 16, "BLOCK_N": 16},
        (("float*", "mat"), ("int", "rows"), ("int", "cols"), ("int", "stride"), ("float", "value")),
        ("mat", "rows", "cols", "stride", "value"),
        GRID_2D,
    ),
    KernelSpec("triton_ceiling_f32", ceiling_kernel_f32, _sig_2d({"ceiling_val": "fp32"}), {"BLOCK_M": 16, "BLOCK_N": 16}, (*UNARY_PARAMS, ("float", "ceiling_val")), (*UNARY_ARGS, "ceiling_val"), GRID_2D),
    KernelSpec("triton_floor_f32", floor_kernel_f32, _sig_2d({"floor_val": "fp32"}), {"BLOCK_M": 16, "BLOCK_N": 16}, (*UNARY_PARAMS, ("float", "floor_val")), (*UNARY_ARGS, "floor_val"), GRID_2D),
    KernelSpec("triton_exp_limited_f32", exp_limited_kernel_f32, _sig_2d({"lower_limit": "fp32", "upper_limit": "fp32"}), {"BLOCK_M": 16, "BLOCK_N": 16}, (*UNARY_PARAMS, ("float", "lower_limit"), ("float", "upper_limit")), (*UNARY_ARGS, "lower_limit", "upper_limit"), GRID_2D),
    KernelSpec("triton_pow_f32", pow_kernel_f32, _sig_2d({"power": "fp32"}), {"BLOCK_M": 16, "BLOCK_N": 16}, (*UNARY_PARAMS, ("float", "power")), (*UNARY_ARGS, "power"), GRID_2D),
    KernelSpec("triton_pow_abs_f32", pow_abs_kernel_f32, _sig_2d({"power": "fp32", "include_sign": "i32"}), {"BLOCK_M": 16, "BLOCK_N": 16}, (*UNARY_PARAMS, ("float", "power"), ("int", "include_sign")), (*UNARY_ARGS, "power", "include_sign"), GRID_2D),
    KernelSpec(
        "triton_vec_apply_exp_f32",
        vec_apply_exp_kernel_f32,
        {"v_ptr": "*fp32", "n": "i32", "BLOCK": "constexpr"},
        {"BLOCK": 1024},
        (("float*", "v"), ("int", "n")),
        ("v", "n"),
        ("(n + 1023) / 1024", "1", "1"),
    ),
    KernelSpec(
        "triton_vec_apply_log_f32",
        vec_apply_log_kernel_f32,
        {"v_ptr": "*fp32", "flag_ptr": "*fp32", "n": "i32", "BLOCK": "constexpr"},
        {"BLOCK": 1024},
        (("float*", "v"), ("float*", "flag"), ("int", "n")),
        ("v", "flag", "n"),
        ("(n + 1023) / 1024", "1", "1"),
    ),
    KernelSpec(
        "triton_mul_elements_f32",
        mul_elements_kernel_f32,
        {"mat_ptr": "*fp32", "src_ptr": "*fp32", "rows": "i32", "cols": "i32", "mat_stride": "i32", "src_stride": "i32", "BLOCK_M": "constexpr", "BLOCK_N": "constexpr"},
        {"BLOCK_M": 16, "BLOCK_N": 16},
        (("float*", "mat"), ("const float*", "src"), ("int", "rows"), ("int", "cols"), ("int", "mat_stride"), ("int", "src_stride")),
        ("mat", "src", "rows", "cols", "mat_stride", "src_stride"),
        GRID_2D,
    ),
    KernelSpec(
        "triton_div_elements_f32",
        div_elements_kernel_f32,
        {"mat_ptr": "*fp32", "src_ptr": "*fp32", "rows": "i32", "cols": "i32", "mat_stride": "i32", "src_stride": "i32", "BLOCK_M": "constexpr", "BLOCK_N": "constexpr"},
        {"BLOCK_M": 16, "BLOCK_N": 16},
        (("float*", "mat"), ("const float*", "src"), ("int", "rows"), ("int", "cols"), ("int", "mat_stride"), ("int", "src_stride")),
        ("mat", "src", "rows", "cols", "mat_stride", "src_stride"),
        GRID_2D,
    ),
    KernelSpec(
        "triton_max_elements_f32",
        max_elements_kernel_f32,
        {"mat_ptr": "*fp32", "src_ptr": "*fp32", "rows": "i32", "cols": "i32", "mat_stride": "i32", "src_stride": "i32", "BLOCK_M": "constexpr", "BLOCK_N": "constexpr"},
        {"BLOCK_M": 16, "BLOCK_N": 16},
        (("float*", "mat"), ("const float*", "src"), ("int", "rows"), ("int", "cols"), ("int", "mat_stride"), ("int", "src_stride")),
        ("mat", "src", "rows", "cols", "mat_stride", "src_stride"),
        GRID_2D,
    ),
    KernelSpec(
        "triton_min_elements_f32",
        min_elements_kernel_f32,
        {"mat_ptr": "*fp32", "src_ptr": "*fp32", "rows": "i32", "cols": "i32", "mat_stride": "i32", "src_stride": "i32", "BLOCK_M": "constexpr", "BLOCK_N": "constexpr"},
        {"BLOCK_M": 16, "BLOCK_N": 16},
        (("float*", "mat"), ("const float*", "src"), ("int", "rows"), ("int", "cols"), ("int", "mat_stride"), ("int", "src_stride")),
        ("mat", "src", "rows", "cols", "mat_stride", "src_stride"),
        GRID_2D,
    ),
    KernelSpec(
        "triton_add_mat_f32",
        add_mat_kernel_f32,
        {"dst_ptr": "*fp32", "src_ptr": "*fp32", "rows": "i32", "cols": "i32", "dst_stride": "i32", "src_stride": "i32", "alpha": "fp32", "trans": "i32", "BLOCK_M": "constexpr", "BLOCK_N": "constexpr"},
        {"BLOCK_M": 16, "BLOCK_N": 16},
        (("float*", "dst"), ("const float*", "src"), ("int", "rows"), ("int", "cols"), ("int", "dst_stride"), ("int", "src_stride"), ("float", "alpha"), ("int", "trans")),
        ("dst", "src", "rows", "cols", "dst_stride", "src_stride", "alpha", "trans"),
        GRID_2D,
    ),
    KernelSpec(
        "triton_ensure_nonzero_f32",
        ensure_nonzero_kernel_f32,
        {"y_ptr": "*fp32", "x_ptr": "*fp32", "rows": "i32", "cols": "i32", "y_stride": "i32", "x_stride": "i32", "epsilon": "fp32", "BLOCK_M": "constexpr", "BLOCK_N": "constexpr"},
        {"BLOCK_M": 16, "BLOCK_N": 16},
        (("float*", "y"), ("const float*", "x"), ("int", "rows"), ("int", "cols"), ("int", "y_stride"), ("int", "x_stride"), ("float", "epsilon")),
        ("y", "x", "rows", "cols", "y_stride", "x_stride", "epsilon"),
        GRID_2D,
    ),
)


def compile_kernel(spec: KernelSpec, arch: str):
    target = GPUTarget("hip", arch, 0)
    backend = backends["amd"].compiler(target)
    options = backend.parse_options(
        {
            "num_warps": 4,
            "num_stages": 0,
            "kernel_name": spec.kernel_name,
            "opt_level": "O1",
        }
    )
    source = ASTSource(fn=spec.jit_fn, signature=spec.signature, constants=spec.constants, attrs=_attrs_descriptor())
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


def _write_bytes_header(spec: KernelSpec, hsaco: bytes, kernel_name: str, arch: str, num_threads: int) -> Path:
    out_path = OUTPUT_DIR / f"{spec.c_name}_hsaco.h"
    chunks = (len(hsaco) + 15) // 16
    hex_lines = []
    for idx, offset in enumerate(range(0, len(hsaco), 16)):
        chunk = hsaco[offset:offset + 16]
        values = ", ".join(f"0x{byte:02x}" for byte in chunk)
        comma = "," if idx < chunks - 1 else ""
        hex_lines.append(f"    {values}{comma}")
    content = f"""\
// AUTO-GENERATED by aot/hygon/compile_elementwise.py -- DO NOT EDIT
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
"""
    out_path.write_text(content, encoding="utf-8")
    return out_path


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


def _write_combined_header() -> Path:
    decls = []
    for spec in KERNEL_SPECS:
        param_str = ", ".join(f"{ctype} {name}" for ctype, name in spec.params)
        decls.append(f"void {spec.c_name}_init(void);\nvoid {spec.c_name}({param_str}, CUstream stream);")
    out_path = OUTPUT_DIR / "triton_elementwise.h"
    out_path.write_text(
        "// AUTO-GENERATED by aot/hygon/compile_elementwise.py -- DO NOT EDIT\n"
        "// C/C++ callable interface for Triton elementwise kernels.\n"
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
        + "\n\n".join(decls)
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


def _write_combined_launcher(headers: list[Path], shared_mem: dict[str, int]) -> Path:
    out_path = OUTPUT_DIR / "triton_elementwise.cc"
    includes = "\n".join(f'#include "{path.name}"' for path in headers)
    bodies = "\n\n".join(_make_launcher(spec, shared_mem[spec.c_name]) for spec in KERNEL_SPECS)
    out_path.write_text(
        "// AUTO-GENERATED by aot/hygon/compile_elementwise.py -- DO NOT EDIT\n"
        "// HIP module launchers for Triton elementwise kernels.\n\n"
        "#include \"triton_elementwise.h\"\n"
        f"{includes}\n\n"
        "#include <hip/hip_runtime_api.h>\n\n"
        "#include <cstdio>\n"
        "#include <cstdlib>\n"
        "#include <mutex>\n\n"
        "#define TRITON_HIP_CHECK(call)                                           \\\n"
        "  do {                                                                   \\\n"
        "    hipError_t _err = (call);                                            \\\n"
        "    if (_err != hipSuccess) {                                            \\\n"
        "      fprintf(stderr, \"[triton_elementwise] HIP error %d: %s at %s:%d\\n\", \\\n"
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
    gcc_version = os.environ.get("GCC_VERSION", "11")
    arch = os.environ.get("AMDGPU_TARGETS", DEFAULT_ARCH).split(";")[0]
    if output_so.exists():
        output_so.unlink()
    command = [
        str(hipcc),
        f"--offload-arch={arch}",
        "-shared",
        "-fPIC",
        "-std=c++17",
        "-isystem",
        f"/usr/include/c++/{gcc_version}",
        "-isystem",
        f"/usr/include/x86_64-linux-gnu/c++/{gcc_version}",
        "-I",
        str(source.parent),
        "-I",
        str(dtk_root / "hip" / "include"),
        "-I",
        str(dtk_root / "include"),
        str(source),
        f"-L/usr/lib/gcc/x86_64-linux-gnu/{gcc_version}",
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
    return OUTPUT_DIR / "triton_elementwise.so"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AOT compile elementwise for Hygon DTK/HIP")
    parser.add_argument("--arch", default=DEFAULT_ARCH, help=f"Target HIP arch (default: {DEFAULT_ARCH})")
    parser.add_argument("--sm", type=int, default=None, help="Accepted for shared runner compatibility; ignored for HIP")
    parser.add_argument("--kernel", default=None, help="Optional C ABI function name to compile")
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--stage-dir", type=Path, default=None)
    parser.add_argument("--output-so", type=Path, default=None)
    args = parser.parse_args(argv)

    selected = [spec for spec in KERNEL_SPECS if args.kernel in {None, spec.c_name, spec.kernel_name}]
    if not selected:
        raise SystemExit(f"Unknown elementwise kernel: {args.kernel}")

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
    if not failed and len(selected) == len(KERNEL_SPECS):
        c_header = _write_combined_header()
        cc_launcher = _write_combined_launcher(hsaco_headers, shared_mem)
        build = build_shared_object(cc_launcher, output_so)
    elif not failed:
        build = {"status": "ready", "reason": "single-kernel compile requested; module launcher not rebuilt"}

    generated_files = sorted(str(path) for path in OUTPUT_DIR.glob("triton_elementwise*"))
    status = "ready" if not failed and (len(selected) != len(KERNEL_SPECS) or (build.get("returncode") == 0 and build.get("output_exists"))) else "failed"
    manifest = {
        "schema_version": "1.0",
        "platform": "hygon",
        "module": "elementwise",
        "backend": "amd",
        "target_backend": "hip",
        "arch": args.arch,
        "kernel_count": len(KERNEL_SPECS),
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
