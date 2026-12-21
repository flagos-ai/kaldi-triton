#!/usr/bin/env python3
"""AOT compiler for cudafeat/batched_ivector on the MTT MUSA platform."""

from __future__ import annotations

import argparse
import json
import os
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
DEFAULT_ARCH = 31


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

    @property
    def kernel_name(self) -> str:
        return self.c_name.removeprefix("triton_")

    @property
    def macro(self) -> str:
        return self.c_name.upper()

    @property
    def symbol(self) -> str:
        return "".join(part.title() for part in self.kernel_name.split("_"))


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
        {"BLOCK_M": 32, "BLOCK_N": 32},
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
        ("((chunk_frames + 31) / 32)", "((num_cols + 31) / 32)", "num_lanes"),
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
        {"BLOCK_M": 32, "BLOCK_N": 32},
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
        ("((num_gauss + 31) / 32)", "((chunk_size + 31) / 32)", "num_lanes"),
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
        {"BLOCK_C": 32},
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
    ),
    KernelSpec(
        "triton_batched_shift_feats_f32",
        batched_shift_feats_kernel_f32,
        {
            "lanes_data_ptr": "*i32",
            # Kernel arg 2 is an immutable snapshot of the stash (clone made by
            # the caller); ldf/stridef are retained only for ABI compatibility.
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
        {"BLOCK_C": 32},
        (0, 1, 4),
        (
            ("const int32_t*", "lanes_data"),
            ("const float*", "src_stash"),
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
        ("lanes_data", "src_stash", "ldf", "stridef", "stash", "ssize", "lds", "strides", "chunk_size", "feat_dim", "num_lanes"),
        ("num_lanes", "ssize", "1"),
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
        {"BLOCK_C": 32},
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
        {"BLOCK_D": 128},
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
        {"BLOCK_C": 128, "BLOCK_R": 16},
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
        {"BLOCK_M": 32, "BLOCK_N": 32},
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
        ("((n + 31) / 32)", "((n + 31) / 32)", "num_lanes"),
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
        {"BLOCK_N": 128},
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
        ("((num_gauss + 127) / 128)", "num_lanes", "1"),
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
        {"BLOCK_N": 32, "BLOCK_C": 32},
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
        {"BLOCK_N": 32, "BLOCK_C": 32},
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
    ),
)


def compile_kernel(spec: KernelSpec, arch: int):
    target = GPUTarget("musa", arch, 32)
    backend = backends["mtgpu"].compiler(target)
    options = backend.parse_options(
        {
            "num_warps": 4,
            "num_stages": 0,
            "kernel_name": spec.kernel_name,
            "opt_level": "O1",
        }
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
    mubin = compiled.asm.get("mubin")
    if not isinstance(mubin, (bytes, bytearray)):
        raise RuntimeError(f"{spec.c_name}: Triton compile did not emit mubin; asm keys={sorted(compiled.asm)}")
    num_warps = getattr(compiled.metadata, "num_warps", 4)
    shared_mem = getattr(compiled.metadata, "shared", 0)
    return compiled, bytes(mubin), str(kernel_name), int(num_warps) * 32, int(shared_mem)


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


def _write_bytes_header(spec: KernelSpec, mubin: bytes, kernel_name: str, arch: int, num_threads: int) -> Path:
    out_path = OUTPUT_DIR / f"{spec.c_name}_mubin.h"
    chunks = (len(mubin) + 15) // 16
    hex_lines = []
    for idx, offset in enumerate(range(0, len(mubin), 16)):
        chunk = mubin[offset : offset + 16]
        values = ", ".join(f"0x{byte:02x}" for byte in chunk)
        comma = "," if idx < chunks - 1 else ""
        hex_lines.append(f"    {values}{comma}")
    out_path.write_text(
        f"""\
// AUTO-GENERATED by aot/mtt/compile_batched_ivector.py -- DO NOT EDIT
// arch={arch}, threads_per_block={num_threads}
// Platform: MTT S5000 (Moore Threads)
// Format: mubin (MUSA binary), loaded via muModuleLoadData
#pragma once

#include <stddef.h>

#define {spec.macro}_KERNEL_NAME  "{kernel_name}"
#define {spec.macro}_ARCH         {arch}
#define {spec.macro}_NUM_THREADS  {num_threads}

static const unsigned char k{spec.symbol}Mubin[] = {{
{chr(10).join(hex_lines)}
}};

static const size_t k{spec.symbol}MubinSize = sizeof(k{spec.symbol}Mubin);
""",
        encoding="utf-8",
    )
    return out_path


def _write_combined_header() -> Path:
    declarations = []
    for spec in KERNEL_SPECS:
        param_lines = ",\n    ".join(f"{ctype} {name}" for ctype, name in spec.params)
        declarations.append(
            f"""void {spec.c_name}_init(void);
void {spec.c_name}(
    {param_lines},
    CUstream stream);"""
        )
    out_path = OUTPUT_DIR / "triton_batched_ivector.h"
    out_path.write_text(
        """// AUTO-GENERATED by aot/mtt/compile_batched_ivector.py -- DO NOT EDIT
// C/C++ callable interface for Triton batched i-vector kernels.
// LaneDesc is passed as const int32_t* with 7 int32 fields per lane.
#pragma once

#include <stdint.h>

#ifndef CUstream
typedef void* CUstream;
#endif

#ifdef __cplusplus
extern "C" {
#endif

"""
        + "\n\n".join(declarations)
        + """

#ifdef __cplusplus
}  // extern "C"
#endif
""",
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
static MUmodule g_{symbol}_module = nullptr;
static MUfunction g_{symbol}_function = nullptr;
static std::once_flag g_{symbol}_once;

extern "C" void {spec.c_name}_init(void) {{
  std::call_once(g_{symbol}_once, []() {{
    TRITON_MU_CHECK(muInit(0));
    TRITON_MU_CHECK(muModuleLoadData(&g_{symbol}_module, k{spec.symbol}Mubin));
    TRITON_MU_CHECK(muModuleGetFunction(
        &g_{symbol}_function, g_{symbol}_module, {spec.macro}_KERNEL_NAME));
  }});
}}

extern "C" void {spec.c_name}(
    {param_str},
    CUstream stream) {{
  {spec.c_name}_init();
  {arg_lines}
  void* _args[] = {{ {arg_array} }};
  TRITON_MU_CHECK(muLaunchKernel(
      g_{symbol}_function,
      (unsigned)({gx}), (unsigned)({gy}), (unsigned)({gz}),
      {spec.macro}_NUM_THREADS, 1, 1,
      {shared_mem},
      reinterpret_cast<MUstream>(stream),
      _args,
      nullptr));
}}
"""


def _write_combined_launcher(headers: list[Path], shared_mem: dict[str, int]) -> Path:
    out_path = OUTPUT_DIR / "triton_batched_ivector.cc"
    includes = "\n".join(f'#include "{path.name}"' for path in headers)
    bodies = "\n\n".join(_make_launcher(spec, shared_mem[spec.c_name]) for spec in KERNEL_SPECS)
    out_path.write_text(
        "// AUTO-GENERATED by aot/mtt/compile_batched_ivector.py -- DO NOT EDIT\n"
        "// MUSA Driver API launchers for Triton batched i-vector kernels.\n\n"
        "#include \"triton_batched_ivector.h\"\n"
        f"{includes}\n\n"
        "#include <musa.h>\n\n"
        "#include <cstdio>\n"
        "#include <cstdlib>\n"
        "#include <mutex>\n\n"
        "#define TRITON_MU_CHECK(call)                                         \\\n"
        "  do {                                                                \\\n"
        "    MUresult _err = (call);                                           \\\n"
        "    if (_err != MUSA_SUCCESS) {                                       \\\n"
        "      const char* _err_str = nullptr;                                 \\\n"
        "      muGetErrorString(_err, &_err_str);                              \\\n"
        "      fprintf(stderr, \"[triton_batched_ivector] MUSA Driver error %d: %s at %s:%d\\n\", \\\n"
        "              (int)_err, _err_str ? _err_str : \"unknown\", __FILE__, __LINE__); \\\n"
        "      abort();                                                       \\\n"
        "    }                                                                 \\\n"
        "  } while (0)\n\n"
        f"{bodies}",
        encoding="utf-8",
    )
    return out_path


def _resolve_output_so(arg_output_so: Path | None) -> Path:
    if arg_output_so is not None:
        return arg_output_so
    expected = os.environ.get("KERNEL_TEST_EXPECTED_ARTIFACT")
    if expected:
        return Path(expected)
    return OUTPUT_DIR / "triton_batched_ivector.so"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AOT compile batched_ivector for MTT MUSA")
    parser.add_argument("--arch", type=int, default=DEFAULT_ARCH, help=f"Target MUSA arch (default: {DEFAULT_ARCH})")
    parser.add_argument("--sm", type=int, default=None, help="Accepted for shared runner compatibility; maps to --arch when set")
    parser.add_argument("--kernel", default=None, help="Optional C ABI function name to compile")
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--stage-dir", type=Path, default=None)
    parser.add_argument("--output-so", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.sm is not None:
        args.arch = args.sm

    compile_all = args.kernel in {None, "all", "batched_ivector"}
    selected = [spec for spec in KERNEL_SPECS if compile_all or args.kernel in {spec.c_name, spec.kernel_name}]
    if not selected:
        raise SystemExit(f"Unknown batched_ivector kernel: {args.kernel}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stage_dir = args.stage_dir or OUTPUT_DIR
    output_so = _resolve_output_so(args.output_so)
    compiled_records: list[dict[str, Any]] = []
    stage_files: list[str] = []
    mubin_headers: list[Path] = []
    shared_mem: dict[str, int] = {}
    failed: list[str] = []

    for spec in selected:
        try:
            compiled, mubin, kernel_name, num_threads, kernel_shared = compile_kernel(spec, args.arch)
            stage_files.extend(_write_stage_files(spec, compiled, stage_dir))
            mubin_headers.append(_write_bytes_header(spec, mubin, kernel_name, args.arch, num_threads))
            shared_mem[spec.c_name] = kernel_shared
            compiled_records.append(
                {
                    "c_name": spec.c_name,
                    "kernel_name": kernel_name,
                    "mubin_header": str(mubin_headers[-1]),
                    "mubin_size": len(mubin),
                    "num_threads": num_threads,
                    "shared_mem": kernel_shared,
                    "status": "ready",
                }
            )
        except Exception as exc:
            failed.append(spec.c_name)
            compiled_records.append({"c_name": spec.c_name, "status": "failed", "error": repr(exc)})

    c_header = None
    cc_launcher = None
    if not failed and len(selected) == len(KERNEL_SPECS):
        c_header = _write_combined_header()
        cc_launcher = _write_combined_launcher(mubin_headers, shared_mem)

    generated_files = sorted(str(path) for path in OUTPUT_DIR.glob("triton*batched_ivector*"))
    status = "ready" if not failed and (len(selected) != len(KERNEL_SPECS) or cc_launcher is not None) else "failed"
    manifest = {
        "schema_version": "1.0",
        "platform": "mtt",
        "module": "batched_ivector",
        "backend": "mtgpu",
        "target_backend": "musa",
        "arch": args.arch,
        "kernel_count": len(KERNEL_SPECS),
        "selected_count": len(selected),
        "compiled_count": len([record for record in compiled_records if record.get("status") == "ready"]),
        "failed_count": len(failed),
        "status": status,
        "stage_dir": str(stage_dir),
        "kernels": compiled_records,
        "stage_files": stage_files,
        "headers": [str(path) for path in mubin_headers] + ([str(c_header)] if c_header else []),
        "launcher": str(cc_launcher) if cc_launcher else "",
        "output_so": str(output_so),
        "generated_files": generated_files,
        "build": {"status": "deferred", "reason": "kernel-test invoke_aot post-build links generated launcher"},
        "triton_version": getattr(triton, "__version__", "unknown"),
    }
    if args.manifest:
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0 if status == "ready" else 1


if __name__ == "__main__":
    raise SystemExit(main())
