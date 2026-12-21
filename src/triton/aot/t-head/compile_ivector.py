#!/usr/bin/env python3
"""AOT compiler for cudafeat/ivector kernels on T-HEAD."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


TRITON_ROOT = Path(__file__).resolve().parents[2]
ROOT = TRITON_ROOT
sys.path.insert(0, str(TRITON_ROOT))


def _ensure_thead_env() -> None:
    thead_cuda = os.environ.get("T_HEAD_CUDA_PATH", "/usr/local/PPU_SDK/CUDA_SDK")
    os.environ.setdefault("CUDA_HOME", thead_cuda)
    os.environ.setdefault("CUDA_PATH", thead_cuda)
    os.environ.setdefault("PPU_SDK", str(Path(thead_cuda).parent))
    ld_path = f"{thead_cuda}/lib64:{thead_cuda}/lib"
    os.environ["LD_LIBRARY_PATH"] = ld_path + ":" + os.environ.get("LD_LIBRARY_PATH", "")
    os.environ["PATH"] = f"{thead_cuda}/bin:" + os.environ.get("PATH", "")


_ensure_thead_env()

from aot.nvidia import compile_ivector as nvidia_ivector  # noqa: E402


OUTPUT_DIR = ROOT / "generated" / "cudafeat"
DEFAULT_SM = 80
_SHARED_BY_KERNEL: dict[str, int] = {}


def _ppu_variant_count() -> int:
    """Number of distinct specialized grouped geometries for this backend."""
    try:
        sys.path.insert(0, str(TRITON_ROOT))
        from kernels.cudafeat.ivector import MATMUL_NT_T_TUNED_CONFIGS
        entries = MATMUL_NT_T_TUNED_CONFIGS.get("ppu", {})
        geoms = {
            (c["BLOCK_M"], c["BLOCK_N"], c["BLOCK_K"], c["GROUP_M"],
             c.get("num_warps"), c.get("num_stages"))
            for c in entries.values()
        }
        return len(geoms)
    except Exception:
        return 0


KERNEL_COUNT = 8 + _ppu_variant_count()


def _extract_cubin(jit_fn):
    """Return a tuple matching NVIDIA extract_ptx(), with cubin bytes instead of PTX."""
    compiled = None
    for _, dev_cache in jit_fn.cache.items():
        for _, binary in dev_cache.items():
            compiled = binary
            break
        if compiled:
            break
    if compiled is None:
        raise RuntimeError("Kernel not in Triton cache after warm-up launch.")

    cubin = compiled.asm.get("cubin") if hasattr(compiled, "asm") else None
    if cubin is None:
        keys = list(compiled.asm.keys()) if hasattr(compiled, "asm") else []
        raise RuntimeError(f"No cubin in kernel. Available asm keys: {keys}")

    metadata = getattr(compiled, "metadata", None)
    kernel_name = getattr(metadata, "name", None) if metadata is not None else None
    if kernel_name is None:
        kernel_name = getattr(compiled, "name", None)
    if kernel_name is None:
        raise RuntimeError(f"Cannot determine kernel name. Attrs: {dir(compiled)}")

    num_warps = getattr(metadata, "num_warps", 4) if metadata is not None else 4
    shared = int(getattr(metadata, "shared", 0) if metadata is not None else 0)
    _SHARED_BY_KERNEL[kernel_name] = shared
    print(
        f"[AOT] {jit_fn.__name__}: cubin {len(cubin)} bytes, "
        f"entry={kernel_name}, threads={num_warps * 32}, shared={shared}"
    )
    return bytes(cubin), kernel_name, num_warps * 32, shared


def _warmup_extract_cubin(jit_fn, warm_fn):
    """T-HEAD counterpart of the NVIDIA warmup_extract_new(): run ``warm_fn``
    (a JIT launch) and return (cubin, kernel_name, threads, shared) for the
    specialization it just compiled, tracked via the JIT cache diff.

    The NVIDIA generator's multi-variant flow routes both the generic
    matmul and every shape-specialized grouped variant through
    warmup_extract_new; this override keeps those variants as cubin bytes
    on the PPU backend the same way extract_ptx does for the fixed kernels.
    """
    import torch  # noqa: F401  (warm_fn tensors already exist on device)
    dev = torch.cuda.current_device()
    before = set(jit_fn.cache.get(dev, {}).keys())
    warm_fn()
    torch.cuda.synchronize()
    cache_dev = jit_fn.cache.get(dev, {})
    new_keys = [k for k in cache_dev.keys() if k not in before]
    if new_keys:
        compiled = cache_dev[new_keys[0]]
    else:
        compiled = list(cache_dev.values())[-1]
    cubin = compiled.asm.get("cubin")
    if cubin is None:
        raise RuntimeError("No cubin in newly compiled kernel variant.")
    import re as _re
    matches = _re.findall(r'\.visible\s+\.entry\s+(\w+)', compiled.asm.get("ptx", "") or "") or \
        _re.findall(r'\.entry\s+(\w+)', compiled.asm.get("ptx", "") or "")
    if matches:
        kname = matches[0]
    else:
        kname = getattr(getattr(compiled, "metadata", None), "name", None) \
            or getattr(compiled, "name", None)
    if kname is None:
        raise RuntimeError("Cannot determine variant kernel name.")
    metadata = getattr(compiled, "metadata", None)
    num_warps = getattr(metadata, "num_warps", 4)
    shared = getattr(metadata, "shared", 0) or 0
    _SHARED_BY_KERNEL[kname] = int(shared)
    print(f"[AOT] {jit_fn.__name__} variant: cubin {len(cubin)} bytes, "
          f"entry={kname}, threads={num_warps * 32}, shared={int(shared)}")
    return bytes(cubin), kname, num_warps * 32, int(shared)


def _write_cubin_header(
    out_path: Path,
    macro: str,
    kernel_name: str,
    cubin: bytes,
    sm: int,
    num_threads: int,
) -> None:
    """Write cubin byte-array headers using NVIDIA-compatible variable names."""
    var = nvidia_ivector.ptx_var(macro.replace("TRITON_", ""))
    num_chunks = (len(cubin) + 15) // 16
    hex_lines = []
    for idx, offset in enumerate(range(0, len(cubin), 16)):
        chunk = cubin[offset:offset + 16]
        values = ", ".join(f"0x{byte:02x}" for byte in chunk)
        comma = "," if idx < num_chunks - 1 else ""
        hex_lines.append(f"    {values}{comma}")

    shared = _SHARED_BY_KERNEL.get(kernel_name, 0)
    out_path.write_text(f"""\
// AUTO-GENERATED by aot/t-head/compile_ivector.py -- DO NOT EDIT
// sm={sm}, threads_per_block={num_threads}, shared={shared}
// Platform: T-HEAD ZW810E
// Format: cubin byte array, loaded via cuModuleLoadData
#pragma once

#define {macro}_KERNEL_NAME  "{kernel_name}"
#define {macro}_SM           {sm}
#define {macro}_NUM_THREADS  {num_threads}
#define {macro}_SHARED       {shared}

static const unsigned char {var}[] = {{
{chr(10).join(hex_lines)}
}};
""")
    print(f"[AOT] Written cubin header: {out_path}")


def _with_dynamic_shared(text: str, macro: str) -> str:
    return text.replace(", 0, stream, _args, nullptr));", f", {macro}_SHARED, stream, _args, nullptr));")


def _patch_launchers() -> None:
    launchers = {
        "launcher_square_matrix": nvidia_ivector.launcher_square_matrix,
        "launcher_splice_features": nvidia_ivector.launcher_splice_features,
        "launcher_get_matrix_sum_db": nvidia_ivector.launcher_get_matrix_sum_db,
        "launcher_update_lq_terms": nvidia_ivector.launcher_update_lq_terms,
        "launcher_batched_gemv": nvidia_ivector.launcher_batched_gemv,
        "launcher_matmul": nvidia_ivector.launcher_matmul,
        "launcher_matvec_t": nvidia_ivector.launcher_matvec_t,
    }

    def _wrap(func):
        def _inner(fn, cubin_var, kernel_name_macro, nthreads, shared):
            macro = kernel_name_macro.replace("_KERNEL_NAME", "")
            return _with_dynamic_shared(func(fn, cubin_var, kernel_name_macro, nthreads, shared), macro)

        return _inner

    for name, func in launchers.items():
        setattr(nvidia_ivector, name, _wrap(func))


def _rewrite_combined_header() -> None:
    out_path = OUTPUT_DIR / "triton_ivector.h"
    text = out_path.read_text(encoding="utf-8")
    text = text.replace(
        """#if defined(HAVE_CUDA) && HAVE_CUDA == 1
#include <cuda.h>
#else
#ifndef CUstream
typedef void* CUstream;
#endif
#endif""",
        "#include <cuda.h>",
    )
    text = text.replace(
        "// AUTO-GENERATED -- DO NOT EDIT",
        "// AUTO-GENERATED by aot/t-head/compile_ivector.py -- DO NOT EDIT\n// Platform: T-HEAD ZW810E",
        1,
    )
    out_path.write_text(text, encoding="utf-8")
    print(f"[AOT] Rewritten combined header: {out_path}")


def _run_reference_main(sm: int) -> None:
    nvidia_ivector.OUTPUT_DIR = OUTPUT_DIR
    nvidia_ivector.extract_ptx = _extract_cubin
    nvidia_ivector.write_ptx_h = _write_cubin_header
    # The NVIDIA generator's multi-variant matmul flow routes the generic
    # kernel and every shape-specialized grouped variant through
    # warmup_extract_new; on T-HEAD those must yield cubin bytes too, and
    # the compiled table is this backend's ("ppu") tuned entry set.
    nvidia_ivector.warmup_extract_new = _warmup_extract_cubin
    nvidia_ivector._AOT_BACKEND_KEY = "ppu"
    _patch_launchers()
    old_argv = sys.argv[:]
    try:
        sys.argv = [str(Path(__file__)), "--sm", str(sm)]
        nvidia_ivector.main()
    finally:
        sys.argv = old_argv
    _rewrite_combined_header()


def _generated_files() -> list[str]:
    patterns = [
        "triton_ivector*",
        "triton_square_matrix_f32*",
        "triton_splice_features_f32*",
        "triton_batched_gemv_reduce_f32*",
        "triton_get_matrix_sum_double_buffer_f32*",
        "triton_update_linear_and_quadratic_terms_f32*",
        "triton_matmul_nt_t_f32*",
        "triton_matmul_t_nt_f32*",
        "triton_matvec_t_f32*",
    ]
    files: set[str] = set()
    for pattern in patterns:
        files.update(str(path) for path in OUTPUT_DIR.glob(pattern))
    return sorted(files)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AOT compile ivector kernels for T-HEAD")
    parser.add_argument("--sm", type=int, default=DEFAULT_SM)
    parser.add_argument("--kernel", default=None, help="Kernel name for agent-isolation compatibility")
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--stage-dir", type=Path, default=None)
    parser.add_argument("--output-so", type=Path, default=None)
    args = parser.parse_args(argv)

    stage_dir = args.stage_dir or OUTPUT_DIR
    stage_dir.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    _ensure_thead_env()

    _run_reference_main(args.sm)

    if args.manifest:
        manifest = {
            "schema_version": "1.0",
            "platform": "t-head",
            "module": "ivector",
            "kernel": args.kernel or "ivector",
            "kernel_count": KERNEL_COUNT,
            "compiled_count": KERNEL_COUNT,
            "failed_count": 0,
            "status": "ready",
            "stage_dir": str(stage_dir),
            "sm": args.sm,
            "generated_files": _generated_files(),
            "output_so": str(args.output_so) if args.output_so else None,
            "artifact_format": "cubin",
        }
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[AOT] Manifest written: {args.manifest}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
