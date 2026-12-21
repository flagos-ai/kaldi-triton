#!/usr/bin/env python3
"""Hygon dispatch-test module for cudamatrix/compress."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import sys
from pathlib import Path

import torch


REPO_ROOT = Path(__file__).resolve().parents[7]
TRITON_ROOT = REPO_ROOT / "src" / "triton"
GENERATED = TRITON_ROOT / "generated" / "cudamatrix"
DEFAULT_PYTHON = Path(os.environ.get("KERNEL_TEST_HYGON_PYTHON", sys.executable))
ATOL = 1.0
ATOL_F = 1e-4


def _env() -> dict[str, str]:
    env = os.environ.copy()
    dtk_root = Path(env.get("DTKROOT", "/opt/dtk-25.04.2"))
    hyhal_path = Path(env.get("HYHAL_PATH", "/opt/dtk-25.04.2/.hyhal"))
    env["DTKROOT"] = str(dtk_root)
    env["ROCM_PATH"] = str(dtk_root)
    env["HIP_PATH"] = str(dtk_root / "hip")
    env["HYHAL_PATH"] = str(hyhal_path)
    env["AMDGPU_TARGETS"] = env.get("AMDGPU_TARGETS", "gfx906;gfx926;gfx928;gfx936")
    env["PATH"] = ":".join(
        str(path)
        for path in [
            dtk_root / "bin",
            dtk_root / "llvm" / "bin",
            dtk_root / "hip" / "bin",
            dtk_root / "hip" / "bin" / "hipify",
            hyhal_path / "bin",
            dtk_root / "opencl" / "bin",
        ]
    ) + ":" + env.get("PATH", "")
    env["LD_LIBRARY_PATH"] = ":".join(
        str(path)
        for path in [
            dtk_root / "dcc" / "gcvm" / "lib",
            dtk_root / "hip" / "lib",
            dtk_root / "llvm" / "lib",
            dtk_root / "lib",
            dtk_root / "lib64",
            hyhal_path / "lib",
            hyhal_path / "lib64",
            dtk_root / "opencl" / "lib",
        ]
    ) + ":" + env.get("LD_LIBRARY_PATH", "")
    return env


def _ptr(tensor: torch.Tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(tensor.data_ptr())


def _check(name: str, ref: torch.Tensor, got: torch.Tensor, *, atol: float) -> dict[str, object]:
    ref_cpu = ref.detach().cpu().float()
    got_cpu = got.detach().cpu().float()
    diff = (ref_cpu - got_cpu).abs()
    passed = torch.allclose(ref_cpu, got_cpu, atol=atol, rtol=0.0)
    return {
        "name": name,
        "passed": bool(passed),
        "max_diff": float(diff.max().item()) if diff.numel() else 0.0,
        "mean_diff": float(diff.mean().item()) if diff.numel() else 0.0,
    }


def _ref_round(src: torch.Tensor, inv_scale: float) -> torch.Tensor:
    scaled = src.detach().cpu().float() * inv_scale
    return torch.where(scaled >= 0.0, torch.floor(scaled + 0.5), torch.ceil(scaled - 0.5))


def _load_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(GENERATED / "triton_compress.so"), mode=ctypes.RTLD_GLOBAL)
    vp = ctypes.c_void_p
    i32 = ctypes.c_int
    f32 = ctypes.c_float
    lib.triton_compress_uint8_sign.argtypes = [vp, i32, i32, i32, vp, i32, vp]
    lib.triton_compress_uint8_sign.restype = None
    for fn in [
        "triton_compress_bounds_check_int8",
        "triton_compress_bounds_check_uint8",
        "triton_compress_bounds_check_int16",
        "triton_compress_bounds_check_uint16",
        "triton_compress_no_bounds_check_int8",
        "triton_compress_no_bounds_check_uint8",
        "triton_compress_no_bounds_check_int16",
        "triton_compress_no_bounds_check_uint16",
    ]:
        getattr(lib, fn).argtypes = [vp, i32, i32, i32, vp, i32, f32, vp]
        getattr(lib, fn).restype = None
    for fn in [
        "triton_uncompress_int8",
        "triton_uncompress_uint8",
        "triton_uncompress_int16",
        "triton_uncompress_uint16",
    ]:
        getattr(lib, fn).argtypes = [vp, i32, i32, i32, vp, i32, f32, vp]
        getattr(lib, fn).restype = None
    return lib


def _run_direct_hygon_cases() -> dict[str, object]:
    if not torch.cuda.is_available():
        return {"status": "skipped", "passed": 0, "failed": 1, "cases": [], "reason": "Hygon DTK torch.cuda device not available"}

    lib = _load_lib()
    results: list[dict[str, object]] = []

    for rows, cols, src_stride, dest_stride, seed in ((8, 16, 20, 20, 1), (5, 10, 13, 12, 2), (17, 33, 40, 36, 3)):
        torch.manual_seed(seed)
        src_store = torch.empty(rows * src_stride, dtype=torch.float32, device="cuda")
        src = torch.as_strided(src_store, (rows, cols), (src_stride, 1))
        src.copy_(torch.randn(rows, cols, dtype=torch.float32, device="cuda"))
        dest_store = torch.zeros(rows * dest_stride, dtype=torch.uint8, device="cuda")
        dest = torch.as_strided(dest_store, (rows, cols), (dest_stride, 1))
        lib.triton_compress_uint8_sign(_ptr(src), rows, cols, src_stride, _ptr(dest), dest_stride, None)
        torch.cuda.synchronize()
        ref = (src.detach().cpu() > 0.0).to(torch.uint8)
        results.append(_check(f"compress_uint8_sign_r{rows}_c{cols}", ref, dest, atol=0.0))

    type_cases = (
        ("int8", torch.int8, -128, 127, 1.0),
        ("uint8", torch.uint8, 0, 255, 64.0),
        ("int16", torch.int16, -32768, 32767, 1.0),
        ("uint16", torch.int16, 0, 65535, 256.0),
    )

    for dtype_name, dtype, min_v, max_v, scale in type_cases:
        inv_scale = 1.0 / scale
        fn = getattr(lib, f"triton_compress_bounds_check_{dtype_name}")
        for rows, cols, src_stride, dest_stride, seed in ((8, 16, 19, 19, 10), (7, 13, 17, 17, 11), (21, 35, 39, 39, 12)):
            torch.manual_seed(seed)
            src_store = torch.empty(rows * src_stride, dtype=torch.float32, device="cuda")
            src = torch.as_strided(src_store, (rows, cols), (src_stride, 1))
            src.copy_(torch.randn(rows, cols, dtype=torch.float32, device="cuda") * scale * 1.5)
            dest_store = torch.zeros(rows * dest_stride, dtype=dtype, device="cuda")
            dest = torch.as_strided(dest_store, (rows, cols), (dest_stride, 1))
            fn(_ptr(src), rows, cols, src_stride, _ptr(dest), dest_stride, inv_scale, None)
            torch.cuda.synchronize()
            ref = torch.clamp(_ref_round(src, inv_scale), min_v, max_v)
            if dtype_name == "uint16":
                ref = torch.where(ref > 32767, ref - 65536, ref)
            results.append(_check(f"compress_bounds_{dtype_name}_r{rows}_c{cols}", ref, dest, atol=ATOL))

    for dtype_name, dtype, min_v, max_v, scale in type_cases:
        inv_scale = 1.0 / scale
        fn = getattr(lib, f"triton_compress_no_bounds_check_{dtype_name}")
        for rows, cols, src_stride, dest_stride, seed in ((8, 16, 19, 19, 20), (7, 13, 17, 17, 21), (21, 35, 39, 39, 22)):
            torch.manual_seed(seed)
            if min_v < 0:
                src_cpu = (torch.rand(rows, cols) * (max_v - min_v) + min_v) * 0.8
            else:
                high = min(max_v, 32767) if dtype_name == "uint16" else max_v
                src_cpu = torch.rand(rows, cols) * high * 0.8
            src_store = torch.empty(rows * src_stride, dtype=torch.float32, device="cuda")
            src = torch.as_strided(src_store, (rows, cols), (src_stride, 1))
            src.copy_((src_cpu * scale).to("cuda"))
            dest_store = torch.zeros(rows * dest_stride, dtype=dtype, device="cuda")
            dest = torch.as_strided(dest_store, (rows, cols), (dest_stride, 1))
            fn(_ptr(src), rows, cols, src_stride, _ptr(dest), dest_stride, inv_scale, None)
            torch.cuda.synchronize()
            ref = _ref_round(src, inv_scale)
            if dtype_name == "uint16":
                ref = torch.where(ref > 32767, ref - 65536, ref)
            results.append(_check(f"compress_no_bounds_{dtype_name}_r{rows}_c{cols}", ref, dest, atol=ATOL))

    for dtype_name, dtype, min_v, max_v, scale in type_cases:
        fn = getattr(lib, f"triton_uncompress_{dtype_name}")
        high = min(max_v + 1, 32767)
        low = max(min_v, -32768)
        for rows, cols, src_stride, dest_stride, seed in ((8, 16, 19, 19, 30), (7, 13, 17, 17, 31), (21, 35, 39, 39, 32)):
            torch.manual_seed(seed)
            src_cpu = torch.randint(low, high, (rows, cols), dtype=torch.int16)
            src_store = torch.empty(rows * src_stride, dtype=dtype, device="cuda")
            src = torch.as_strided(src_store, (rows, cols), (src_stride, 1))
            src.copy_(src_cpu.to(dtype=dtype, device="cuda"))
            dest_store = torch.zeros(rows * dest_stride, dtype=torch.float32, device="cuda")
            dest = torch.as_strided(dest_store, (rows, cols), (dest_stride, 1))
            fn(_ptr(dest), rows, cols, dest_stride, _ptr(src), src_stride, scale, None)
            torch.cuda.synchronize()
            ref = src.detach().cpu().float() * scale
            if dtype_name == "uint16":
                src_i16 = src.detach().cpu().short().float()
                ref = torch.where(src_i16 < 0, src_i16 + 65536.0, src_i16) * scale
            results.append(_check(f"uncompress_{dtype_name}_r{rows}_c{cols}", ref, dest, atol=ATOL_F))

    failed = [item for item in results if not item["passed"]]
    return {
        "status": "passed" if not failed else "failed",
        "passed": len(results) - len(failed),
        "failed": len(failed),
        "cases": results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--python-executable", type=Path, default=DEFAULT_PYTHON)
    parser.add_argument("--force-rebuild", action="store_true")
    args = parser.parse_args(argv)

    command = [
        str(args.python_executable),
        str(TRITON_ROOT / "tests" / "kernel-test" / "run-kernel-test.py"),
        "--platform",
        "hygon",
        "--manifest",
        str(TRITON_ROOT / "tests" / "kernel-test" / "kernel-test-case" / "kernel-test.yaml"),
        "--module",
        "compress",
        "--out-dir",
        str(args.out_dir),
        "--python-executable",
        str(args.python_executable),
    ]
    if args.force_rebuild:
        command.append("--force-rebuild")

    completed = subprocess.run(command, cwd=REPO_ROOT, env=_env(), text=True, capture_output=True, check=False)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "stdout.log").write_text(completed.stdout, encoding="utf-8")
    (args.out_dir / "stderr.log").write_text(completed.stderr, encoding="utf-8")
    print(completed.stdout, end="")
    print(completed.stderr, end="", file=sys.stderr)

    direct_summary = _run_direct_hygon_cases() if completed.returncode == 0 else {
        "status": "skipped",
        "passed": 0,
        "failed": 1,
        "cases": [],
        "reason": "kernel-test failed",
    }
    (args.out_dir / "direct-hygon-summary.json").write_text(
        json.dumps(direct_summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    summary_path = args.out_dir / "kernel-summary.json"
    if not summary_path.exists():
        matches = sorted(args.out_dir.rglob("kernel-summary.json"))
        if matches:
            summary_path = matches[-1]

    status = "failed"
    passed = 0
    failed = 1
    reason = f"kernel-test exited {completed.returncode}"
    if completed.returncode == 0 and summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        run = summary.get("run", {})
        totals = run.get("totals", {})
        status = run.get("overall_status", "unknown")
        passed = int(totals.get("passed_count", 0) or totals.get("case_passed", 0) or (1 if status == "passed" else 0))
        failed = int(totals.get("failed_count", 0) or totals.get("case_failed", 0) or 0)
        reason = "kernel-test summary available"
    if status in {"passed", "passed_with_known_failures"} and direct_summary["status"] != "passed":
        status = "failed"
        reason = "direct Hygon compress cases failed"
        failed += int(direct_summary.get("failed", 1))

    result = {
        "schema_version": "1.0",
        "platform": "hygon",
        "module": "compress",
        "status": status,
        "reason": reason,
        "returncode": completed.returncode,
        "passed": passed,
        "failed": failed,
        "summary": str(summary_path) if summary_path.exists() else "",
        "direct_hygon_summary": str(args.out_dir / "direct-hygon-summary.json"),
        "direct_hygon": direct_summary,
        "command": " ".join(command),
        "stdout": str(args.out_dir / "stdout.log"),
        "stderr": str(args.out_dir / "stderr.log"),
    }
    (args.out_dir / "dispatch-module-summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return 0 if completed.returncode == 0 and status in {"passed", "passed_with_known_failures"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
