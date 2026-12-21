#!/usr/bin/env python3
"""MTT dispatch-test module for cudamatrix/compress."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import sys
from pathlib import Path

import torch
import torch_musa  # noqa: F401


REPO_ROOT = Path(__file__).resolve().parents[7]
TRITON_ROOT = REPO_ROOT / "src" / "triton"
KERNEL_TEST_SCRIPT = TRITON_ROOT / "tests" / "kernel-test" / "run-kernel-test.py"
KERNEL_TEST_MANIFEST = TRITON_ROOT / "tests" / "kernel-test" / "kernel-test-case" / "kernel-test.yaml"
DEFAULT_PYTHON = Path(sys.executable)
SO_PATH = TRITON_ROOT / "generated" / "cudamatrix" / "triton_compress.so"

DTYPE_INT8 = 0
DTYPE_UINT8 = 1
DTYPE_INT16 = 2
DTYPE_UINT16 = 3

TYPE_CASES = (
    ("int8", DTYPE_INT8, torch.int8, -128, 127, 1.0),
    ("uint8", DTYPE_UINT8, torch.uint8, 0, 255, 64.0),
    ("int16", DTYPE_INT16, torch.int16, -32768, 32767, 1.0),
    ("uint16", DTYPE_UINT16, torch.int16, 0, 65535, 256.0),
)


def _env() -> dict[str, str]:
    env = os.environ.copy()
    musa_home = env.get("MUSA_HOME", "")
    env["MUSA_HOME"] = musa_home
    env["MUSA_PATH"] = musa_home
    env["MUSA_LIBDEVICE_PATH"] = f"{musa_home}/mtgpu/bitcode/libdevice.31.bc"
    env["PYTHONNOUSERSITE"] = "1"
    ld_parts = [
        "/opt/musa-sdk/MCCL_2.1.6/mccl/lib",
        "/opt/musa-sdk/muDNN_3.1.6/mudnn/lib",
        "/opt/mkl/lib",
        "/opt/kaldi-envs/envs-test/lib",
        "/opt/kaldi-envs/envs-test/lib/python3.10/site-packages/triton/_C",
        "/opt/kaldi-envs/triton-musa-s5000/lib/python3.10/site-packages/triton/_C",
        f"{musa_home}/lib",
        "/opt/musa-sdk/driver_lib",
    ]
    env["LD_LIBRARY_PATH"] = ":".join(ld_parts) + ":" + env.get("LD_LIBRARY_PATH", "")
    env["PATH"] = f"{musa_home}/bin:" + env.get("PATH", "")
    env["PYTHONPATH"] = str(TRITON_ROOT) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env


def _ptr(tensor: torch.Tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(tensor.data_ptr())


def _make_float_matrix(rows: int, cols: int, stride: int, *, scale: float = 1.0, seed: int = 0) -> torch.Tensor:
    if stride < cols:
        raise ValueError(f"stride ({stride}) must be >= cols ({cols})")
    torch.manual_seed(seed)
    storage = torch.empty(rows * stride, dtype=torch.float32, device="musa")
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
    view.copy_(torch.randn(rows, cols, dtype=torch.float32, device="musa") * scale)
    return view


def _make_zero_float_matrix(rows: int, cols: int, stride: int) -> torch.Tensor:
    storage = torch.zeros(rows * stride, dtype=torch.float32, device="musa")
    return torch.as_strided(storage, (rows, cols), (stride, 1))


def _make_int_matrix(rows: int, cols: int, stride: int, dtype: torch.dtype) -> torch.Tensor:
    if stride < cols:
        raise ValueError(f"stride ({stride}) must be >= cols ({cols})")
    storage = torch.zeros(rows * stride, dtype=dtype, device="musa")
    return torch.as_strided(storage, (rows, cols), (stride, 1))


def _make_safe_compress_src(
    rows: int,
    cols: int,
    stride: int,
    *,
    dtype_code: int,
    inv_scale: float,
    seed: int,
) -> torch.Tensor:
    if dtype_code == DTYPE_INT8:
        low, high = -120, 120
    elif dtype_code == DTYPE_UINT8:
        low, high = 0, 250
    elif dtype_code == DTYPE_INT16:
        low, high = -32000, 32000
    else:
        low, high = 0, 30000
    torch.manual_seed(seed)
    quantized = torch.randint(low, high + 1, (rows, cols), dtype=torch.int32).float()
    src_cpu = quantized / inv_scale
    storage = torch.empty(rows * stride, dtype=torch.float32, device="musa")
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
    view.copy_(src_cpu.to("musa"))
    return view


def _make_int_source(
    rows: int,
    cols: int,
    stride: int,
    *,
    dtype_code: int,
    dtype: torch.dtype,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(seed)
    if dtype_code == DTYPE_INT8:
        values = torch.randint(-128, 128, (rows, cols), dtype=torch.int16)
        encoded = values.to(torch.int8)
        ref_values = values.float()
    elif dtype_code == DTYPE_UINT8:
        values = torch.randint(0, 256, (rows, cols), dtype=torch.int16)
        encoded = values.to(torch.uint8)
        ref_values = values.float()
    elif dtype_code == DTYPE_INT16:
        values = torch.randint(-32768, 32768, (rows, cols), dtype=torch.int32)
        encoded = values.to(torch.int16)
        ref_values = values.float()
    else:
        values = torch.randint(0, 60000, (rows, cols), dtype=torch.int32)
        encoded = torch.where(values > 32767, values - 65536, values).to(torch.int16)
        ref_values = values.float()

    storage = torch.empty(rows * stride, dtype=dtype, device="musa")
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
    view.copy_(encoded.to(dtype=dtype, device="musa"))
    return view, ref_values


def _round_away_from_half(src: torch.Tensor, scale: float) -> torch.Tensor:
    scaled = src.detach().cpu().float() * scale
    return torch.where(scaled >= 0.0, torch.floor(scaled + 0.5), torch.ceil(scaled - 0.5))


def _encode_uint16(values: torch.Tensor) -> torch.Tensor:
    return torch.where(values > 32767, values - 65536, values)


def _check(name: str, ref: torch.Tensor, got: torch.Tensor, *, atol: float = 0.0, rtol: float = 0.0) -> dict[str, object]:
    ref_cpu = ref.detach().cpu().float()
    got_cpu = got.detach().cpu().float()
    diff = (ref_cpu - got_cpu).abs()
    passed = torch.allclose(ref_cpu, got_cpu, atol=atol, rtol=rtol)
    return {
        "name": name,
        "passed": bool(passed),
        "max_diff": float(diff.max().item()) if diff.numel() else 0.0,
        "mean_diff": float(diff.mean().item()) if diff.numel() else 0.0,
        "atol": atol,
        "rtol": rtol,
    }


def _bind(lib: ctypes.CDLL) -> ctypes.CDLL:
    vp = ctypes.c_void_p
    i = ctypes.c_int
    f = ctypes.c_float
    lib.triton_compress_uint8_sign.argtypes = [vp, i, i, i, vp, i, vp]
    lib.triton_compress_uint8_sign.restype = None
    for prefix in ("triton_compress_bounds_check", "triton_compress_no_bounds_check"):
        for suffix in ("int8", "uint8", "int16", "uint16"):
            fn = getattr(lib, f"{prefix}_{suffix}")
            fn.argtypes = [vp, i, i, i, vp, i, f, vp]
            fn.restype = None
    for suffix in ("int8", "uint8", "int16", "uint16"):
        fn = getattr(lib, f"triton_uncompress_{suffix}")
        fn.argtypes = [vp, i, i, i, vp, i, f, vp]
        fn.restype = None
    return lib


def _load_lib() -> ctypes.CDLL:
    if not SO_PATH.exists():
        raise FileNotFoundError(f"{SO_PATH} does not exist; kernel-test build did not produce the AOT shared library")
    return _bind(ctypes.CDLL(str(SO_PATH)))


def _run_direct_musa_cases() -> dict[str, object]:
    if not SO_PATH.exists():
        return {
            "status": "failed",
            "passed": 0,
            "failed": 1,
            "reason": "AOT shared library not present after kernel-test build",
            "shared_library": str(SO_PATH),
        }
    lib = _load_lib()
    results: list[dict[str, object]] = []

    for rows, cols, stride, seed in ((8, 16, 20, 1), (17, 31, 36, 2)):
        src = _make_float_matrix(rows, cols, stride, seed=seed)
        got = _make_int_matrix(rows, cols, cols + 5, torch.uint8)
        lib.triton_compress_uint8_sign(
            _ptr(src),
            rows,
            cols,
            src.stride(0),
            _ptr(got),
            got.stride(0),
            None,
        )
        torch.musa.synchronize()
        ref = (src.detach().cpu() > 0.0).to(torch.uint8)
        results.append(_check(f"compress_uint8_sign_r{rows}_c{cols}", ref, got, atol=0.0))

    for dtype_name, dtype_code, dtype, min_v, max_v, scale in TYPE_CASES:
        rows, cols, src_stride, dest_stride = 9, 17, 23, 21
        inv_scale = 1.0 / scale
        src = _make_float_matrix(rows, cols, src_stride, scale=scale * 1.5, seed=10 + dtype_code)
        got = _make_int_matrix(rows, cols, dest_stride, dtype)
        getattr(lib, f"triton_compress_bounds_check_{dtype_name}")(
            _ptr(src),
            rows,
            cols,
            src.stride(0),
            _ptr(got),
            got.stride(0),
            ctypes.c_float(inv_scale),
            None,
        )
        torch.musa.synchronize()
        ref = torch.clamp(_round_away_from_half(src, inv_scale), min_v, max_v)
        if dtype_code == DTYPE_UINT16:
            ref = _encode_uint16(ref)
        results.append(_check(f"compress_bounds_check_{dtype_name}", ref, got))

    for dtype_name, dtype_code, dtype, _min_v, _max_v, scale in TYPE_CASES:
        rows, cols, src_stride, dest_stride = 11, 19, 24, 22
        inv_scale = 1.0 / scale
        src = _make_safe_compress_src(rows, cols, src_stride, dtype_code=dtype_code, inv_scale=inv_scale, seed=30 + dtype_code)
        got = _make_int_matrix(rows, cols, dest_stride, dtype)
        getattr(lib, f"triton_compress_no_bounds_check_{dtype_name}")(
            _ptr(src),
            rows,
            cols,
            src.stride(0),
            _ptr(got),
            got.stride(0),
            ctypes.c_float(inv_scale),
            None,
        )
        torch.musa.synchronize()
        ref = _round_away_from_half(src, inv_scale)
        if dtype_code == DTYPE_UINT16:
            ref = _encode_uint16(ref)
        results.append(_check(f"compress_no_bounds_check_{dtype_name}", ref, got))

    for dtype_name, dtype_code, dtype, _min_v, _max_v, scale in TYPE_CASES:
        rows, cols, src_stride, dest_stride = 13, 15, 19, 18
        src, ref_values = _make_int_source(rows, cols, src_stride, dtype_code=dtype_code, dtype=dtype, seed=50 + dtype_code)
        got = _make_zero_float_matrix(rows, cols, dest_stride)
        getattr(lib, f"triton_uncompress_{dtype_name}")(
            _ptr(got),
            rows,
            cols,
            got.stride(0),
            _ptr(src),
            src.stride(0),
            ctypes.c_float(scale),
            None,
        )
        torch.musa.synchronize()
        ref = ref_values * scale
        results.append(_check(f"uncompress_{dtype_name}", ref, got, atol=1e-4, rtol=1e-6))

    failed = [item for item in results if not item["passed"]]
    return {
        "status": "passed" if not failed else "failed",
        "passed": len(results) - len(failed),
        "failed": len(failed),
        "cases": results,
        "shared_library": str(SO_PATH),
        "note": "Direct MUSA validation loads the generated AOT shared library and calls all 13 compress C ABI entry points via ctypes.",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--python-executable", type=Path, default=DEFAULT_PYTHON)
    parser.add_argument("--force-rebuild", action="store_true")
    args = parser.parse_args(argv)

    command = [
        str(args.python_executable),
        str(KERNEL_TEST_SCRIPT),
        "--platform",
        "mtt",
        "--manifest",
        str(KERNEL_TEST_MANIFEST),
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

    if completed.returncode == 0:
        direct_summary = _run_direct_musa_cases()
    else:
        direct_summary = {
            "status": "skipped",
            "passed": 0,
            "failed": 1,
            "cases": [],
            "reason": "kernel-test failed",
            "shared_library": str(SO_PATH),
        }
    (args.out_dir / "direct-musa-summary.json").write_text(
        json.dumps(direct_summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    kernel_summaries = sorted(args.out_dir.rglob("kernel-summary.json"))
    summary_path = kernel_summaries[-1] if kernel_summaries else args.out_dir / "kernel-summary.json"
    status = "failed"
    passed = 0
    failed = 1
    reason = f"kernel-test exited {completed.returncode}"
    if completed.returncode == 0 and kernel_summaries:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        run = summary.get("run", {})
        totals = run.get("totals", {})
        status = run.get("overall_status", "unknown")
        passed = int(totals.get("passed", 0) or totals.get("passed_count", 0) or 0)
        failed = int(totals.get("failed", 0) or totals.get("failed_count", 0) or 0)
        reason = "kernel-test summary available"
    if status in {"passed", "passed_with_known_failures"} and direct_summary.get("status") != "passed":
        status = "failed"
        failed += int(direct_summary.get("failed", 1) or 1)
        reason = "direct MUSA compress replay failed"

    result = {
        "schema_version": "1.0",
        "platform": "mtt",
        "module": "compress",
        "status": status,
        "reason": reason,
        "returncode": completed.returncode,
        "passed": passed,
        "failed": failed,
        "summary": str(summary_path) if summary_path.exists() else "",
        "direct_musa_summary": str(args.out_dir / "direct-musa-summary.json"),
        "direct_musa": direct_summary,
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
