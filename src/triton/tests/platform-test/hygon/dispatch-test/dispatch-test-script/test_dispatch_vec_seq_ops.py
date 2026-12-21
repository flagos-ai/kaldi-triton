#!/usr/bin/env python3
"""Hygon dispatch-test module for cudamatrix/vec_seq_ops."""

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


def _make(rows: int, cols: int) -> torch.Tensor:
    return torch.randn(rows, cols, device="cuda", dtype=torch.float32)


def _check(name: str, ref: torch.Tensor, got: torch.Tensor, *, atol: float = 1e-4, rtol: float = 1e-4) -> dict[str, object]:
    ref_cpu = ref.detach().cpu().float()
    got_cpu = got.detach().cpu().float()
    diff = (ref_cpu - got_cpu).abs()
    return {
        "name": name,
        "passed": bool(torch.allclose(ref_cpu, got_cpu, atol=atol, rtol=rtol)),
        "max_diff": float(diff.max().item()) if diff.numel() else 0.0,
        "mean_diff": float(diff.mean().item()) if diff.numel() else 0.0,
        "atol": atol,
        "rtol": rtol,
    }


def _load_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(GENERATED / "triton_vec_seq_ops.so"), mode=ctypes.RTLD_GLOBAL)
    vp = ctypes.c_void_p
    i32 = ctypes.c_int
    f32 = ctypes.c_float

    lib.triton_vec_set_one_f32.argtypes = [vp, i32, vp]
    lib.triton_sequence_f32.argtypes = [vp, i32, f32, vp]
    lib.triton_splice_f32.argtypes = [vp, vp, vp, i32, i32, i32, i32, i32, i32, vp]
    lib.triton_randomize_f32.argtypes = [vp, vp, vp, i32, i32, i32, i32, i32, i32, vp]
    lib.triton_vec_apply_ceiling_f32.argtypes = [vp, f32, vp, i32, vp]
    lib.triton_vec_apply_floor_f32.argtypes = [vp, f32, vp, i32, vp]
    lib.triton_add_row_ranges_f32.argtypes = [vp, i32, i32, i32, vp, i32, i32, i32, vp, vp]
    lib.triton_add_to_rows_f32.argtypes = [f32, vp, vp, vp, i32, i32, i32, i32, vp]
    lib.triton_copy_to_rows_f32.argtypes = [vp, vp, i32, i32, i32, i32, vp]
    lib.triton_sum_column_ranges_f32.argtypes = [vp, i32, i32, i32, vp, i32, i32, i32, vp, vp]
    lib.triton_apply_mask_f32.argtypes = [vp, vp, i32, i32, i32, i32, vp]
    lib.triton_equal_element_mask_f32.argtypes = [vp, vp, vp, i32, i32, i32, i32, i32, vp]
    lib.triton_mul_rows_f32.argtypes = [vp, vp, vp, i32, i32, i32, i32, vp]
    lib.triton_set_mat_mat_div_mat_f32.argtypes = [vp, vp, vp, vp, i32, i32, i32, i32, i32, i32, vp]

    for name in [
        "triton_vec_set_one_f32",
        "triton_sequence_f32",
        "triton_splice_f32",
        "triton_randomize_f32",
        "triton_vec_apply_ceiling_f32",
        "triton_vec_apply_floor_f32",
        "triton_add_row_ranges_f32",
        "triton_add_to_rows_f32",
        "triton_copy_to_rows_f32",
        "triton_sum_column_ranges_f32",
        "triton_apply_mask_f32",
        "triton_equal_element_mask_f32",
        "triton_mul_rows_f32",
        "triton_set_mat_mat_div_mat_f32",
    ]:
        getattr(lib, name).restype = None
    return lib


def _run_direct_hygon_cases() -> dict[str, object]:
    if not torch.cuda.is_available():
        return {"status": "skipped", "passed": 0, "failed": 1, "cases": [], "reason": "Hygon DTK torch.cuda device not available"}

    lib = _load_lib()
    cases: list[dict[str, object]] = []

    for i, n in enumerate([16, 255, 1024]):
        data = torch.randn(n, device="cuda", dtype=torch.float32)
        ref = torch.ones(n, device="cuda", dtype=torch.float32)
        out = data.clone()
        lib.triton_vec_set_one_f32(_ptr(out), n, None)
        torch.cuda.synchronize()
        cases.append(_check(f"vec_set_one_{i+1}(n={n})", ref, out))

    for i, (n, base) in enumerate([(64, 0.0), (256, 5.0), (1024, -1.0)]):
        data = torch.zeros(n, device="cuda", dtype=torch.float32)
        ref = torch.arange(n, device="cuda", dtype=torch.float32) + base
        lib.triton_sequence_f32(_ptr(data), n, ctypes.c_float(base), None)
        torch.cuda.synchronize()
        cases.append(_check(f"sequence_{i+1}(n={n},base={base})", ref, data))

    for i, (out_rows, out_cols, in_rows, in_cols, n_off) in enumerate([(8, 6, 8, 3, 2), (16, 9, 16, 3, 3)]):
        x = _make(in_rows, in_cols)
        off = torch.randint(-1, 2, (n_off,), device="cuda", dtype=torch.int32)
        y = torch.zeros(out_rows, out_cols, device="cuda", dtype=torch.float32)
        ref = torch.zeros_like(y)
        for jj in range(out_rows):
            for ii in range(out_cols):
                sc = ii % in_cols
                sr = jj + off[ii // in_cols].item()
                sr = max(0, min(sr, in_rows - 1))
                ref[jj, ii] = x[sr, sc]
        lib.triton_splice_f32(_ptr(y), _ptr(x), _ptr(off), out_rows, out_cols, out_cols, in_rows, in_cols, in_cols, None)
        torch.cuda.synchronize()
        cases.append(_check(f"splice_{i+1}({out_rows}x{out_cols})", ref, y))

    for i, (rows, cols) in enumerate([(8, 8), (32, 16)]):
        x = _make(rows, cols)
        copy_from = torch.randperm(rows, device="cuda", dtype=torch.int32)
        ref = x[copy_from.long()]
        y = torch.zeros(rows, cols, device="cuda", dtype=torch.float32)
        lib.triton_randomize_f32(_ptr(y), _ptr(x), _ptr(copy_from), rows, cols, cols, rows, cols, cols, None)
        torch.cuda.synchronize()
        cases.append(_check(f"randomize_{i+1}({rows}x{cols})", ref, y))

    for i, (n, ceiling_val) in enumerate([(64, 0.5), (256, -0.5), (1024, 0.0)]):
        v = torch.randn(n, device="cuda", dtype=torch.float32)
        ref_v = torch.clamp(v, max=ceiling_val)
        ref_cnt = (v > ceiling_val).float()
        v_out = v.clone()
        cnt_out = torch.zeros(n, device="cuda", dtype=torch.float32)
        lib.triton_vec_apply_ceiling_f32(_ptr(v_out), ctypes.c_float(ceiling_val), _ptr(cnt_out), n, None)
        torch.cuda.synchronize()
        cases.append(_check(f"vec_apply_ceiling_v_{i+1}(n={n})", ref_v, v_out))
        cases.append(_check(f"vec_apply_ceiling_cnt_{i+1}(n={n})", ref_cnt, cnt_out))

    for i, (n, floor_val) in enumerate([(64, -0.5), (256, 0.5), (1024, 0.0)]):
        v = torch.randn(n, device="cuda", dtype=torch.float32)
        ref_v = torch.clamp(v, min=floor_val)
        ref_cnt = (v < floor_val).float()
        v_out = v.clone()
        cnt_out = torch.zeros(n, device="cuda", dtype=torch.float32)
        lib.triton_vec_apply_floor_f32(_ptr(v_out), ctypes.c_float(floor_val), _ptr(cnt_out), n, None)
        torch.cuda.synchronize()
        cases.append(_check(f"vec_apply_floor_v_{i+1}(n={n})", ref_v, v_out))
        cases.append(_check(f"vec_apply_floor_cnt_{i+1}(n={n})", ref_cnt, cnt_out))

    for i, (rows, cols, src_rows) in enumerate([(4, 4, 8), (8, 8, 16)]):
        data = _make(rows, cols)
        src = _make(src_rows, cols)
        firsts = torch.zeros(rows, dtype=torch.int32)
        seconds = torch.full((rows,), src_rows // 2, dtype=torch.int32)
        indices = torch.stack([firsts, seconds], dim=1).reshape(-1).cuda()
        ref = data.clone()
        for row in range(rows):
            ref[row] += src[firsts[row].item() : seconds[row].item()].sum(dim=0)
        out = data.clone()
        lib.triton_add_row_ranges_f32(_ptr(out), rows, cols, cols, _ptr(src), src_rows, cols, cols, _ptr(indices), None)
        torch.cuda.synchronize()
        cases.append(_check(f"add_row_ranges_{i+1}({rows}x{cols})", ref, out))

    for i, (src_rows, cols, dst_rows, alpha) in enumerate([(4, 4, 4, 1.0), (8, 8, 8, 2.0)]):
        src = _make(src_rows, cols)
        dst = _make(dst_rows, cols)
        reorder = torch.arange(src_rows, dtype=torch.int32, device="cuda") % dst_rows
        ref = dst.clone()
        for row in range(src_rows):
            dr = reorder[row].item()
            if dr >= 0:
                ref[dr] += alpha * src[row]
        out = dst.clone()
        lib.triton_add_to_rows_f32(ctypes.c_float(alpha), _ptr(out), _ptr(src), _ptr(reorder), src_rows, cols, cols, cols, None)
        torch.cuda.synchronize()
        cases.append(_check(f"add_to_rows_{i+1}(src={src_rows}x{cols})", ref, out))

    for i, (rows, cols) in enumerate([(4, 8), (8, 16), (16, 32)]):
        src = torch.randn(rows, cols, device="cuda", dtype=torch.float32)
        ref = src.clone()
        dev_dst = torch.zeros(rows, cols, device="cuda", dtype=torch.float32)
        lib.triton_copy_to_rows_f32(_ptr(dev_dst), _ptr(src), rows, cols, cols, cols, None)
        torch.cuda.synchronize()
        cases.append(_check(f"copy_to_rows_{i+1}({rows}x{cols})", ref, dev_dst))

    for i, (rows, cols, src_cols) in enumerate([(4, 4, 8), (8, 8, 16)]):
        src = _make(rows, src_cols)
        firsts = torch.zeros(cols, dtype=torch.int32)
        seconds = torch.full((cols,), src_cols // 2, dtype=torch.int32)
        indices = torch.stack([firsts, seconds], dim=1).reshape(-1).cuda()
        ref = torch.zeros(rows, cols, device="cuda", dtype=torch.float32)
        for col in range(cols):
            ref[:, col] = src[:, 0 : src_cols // 2].sum(dim=1)
        data = torch.zeros(rows, cols, device="cuda", dtype=torch.float32)
        lib.triton_sum_column_ranges_f32(_ptr(data), rows, cols, cols, _ptr(src), rows, src_cols, src_cols, _ptr(indices), None)
        torch.cuda.synchronize()
        cases.append(_check(f"sum_column_ranges_{i+1}({rows}x{cols})", ref, data))

    for i, (rows, cols) in enumerate([(8, 8), (16, 16), (32, 32)]):
        mat = _make(rows, cols)
        mask = torch.randint(0, 2, (rows, cols), device="cuda", dtype=torch.int8)
        ref = torch.where(mask == 0, torch.zeros_like(mat), mat)
        out = mat.clone()
        lib.triton_apply_mask_f32(_ptr(out), _ptr(mask), rows, cols, cols, cols, None)
        torch.cuda.synchronize()
        cases.append(_check(f"apply_mask_{i+1}({rows}x{cols})", ref, out))

    for i, (rows, cols) in enumerate([(8, 8), (16, 16), (32, 32)]):
        mat1 = _make(rows, cols)
        mat2 = mat1.clone()
        mat2.view(-1)[::3] += 1.0
        ref = (mat1 == mat2).float()
        mask_out = torch.zeros(rows, cols, device="cuda", dtype=torch.float32)
        lib.triton_equal_element_mask_f32(_ptr(mat1), _ptr(mat2), _ptr(mask_out), rows, cols, cols, cols, cols, None)
        torch.cuda.synchronize()
        cases.append(_check(f"equal_element_mask_{i+1}({rows}x{cols})", ref, mask_out))

    for i, (rows, cols) in enumerate([(8, 8), (16, 16), (32, 32)]):
        dst = _make(rows, cols)
        src = _make(rows, cols)
        reorder = torch.randperm(rows, dtype=torch.int32, device="cuda")
        ref = dst.clone()
        for row in range(rows):
            sr = reorder[row].item()
            if sr >= 0:
                ref[row] *= src[sr]
        out = dst.clone()
        lib.triton_mul_rows_f32(_ptr(out), _ptr(src), _ptr(reorder), rows, cols, cols, cols, None)
        torch.cuda.synchronize()
        cases.append(_check(f"mul_rows_{i+1}({rows}x{cols})", ref, out))

    for i, (rows, cols) in enumerate([(8, 8), (16, 16), (32, 32)]):
        a = _make(rows, cols)
        b = _make(rows, cols)
        c = _make(rows, cols)
        c.view(-1)[::5] = 0.0
        ref = torch.where(c == 0.0, a, a * b / c)
        dst = torch.zeros(rows, cols, device="cuda", dtype=torch.float32)
        lib.triton_set_mat_mat_div_mat_f32(_ptr(a), _ptr(b), _ptr(c), _ptr(dst), rows, cols, cols, cols, cols, cols, None)
        torch.cuda.synchronize()
        cases.append(_check(f"set_mat_mat_div_mat_{i+1}({rows}x{cols})", ref, dst))

    failed = [case for case in cases if not case["passed"]]
    return {
        "status": "passed" if not failed else "failed",
        "passed": len(cases) - len(failed),
        "failed": len(failed),
        "cases": cases,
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
        "vec_seq_ops",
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
        "reason": f"kernel-test exited {completed.returncode}",
    }
    direct_path = args.out_dir / "direct-hygon-summary.json"
    direct_path.write_text(json.dumps(direct_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    kernel_summaries = sorted(args.out_dir.rglob("kernel-summary.json"))
    summary_path = kernel_summaries[-1] if kernel_summaries else (args.out_dir / "kernel-summary.json")
    status = "failed"
    passed = 0
    failed = 1
    reason = f"kernel-test exited {completed.returncode}"
    if completed.returncode == 0 and kernel_summaries:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        run = summary.get("run", {})
        totals = run.get("totals", {})
        status = run.get("overall_status", "unknown")
        passed = int(totals.get("passed", 0) or totals.get("case_passed", 0) or (1 if status == "passed" else 0))
        failed = int(totals.get("failed", 0) or totals.get("case_failed", 0) or 0)
        reason = "kernel-test summary available"
    if status in {"passed", "passed_with_known_failures"} and direct_summary["status"] != "passed":
        status = "failed"
        reason = "direct Hygon vec_seq_ops cases failed"
        failed += int(direct_summary.get("failed", 1))

    result = {
        "schema_version": "1.0",
        "platform": "hygon",
        "module": "vec_seq_ops",
        "status": status,
        "reason": reason,
        "returncode": completed.returncode,
        "passed": passed,
        "failed": failed,
        "summary": str(summary_path) if summary_path.exists() else "",
        "direct_hygon_summary": str(direct_path),
        "direct_hygon": direct_summary,
        "command": " ".join(command),
        "stdout": str(args.out_dir / "stdout.log"),
        "stderr": str(args.out_dir / "stderr.log"),
    }
    (args.out_dir / "dispatch-module-summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0 if completed.returncode == 0 and status in {"passed", "passed_with_known_failures"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
