#!/usr/bin/env python3
"""MTT dispatch-test module for cudamatrix/vec_seq_ops."""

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
SO_PATH = TRITON_ROOT / "generated" / "cudamatrix" / "triton_vec_seq_ops.so"
ATOL = 1e-4
RTOL = 1e-4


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


def _make_matrix(rows: int, cols: int, stride: int | None = None, *, fill_zero: bool = False) -> torch.Tensor:
    stride = stride or cols
    if stride < cols:
        raise ValueError(f"stride ({stride}) must be >= cols ({cols})")
    storage = torch.zeros(rows * stride, dtype=torch.float32, device="musa")
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
    if not fill_zero:
        view.copy_(torch.randn(rows, cols, dtype=torch.float32, device="musa"))
    return view


def _clone_matrix(matrix: torch.Tensor) -> torch.Tensor:
    rows, cols = matrix.shape
    out = _make_matrix(rows, cols, int(matrix.stride(0)), fill_zero=True)
    out.copy_(matrix)
    return out


def _ptr(tensor: torch.Tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(tensor.data_ptr())


def _check(name: str, ref: torch.Tensor, got: torch.Tensor) -> dict[str, object]:
    ref_cpu = ref.detach().cpu().float()
    got_cpu = got.detach().cpu().float()
    diff = (ref_cpu - got_cpu).abs()
    passed = torch.allclose(ref_cpu, got_cpu, atol=ATOL, rtol=RTOL)
    return {
        "name": name,
        "passed": bool(passed),
        "max_diff": float(diff.max().item()) if diff.numel() else 0.0,
        "mean_diff": float(diff.mean().item()) if diff.numel() else 0.0,
    }


def _bind(lib: ctypes.CDLL) -> ctypes.CDLL:
    vp = ctypes.c_void_p
    i = ctypes.c_int
    f = ctypes.c_float
    lib.triton_vec_set_one_f32.argtypes = [vp, i, vp]
    lib.triton_sequence_f32.argtypes = [vp, i, f, vp]
    lib.triton_splice_f32.argtypes = [vp, vp, vp, i, i, i, i, i, i, vp]
    lib.triton_randomize_f32.argtypes = [vp, vp, vp, i, i, i, i, i, i, vp]
    lib.triton_vec_apply_ceiling_f32.argtypes = [vp, f, vp, i, vp]
    lib.triton_vec_apply_floor_f32.argtypes = [vp, f, vp, i, vp]
    lib.triton_add_row_ranges_f32.argtypes = [vp, i, i, i, vp, i, i, i, vp, vp]
    lib.triton_add_to_rows_f32.argtypes = [f, vp, vp, vp, i, i, i, i, vp]
    lib.triton_copy_to_rows_f32.argtypes = [vp, vp, i, i, i, i, vp]
    lib.triton_sum_column_ranges_f32.argtypes = [vp, i, i, i, vp, i, i, i, vp, vp]
    lib.triton_apply_mask_f32.argtypes = [vp, vp, i, i, i, i, vp]
    lib.triton_equal_element_mask_f32.argtypes = [vp, vp, vp, i, i, i, i, i, vp]
    lib.triton_mul_rows_f32.argtypes = [vp, vp, vp, i, i, i, i, vp]
    lib.triton_set_mat_mat_div_mat_f32.argtypes = [vp, vp, vp, vp, i, i, i, i, i, i, vp]
    for name in (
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
    ):
        getattr(lib, name).restype = None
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

    for n in (17, 257, 1024):
        data = torch.randn(n, dtype=torch.float32, device="musa")
        got = data.clone()
        lib.triton_vec_set_one_f32(_ptr(got), n, None)
        torch.musa.synchronize()
        results.append(_check(f"vec_set_one_n{n}", torch.ones_like(got), got))

    for n, base in ((23, -1.25), (256, 2.0), (513, 0.5)):
        got = torch.zeros(n, dtype=torch.float32, device="musa")
        lib.triton_sequence_f32(_ptr(got), n, ctypes.c_float(base), None)
        torch.musa.synchronize()
        results.append(_check(f"sequence_n{n}_base{base}", torch.arange(n, dtype=torch.float32, device="musa") + base, got))

    out_rows, in_rows, in_cols, size = 9, 7, 5, 3
    out_cols = in_cols * size
    x = _make_matrix(in_rows, in_cols, 8)
    y = _make_matrix(out_rows, out_cols, 16, fill_zero=True)
    off = torch.tensor([0, 1, -1], dtype=torch.int32, device="musa")
    got = _clone_matrix(y)
    lib.triton_splice_f32(_ptr(got), _ptr(x), _ptr(off), out_rows, out_cols, 16, in_rows, in_cols, 8, None)
    torch.musa.synchronize()
    ref = torch.zeros(out_rows, out_cols, dtype=torch.float32)
    x_cpu = x.detach().cpu()
    off_cpu = off.detach().cpu()
    for row in range(out_rows):
        for col in range(out_cols):
            src_col = col % in_cols
            src_row = max(0, min(row + int(off_cpu[col // in_cols].item()), in_rows - 1))
            ref[row, col] = x_cpu[src_row, src_col]
    results.append(_check("splice_basic", ref.to("musa"), got))

    rows, cols = 8, 11
    x = _make_matrix(rows, cols, 14)
    copy_from = torch.tensor(list(reversed(range(rows))), dtype=torch.int32, device="musa")
    got = _make_matrix(rows, cols, 16, fill_zero=True)
    lib.triton_randomize_f32(_ptr(got), _ptr(x), _ptr(copy_from), rows, cols, 16, rows, cols, 14, None)
    torch.musa.synchronize()
    results.append(_check("randomize_reverse", x.detach().cpu()[copy_from.detach().cpu().long()].to("musa"), got))

    for name, threshold in (("vec_apply_ceiling", 0.5), ("vec_apply_floor", -0.5)):
        dim = 257
        v = torch.randn(dim, dtype=torch.float32, device="musa")
        got_v = v.clone()
        count = torch.zeros(dim, dtype=torch.float32, device="musa")
        if name.endswith("ceiling"):
            lib.triton_vec_apply_ceiling_f32(_ptr(got_v), ctypes.c_float(threshold), _ptr(count), dim, None)
            ref_v = torch.clamp(v, max=threshold)
            ref_count = (v > threshold).float()
        else:
            lib.triton_vec_apply_floor_f32(_ptr(got_v), ctypes.c_float(threshold), _ptr(count), dim, None)
            ref_v = torch.clamp(v, min=threshold)
            ref_count = (v < threshold).float()
        torch.musa.synchronize()
        results.append(_check(f"{name}_values", ref_v, got_v))
        results.append(_check(f"{name}_count", ref_count, count))

    rows, cols, src_rows = 6, 5, 9
    data = _make_matrix(rows, cols, 8)
    src = _make_matrix(src_rows, cols, 8)
    indices = torch.tensor([0, 3, 2, 5, 1, 7, 4, 9, 0, 6, 3, 8], dtype=torch.int32, device="musa")
    got = _clone_matrix(data)
    lib.triton_add_row_ranges_f32(_ptr(got), rows, cols, 8, _ptr(src), src_rows, cols, 8, _ptr(indices), None)
    torch.musa.synchronize()
    ref = data.detach().cpu().clone()
    src_cpu = src.detach().cpu()
    idx_cpu = indices.detach().cpu()
    for row in range(rows):
        first = int(idx_cpu[row * 2].item())
        second = int(idx_cpu[row * 2 + 1].item())
        ref[row, :cols] += src_cpu[first:second, :cols].sum(dim=0)
    results.append(_check("add_row_ranges_basic", ref.to("musa"), got))

    src_rows, cols, alpha = 8, 7, 0.75
    dst = _make_matrix(src_rows, cols, 10)
    src = _make_matrix(src_rows, cols, 9)
    reorder = torch.flip(torch.arange(src_rows, dtype=torch.int32, device="musa"), dims=(0,))
    got = _clone_matrix(dst)
    lib.triton_add_to_rows_f32(ctypes.c_float(alpha), _ptr(got), _ptr(src), _ptr(reorder), src_rows, cols, 9, 10, None)
    torch.musa.synchronize()
    ref = dst.detach().cpu().clone()
    src_cpu = src.detach().cpu()
    for row, dst_row in enumerate(reorder.detach().cpu().tolist()):
        ref[dst_row, :cols] += alpha * src_cpu[row, :cols]
    results.append(_check("add_to_rows_basic", ref.to("musa"), got))

    rows, cols = 7, 13
    src = _make_matrix(rows, cols, 16)
    got = _make_matrix(rows, cols, 14, fill_zero=True)
    lib.triton_copy_to_rows_f32(_ptr(got), _ptr(src), rows, cols, 16, 14, None)
    torch.musa.synchronize()
    results.append(_check("copy_to_rows_basic", src.contiguous(), got.contiguous()))

    rows, cols, src_cols = 6, 5, 9
    data = _make_matrix(rows, cols, 8, fill_zero=True)
    src = _make_matrix(rows, src_cols, 12)
    indices = torch.tensor([0, 3, 2, 5, 1, 7, 4, 9, 0, 6], dtype=torch.int32, device="musa")
    lib.triton_sum_column_ranges_f32(_ptr(data), rows, cols, 8, _ptr(src), rows, src_cols, 12, _ptr(indices), None)
    torch.musa.synchronize()
    ref = torch.zeros(rows, cols, dtype=torch.float32)
    src_cpu = src.detach().cpu()
    idx_cpu = indices.detach().cpu()
    for col in range(cols):
        first = int(idx_cpu[col * 2].item())
        second = int(idx_cpu[col * 2 + 1].item())
        ref[:, col] = src_cpu[:, first:second].sum(dim=1)
    results.append(_check("sum_column_ranges_basic", ref.to("musa"), data))

    rows, cols = 17, 9
    mat = _make_matrix(rows, cols, 12)
    mask = torch.randint(0, 2, (rows, cols), dtype=torch.int8, device="musa")
    got = _clone_matrix(mat)
    lib.triton_apply_mask_f32(_ptr(got), _ptr(mask), rows, cols, 12, cols, None)
    torch.musa.synchronize()
    results.append(_check("apply_mask_basic", torch.where(mask == 0, torch.zeros_like(mat), mat), got))

    rows, cols = 9, 7
    mat1 = _make_matrix(rows, cols, 10)
    mat2 = _clone_matrix(mat1)
    mat2[:, ::2] += 1.0
    got = _make_matrix(rows, cols, 9, fill_zero=True)
    lib.triton_equal_element_mask_f32(_ptr(mat1), _ptr(mat2), _ptr(got), rows, cols, 10, 10, 9, None)
    torch.musa.synchronize()
    results.append(_check("equal_element_mask_basic", (mat1 == mat2).float(), got))

    rows, cols = 8, 11
    dst = _make_matrix(rows, cols, 12)
    src = _make_matrix(rows, cols, 13)
    reorder = torch.tensor([7, 6, 5, 4, 3, 2, 1, 0], dtype=torch.int32, device="musa")
    got = _clone_matrix(dst)
    lib.triton_mul_rows_f32(_ptr(got), _ptr(src), _ptr(reorder), rows, cols, 12, 13, None)
    torch.musa.synchronize()
    ref = dst.detach().cpu().clone()
    src_cpu = src.detach().cpu()
    for row, src_row in enumerate(reorder.detach().cpu().tolist()):
        ref[row, :cols] *= src_cpu[src_row, :cols]
    results.append(_check("mul_rows_basic", ref.to("musa"), got))

    rows, cols = 9, 10
    a = _make_matrix(rows, cols, 12)
    b = _make_matrix(rows, cols, 12)
    c = _make_matrix(rows, cols, 12)
    c.copy_(c.abs() + 0.1)
    c[:, ::4] = 0.0
    got = _make_matrix(rows, cols, 12, fill_zero=True)
    lib.triton_set_mat_mat_div_mat_f32(_ptr(a), _ptr(b), _ptr(c), _ptr(got), rows, cols, 12, 12, 12, 12, None)
    torch.musa.synchronize()
    results.append(_check("set_mat_mat_div_mat_basic", torch.where(c == 0.0, a, a * b / c), got))

    failed = [item for item in results if not item["passed"]]
    return {
        "status": "passed" if not failed else "failed",
        "passed": len(results) - len(failed),
        "failed": len(failed),
        "cases": results,
        "shared_library": str(SO_PATH),
        "note": "Direct MUSA validation loads the generated AOT shared library and calls all vec_seq_ops C ABI functions via ctypes.",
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

    summary_path = args.out_dir / "kernel-summary.json"
    if not summary_path.exists():
        matches = sorted(args.out_dir.rglob("kernel-summary.json"))
        if matches:
            summary_path = matches[-1]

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
        reason = "direct MUSA AOT vec_seq_ops cases failed"
        failed += int(direct_summary.get("failed", 1))

    result = {
        "schema_version": "1.0",
        "platform": "mtt",
        "module": "vec_seq_ops",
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
