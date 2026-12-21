#!/usr/bin/env python3
"""Hygon dispatch-test module for cudamatrix/indexed_ops."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import torch


REPO_ROOT = Path(__file__).resolve().parents[7]
TRITON_ROOT = REPO_ROOT / "src" / "triton"
KERNEL_TEST_SCRIPT = TRITON_ROOT / "tests" / "kernel-test" / "kernel-test-script"
if str(KERNEL_TEST_SCRIPT) not in sys.path:
    sys.path.insert(0, str(KERNEL_TEST_SCRIPT))

from core.platform_env_record import apply_platform_env, load_platform_env  # noqa: E402

GENERATED = TRITON_ROOT / "generated" / "cudamatrix"
_HYGON_ENV = load_platform_env("hygon", "runtime")
DEFAULT_PYTHON = Path(
    os.environ.get("KERNEL_TEST_HYGON_PYTHON")
    or dict(_HYGON_ENV.get("python", {})).get("interpreter")
    or "/opt/python/3.10.16/bin/python"
)
ATOL = 4e-4
RTOL = 4e-4


def _env() -> dict[str, str]:
    env = os.environ.copy()
    payload = apply_platform_env(env, "hygon", "runtime")
    path_entries = [str(item) for item in payload.get("path_entries", [])]
    library_paths = [str(item) for item in payload.get("library_paths", [])]
    env["PATH"] = ":".join(
        path_entries
    ) + ":" + env.get("PATH", "")
    env["LD_LIBRARY_PATH"] = ":".join(
        library_paths
    ) + ":" + env.get("LD_LIBRARY_PATH", "")
    return env


def _ptr(tensor: torch.Tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(tensor.data_ptr())


def _make_matrix(rows: int, cols: int, stride: int, *, positive: bool = False, zeros: bool = False) -> torch.Tensor:
    storage = torch.empty(rows * stride, device="cuda", dtype=torch.float32)
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
    if zeros:
        view.zero_()
    elif positive:
        view.copy_(torch.rand(rows, cols, device="cuda", dtype=torch.float32).abs() + 0.1)
    else:
        view.copy_(torch.randn(rows, cols, device="cuda", dtype=torch.float32))
    return view


def _flat_pairs(pairs: list[tuple[int, int]]) -> torch.Tensor:
    flat: list[int] = []
    for row, col in pairs:
        flat.extend([int(row), int(col)])
    return torch.tensor(flat, device="cuda", dtype=torch.int32)


def _flat_elements(elements: list[tuple[int, int, float]]) -> torch.Tensor:
    flat: list[int] = []
    for row, col, weight in elements:
        bits = struct.unpack("i", struct.pack("f", float(weight)))[0]
        flat.extend([int(row), int(col), bits])
    return torch.tensor(flat, device="cuda", dtype=torch.int32)


def _weights_from_x_data(x_data: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    triples = x_data.detach().cpu().view(-1, 3)
    rows = triples[:, 0].long()
    cols = triples[:, 1].long()
    weights = triples[:, 2].to(torch.int32).contiguous().view(torch.float32)
    return rows, cols, weights


def _logical(tensor: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    return tensor.detach().cpu()[:rows, :cols].contiguous()


def _check(name: str, ref: torch.Tensor, got: torch.Tensor, *, atol: float = ATOL, rtol: float = RTOL) -> dict[str, object]:
    ref_cpu = ref.detach().cpu().float().reshape(-1)
    got_cpu = got.detach().cpu().float().reshape(-1)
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


def _load_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(GENERATED / "triton_indexed_ops.so"), mode=ctypes.RTLD_GLOBAL)
    vp = ctypes.c_void_p
    i32 = ctypes.c_int
    f32 = ctypes.c_float
    lib.triton_matrix_lookup_f32.argtypes = [vp, i32, i32, i32, vp, i32, vp, vp]
    lib.triton_matrix_lookup_f32.restype = None
    lib.triton_comp_obj_deriv_f32.argtypes = [vp, i32, vp, i32, i32, i32, vp, i32, i32, i32, vp, vp]
    lib.triton_comp_obj_deriv_f32.restype = None
    lib.triton_matrix_add_elements_f32.argtypes = [vp, i32, i32, i32, f32, vp, i32, vp]
    lib.triton_matrix_add_elements_f32.restype = None
    lib.triton_matrix_add_indexed_values_f32.argtypes = [i32, i32, i32, f32, vp, vp, i32, vp, vp]
    lib.triton_matrix_add_indexed_values_f32.restype = None
    lib.triton_matrix_add_to_elements_f32.argtypes = [f32, vp, i32, i32, i32, vp, vp]
    lib.triton_matrix_add_to_elements_f32.restype = None
    lib.triton_vector_copy_elements_f32.argtypes = [vp, i32, vp, i32, i32, vp, vp]
    lib.triton_vector_copy_elements_f32.restype = None
    lib.triton_sy_add_tr2_f32.argtypes = [f32, f32, vp, i32, i32, i32, vp, i32, i32, i32, vp]
    lib.triton_sy_add_tr2_f32.restype = None
    return lib


def _run_direct_hygon_cases() -> dict[str, object]:
    if not torch.cuda.is_available():
        return {"status": "skipped", "passed": 0, "failed": 1, "cases": [], "reason": "Hygon DTK torch.cuda device not available"}

    lib = _load_lib()
    cases: list[dict[str, object]] = []

    torch.manual_seed(2101)
    rows, cols, stride = 8, 12, 16
    pairs = [(1, 3), (0, 7), (5, 0), (3, 4), (7, 11)]
    data = _make_matrix(rows, cols, stride)
    indices = _flat_pairs(pairs)
    output = torch.zeros(len(pairs), device="cuda", dtype=torch.float32)
    lib.triton_matrix_lookup_f32(_ptr(data), rows, cols, stride, _ptr(indices), len(pairs), _ptr(output), None)
    torch.cuda.synchronize()
    idx_cpu = torch.tensor(pairs, dtype=torch.long)
    cases.append(_check("matrix_lookup_basic", _logical(data, rows, cols)[idx_cpu[:, 0], idx_cpu[:, 1]], output))

    torch.manual_seed(2102)
    elements = [(0, 1, 1.0), (1, 3, 0.5), (2, 2, 2.0), (4, 4, 1.5), (1, 3, -0.25)]
    x_data = _flat_elements(elements)
    z = _make_matrix(6, 5, 8, positive=True)
    z2 = _make_matrix(6, 5, 8, zeros=True)
    t = torch.zeros(2, device="cuda", dtype=torch.float32)
    lib.triton_comp_obj_deriv_f32(_ptr(x_data), len(elements), _ptr(z), 6, 5, 8, _ptr(z2), 6, 5, 8, _ptr(t), None)
    torch.cuda.synchronize()
    ref_z2 = torch.zeros(6, 5)
    ref_t = torch.zeros(2)
    elem_rows, elem_cols, elem_weights = _weights_from_x_data(x_data)
    z_cpu = _logical(z, 6, 5)
    for row, col, weight in zip(elem_rows.tolist(), elem_cols.tolist(), elem_weights.tolist()):
        z_val = z_cpu[row, col]
        ref_z2[row, col] += weight / z_val
        ref_t[0] += weight * torch.log(z_val)
        ref_t[1] += weight
    cases.append(_check("comp_obj_deriv_basic", torch.cat([ref_z2.flatten(), ref_t]), torch.cat([_logical(z2, 6, 5).flatten(), t.detach().cpu()])))

    torch.manual_seed(2103)
    elements = [(0, 3, 1.5), (1, 5, -0.25), (2, 2, 2.0), (1, 5, 1.0)]
    x_data = _flat_elements(elements)
    data = _make_matrix(rows, cols, stride)
    ref = _logical(data, rows, cols)
    elem_rows, elem_cols, elem_weights = _weights_from_x_data(x_data)
    for row, col, weight in zip(elem_rows.tolist(), elem_cols.tolist(), elem_weights.tolist()):
        ref[row, col] += 0.5 * weight
    lib.triton_matrix_add_elements_f32(_ptr(data), rows, cols, stride, ctypes.c_float(0.5), _ptr(x_data), len(elements), None)
    torch.cuda.synchronize()
    cases.append(_check("matrix_add_elements_basic", ref, _logical(data, rows, cols)))

    torch.manual_seed(2104)
    pairs = [(1, 3), (0, 7), (5, 0), (3, 4), (1, 3)]
    indices = _flat_pairs(pairs)
    x = torch.randn(len(pairs), device="cuda", dtype=torch.float32)
    data = _make_matrix(rows, cols, stride)
    ref = _logical(data, rows, cols)
    for item, value in zip(pairs, x.detach().cpu().tolist()):
        ref[item[0], item[1]] += 1.25 * value
    lib.triton_matrix_add_indexed_values_f32(rows, cols, stride, ctypes.c_float(1.25), _ptr(indices), _ptr(x), len(pairs), _ptr(data), None)
    torch.cuda.synchronize()
    cases.append(_check("matrix_add_indexed_values_basic", ref, _logical(data, rows, cols)))

    torch.manual_seed(2105)
    element_cols = torch.tensor([2, -1, 4, 0, 7, 8, 2, 3], device="cuda", dtype=torch.int32)
    mat = _make_matrix(rows, cols, stride)
    ref = _logical(mat, rows, cols)
    for row, col in enumerate(element_cols.detach().cpu().tolist()):
        if col >= 0:
            ref[row, col] += 1.0
    lib.triton_matrix_add_to_elements_f32(ctypes.c_float(1.0), _ptr(mat), rows, cols, stride, _ptr(element_cols), None)
    torch.cuda.synchronize()
    cases.append(_check("matrix_add_to_elements_basic", ref, _logical(mat, rows, cols)))

    torch.manual_seed(2106)
    dim, src_cols, mat_stride = 8, 12, 16
    element_cols = torch.tensor([2, 0, 5, 1, 6, 4, 3, 2], device="cuda", dtype=torch.int32)
    src = _make_matrix(dim, src_cols, mat_stride)
    out = torch.empty(dim, device="cuda", dtype=torch.float32)
    lib.triton_vector_copy_elements_f32(_ptr(out), dim, _ptr(src), mat_stride, 0, _ptr(element_cols), None)
    torch.cuda.synchronize()
    ref = _logical(src, dim, src_cols)[torch.arange(dim), element_cols.detach().cpu().long()]
    cases.append(_check("vector_copy_elements_non_trans", ref, out))

    torch.manual_seed(2107)
    trans_rows, trans_cols, mat_stride = 7, 8, 16
    element_rows = torch.tensor([2, 0, 5, 1, 6, 4, 3, 2], device="cuda", dtype=torch.int32)
    src = _make_matrix(trans_rows, trans_cols, mat_stride)
    out = torch.empty(trans_cols, device="cuda", dtype=torch.float32)
    lib.triton_vector_copy_elements_f32(_ptr(out), trans_cols, _ptr(src), mat_stride, 1, _ptr(element_rows), None)
    torch.cuda.synchronize()
    ref = _logical(src, trans_rows, trans_cols)[element_rows.detach().cpu().long(), torch.arange(trans_cols)]
    cases.append(_check("vector_copy_elements_trans", ref, out))

    torch.manual_seed(2108)
    n, t_stride, s_stride = 8, 8, 8
    t_mat = _make_matrix(n, n, t_stride)
    t_mat.copy_(torch.tril(t_mat))
    s_mat = _make_matrix(n, n, s_stride)
    ref = 0.3 * _logical(s_mat, n, n) + 0.75 * (_logical(t_mat, n, n).tril().transpose(0, 1) @ _logical(t_mat, n, n).tril())
    lib.triton_sy_add_tr2_f32(ctypes.c_float(0.75), ctypes.c_float(0.3), _ptr(t_mat), n, n, t_stride, _ptr(s_mat), n, n, s_stride, None)
    torch.cuda.synchronize()
    cases.append(_check("sy_add_tr2_basic", ref, _logical(s_mat, n, n), atol=8e-4, rtol=8e-4))

    failed = [item for item in cases if not item["passed"]]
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
        "indexed_ops",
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
    direct_path = args.out_dir / "direct-hygon-summary.json"
    direct_path.write_text(json.dumps(direct_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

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
        reason = "direct Hygon indexed_ops cases failed"
        failed += int(direct_summary.get("failed", 1))

    result = {
        "schema_version": "1.0",
        "platform": "hygon",
        "module": "indexed_ops",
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
    (args.out_dir / "dispatch-module-summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return 0 if completed.returncode == 0 and status in {"passed", "passed_with_known_failures"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
