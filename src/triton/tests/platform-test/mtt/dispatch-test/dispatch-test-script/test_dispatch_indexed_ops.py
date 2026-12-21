#!/usr/bin/env python3
"""MTT dispatch-test module for cudamatrix/indexed_ops."""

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
import torch_musa  # noqa: F401


REPO_ROOT = Path(__file__).resolve().parents[7]
TRITON_ROOT = REPO_ROOT / "src" / "triton"
KERNEL_TEST_SCRIPT = TRITON_ROOT / "tests" / "kernel-test" / "run-kernel-test.py"
KERNEL_TEST_MANIFEST = TRITON_ROOT / "tests" / "kernel-test" / "kernel-test-case" / "kernel-test.yaml"
DEFAULT_PYTHON = Path(sys.executable)
SO_PATH = TRITON_ROOT / "generated" / "cudamatrix" / "triton_indexed_ops.so"
ATOL = 3e-4
RTOL = 3e-4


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


def _make_matrix(rows: int, cols: int, stride: int, *, seed: int, positive: bool = False, fill_zero: bool = False) -> torch.Tensor:
    if stride < cols:
        raise ValueError(f"stride ({stride}) must be >= cols ({cols})")
    torch.manual_seed(seed)
    storage = torch.zeros(rows * stride, dtype=torch.float32, device="musa")
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
    if not fill_zero:
        values = torch.rand(rows, cols, dtype=torch.float32, device="musa") + 0.25 if positive else torch.randn(rows, cols, dtype=torch.float32, device="musa")
        view.copy_(values)
    return view


def _pairs(items: list[tuple[int, int]]) -> torch.Tensor:
    flat: list[int] = []
    for row, col in items:
        flat.extend([row, col])
    return torch.tensor(flat, dtype=torch.int32, device="musa")


def _elements(items: list[tuple[int, int, float]]) -> torch.Tensor:
    flat: list[int] = []
    for row, col, value in items:
        bits = struct.unpack("i", struct.pack("f", float(value)))[0]
        flat.extend([row, col, bits])
    return torch.tensor(flat, dtype=torch.int32, device="musa")


def _check(name: str, ref: torch.Tensor, got: torch.Tensor, *, atol: float = ATOL, rtol: float = RTOL) -> dict[str, object]:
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
    lib.triton_matrix_lookup_f32.argtypes = [vp, i, i, i, vp, i, vp, vp]
    lib.triton_comp_obj_deriv_f32.argtypes = [vp, i, vp, i, i, i, vp, i, i, i, vp, vp]
    lib.triton_matrix_add_elements_f32.argtypes = [vp, i, i, i, f, vp, i, vp]
    lib.triton_matrix_add_indexed_values_f32.argtypes = [i, i, i, f, vp, vp, i, vp, vp]
    lib.triton_matrix_add_to_elements_f32.argtypes = [f, vp, i, i, i, vp, vp]
    lib.triton_vector_copy_elements_f32.argtypes = [vp, i, vp, i, i, vp, vp]
    lib.triton_sy_add_tr2_f32.argtypes = [f, f, vp, i, i, i, vp, i, i, i, vp]
    for name in (
        "triton_matrix_lookup_f32",
        "triton_comp_obj_deriv_f32",
        "triton_matrix_add_elements_f32",
        "triton_matrix_add_indexed_values_f32",
        "triton_matrix_add_to_elements_f32",
        "triton_vector_copy_elements_f32",
        "triton_sy_add_tr2_f32",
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
    rows, cols, stride = 5, 7, 9

    index_pairs = [(0, 1), (2, 4), (3, 0), (4, 6)]
    indices = _pairs(index_pairs)
    data = _make_matrix(rows, cols, stride, seed=11)
    out = torch.empty(len(index_pairs), dtype=torch.float32, device="musa")
    lib.triton_matrix_lookup_f32(_ptr(data), rows, cols, stride, _ptr(indices), len(index_pairs), _ptr(out), None)
    torch.musa.synchronize()
    data_cpu = data.detach().cpu()
    ref = data_cpu[[row for row, _ in index_pairs], [col for _, col in index_pairs]]
    results.append(_check("matrix_lookup", ref.to("musa"), out))

    elem_items = [(0, 1, 1.5), (2, 4, -0.25), (3, 0, 2.0), (4, 6, 0.75)]
    elems = _elements(elem_items)
    z = _make_matrix(rows, cols, stride, seed=12, positive=True)
    z2 = _make_matrix(rows, cols, stride, seed=13, fill_zero=True)
    t = torch.zeros(2, dtype=torch.float32, device="musa")
    lib.triton_comp_obj_deriv_f32(
        _ptr(elems),
        len(elem_items),
        _ptr(z),
        rows,
        cols,
        stride,
        _ptr(z2),
        rows,
        cols,
        stride,
        _ptr(t),
        None,
    )
    torch.musa.synchronize()
    z_cpu = z.detach().cpu()
    z2_ref = torch.zeros_like(z_cpu)
    t_ref = torch.zeros(2, dtype=torch.float32)
    for row, col, weight in elem_items:
        z_val = float(z_cpu[row, col].item())
        z2_ref[row, col] += float(weight) / z_val
        t_ref[0] += float(weight) * torch.log(torch.tensor(z_val))
        t_ref[1] += float(weight)
    results.append(_check("comp_obj_deriv", torch.cat([z2_ref.flatten(), t_ref]).to("musa"), torch.cat([z2.flatten(), t])))

    mat = _make_matrix(rows, cols, stride, seed=14)
    ref_mat = mat.detach().cpu().clone()
    alpha = 1.25
    lib.triton_matrix_add_elements_f32(_ptr(mat), rows, cols, stride, ctypes.c_float(alpha), _ptr(elems), len(elem_items), None)
    torch.musa.synchronize()
    for row, col, weight in elem_items:
        ref_mat[row, col] += alpha * float(weight)
    results.append(_check("matrix_add_elements", ref_mat.to("musa"), mat))

    mat2 = _make_matrix(rows, cols, stride, seed=15)
    ref_mat2 = mat2.detach().cpu().clone()
    x = torch.tensor([0.5, -1.0, 2.5, 1.25], dtype=torch.float32, device="musa")
    lib.triton_matrix_add_indexed_values_f32(
        rows,
        cols,
        stride,
        ctypes.c_float(alpha),
        _ptr(indices),
        _ptr(x),
        len(index_pairs),
        _ptr(mat2),
        None,
    )
    torch.musa.synchronize()
    x_cpu = x.detach().cpu()
    for idx, (row, col) in enumerate(index_pairs):
        ref_mat2[row, col] += alpha * float(x_cpu[idx].item())
    results.append(_check("matrix_add_indexed_values", ref_mat2.to("musa"), mat2))

    mat3 = _make_matrix(rows, cols, stride, seed=16)
    ref_mat3 = mat3.detach().cpu().clone()
    columns = torch.tensor([1, -1, 4, 0, 6], dtype=torch.int32, device="musa")
    lib.triton_matrix_add_to_elements_f32(ctypes.c_float(alpha), _ptr(mat3), rows, cols, stride, _ptr(columns), None)
    torch.musa.synchronize()
    for row, col in enumerate(columns.detach().cpu().tolist()):
        if col >= 0:
            ref_mat3[row, col] += alpha
    results.append(_check("matrix_add_to_elements", ref_mat3.to("musa"), mat3))

    src = _make_matrix(rows, cols, stride, seed=17)
    vec_elems = torch.tensor([1, 3, 2, 4, 0], dtype=torch.int32, device="musa")
    vec = torch.empty(rows, dtype=torch.float32, device="musa")
    lib.triton_vector_copy_elements_f32(_ptr(vec), rows, _ptr(src), stride, 0, _ptr(vec_elems), None)
    torch.musa.synchronize()
    src_cpu = src.detach().cpu()
    ref_vec = src_cpu[torch.arange(rows), vec_elems.detach().cpu().long()]
    results.append(_check("vector_copy_elements", ref_vec.to("musa"), vec))

    vec_t = torch.empty(rows, dtype=torch.float32, device="musa")
    lib.triton_vector_copy_elements_f32(_ptr(vec_t), rows, _ptr(src), stride, 1, _ptr(vec_elems), None)
    torch.musa.synchronize()
    ref_vec_t = src_cpu[vec_elems.detach().cpu().long(), torch.arange(rows)]
    results.append(_check("vector_copy_elements_trans", ref_vec_t.to("musa"), vec_t))

    n = 6
    tmat = _make_matrix(n, n, n + 2, seed=18)
    tmat.copy_(torch.tril(tmat))
    smat = _make_matrix(n, n, n + 3, seed=19)
    smat_ref = smat.detach().cpu().clone()
    t_ref_mat = tmat.detach().cpu()
    alpha_sy = 0.75
    beta_sy = 0.3
    lib.triton_sy_add_tr2_f32(
        ctypes.c_float(alpha_sy),
        ctypes.c_float(beta_sy),
        _ptr(tmat),
        n,
        n,
        tmat.stride(0),
        _ptr(smat),
        n,
        n,
        smat.stride(0),
        None,
    )
    torch.musa.synchronize()
    lower = torch.tril(t_ref_mat)
    smat_ref.copy_(beta_sy * smat_ref + alpha_sy * (lower.t() @ lower))
    results.append(_check("sy_add_tr2", smat_ref.to("musa"), smat, atol=5e-4, rtol=5e-4))

    failed = [item for item in results if not item["passed"]]
    return {
        "status": "passed" if not failed else "failed",
        "passed": len(results) - len(failed),
        "failed": len(failed),
        "cases": results,
        "shared_library": str(SO_PATH),
        "note": "Direct MUSA validation loads the generated AOT shared library and calls all seven indexed_ops C ABI functions via ctypes.",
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
        reason = "direct MUSA indexed_ops replay failed"

    result = {
        "schema_version": "1.0",
        "platform": "mtt",
        "module": "indexed_ops",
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
