#!/usr/bin/env python3
"""Cambricon dispatch-test module for cudamatrix/indexed_ops."""

from __future__ import annotations

import argparse
import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import torch
import torch_mlu  # noqa: F401


REPO_ROOT = Path(__file__).resolve().parents[7]
TRITON_ROOT = REPO_ROOT / "src" / "triton"
DEFAULT_PYTHON = Path("python")
ATOL = 3e-4
RTOL = 3e-4

sys.path.insert(0, str(TRITON_ROOT))
from kernels.cudamatrix.indexed_ops import (  # noqa: E402
    matrix_add_elements_triton,
    matrix_add_indexed_values_triton,
    matrix_add_to_elements_triton,
    matrix_lookup_triton,
    vector_copy_elements_triton,
)


def _env() -> dict[str, str]:
    env = os.environ.copy()
    neuware_home = env.get("NEUWARE_HOME", "/usr/local/neuware")
    env["NEUWARE_HOME"] = neuware_home
    env["PYTHONNOUSERSITE"] = "1"
    env["LD_LIBRARY_PATH"] = f"{neuware_home}/lib64:" + env.get("LD_LIBRARY_PATH", "")
    env["PATH"] = f"{neuware_home}/bin:" + env.get("PATH", "")
    return env


def _matrix(rows: int, cols: int, stride: int, *, seed: int) -> torch.Tensor:
    torch.manual_seed(seed)
    storage = torch.empty(rows * stride, dtype=torch.float32, device="mlu")
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
    view.copy_(torch.randn(rows, cols, dtype=torch.float32, device="mlu"))
    return view


def _pairs(items: list[tuple[int, int]]) -> torch.Tensor:
    flat: list[int] = []
    for row, col in items:
        flat.extend([row, col])
    return torch.tensor(flat, dtype=torch.int32, device="mlu")


def _elements(items: list[tuple[int, int, float]]) -> torch.Tensor:
    flat: list[int] = []
    for row, col, value in items:
        bits = struct.unpack("i", struct.pack("f", float(value)))[0]
        flat.extend([row, col, bits])
    return torch.tensor(flat, dtype=torch.int32, device="mlu")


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
    }


def _run_direct_mlu_cases() -> dict[str, object]:
    results: list[dict[str, object]] = []
    rows, cols, stride = 5, 7, 9
    index_pairs = [(0, 1), (2, 4), (3, 0), (4, 6)]
    elem_items = [(0, 1, 1.5), (2, 4, -0.25), (3, 0, 2.0), (4, 6, 0.75)]
    indices = _pairs(index_pairs)
    elems = _elements(elem_items)

    data = _matrix(rows, cols, stride, seed=11)
    out = torch.empty(len(index_pairs), dtype=torch.float32, device="mlu")
    matrix_lookup_triton(data, rows, cols, stride, indices, len(index_pairs), out)
    torch.mlu.synchronize()
    ref = data.detach().cpu()[[r for r, _ in index_pairs], [c for _, c in index_pairs]]
    results.append(_check("matrix_lookup", ref, out))

    mat = _matrix(rows, cols, stride, seed=13)
    ref_mat = mat.detach().cpu().clone()
    alpha = 1.25
    matrix_add_elements_triton(mat, rows, cols, stride, alpha, elems, len(elem_items))
    torch.mlu.synchronize()
    for row, col, weight in elem_items:
        ref_mat[row, col] += alpha * weight
    results.append(_check("matrix_add_elements", ref_mat[:, :cols], mat[:, :cols]))

    mat2 = _matrix(rows, cols, stride, seed=14)
    ref_mat2 = mat2.detach().cpu().clone()
    x = torch.tensor([0.5, -1.0, 2.5, 1.25], dtype=torch.float32, device="mlu")
    matrix_add_indexed_values_triton(rows, cols, stride, alpha, indices, x, len(index_pairs), mat2)
    torch.mlu.synchronize()
    for idx, (row, col) in enumerate(index_pairs):
        ref_mat2[row, col] += alpha * float(x.detach().cpu()[idx].item())
    results.append(_check("matrix_add_indexed_values", ref_mat2[:, :cols], mat2[:, :cols]))

    mat3 = _matrix(rows, cols, stride, seed=15)
    ref_mat3 = mat3.detach().cpu().clone()
    columns = torch.tensor([1, -1, 4, 0, 6], dtype=torch.int32, device="mlu")
    matrix_add_to_elements_triton(alpha, mat3, rows, cols, stride, columns)
    torch.mlu.synchronize()
    for row, col in enumerate(columns.detach().cpu().tolist()):
        if col >= 0:
            ref_mat3[row, col] += alpha
    results.append(_check("matrix_add_to_elements", ref_mat3[:, :cols], mat3[:, :cols]))

    src = _matrix(rows, cols, stride, seed=16)
    vec = torch.empty(rows, dtype=torch.float32, device="mlu")
    vec_elems = torch.tensor([1, 3, 2, 4, 0], dtype=torch.int32, device="mlu")
    vector_copy_elements_triton(vec, rows, src, stride, 0, vec_elems)
    torch.mlu.synchronize()
    ref_vec = src.detach().cpu()[torch.arange(rows), vec_elems.detach().cpu().long()]
    results.append(_check("vector_copy_elements", ref_vec, vec))

    failed = [item for item in results if not item["passed"]]
    return {
        "status": "passed" if not failed else "failed",
        "passed": len(results) - len(failed),
        "failed": len(failed),
        "skipped": [
            "comp_obj_deriv and sy_add_tr2 direct JIT smoke are omitted; 7/7 C ABI AOT replay is covered by kernel-test.",
        ],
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
        "cambricon",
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

    kernel_summary_paths = list(args.out_dir.rglob("kernel-summary.json"))
    kernel_summary = json.loads(kernel_summary_paths[-1].read_text(encoding="utf-8")) if kernel_summary_paths else {}
    direct = _run_direct_mlu_cases()
    status = "passed" if completed.returncode == 0 and direct["status"] == "passed" else "failed"
    summary = {
        "schema_version": "1.0",
        "platform": "cambricon",
        "module": "indexed_ops",
        "status": status,
        "kernel_test": {
            "returncode": completed.returncode,
            "summary": str(kernel_summary_paths[-1]) if kernel_summary_paths else "",
            "status": kernel_summary.get("status", "missing"),
        },
        "direct_mlu": direct,
        "passed": int(completed.returncode == 0) + int(direct["status"] == "passed"),
        "failed": int(completed.returncode != 0) + int(direct["status"] != "passed"),
    }
    (args.out_dir / "dispatch-module-summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if status == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
