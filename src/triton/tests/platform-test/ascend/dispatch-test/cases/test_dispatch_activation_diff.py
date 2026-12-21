#!/usr/bin/env python3
"""Dispatch-test case for cudamatrix/activation_diff on Ascend NPU."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import torch
import torch_npu  # noqa: F401


ROOT = Path(__file__).resolve().parents[7]
SRC_ROOT = ROOT / "src"
TRITON_ROOT = SRC_ROOT / "triton"
NPU_ROOT = TRITON_ROOT
if str(TRITON_ROOT) not in sys.path:
    sys.path.insert(0, str(TRITON_ROOT))

from kernels.cudamatrix.activation_diff import (  # noqa: E402
    calc_group_max_deriv_triton,
    diff_parametric_relu_triton,
    diff_sigmoid_triton,
    diff_tanh_triton,
    diff_xent_triton,
    group_max_triton,
    group_pnorm_triton,
    mul_rows_group_mat_triton,
    parametric_relu_triton,
)


MANIFEST_PATH = TRITON_ROOT / "generated" / "cudamatrix" / "triton_activation_diff_npu_rt.json"
COMPILE_SCRIPT = TRITON_ROOT / "aot" / "ascend" / "compile_npu_rt.py"
EXPECTED_KERNELS = [
    "diff_sigmoid_kernel_f32",
    "diff_tanh_kernel_f32",
    "parametric_relu_kernel_f32",
    "diff_parametric_relu_kernel_f32",
    "group_pnorm_kernel_f32",
    "group_max_kernel_f32",
    "calc_group_max_deriv_kernel_f32",
    "diff_xent_kernel_f32",
]

ATOL = 1e-4
DEVICE = "npu"
PASS = 0
FAIL = 0
SHAPES = [(4, 8), (32, 64), (128, 256), (33, 33), (1, 16)]


def _check(name: str, ref_cpu: torch.Tensor, out_npu: torch.Tensor, atol: float = ATOL) -> None:
    global PASS, FAIL
    out_cpu = out_npu.cpu().float()
    ref = ref_cpu.float()
    ok = torch.allclose(ref, out_cpu, atol=atol, rtol=atol)
    diff = (out_cpu - ref).abs().max().item()
    if ok:
        PASS += 1
        print(f"  PASS  {name}")
    else:
        FAIL += 1
        print(f"  FAIL  {name}: max_diff={diff:.2e}")


def _ensure_manifest() -> dict:
    if not MANIFEST_PATH.exists():
        proc = subprocess.run(
            [sys.executable, str(COMPILE_SCRIPT), "--only", "activation_diff"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            env=os.environ.copy(),
        )
        if proc.returncode != 0:
            raise RuntimeError(
                "AOT compile failed: "
                + (proc.stderr or proc.stdout or f"exit={proc.returncode}")
            )
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"manifest missing after compile: {MANIFEST_PATH}")
    payload = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    kernels = payload.get("kernels", {})
    if isinstance(kernels, list):  # 3-layer npu_rt sidecar
        kernels = {k["entry_name"]: k for k in kernels}
    missing = [name for name in EXPECTED_KERNELS if name not in kernels]
    if missing:
        raise RuntimeError(f"manifest missing kernels: {missing}")
    module_so = MANIFEST_PATH.parent / "triton_activation_diff.so"
    if not module_so.exists():
        raise RuntimeError(f"3-layer npu_rt .so missing: {module_so}")
    return payload


def _run_diff_sigmoid() -> None:
    print("\n[diff_sigmoid]")
    for rows, cols in SHAPES:
        x_cpu = torch.randn(rows, cols)
        s = torch.sigmoid(x_cpu)
        grad_cpu = torch.randn(rows, cols)
        ref = grad_cpu * s * (1.0 - s)
        out_npu = diff_sigmoid_triton(grad_cpu.to(DEVICE), s.to(DEVICE))
        _check(f"diff_sigmoid {rows}x{cols}", ref, out_npu)

    x_edge = torch.tensor([[10.0, -10.0, 0.0, 100.0]])
    s_edge = torch.sigmoid(x_edge)
    grad_edge = torch.ones_like(x_edge)
    ref_edge = grad_edge * s_edge * (1.0 - s_edge)
    _check("diff_sigmoid edge_values", ref_edge, diff_sigmoid_triton(grad_edge.to(DEVICE), s_edge.to(DEVICE)))


def _run_diff_tanh() -> None:
    print("\n[diff_tanh]")
    for rows, cols in SHAPES:
        x_cpu = torch.randn(rows, cols)
        t = torch.tanh(x_cpu)
        grad_cpu = torch.randn(rows, cols)
        ref = grad_cpu * (1.0 - t * t)
        out_npu = diff_tanh_triton(grad_cpu.to(DEVICE), t.to(DEVICE))
        _check(f"diff_tanh {rows}x{cols}", ref, out_npu)

    x_edge = torch.tensor([[5.0, -5.0, 0.0, 100.0]])
    t_edge = torch.tanh(x_edge)
    grad_edge = torch.ones_like(x_edge)
    ref_edge = grad_edge * (1.0 - t_edge * t_edge)
    _check("diff_tanh edge_values", ref_edge, diff_tanh_triton(grad_edge.to(DEVICE), t_edge.to(DEVICE)))


def _run_parametric_relu() -> None:
    print("\n[parametric_relu]")
    for rows, cols in SHAPES:
        x_cpu = torch.randn(rows, cols)
        alpha = 0.1
        ref = torch.where(x_cpu > 0, x_cpu, alpha * x_cpu)
        x_npu = x_cpu.to(DEVICE)
        a = torch.ones(cols, device=DEVICE, dtype=torch.float32)
        b = torch.full((cols,), alpha, device=DEVICE, dtype=torch.float32)
        _check(f"parametric_relu {rows}x{cols}", ref, parametric_relu_triton(x_npu, a, b))

    for alpha, label in [(0.0, "alpha=0"), (1.0, "alpha=1")]:
        x_cpu = torch.randn(32, 32)
        ref = torch.where(x_cpu > 0, x_cpu, alpha * x_cpu)
        x_npu = x_cpu.to(DEVICE)
        a = torch.ones(32, device=DEVICE, dtype=torch.float32)
        b = torch.full((32,), alpha, device=DEVICE, dtype=torch.float32)
        _check(f"parametric_relu {label}", ref, parametric_relu_triton(x_npu, a, b))


def _run_diff_parametric_relu() -> None:
    print("\n[diff_parametric_relu]")
    for rows, cols in SHAPES:
        x_cpu = torch.randn(rows, cols)
        alpha = 0.25
        grad_cpu = torch.randn(rows, cols)
        ref = torch.where(x_cpu > 0, grad_cpu, alpha * grad_cpu)
        y_cpu = torch.where(x_cpu > 0, x_cpu, alpha * x_cpu)
        a = torch.ones(cols, device=DEVICE, dtype=torch.float32)
        b = torch.full((cols,), alpha, device=DEVICE, dtype=torch.float32)
        _check(
            f"diff_parametric_relu {rows}x{cols}",
            ref,
            diff_parametric_relu_triton(grad_cpu.to(DEVICE), y_cpu.to(DEVICE), a, b),
        )

    x_pos = torch.abs(torch.randn(32, 32)) + 0.1
    grad_cpu = torch.randn(32, 32)
    ref = grad_cpu.clone()
    y_cpu = torch.where(x_pos > 0, x_pos, 0.1 * x_pos)
    a = torch.ones(32, device=DEVICE, dtype=torch.float32)
    b = torch.full((32,), 0.1, device=DEVICE, dtype=torch.float32)
    _check("diff_parametric_relu all_positive", ref, diff_parametric_relu_triton(grad_cpu.to(DEVICE), y_cpu.to(DEVICE), a, b))


def _run_group_pnorm() -> None:
    print("\n[group_pnorm]")
    cases = [(4, 8, 2, 2.0), (8, 16, 4, 2.0), (16, 32, 8, 2.0), (32, 64, 16, 2.0), (33, 33, 3, 2.0)]
    for rows, cols, gs, p in cases:
        x_cpu = torch.randn(rows, cols)
        n_groups = cols // gs
        ref = torch.zeros(rows, n_groups)
        for g in range(n_groups):
            segment = x_cpu[:, g * gs:(g + 1) * gs]
            ref[:, g] = (segment.abs().pow(p).sum(dim=1)).pow(1.0 / p)
        _check(f"group_pnorm {rows}x{cols} gs={gs} p={p}", ref, group_pnorm_triton(x_cpu.to(DEVICE), gs, p))

    x_cpu = torch.randn(16, 16)
    ref = x_cpu.abs().reshape(16, 4, 4).sum(dim=2)
    _check("group_pnorm p=1", ref, group_pnorm_triton(x_cpu.to(DEVICE), 4, 1.0))


def _run_group_max() -> None:
    print("\n[group_max]")
    cases = [(4, 8, 2), (8, 16, 4), (16, 32, 8), (32, 64, 16), (33, 33, 3)]
    for rows, cols, gs in cases:
        x_cpu = torch.randn(rows, cols)
        n_groups = cols // gs
        ref = torch.zeros(rows, n_groups)
        for g in range(n_groups):
            ref[:, g] = x_cpu[:, g * gs:(g + 1) * gs].max(dim=1).values
        _check(f"group_max {rows}x{cols} gs={gs}", ref, group_max_triton(x_cpu.to(DEVICE), gs))

    x_cpu = torch.randn(8, 8)
    ref = x_cpu.clone()
    _check("group_max gs=1", ref, group_max_triton(x_cpu.to(DEVICE), 1))


def _run_calc_group_max_deriv() -> None:
    print("\n[calc_group_max_deriv]")
    cases = [(4, 8, 2), (8, 16, 4), (16, 32, 8), (32, 64, 16), (33, 33, 3)]
    for rows, cols, gs in cases:
        x_cpu = torch.randn(rows, cols)
        n_groups = cols // gs
        group_max_cpu = torch.zeros(rows, n_groups)
        for g in range(n_groups):
            group_max_cpu[:, g] = x_cpu[:, g * gs:(g + 1) * gs].max(dim=1).values

        ref = torch.zeros_like(x_cpu)
        for g in range(n_groups):
            segment = x_cpu[:, g * gs:(g + 1) * gs]
            mask = segment == group_max_cpu[:, g].unsqueeze(1)
            ref[:, g * gs:(g + 1) * gs] = mask.float()

        _check(
            f"calc_group_max_deriv {rows}x{cols} gs={gs}",
            ref,
            calc_group_max_deriv_triton(x_cpu.to(DEVICE), group_max_cpu.to(DEVICE), gs),
        )


def _run_mul_rows_group_mat() -> None:
    print("\n[mul_rows_group_mat]")
    cases = [(4, 8, 2), (8, 16, 4), (16, 32, 8), (32, 64, 16), (33, 33, 3)]
    for rows, cols, gs in cases:
        mat_cpu = torch.randn(rows, cols)
        n_groups = cols // gs
        x_cpu = torch.randn(rows, n_groups)
        ref = mat_cpu.clone()
        for j in range(cols):
            ref[:, j] *= x_cpu[:, j // gs]
        mat_npu = mat_cpu.to(DEVICE)
        mul_rows_group_mat_triton(mat_npu, x_cpu.to(DEVICE), gs)
        _check(f"mul_rows_group_mat {rows}x{cols} gs={gs}", ref, mat_npu)


def _run_diff_xent() -> None:
    print("\n[diff_xent]")
    cases = [(4, 8), (8, 16), (16, 32), (32, 64), (33, 33)]
    for rows, cols in cases:
        logits_cpu = torch.randn(rows, cols)
        probs_cpu = torch.softmax(logits_cpu, dim=1)
        labels_cpu = torch.randint(0, cols, (rows,), dtype=torch.int32)

        one_hot = torch.zeros_like(probs_cpu)
        one_hot.scatter_(1, labels_cpu.to(torch.int64).unsqueeze(1), 1.0)
        ref_grad = probs_cpu - one_hot
        ref_log_post = torch.log(probs_cpu[torch.arange(rows), labels_cpu.to(torch.int64)])

        probs_npu = probs_cpu.clone().to(DEVICE)
        log_post_npu = diff_xent_triton(probs_npu, labels_cpu.to(DEVICE))
        _check(f"diff_xent {rows}x{cols} grad", ref_grad, probs_npu)
        _check(f"diff_xent {rows}x{cols} log_post", ref_log_post, log_post_npu)


def main() -> int:
    try:
        if torch.npu.device_count() == 0:
            print("ERROR: NPU not available.")
            return 1
    except Exception as exc:
        print(f"ERROR: {exc}")
        return 1

    try:
        manifest = _ensure_manifest()
        print(f"  PASS  manifest_loaded kernels={list((manifest.get('kernels') if isinstance(manifest.get('kernels'), dict) else [k.get('entry_name') for k in manifest.get('kernels', [])]))}")
        global PASS
        PASS += 1
    except Exception as exc:
        print(f"  FAIL  manifest_check: {exc}")
        print("Results: 0/1 passed, 1 failed")
        return 1

    print("=" * 70)
    print("  test_dispatch_activation_diff — Ascend NPU (dispatch-test)")
    print(f"  manifest: {MANIFEST_PATH}")
    print("=" * 70)

    _run_diff_sigmoid()
    _run_diff_tanh()
    _run_parametric_relu()
    _run_diff_parametric_relu()
    _run_group_pnorm()
    _run_group_max()
    _run_calc_group_max_deriv()
    _run_mul_rows_group_mat()
    _run_diff_xent()

    print(f"\nResults: {PASS}/{PASS+FAIL} passed, {FAIL} failed")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
