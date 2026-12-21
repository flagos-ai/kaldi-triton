#!/usr/bin/env python3
"""MTT dispatch-test module for cudamatrix/lstm."""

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
SO_PATH = TRITON_ROOT / "generated" / "cudamatrix" / "triton_lstm.so"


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


def _make_matrix(
    rows: int,
    cols: int,
    stride: int | None,
    dtype: torch.dtype,
    *,
    fill_zero: bool = False,
) -> torch.Tensor:
    stride = stride or cols
    if stride < cols:
        raise ValueError(f"stride ({stride}) must be >= cols ({cols})")
    storage = torch.zeros(rows * stride, dtype=dtype, device="musa")
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
    if not fill_zero:
        view.copy_(torch.randn(rows, cols, dtype=dtype, device="musa"))
    return view


def _ptr(tensor: torch.Tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(tensor.data_ptr())


def _check(name: str, ref: torch.Tensor, got: torch.Tensor, atol: float, rtol: float) -> dict[str, object]:
    ref_cpu = ref.detach().cpu()
    got_cpu = got.detach().cpu()
    diff = (ref_cpu - got_cpu).abs()
    passed = torch.allclose(ref_cpu, got_cpu, atol=atol, rtol=rtol)
    return {
        "name": name,
        "passed": bool(passed),
        "max_diff": float(diff.max().item()) if diff.numel() else 0.0,
        "mean_diff": float(diff.float().mean().item()) if diff.numel() else 0.0,
        "atol": atol,
        "rtol": rtol,
    }


def _bind(lib: ctypes.CDLL) -> ctypes.CDLL:
    vp = ctypes.c_void_p
    i = ctypes.c_int
    d = ctypes.c_double
    for name in ("triton_lstm_nonlinearity_f32", "triton_lstm_nonlinearity_f64"):
        getattr(lib, name).argtypes = [vp, i, vp, i, i, i, i, i, vp, vp]
        getattr(lib, name).restype = None
    for name in ("triton_diff_lstm_nonlinearity_f32", "triton_diff_lstm_nonlinearity_f64"):
        getattr(lib, name).argtypes = [
            i,
            i,
            i,
            vp,
            i,
            vp,
            i,
            vp,
            i,
            vp,
            i,
            vp,
            d,
            vp,
            i,
            vp,
            i,
            vp,
            i,
            vp,
            i,
            vp,
            i,
            vp,
        ]
        getattr(lib, name).restype = None
    return lib


def _load_lib() -> ctypes.CDLL:
    if not SO_PATH.exists():
        raise FileNotFoundError(f"{SO_PATH} does not exist; kernel-test build did not produce the AOT shared library")
    return _bind(ctypes.CDLL(str(SO_PATH)))


def _forward_ref(input_tensor: torch.Tensor, params: torch.Tensor, *, cell_dim: int, have_dropout_mask: bool) -> torch.Tensor:
    x = input_tensor.detach().cpu()
    p = params.detach().cpu()
    i_part = x[:, :cell_dim]
    f_part = x[:, cell_dim:2 * cell_dim]
    c_part = x[:, 2 * cell_dim:3 * cell_dim]
    o_part = x[:, 3 * cell_dim:4 * cell_dim]
    c_prev = x[:, 4 * cell_dim:5 * cell_dim]
    if have_dropout_mask:
        i_scale = x[:, 5 * cell_dim].unsqueeze(1)
        f_scale = x[:, 5 * cell_dim + 1].unsqueeze(1)
        o_scale = x[:, 5 * cell_dim + 2].unsqueeze(1)
    else:
        i_scale = f_scale = o_scale = 1.0
    i_t = torch.sigmoid(i_part + p[0, :cell_dim] * c_prev)
    f_t = torch.sigmoid(f_part + p[1, :cell_dim] * c_prev)
    tanh_c_part = torch.tanh(c_part)
    c_t = f_t * f_scale * c_prev + i_t * i_scale * tanh_c_part
    o_t = torch.sigmoid(o_part + p[2, :cell_dim] * c_t)
    m_t = o_t * o_scale * torch.tanh(c_t)
    return torch.cat([c_t, m_t], dim=1)


def _backward_ref(
    input_tensor: torch.Tensor,
    params: torch.Tensor,
    output_deriv: torch.Tensor,
    deriv_sum_in: torch.Tensor,
    self_repair_config: torch.Tensor,
    input_deriv_seed: torch.Tensor,
    value_sum_out_seed: torch.Tensor,
    deriv_sum_out_seed: torch.Tensor,
    *,
    cell_dim: int,
    have_dropout_mask: bool,
    count: float,
) -> dict[str, torch.Tensor]:
    x = input_tensor.detach().cpu()
    p = params.detach().cpu()
    od = output_deriv.detach().cpu()
    dsi = deriv_sum_in.detach().cpu()
    sr = self_repair_config.detach().cpu()
    dtype = x.dtype

    i_part = x[:, :cell_dim]
    f_part = x[:, cell_dim:2 * cell_dim]
    c_part = x[:, 2 * cell_dim:3 * cell_dim]
    o_part = x[:, 3 * cell_dim:4 * cell_dim]
    c_prev = x[:, 4 * cell_dim:5 * cell_dim]
    if have_dropout_mask:
        i_scale = x[:, 5 * cell_dim].unsqueeze(1)
        f_scale = x[:, 5 * cell_dim + 1].unsqueeze(1)
        o_scale = x[:, 5 * cell_dim + 2].unsqueeze(1)
    else:
        i_scale = f_scale = o_scale = torch.tensor(1.0, dtype=dtype)

    w_ic = p[0, :cell_dim]
    w_fc = p[1, :cell_dim]
    w_oc = p[2, :cell_dim]
    i_t = torch.sigmoid(i_part + w_ic * c_prev)
    f_t = torch.sigmoid(f_part + w_fc * c_prev)
    tanh_c_part = torch.tanh(c_part)
    c_t = f_t * f_scale * c_prev + i_t * i_scale * tanh_c_part
    o_t = torch.sigmoid(o_part + w_oc * c_t)
    tanh_c_t = torch.tanh(c_t)

    i_t_deriv = i_t * (1.0 - i_t)
    f_t_deriv = f_t * (1.0 - f_t)
    c_part_deriv = 1.0 - tanh_c_part * tanh_c_part
    o_t_deriv = o_t * (1.0 - o_t)
    c_t_deriv = 1.0 - tanh_c_t * tanh_c_t

    active = torch.stack([dsi[row, :cell_dim] < sr[row] * count for row in range(5)])
    repair = torch.stack([torch.where(active[row], sr[row + 5], torch.zeros((), dtype=dtype)) for row in range(5)])
    i_t_self_repair, f_t_self_repair, c_part_self_repair, o_t_self_repair, c_t_self_repair = repair

    dc_t_out = od[:, :cell_dim]
    dm_t = od[:, cell_dim:2 * cell_dim]
    dtanh_c_t = o_t * o_scale * dm_t
    do_t = o_scale * tanh_c_t * dm_t
    do_t_input = o_t_deriv * do_t - (2.0 * o_t - 1.0) * o_t_self_repair
    dc_t = c_t_deriv * dtanh_c_t + dc_t_out + do_t_input * w_oc - tanh_c_t * c_t_self_repair
    dtanh_c_part = i_t * i_scale * dc_t
    df_t = dc_t * f_scale * c_prev
    df_t_input = df_t * f_t_deriv - (2.0 * f_t - 1.0) * f_t_self_repair
    di_t = dc_t * i_scale * tanh_c_part
    di_t_input = di_t * i_t_deriv - (2.0 * i_t - 1.0) * i_t_self_repair

    dc_prev = w_ic * di_t_input + w_fc * df_t_input + f_t * f_scale * dc_t
    do_part = do_t_input
    dc_part = c_part_deriv * dtanh_c_part - tanh_c_part * c_part_self_repair
    df_part = df_t_input
    di_part = di_t_input

    input_deriv = input_deriv_seed.detach().cpu().clone()
    input_deriv[:, :cell_dim] = di_part
    input_deriv[:, cell_dim:2 * cell_dim] = df_part
    input_deriv[:, 2 * cell_dim:3 * cell_dim] = dc_part
    input_deriv[:, 3 * cell_dim:4 * cell_dim] = do_part
    input_deriv[:, 4 * cell_dim:5 * cell_dim] = dc_prev

    params_deriv = torch.zeros((3, params.shape[1]), dtype=dtype)
    params_deriv[0, :cell_dim] = (c_prev * di_t_input).sum(dim=0)
    params_deriv[1, :cell_dim] = (c_prev * df_t_input).sum(dim=0)
    params_deriv[2, :cell_dim] = (c_t * do_t_input).sum(dim=0)

    value_sum_out = value_sum_out_seed.detach().cpu().clone()
    deriv_sum_out = deriv_sum_out_seed.detach().cpu().clone()
    value_sums = (i_t.sum(dim=0), f_t.sum(dim=0), tanh_c_part.sum(dim=0), o_t.sum(dim=0), tanh_c_t.sum(dim=0))
    deriv_sums = (
        i_t_deriv.sum(dim=0),
        f_t_deriv.sum(dim=0),
        c_part_deriv.sum(dim=0),
        o_t_deriv.sum(dim=0),
        c_t_deriv.sum(dim=0),
    )
    for row, values in enumerate(value_sums):
        value_sum_out[row, :cell_dim] += values.to(value_sum_out.dtype)
    for row, values in enumerate(deriv_sums):
        deriv_sum_out[row, :cell_dim] += values.to(deriv_sum_out.dtype)

    self_repair_sum_out = torch.zeros((5, cell_dim), dtype=dtype)
    for row in range(5):
        self_repair_sum_out[row, :cell_dim] = torch.where(
            active[row],
            torch.full((cell_dim,), input_tensor.shape[0], dtype=dtype),
            torch.zeros((cell_dim,), dtype=dtype),
        )

    return {
        "input_deriv": input_deriv,
        "params_deriv": params_deriv[:, :cell_dim],
        "value_sum_out": value_sum_out[:, :cell_dim],
        "deriv_sum_out": deriv_sum_out[:, :cell_dim],
        "self_repair_sum_out": self_repair_sum_out,
    }


def _run_forward_case(lib: ctypes.CDLL, *, dtype: torch.dtype, rows: int, cell_dim: int, dropout_dim: int, stride_pad: int, label: str) -> list[dict[str, object]]:
    input_cols = 5 * cell_dim + dropout_dim
    input_tensor = _make_matrix(rows, input_cols, input_cols + stride_pad, dtype)
    params = _make_matrix(3, cell_dim, cell_dim + stride_pad, dtype)
    out = _make_matrix(rows, 2 * cell_dim, 2 * cell_dim + stride_pad, dtype, fill_zero=True)
    fn = lib.triton_lstm_nonlinearity_f32 if dtype == torch.float32 else lib.triton_lstm_nonlinearity_f64
    fn(
        _ptr(input_tensor),
        input_tensor.stride(0),
        _ptr(params),
        params.stride(0),
        out.stride(0),
        cell_dim,
        int(dropout_dim != 0),
        rows,
        _ptr(out),
        None,
    )
    torch.musa.synchronize()
    ref = _forward_ref(input_tensor, params, cell_dim=cell_dim, have_dropout_mask=bool(dropout_dim)).to("musa")
    atol = 2e-4 if dtype == torch.float32 else 1e-8
    rtol = 2e-4 if dtype == torch.float32 else 1e-8
    return [_check(label, ref, out[:, :2 * cell_dim], atol, rtol)]


def _run_backward_case(lib: ctypes.CDLL, *, dtype: torch.dtype, rows: int, cell_dim: int, dropout_dim: int, stride_pad: int, label: str) -> list[dict[str, object]]:
    input_cols = 5 * cell_dim + dropout_dim
    output_cols = 2 * cell_dim
    input_tensor = _make_matrix(rows, input_cols, input_cols + stride_pad, dtype)
    params = _make_matrix(3, cell_dim, cell_dim + stride_pad, dtype)
    output_deriv = _make_matrix(rows, output_cols, output_cols + stride_pad, dtype)
    deriv_sum_in = _make_matrix(5, cell_dim, cell_dim + stride_pad, torch.float64)
    self_repair_config = torch.rand(10, dtype=dtype, device="musa") * 0.2
    input_deriv = _make_matrix(rows, input_cols, input_cols + stride_pad, dtype)
    params_deriv = _make_matrix(3, cell_dim, cell_dim + stride_pad, dtype)
    value_sum_out = _make_matrix(5, cell_dim, cell_dim + stride_pad, torch.float64)
    deriv_sum_out = _make_matrix(5, cell_dim, cell_dim + stride_pad, torch.float64)
    self_repair_sum_out = _make_matrix(5, cell_dim, cell_dim + stride_pad, dtype)

    ref = _backward_ref(
        input_tensor,
        params,
        output_deriv,
        deriv_sum_in,
        self_repair_config,
        input_deriv,
        value_sum_out,
        deriv_sum_out,
        cell_dim=cell_dim,
        have_dropout_mask=bool(dropout_dim),
        count=3.5,
    )

    fn = lib.triton_diff_lstm_nonlinearity_f32 if dtype == torch.float32 else lib.triton_diff_lstm_nonlinearity_f64
    fn(
        cell_dim,
        int(dropout_dim != 0),
        rows,
        _ptr(input_tensor),
        input_tensor.stride(0),
        _ptr(params),
        params.stride(0),
        _ptr(output_deriv),
        output_deriv.stride(0),
        _ptr(deriv_sum_in),
        deriv_sum_in.stride(0),
        _ptr(self_repair_config),
        ctypes.c_double(3.5),
        _ptr(input_deriv),
        input_deriv.stride(0),
        _ptr(params_deriv),
        params_deriv.stride(0),
        _ptr(value_sum_out),
        value_sum_out.stride(0),
        _ptr(deriv_sum_out),
        deriv_sum_out.stride(0),
        _ptr(self_repair_sum_out),
        self_repair_sum_out.stride(0),
        None,
    )
    torch.musa.synchronize()

    atol = 5e-4 if dtype == torch.float32 else 1e-7
    rtol = 5e-4 if dtype == torch.float32 else 1e-7
    checks = [
        _check(f"{label}_input_deriv", ref["input_deriv"].to("musa"), input_deriv[:, :input_cols], atol, rtol),
        _check(f"{label}_params_deriv", ref["params_deriv"].to("musa"), params_deriv[:, :cell_dim], atol, rtol),
        _check(f"{label}_value_sum_out", ref["value_sum_out"].to("musa"), value_sum_out[:, :cell_dim], atol, rtol),
        _check(f"{label}_deriv_sum_out", ref["deriv_sum_out"].to("musa"), deriv_sum_out[:, :cell_dim], atol, rtol),
        _check(f"{label}_self_repair_sum_out", ref["self_repair_sum_out"].to("musa"), self_repair_sum_out[:, :cell_dim], atol, rtol),
    ]
    return checks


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
    torch.manual_seed(20260522)
    results: list[dict[str, object]] = []
    results.extend(_run_forward_case(lib, dtype=torch.float32, rows=5, cell_dim=7, dropout_dim=0, stride_pad=2, label="forward_f32_basic"))
    results.extend(_run_forward_case(lib, dtype=torch.float32, rows=9, cell_dim=17, dropout_dim=3, stride_pad=4, label="forward_f32_dropout"))
    results.extend(_run_forward_case(lib, dtype=torch.float64, rows=3, cell_dim=65, dropout_dim=3, stride_pad=5, label="forward_f64_irregular"))
    results.extend(_run_backward_case(lib, dtype=torch.float32, rows=6, cell_dim=11, dropout_dim=0, stride_pad=3, label="backward_f32_basic"))
    results.extend(_run_backward_case(lib, dtype=torch.float32, rows=7, cell_dim=19, dropout_dim=3, stride_pad=5, label="backward_f32_dropout"))
    results.extend(_run_backward_case(lib, dtype=torch.float64, rows=5, cell_dim=13, dropout_dim=3, stride_pad=4, label="backward_f64_irregular"))
    failed = [item for item in results if not item["passed"]]
    return {
        "status": "passed" if not failed else "failed",
        "passed": len(results) - len(failed),
        "failed": len(failed),
        "cases": results,
        "shared_library": str(SO_PATH),
        "note": "Direct MUSA validation loads the generated AOT shared library and calls all four LSTM C ABI functions via ctypes.",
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
        "lstm",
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
        reason = "direct MUSA LSTM replay failed"

    result = {
        "schema_version": "1.0",
        "platform": "mtt",
        "module": "lstm",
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
