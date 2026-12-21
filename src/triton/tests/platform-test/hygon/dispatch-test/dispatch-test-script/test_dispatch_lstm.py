#!/usr/bin/env python3
"""Hygon dispatch-test module for cudamatrix/lstm."""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import torch


REPO_ROOT = Path(__file__).resolve().parents[7]
TRITON_ROOT = REPO_ROOT / "src" / "triton"
GENERATED = TRITON_ROOT / "generated" / "cudamatrix"
DEFAULT_PYTHON = Path(os.environ.get("KERNEL_TEST_HYGON_PYTHON", sys.executable))

sys.path.insert(0, str(TRITON_ROOT / "tests" / "kernel-test" / "kernel-test-script"))
from operators.lstm import DEFAULT_CASE_SPECS, ensure_cuda, make_case_tensors  # noqa: E402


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


def _ptr(tensor: torch.Tensor | None) -> ctypes.c_void_p | None:
    if tensor is None:
        return None
    return ctypes.c_void_p(tensor.data_ptr())


def _clone_preserve_layout(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.ndim == 0:
        return tensor.clone()
    cloned = torch.empty_strided(tensor.size(), tensor.stride(), dtype=tensor.dtype, device=tensor.device)
    cloned.copy_(tensor)
    return cloned


def _load_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(GENERATED / "triton_lstm.so"), mode=ctypes.RTLD_GLOBAL)
    vp = ctypes.c_void_p
    i32 = ctypes.c_int
    f64 = ctypes.c_double

    lib.triton_lstm_nonlinearity_f32.restype = None
    lib.triton_lstm_nonlinearity_f32.argtypes = [vp, i32, vp, i32, i32, i32, i32, i32, vp, vp]
    lib.triton_lstm_nonlinearity_f64.restype = None
    lib.triton_lstm_nonlinearity_f64.argtypes = [vp, i32, vp, i32, i32, i32, i32, i32, vp, vp]

    lib.triton_diff_lstm_nonlinearity_f32.restype = None
    lib.triton_diff_lstm_nonlinearity_f32.argtypes = [
        i32, i32, i32,
        vp, i32,
        vp, i32,
        vp, i32,
        vp, i32,
        vp, f64,
        vp, i32,
        vp, i32,
        vp, i32,
        vp, i32,
        vp, i32,
        vp,
    ]
    lib.triton_diff_lstm_nonlinearity_f64.restype = None
    lib.triton_diff_lstm_nonlinearity_f64.argtypes = [
        i32, i32, i32,
        vp, i32,
        vp, i32,
        vp, i32,
        vp, i32,
        vp, f64,
        vp, i32,
        vp, i32,
        vp, i32,
        vp, i32,
        vp, i32,
        vp,
    ]
    return lib


def _check(name: str, ref: torch.Tensor, got: torch.Tensor, *, atol: float, rtol: float) -> dict[str, object]:
    ref_cpu = ref.detach().cpu()
    got_cpu = got.detach().cpu()
    compare_ref = ref_cpu.float() if ref_cpu.dtype != torch.float32 else ref_cpu
    compare_got = got_cpu.float() if got_cpu.dtype != torch.float32 else got_cpu
    diff = (compare_ref - compare_got).abs()
    passed = torch.allclose(compare_ref, compare_got, atol=atol, rtol=rtol)
    return {
        "name": name,
        "passed": bool(passed),
        "max_diff": float(diff.max().item()) if diff.numel() else 0.0,
        "mean_diff": float(diff.mean().item()) if diff.numel() else 0.0,
        "atol": atol,
        "rtol": rtol,
    }


def _forward_ref(input_cpu: torch.Tensor, params_cpu: torch.Tensor, cell_dim: int, dropout_dim: int) -> torch.Tensor:
    rows = input_cpu.shape[0]
    out = torch.empty((rows, 2 * cell_dim), dtype=input_cpu.dtype)
    for row in range(rows):
        i_scale = 1.0 if dropout_dim == 0 else input_cpu[row, 5 * cell_dim].item()
        f_scale = 1.0 if dropout_dim == 0 else input_cpu[row, 5 * cell_dim + 1].item()
        o_scale = 1.0 if dropout_dim == 0 else input_cpu[row, 5 * cell_dim + 2].item()
        for col in range(cell_dim):
            i_part = input_cpu[row, col].item()
            f_part = input_cpu[row, col + cell_dim].item()
            c_part = input_cpu[row, col + 2 * cell_dim].item()
            o_part = input_cpu[row, col + 3 * cell_dim].item()
            c_prev = input_cpu[row, col + 4 * cell_dim].item()
            w_ic = params_cpu[0, col].item()
            w_fc = params_cpu[1, col].item()
            w_oc = params_cpu[2, col].item()
            i_t = 1.0 / (1.0 + math.exp(-(i_part + w_ic * c_prev)))
            f_t = 1.0 / (1.0 + math.exp(-(f_part + w_fc * c_prev)))
            tanh_c_part = math.tanh(c_part)
            c_t = f_t * f_scale * c_prev + i_t * i_scale * tanh_c_part
            o_t = 1.0 / (1.0 + math.exp(-(o_part + w_oc * c_t)))
            m_t = o_t * o_scale * math.tanh(c_t)
            out[row, col] = c_t
            out[row, col + cell_dim] = m_t
    return out


def _backward_ref(
    input_cpu: torch.Tensor,
    params_cpu: torch.Tensor,
    output_deriv_cpu: torch.Tensor,
    deriv_sum_in_cpu: torch.Tensor,
    self_repair_config_cpu: torch.Tensor,
    count: float,
    cell_dim: int,
    dropout_dim: int,
) -> dict[str, torch.Tensor]:
    rows = input_cpu.shape[0]
    input_cols = 5 * cell_dim + dropout_dim
    input_deriv = torch.empty((rows, input_cols), dtype=input_cpu.dtype)
    params_deriv = torch.zeros((3, cell_dim), dtype=input_cpu.dtype)
    value_sum_out = torch.zeros((5, cell_dim), dtype=torch.float64)
    deriv_sum_out = torch.zeros((5, cell_dim), dtype=torch.float64)
    self_repair_sum_out = torch.empty((5, cell_dim), dtype=input_cpu.dtype)

    for col in range(cell_dim):
        w_ic = params_cpu[0, col].item()
        w_fc = params_cpu[1, col].item()
        w_oc = params_cpu[2, col].item()
        w_ic_deriv_sum = 0.0
        w_fc_deriv_sum = 0.0
        w_oc_deriv_sum = 0.0
        i_t_self_repair = self_repair_config_cpu[5].item() if deriv_sum_in_cpu[0, col].item() < self_repair_config_cpu[0].item() * count else 0.0
        f_t_self_repair = self_repair_config_cpu[6].item() if deriv_sum_in_cpu[1, col].item() < self_repair_config_cpu[1].item() * count else 0.0
        c_part_self_repair = self_repair_config_cpu[7].item() if deriv_sum_in_cpu[2, col].item() < self_repair_config_cpu[2].item() * count else 0.0
        o_t_self_repair = self_repair_config_cpu[8].item() if deriv_sum_in_cpu[3, col].item() < self_repair_config_cpu[3].item() * count else 0.0
        c_t_self_repair = self_repair_config_cpu[9].item() if deriv_sum_in_cpu[4, col].item() < self_repair_config_cpu[4].item() * count else 0.0

        for row in range(rows):
            i_scale = 1.0 if dropout_dim == 0 else input_cpu[row, 5 * cell_dim].item()
            f_scale = 1.0 if dropout_dim == 0 else input_cpu[row, 5 * cell_dim + 1].item()
            o_scale = 1.0 if dropout_dim == 0 else input_cpu[row, 5 * cell_dim + 2].item()
            i_part = input_cpu[row, col].item()
            f_part = input_cpu[row, col + cell_dim].item()
            c_part = input_cpu[row, col + 2 * cell_dim].item()
            o_part = input_cpu[row, col + 3 * cell_dim].item()
            c_prev = input_cpu[row, col + 4 * cell_dim].item()
            i_t = 1.0 / (1.0 + math.exp(-(i_part + w_ic * c_prev)))
            f_t = 1.0 / (1.0 + math.exp(-(f_part + w_fc * c_prev)))
            tanh_c_part = math.tanh(c_part)
            c_t = f_t * f_scale * c_prev + i_t * i_scale * tanh_c_part
            o_t = 1.0 / (1.0 + math.exp(-(o_part + w_oc * c_t)))
            tanh_c_t = math.tanh(c_t)

            i_t_deriv = i_t * (1.0 - i_t)
            f_t_deriv = f_t * (1.0 - f_t)
            c_part_deriv = 1.0 - tanh_c_part * tanh_c_part
            o_t_deriv = o_t * (1.0 - o_t)
            c_t_deriv = 1.0 - tanh_c_t * tanh_c_t

            value_sum_out[0, col] += i_t
            value_sum_out[1, col] += f_t
            value_sum_out[2, col] += tanh_c_part
            value_sum_out[3, col] += o_t
            value_sum_out[4, col] += tanh_c_t
            deriv_sum_out[0, col] += i_t_deriv
            deriv_sum_out[1, col] += f_t_deriv
            deriv_sum_out[2, col] += c_part_deriv
            deriv_sum_out[3, col] += o_t_deriv
            deriv_sum_out[4, col] += c_t_deriv

            dc_t_out = output_deriv_cpu[row, col].item()
            dm_t = output_deriv_cpu[row, col + cell_dim].item()
            dtanh_c_t = o_t * o_scale * dm_t
            do_t = o_scale * tanh_c_t * dm_t
            do_t_input = o_t_deriv * do_t - (2.0 * o_t - 1.0) * o_t_self_repair
            dc_t = c_t_deriv * dtanh_c_t + dc_t_out + do_t_input * w_oc - tanh_c_t * c_t_self_repair
            dtanh_c_part = i_t * i_scale * dc_t
            df_t = dc_t * f_scale * c_prev
            df_t_input = df_t * f_t_deriv - (2.0 * f_t - 1.0) * f_t_self_repair
            di_t = dc_t * i_scale * tanh_c_part
            di_t_input = di_t * i_t_deriv - (2.0 * i_t - 1.0) * i_t_self_repair

            w_ic_deriv_sum += c_prev * di_t_input
            w_fc_deriv_sum += c_prev * df_t_input
            w_oc_deriv_sum += c_t * do_t_input

            dc_prev = w_ic * di_t_input + w_fc * df_t_input + f_t * f_scale * dc_t
            input_deriv[row, col] = di_t_input
            input_deriv[row, col + cell_dim] = df_t_input
            input_deriv[row, col + 2 * cell_dim] = c_part_deriv * dtanh_c_part - tanh_c_part * c_part_self_repair
            input_deriv[row, col + 3 * cell_dim] = do_t_input
            input_deriv[row, col + 4 * cell_dim] = dc_prev

        params_deriv[0, col] = w_ic_deriv_sum
        params_deriv[1, col] = w_fc_deriv_sum
        params_deriv[2, col] = w_oc_deriv_sum
        self_repair_sum_out[0, col] = rows if i_t_self_repair != 0.0 else 0.0
        self_repair_sum_out[1, col] = rows if f_t_self_repair != 0.0 else 0.0
        self_repair_sum_out[2, col] = rows if c_part_self_repair != 0.0 else 0.0
        self_repair_sum_out[3, col] = rows if o_t_self_repair != 0.0 else 0.0
        self_repair_sum_out[4, col] = rows if c_t_self_repair != 0.0 else 0.0
    return {
        "input_deriv": input_deriv[:, : 5 * cell_dim].contiguous(),
        "params_deriv": params_deriv.contiguous(),
        "value_sum_out": value_sum_out.contiguous(),
        "deriv_sum_out": deriv_sum_out.contiguous(),
        "self_repair_sum_out": self_repair_sum_out.contiguous(),
    }


def _run_forward_case(lib: ctypes.CDLL, spec) -> list[dict[str, object]]:
    tensors = make_case_tensors(spec)
    input_t = tensors["input"]
    params_t = tensors["params"]
    output = torch.empty_strided((spec.rows, 2 * spec.cell_dim), (int(spec.out_stride or 2 * spec.cell_dim), 1), dtype=input_t.dtype, device=input_t.device)
    fn_name = "triton_lstm_nonlinearity_f32" if input_t.dtype == torch.float32 else "triton_lstm_nonlinearity_f64"
    getattr(lib, fn_name)(
        _ptr(input_t),
        input_t.stride(0),
        _ptr(params_t),
        params_t.stride(0),
        output.stride(0),
        spec.cell_dim,
        1 if spec.dropout_dim else 0,
        spec.rows,
        _ptr(output),
        None,
    )
    torch.cuda.synchronize()
    ref = _forward_ref(input_t.cpu(), params_t.cpu(), spec.cell_dim, spec.dropout_dim)
    return [
        _check(
            f"{spec.case_id}_forward",
            ref,
            output[:, : 2 * spec.cell_dim].contiguous(),
            atol=spec.atol,
            rtol=spec.rtol,
        )
    ]


def _run_backward_case(lib: ctypes.CDLL, spec) -> list[dict[str, object]]:
    tensors = make_case_tensors(spec)
    input_t = tensors["input"]
    params_t = tensors["params"]
    output_deriv = tensors["output_deriv"]
    deriv_sum_in = tensors["deriv_sum_in"]
    self_repair_config = tensors["self_repair_config"]
    input_deriv = _clone_preserve_layout(tensors["input_deriv_seed"])
    params_deriv = _clone_preserve_layout(tensors["params_deriv_seed"])
    value_sum_out = _clone_preserve_layout(tensors["value_sum_out_seed"])
    deriv_sum_out = _clone_preserve_layout(tensors["deriv_sum_out_seed"])
    self_repair_sum_out = _clone_preserve_layout(tensors["self_repair_sum_out_seed"])

    value_base = value_sum_out[:, : spec.cell_dim].cpu().clone()
    deriv_base = deriv_sum_out[:, : spec.cell_dim].cpu().clone()
    ref = _backward_ref(
        input_t.cpu(),
        params_t.cpu(),
        output_deriv.cpu(),
        deriv_sum_in.cpu(),
        self_repair_config.cpu(),
        spec.count,
        spec.cell_dim,
        spec.dropout_dim,
    )
    ref["value_sum_out"] = (value_base + ref["value_sum_out"]).contiguous()
    ref["deriv_sum_out"] = (deriv_base + ref["deriv_sum_out"]).contiguous()

    fn_name = "triton_diff_lstm_nonlinearity_f32" if input_t.dtype == torch.float32 else "triton_diff_lstm_nonlinearity_f64"
    getattr(lib, fn_name)(
        spec.cell_dim,
        1 if spec.dropout_dim else 0,
        spec.rows,
        _ptr(input_t),
        input_t.stride(0),
        _ptr(params_t),
        params_t.stride(0),
        _ptr(output_deriv),
        output_deriv.stride(0),
        _ptr(deriv_sum_in),
        deriv_sum_in.stride(0),
        _ptr(self_repair_config),
        ctypes.c_double(spec.count),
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
    torch.cuda.synchronize()

    stats_atol = 1e-8 if input_t.dtype == torch.float64 else 1e-6
    stats_rtol = 1e-6 if input_t.dtype == torch.float64 else 1e-5
    return [
        _check(
            f"{spec.case_id}_input_deriv",
            ref["input_deriv"],
            input_deriv[:, : 5 * spec.cell_dim].contiguous(),
            atol=spec.atol,
            rtol=spec.rtol,
        ),
        _check(
            f"{spec.case_id}_params_deriv",
            ref["params_deriv"],
            params_deriv[:, : spec.cell_dim].contiguous(),
            atol=spec.atol,
            rtol=spec.rtol,
        ),
        _check(
            f"{spec.case_id}_value_sum_out",
            ref["value_sum_out"],
            value_sum_out[:, : spec.cell_dim].contiguous(),
            atol=stats_atol,
            rtol=stats_rtol,
        ),
        _check(
            f"{spec.case_id}_deriv_sum_out",
            ref["deriv_sum_out"],
            deriv_sum_out[:, : spec.cell_dim].contiguous(),
            atol=stats_atol,
            rtol=stats_rtol,
        ),
        _check(
            f"{spec.case_id}_self_repair_sum_out",
            ref["self_repair_sum_out"],
            self_repair_sum_out[:, : spec.cell_dim].contiguous(),
            atol=spec.atol,
            rtol=spec.rtol,
        ),
    ]


def _run_null_output_case(lib: ctypes.CDLL, dtype: torch.dtype) -> dict[str, object]:
    case = next(spec for spec in DEFAULT_CASE_SPECS if spec.op == "backward" and ((dtype == torch.float32 and spec.dtype == "float32") or (dtype == torch.float64 and spec.dtype == "float64")))
    tensors = make_case_tensors(case)
    input_t = tensors["input"]
    params_t = tensors["params"]
    output_deriv = tensors["output_deriv"]
    deriv_sum_in = tensors["deriv_sum_in"]
    self_repair_config = tensors["self_repair_config"]
    fn_name = "triton_diff_lstm_nonlinearity_f32" if dtype == torch.float32 else "triton_diff_lstm_nonlinearity_f64"
    getattr(lib, fn_name)(
        case.cell_dim,
        1 if case.dropout_dim else 0,
        case.rows,
        _ptr(input_t),
        input_t.stride(0),
        _ptr(params_t),
        params_t.stride(0),
        _ptr(output_deriv),
        output_deriv.stride(0),
        _ptr(deriv_sum_in),
        deriv_sum_in.stride(0),
        _ptr(self_repair_config),
        ctypes.c_double(case.count),
        None,
        0,
        None,
        0,
        None,
        0,
        None,
        0,
        None,
        0,
        None,
    )
    torch.cuda.synchronize()
    return {
        "name": f"backward_null_outputs_{'f32' if dtype == torch.float32 else 'f64'}",
        "passed": True,
        "max_diff": 0.0,
        "mean_diff": 0.0,
        "atol": 0.0,
        "rtol": 0.0,
    }


def _run_direct_hygon_cases() -> dict[str, object]:
    ensure_cuda()
    if not torch.cuda.is_available():
        return {"status": "skipped", "passed": 0, "failed": 1, "cases": [], "reason": "Hygon DTK torch.cuda device not available"}

    lib = _load_lib()
    cases: list[dict[str, object]] = []
    for spec in DEFAULT_CASE_SPECS:
        if spec.op == "forward":
            cases.extend(_run_forward_case(lib, spec))
        else:
            cases.extend(_run_backward_case(lib, spec))
    cases.append(_run_null_output_case(lib, torch.float32))
    cases.append(_run_null_output_case(lib, torch.float64))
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

    direct_summary = _run_direct_hygon_cases() if completed.returncode == 0 and torch.cuda.is_available() else {
        "status": "skipped",
        "passed": 0,
        "failed": 1,
        "cases": [],
        "reason": "kernel-test failed or Hygon DTK torch.cuda device not available",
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
        reason = "direct Hygon lstm cases failed"
        failed += int(direct_summary.get("failed", 1))

    result = {
        "schema_version": "1.0",
        "platform": "hygon",
        "module": "lstm",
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
