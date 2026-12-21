#!/usr/bin/env python3
"""
Dispatch layer integration tests for Triton LSTM kernels (A5).

Validates the EXACT calling convention used by the float/double dispatch blocks
in cu-kernels.h:

  cuda_lstm_nonlinearity      -> triton_lstm_nonlinearity_f32
  cuda_lstm_nonlinearity      -> triton_lstm_nonlinearity_f64
  cuda_diff_lstm_nonlinearity -> triton_diff_lstm_nonlinearity_f32
  cuda_diff_lstm_nonlinearity -> triton_diff_lstm_nonlinearity_f64
"""

import ctypes
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).parents[5]

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parents[1]))
from aot_loader import compile_so, load_lib

CC_PATH = ROOT / "generated/cudamatrix/triton_lstm.cc"

ATOL = 1e-4
RTOL = 1e-3

PASS = 0
FAIL = 0
FAILURES = []


def _setup_lib(lib):
    VP = ctypes.c_void_p
    I = ctypes.c_int
    D = ctypes.c_double

    lib.triton_lstm_nonlinearity_f32.restype = None
    lib.triton_lstm_nonlinearity_f32.argtypes = [
        VP, I, VP, I, I, I, I, I, VP
    ]
    lib.triton_lstm_nonlinearity_f64.restype = None
    lib.triton_lstm_nonlinearity_f64.argtypes = [
        VP, I, VP, I, I, I, I, I, VP
    ]

    lib.triton_diff_lstm_nonlinearity_f32.restype = None
    lib.triton_diff_lstm_nonlinearity_f32.argtypes = [
        I, I, I,
        VP, I,
        VP, I,
        VP, I,
        VP, I,
        VP, D,
        VP, I,
        VP, I,
        VP, I,
        VP, I,
        VP, I,
        VP,
    ]
    lib.triton_diff_lstm_nonlinearity_f64.restype = None
    lib.triton_diff_lstm_nonlinearity_f64.argtypes = [
        I, I, I,
        VP, I,
        VP, I,
        VP, I,
        VP, I,
        VP, D,
        VP, I,
        VP, I,
        VP, I,
        VP, I,
        VP, I,
        VP,
    ]
    return lib


LIB = _setup_lib(load_lib(compile_so(CC_PATH)))


def gptr(t):
    return None if t is None else ctypes.c_void_p(t.data_ptr())


def check(name, ref, got, atol=ATOL, rtol=RTOL):
    global PASS, FAIL
    ref_cpu = ref.cpu()
    got_cpu = got.cpu()
    ok = torch.allclose(ref_cpu.float(), got_cpu.float(), atol=atol, rtol=rtol)
    if ok:
        PASS += 1
        print(f"  PASS  {name}")
    else:
        diff = (ref_cpu.float() - got_cpu.float()).abs()
        msg = f"max_diff={diff.max():.4e} mean_diff={diff.mean():.4e}"
        FAIL += 1
        FAILURES.append(f"{name}: {msg}")
        print(f"  FAIL  {name}: {msg}")


def ref_lstm_forward(input_cpu, params_cpu):
    rows = input_cpu.shape[0]
    cell_dim = params_cpu.shape[1]
    input_cols = input_cpu.shape[1]
    output = torch.empty((rows, 2 * cell_dim), dtype=input_cpu.dtype)
    for r in range(rows):
        i_scale = 1.0 if input_cols == 5 * cell_dim else input_cpu[r, 5 * cell_dim].item()
        f_scale = 1.0 if input_cols == 5 * cell_dim else input_cpu[r, 5 * cell_dim + 1].item()
        o_scale = 1.0 if input_cols == 5 * cell_dim else input_cpu[r, 5 * cell_dim + 2].item()
        for c in range(cell_dim):
            i_part = input_cpu[r, c].item()
            f_part = input_cpu[r, c + cell_dim].item()
            c_part = input_cpu[r, c + 2 * cell_dim].item()
            o_part = input_cpu[r, c + 3 * cell_dim].item()
            c_prev = input_cpu[r, c + 4 * cell_dim].item()
            w_ic = params_cpu[0, c].item()
            w_fc = params_cpu[1, c].item()
            w_oc = params_cpu[2, c].item()
            i_t = 1.0 / (1.0 + torch.exp(torch.tensor(-(i_part + w_ic * c_prev)))).item()
            f_t = 1.0 / (1.0 + torch.exp(torch.tensor(-(f_part + w_fc * c_prev)))).item()
            tanh_c_part = torch.tanh(torch.tensor(c_part)).item()
            c_t = f_t * f_scale * c_prev + i_t * i_scale * tanh_c_part
            o_t = 1.0 / (1.0 + torch.exp(torch.tensor(-(o_part + w_oc * c_t)))).item()
            m_t = o_t * o_scale * torch.tanh(torch.tensor(c_t)).item()
            output[r, c] = c_t
            output[r, c + cell_dim] = m_t
    return output


def ref_lstm_backward(input_cpu, params_cpu, output_deriv_cpu,
                      deriv_sum_in_cpu, self_repair_config_cpu, count):
    rows = input_cpu.shape[0]
    cell_dim = params_cpu.shape[1]
    input_cols = input_cpu.shape[1]
    input_deriv = torch.empty_like(input_cpu)
    params_deriv = torch.zeros_like(params_cpu)
    value_sum_out = torch.zeros((5, cell_dim), dtype=torch.float64)
    deriv_sum_out = torch.zeros((5, cell_dim), dtype=torch.float64)
    self_repair_sum_out = torch.empty((5, cell_dim), dtype=input_cpu.dtype)

    for c in range(cell_dim):
        w_ic = params_cpu[0, c].item()
        w_fc = params_cpu[1, c].item()
        w_oc = params_cpu[2, c].item()
        w_ic_deriv_sum = 0.0
        w_fc_deriv_sum = 0.0
        w_oc_deriv_sum = 0.0
        i_t_self_repair = self_repair_config_cpu[5].item() if deriv_sum_in_cpu[0, c].item() < self_repair_config_cpu[0].item() * count else 0.0
        f_t_self_repair = self_repair_config_cpu[6].item() if deriv_sum_in_cpu[1, c].item() < self_repair_config_cpu[1].item() * count else 0.0
        c_part_self_repair = self_repair_config_cpu[7].item() if deriv_sum_in_cpu[2, c].item() < self_repair_config_cpu[2].item() * count else 0.0
        o_t_self_repair = self_repair_config_cpu[8].item() if deriv_sum_in_cpu[3, c].item() < self_repair_config_cpu[3].item() * count else 0.0
        c_t_self_repair = self_repair_config_cpu[9].item() if deriv_sum_in_cpu[4, c].item() < self_repair_config_cpu[4].item() * count else 0.0

        for r in range(rows):
            i_scale = 1.0 if input_cols == 5 * cell_dim else input_cpu[r, 5 * cell_dim].item()
            f_scale = 1.0 if input_cols == 5 * cell_dim else input_cpu[r, 5 * cell_dim + 1].item()
            o_scale = 1.0 if input_cols == 5 * cell_dim else input_cpu[r, 5 * cell_dim + 2].item()
            i_part = input_cpu[r, c].item()
            f_part = input_cpu[r, c + cell_dim].item()
            c_part = input_cpu[r, c + 2 * cell_dim].item()
            o_part = input_cpu[r, c + 3 * cell_dim].item()
            c_prev = input_cpu[r, c + 4 * cell_dim].item()
            i_t = 1.0 / (1.0 + torch.exp(torch.tensor(-(i_part + w_ic * c_prev)))).item()
            f_t = 1.0 / (1.0 + torch.exp(torch.tensor(-(f_part + w_fc * c_prev)))).item()
            tanh_c_part = torch.tanh(torch.tensor(c_part)).item()
            c_t = f_t * f_scale * c_prev + i_t * i_scale * tanh_c_part
            o_t = 1.0 / (1.0 + torch.exp(torch.tensor(-(o_part + w_oc * c_t)))).item()
            tanh_c_t = torch.tanh(torch.tensor(c_t)).item()

            i_t_deriv = i_t * (1.0 - i_t)
            f_t_deriv = f_t * (1.0 - f_t)
            c_part_deriv = 1.0 - tanh_c_part * tanh_c_part
            o_t_deriv = o_t * (1.0 - o_t)
            c_t_deriv = 1.0 - tanh_c_t * tanh_c_t

            value_sum_out[0, c] += i_t
            value_sum_out[1, c] += f_t
            value_sum_out[2, c] += tanh_c_part
            value_sum_out[3, c] += o_t
            value_sum_out[4, c] += tanh_c_t
            deriv_sum_out[0, c] += i_t_deriv
            deriv_sum_out[1, c] += f_t_deriv
            deriv_sum_out[2, c] += c_part_deriv
            deriv_sum_out[3, c] += o_t_deriv
            deriv_sum_out[4, c] += c_t_deriv

            dc_t_out = output_deriv_cpu[r, c].item()
            dm_t = output_deriv_cpu[r, c + cell_dim].item()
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
            input_deriv[r, c] = di_t_input
            input_deriv[r, c + cell_dim] = df_t_input
            input_deriv[r, c + 2 * cell_dim] = c_part_deriv * dtanh_c_part - tanh_c_part * c_part_self_repair
            input_deriv[r, c + 3 * cell_dim] = do_t_input
            input_deriv[r, c + 4 * cell_dim] = dc_prev

        params_deriv[0, c] = w_ic_deriv_sum
        params_deriv[1, c] = w_fc_deriv_sum
        params_deriv[2, c] = w_oc_deriv_sum
        self_repair_sum_out[0, c] = rows if i_t_self_repair != 0.0 else 0.0
        self_repair_sum_out[1, c] = rows if f_t_self_repair != 0.0 else 0.0
        self_repair_sum_out[2, c] = rows if c_part_self_repair != 0.0 else 0.0
        self_repair_sum_out[3, c] = rows if o_t_self_repair != 0.0 else 0.0
        self_repair_sum_out[4, c] = rows if c_t_self_repair != 0.0 else 0.0
    return input_deriv, params_deriv, value_sum_out, deriv_sum_out, self_repair_sum_out


def test_forward():
    print("\n[cuda_lstm_nonlinearity -> triton_lstm_nonlinearity_f32/f64]")

    def run(rows, cell_dim, dropout_dim, seed, dtype, fn_name):
        torch.manual_seed(seed)
        input_t = torch.randn(rows, 5 * cell_dim + dropout_dim, device="cuda", dtype=dtype)
        params_t = torch.randn(3, cell_dim, device="cuda", dtype=dtype)
        out_t = torch.empty(rows, 2 * cell_dim, device="cuda", dtype=dtype)
        getattr(LIB, fn_name)(
            gptr(input_t), input_t.stride(0),
            gptr(params_t), params_t.stride(0),
            out_t.stride(0), cell_dim, 1 if dropout_dim else 0, rows,
            gptr(out_t), None,
        )
        torch.cuda.synchronize()
        ref = ref_lstm_forward(input_t.cpu(), params_t.cpu())
        suffix = "f32" if dtype == torch.float32 else "f64"
        check(f"forward_{suffix}_r{rows}_c{cell_dim}_d{dropout_dim}", ref, out_t, atol=1e-6 if dtype == torch.float64 else ATOL, rtol=1e-5 if dtype == torch.float64 else RTOL)

    for rows, cell_dim, dropout_dim, seed in [(5, 7, 0, 101), (9, 17, 3, 202), (3, 65, 3, 303)]:
        run(rows, cell_dim, dropout_dim, seed, torch.float32, "triton_lstm_nonlinearity_f32")
        run(rows, cell_dim, dropout_dim, seed, torch.float64, "triton_lstm_nonlinearity_f64")


def test_backward():
    print("\n[cuda_diff_lstm_nonlinearity -> triton_diff_lstm_nonlinearity_f32/f64]")

    def run(rows, cell_dim, dropout_dim, seed, dtype, fn_name):
        torch.manual_seed(seed)
        input_t = torch.randn(rows, 5 * cell_dim + dropout_dim, device="cuda", dtype=dtype)
        params_t = torch.randn(3, cell_dim, device="cuda", dtype=dtype)
        output_deriv_t = torch.randn(rows, 2 * cell_dim, device="cuda", dtype=dtype)
        deriv_sum_in_t = torch.randn(5, cell_dim, device="cuda", dtype=torch.float64)
        self_repair_config_t = torch.randn(10, device="cuda", dtype=dtype)
        count = 3.5

        input_deriv_t = torch.empty_like(input_t)
        params_deriv_t = torch.full((3, cell_dim), 9.0, device="cuda", dtype=dtype)
        value_sum_out_t = torch.randn(5, cell_dim, device="cuda", dtype=torch.float64)
        deriv_sum_out_t = torch.randn(5, cell_dim, device="cuda", dtype=torch.float64)
        self_repair_sum_out_t = torch.empty(5, cell_dim, device="cuda", dtype=dtype)

        value_base = value_sum_out_t.cpu().clone()
        deriv_base = deriv_sum_out_t.cpu().clone()
        ref_id, ref_pd, ref_vs, ref_ds, ref_sr = ref_lstm_backward(
            input_t.cpu(), params_t.cpu(), output_deriv_t.cpu(),
            deriv_sum_in_t.cpu(), self_repair_config_t.cpu(), count
        )

        getattr(LIB, fn_name)(
            cell_dim, 1 if dropout_dim else 0, rows,
            gptr(input_t), input_t.stride(0),
            gptr(params_t), params_t.stride(0),
            gptr(output_deriv_t), output_deriv_t.stride(0),
            gptr(deriv_sum_in_t), deriv_sum_in_t.stride(0),
            gptr(self_repair_config_t), ctypes.c_double(count),
            gptr(input_deriv_t), input_deriv_t.stride(0),
            gptr(params_deriv_t), params_deriv_t.stride(0),
            gptr(value_sum_out_t), value_sum_out_t.stride(0),
            gptr(deriv_sum_out_t), deriv_sum_out_t.stride(0),
            gptr(self_repair_sum_out_t), self_repair_sum_out_t.stride(0),
            None,
        )
        torch.cuda.synchronize()

        suffix = "f32" if dtype == torch.float32 else "f64"
        atol = 1e-6 if dtype == torch.float64 else ATOL
        rtol = 1e-5 if dtype == torch.float64 else RTOL
        check(
            f"backward_input_deriv_{suffix}_r{rows}_c{cell_dim}_d{dropout_dim}",
            ref_id[:, : 5 * cell_dim],
            input_deriv_t[:, : 5 * cell_dim],
            atol=atol,
            rtol=rtol,
        )
        check(f"backward_params_deriv_{suffix}_r{rows}_c{cell_dim}_d{dropout_dim}", ref_pd, params_deriv_t, atol=atol, rtol=rtol)
        stats_atol = 1e-8 if dtype == torch.float64 else 1e-6
        stats_rtol = 1e-6 if dtype == torch.float64 else 1e-5
        check(f"backward_value_sum_{suffix}_r{rows}_c{cell_dim}_d{dropout_dim}", value_base + ref_vs, value_sum_out_t, atol=stats_atol, rtol=stats_rtol)
        check(f"backward_deriv_sum_{suffix}_r{rows}_c{cell_dim}_d{dropout_dim}", deriv_base + ref_ds, deriv_sum_out_t, atol=stats_atol, rtol=stats_rtol)
        check(f"backward_self_repair_sum_{suffix}_r{rows}_c{cell_dim}_d{dropout_dim}", ref_sr, self_repair_sum_out_t, atol=atol, rtol=rtol)

        getattr(LIB, fn_name)(
            cell_dim, 1 if dropout_dim else 0, rows,
            gptr(input_t), input_t.stride(0),
            gptr(params_t), params_t.stride(0),
            gptr(output_deriv_t), output_deriv_t.stride(0),
            gptr(deriv_sum_in_t), deriv_sum_in_t.stride(0),
            gptr(self_repair_config_t), ctypes.c_double(count),
            None, 0,
            None, 0,
            None, 0,
            None, 0,
            None, 0,
            None,
        )
        torch.cuda.synchronize()
        PASS_case(f"backward_null_outputs_no_crash_{suffix}")

    for rows, cell_dim, dropout_dim, seed in [(6, 11, 0, 404), (7, 19, 3, 505)]:
        run(rows, cell_dim, dropout_dim, seed, torch.float32, "triton_diff_lstm_nonlinearity_f32")
        run(rows, cell_dim, dropout_dim, seed, torch.float64, "triton_diff_lstm_nonlinearity_f64")


def PASS_case(name):
    global PASS
    PASS += 1
    print(f"  PASS  {name}")


if __name__ == "__main__":
    print("LSTM dispatch integration tests (A5)")
    test_forward()
    test_backward()
    print("\nResults: {} passed, {} failed".format(PASS, FAIL))
    if FAILURES:
        print("\nFailed tests:")
        for item in FAILURES:
            print(" -", item)
    raise SystemExit(1 if FAIL else 0)
