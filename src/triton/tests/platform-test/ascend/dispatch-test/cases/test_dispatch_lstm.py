#!/usr/bin/env python3
"""Dispatch-test case for cudamatrix/lstm on Ascend NPU."""

from __future__ import annotations

import ctypes
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch_npu  # noqa: F401


ROOT = Path(__file__).resolve().parents[7]
TRITON_ROOT = ROOT / "src" / "triton"
GENERATED_DIR = TRITON_ROOT / "generated" / "cudamatrix"
GEN_SO = GENERATED_DIR / "triton_lstm.so"
MANIFEST_PATH = GENERATED_DIR / "triton_lstm_npu_rt.json"
BASELINE_DIR = TRITON_ROOT / "tests" / "kernel-test" / "cuda-baseline" / "lstm_cuda"
METADATA_PATH = BASELINE_DIR / "metadata.json"
TENSORS_PATH = BASELINE_DIR / "tensors.npz"

# npu_rt sidecar entry names are the kernel JIT function names.  The f64 ABI
# entry points still exist in triton_lstm.so (host_fn conversion), but the
# f64 fallback has no separate npubin entries in the sidecar.
EXPECTED_KERNELS = {
    "lstm_nonlinearity_kernel_f32",
    "diff_lstm_nonlinearity_kernel_f32_stats_f32",
}

DEVICE = "npu"
PASS = 0
FAIL = 0
FAILURES: list[str] = []


def _record_pass(name: str) -> None:
    global PASS
    PASS += 1
    print(f"  PASS  {name}")


def _record_fail(name: str, detail: str) -> None:
    global FAIL
    FAIL += 1
    msg = f"{name}: {detail}"
    FAILURES.append(msg)
    print(f"  FAIL  {msg}")


def _load_lib() -> ctypes.CDLL:
    if not GEN_SO.exists():
        raise FileNotFoundError(f"missing shared library: {GEN_SO}")
    lib = ctypes.CDLL(str(GEN_SO), mode=ctypes.RTLD_GLOBAL)
    vp = ctypes.c_void_p
    i = ctypes.c_int
    d = ctypes.c_double
    lib.triton_lstm_nonlinearity_f32.restype = None
    lib.triton_lstm_nonlinearity_f32.argtypes = [vp, i, vp, i, i, i, i, i, vp, vp]
    lib.triton_lstm_nonlinearity_f64.restype = None
    lib.triton_lstm_nonlinearity_f64.argtypes = [vp, i, vp, i, i, i, i, i, vp, vp]
    lib.triton_diff_lstm_nonlinearity_f32.restype = None
    lib.triton_diff_lstm_nonlinearity_f32.argtypes = [
        i, i, i, vp, i, vp, i, vp, i, vp, i, vp, d,
        vp, i, vp, i, vp, i, vp, i, vp, i, vp,
    ]
    lib.triton_diff_lstm_nonlinearity_f64.restype = None
    lib.triton_diff_lstm_nonlinearity_f64.argtypes = [
        i, i, i, vp, i, vp, i, vp, i, vp, i, vp, d,
        vp, i, vp, i, vp, i, vp, i, vp, i, vp,
    ]
    return lib


def _ptr(tensor: torch.Tensor | None) -> ctypes.c_void_p | None:
    return None if tensor is None else ctypes.c_void_p(tensor.data_ptr())



def _check_manifest() -> dict[str, Any] | None:
    print("\n[manifest_integrity]")
    if not MANIFEST_PATH.exists():
        _record_fail("manifest_exists", f"missing: {MANIFEST_PATH}")
        return None
    try:
        payload = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    except Exception as exc:
        _record_fail("manifest_parse", str(exc))
        return None

    # 3-layer npu_rt sidecar: kernels is a list of variant records keyed by
    # entry_name; npubins are embedded in the module .so (no per-kernel
    # launcher cache paths, no bridge artifacts.primary contract).
    kernels = payload.get("kernels", [])
    if isinstance(kernels, list):
        entry_names = {k.get("entry_name") for k in kernels}
    else:
        entry_names = set(kernels)
    missing = sorted(EXPECTED_KERNELS.difference(entry_names))
    if missing:
        _record_fail("manifest_kernel_set", f"missing kernels: {missing}")
    else:
        _record_pass("manifest_kernel_set")

    if payload.get("module") != "lstm":
        _record_fail("manifest_module", f"got={payload.get('module')!r}")
    else:
        _record_pass("manifest_module")

    if payload.get("kind") != "triton-npu-rt-manifest":
        _record_fail("manifest_kind", f"got={payload.get('kind')!r}")
    else:
        _record_pass("manifest_kind")

    if not GEN_SO.exists():
        _record_fail("manifest_module_so", f"3-layer npu_rt .so missing: {GEN_SO}")
    else:
        _record_pass("manifest_module_so")

    for name in sorted(EXPECTED_KERNELS):
        if name in entry_names:
            _record_pass(f"manifest_{name}")
        else:
            _record_fail(f"manifest_{name}", "missing entry_name")
    return payload


def _dtype(name: str) -> torch.dtype:
    if name == "float32":
        return torch.float32
    if name == "float64":
        return torch.float64
    raise ValueError(name)


def _to_tensor(array: np.ndarray, *, dtype: str) -> torch.Tensor:
    return torch.from_numpy(array).to(device=DEVICE, dtype=_dtype(dtype)).clone()


def _make_strided_tensor(array: np.ndarray, *, rows: int, cols: int, stride: int, dtype: str) -> torch.Tensor:
    target = _dtype(dtype)
    storage = torch.zeros(rows * stride, device=DEVICE, dtype=target)
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
    src = torch.from_numpy(array).to(device=DEVICE, dtype=target)
    view.copy_(src)
    return view


def _check(name: str, ref: torch.Tensor, got: torch.Tensor, *, atol: float, rtol: float) -> None:
    ref_cpu = ref.cpu()
    got_cpu = got.cpu()
    if got_cpu.dtype != ref_cpu.dtype:
        got_cpu = got_cpu.to(ref_cpu.dtype)
    ok = torch.allclose(ref_cpu, got_cpu, atol=atol, rtol=rtol)
    if ok:
        _record_pass(name)
        return
    diff = (ref_cpu - got_cpu).abs()
    _record_fail(name, f"max_diff={diff.max().item():.4e} mean_diff={diff.mean().item():.4e}")


def _run_forward_case(lib: ctypes.CDLL, tensors: np.lib.npyio.NpzFile, case: dict[str, Any]) -> None:
    cid = str(case["id"])
    dtype = str(case["dtype"])
    fn = lib.triton_lstm_nonlinearity_f32 if dtype == "float32" else lib.triton_lstm_nonlinearity_f64
    rows = int(case["rows"])
    cell_dim = int(case["cell_dim"])
    input_cols = 5 * cell_dim + int(case["dropout_dim"])
    input_t = _make_strided_tensor(
        tensors[f"case::{cid}::input"],
        rows=rows,
        cols=input_cols,
        stride=int(case["input_stride"]),
        dtype=dtype,
    )
    params_t = _make_strided_tensor(
        tensors[f"case::{cid}::params"],
        rows=3,
        cols=cell_dim,
        stride=int(case["params_stride"]),
        dtype=dtype,
    )
    out_t = torch.as_strided(
        torch.zeros(rows * int(case["out_stride"]), device=DEVICE, dtype=input_t.dtype),
        (rows, 2 * cell_dim),
        (int(case["out_stride"]), 1),
    )
    fn(
        _ptr(input_t),
        int(case["input_stride"]),
        _ptr(params_t),
        int(case["params_stride"]),
        int(case["out_stride"]),
        cell_dim,
        1 if int(case["dropout_dim"]) else 0,
        rows,
        _ptr(out_t),
        None,
    )
    torch.npu.synchronize()
    ref = _to_tensor(tensors[f"case::{cid}::expected::output"], dtype=dtype)
    _check(cid, ref, out_t[:, : ref.shape[1]], atol=float(case["atol"]), rtol=float(case["rtol"]))


def _run_backward_case(lib: ctypes.CDLL, tensors: np.lib.npyio.NpzFile, case: dict[str, Any]) -> None:
    cid = str(case["id"])
    dtype = str(case["dtype"])
    fn = lib.triton_diff_lstm_nonlinearity_f32 if dtype == "float32" else lib.triton_diff_lstm_nonlinearity_f64
    rows = int(case["rows"])
    cell_dim = int(case["cell_dim"])
    input_cols = 5 * cell_dim + int(case["dropout_dim"])
    input_t = _make_strided_tensor(
        tensors[f"case::{cid}::input"],
        rows=rows,
        cols=input_cols,
        stride=int(case["input_stride"]),
        dtype=dtype,
    )
    params_t = _make_strided_tensor(
        tensors[f"case::{cid}::params"],
        rows=3,
        cols=cell_dim,
        stride=int(case["params_stride"]),
        dtype=dtype,
    )
    output_deriv_t = _make_strided_tensor(
        tensors[f"case::{cid}::output_deriv"],
        rows=rows,
        cols=2 * cell_dim,
        stride=int(case["output_deriv_stride"]),
        dtype=dtype,
    )
    deriv_sum_in_t = _make_strided_tensor(
        tensors[f"case::{cid}::deriv_sum_in"],
        rows=5,
        cols=cell_dim,
        stride=int(case["deriv_sum_in_stride"]),
        dtype="float64",
    )
    self_repair_t = _to_tensor(tensors[f"case::{cid}::self_repair_config"], dtype=dtype)
    input_deriv_t = _make_strided_tensor(
        tensors[f"case::{cid}::input_deriv_seed"],
        rows=rows,
        cols=input_cols,
        stride=int(case["input_deriv_stride"]),
        dtype=dtype,
    )
    params_deriv_t = _make_strided_tensor(
        tensors[f"case::{cid}::params_deriv_seed"],
        rows=3,
        cols=cell_dim,
        stride=int(case["params_deriv_stride"]),
        dtype=dtype,
    )
    value_sum_out_t = _make_strided_tensor(
        tensors[f"case::{cid}::value_sum_out_seed"],
        rows=5,
        cols=cell_dim,
        stride=int(case["value_sum_out_stride"]),
        dtype="float64",
    )
    deriv_sum_out_t = _make_strided_tensor(
        tensors[f"case::{cid}::deriv_sum_out_seed"],
        rows=5,
        cols=cell_dim,
        stride=int(case["deriv_sum_out_stride"]),
        dtype="float64",
    )
    self_repair_sum_out_t = _make_strided_tensor(
        tensors[f"case::{cid}::self_repair_sum_out_seed"],
        rows=5,
        cols=cell_dim,
        stride=int(case["self_repair_sum_out_stride"]),
        dtype=dtype,
    )
    fn(
        cell_dim,
        1 if int(case["dropout_dim"]) else 0,
        rows,
        _ptr(input_t),
        int(case["input_stride"]),
        _ptr(params_t),
        int(case["params_stride"]),
        _ptr(output_deriv_t),
        int(case["output_deriv_stride"]),
        _ptr(deriv_sum_in_t),
        int(case["deriv_sum_in_stride"]),
        _ptr(self_repair_t),
        float(case["count"]),
        _ptr(input_deriv_t),
        int(case["input_deriv_stride"]),
        _ptr(params_deriv_t),
        int(case["params_deriv_stride"]),
        _ptr(value_sum_out_t),
        int(case["value_sum_out_stride"]),
        _ptr(deriv_sum_out_t),
        int(case["deriv_sum_out_stride"]),
        _ptr(self_repair_sum_out_t),
        int(case["self_repair_sum_out_stride"]),
        None,
    )
    torch.npu.synchronize()

    refs = {
        "input_deriv": _to_tensor(tensors[f"case::{cid}::expected::input_deriv"], dtype=dtype),
        "params_deriv": _to_tensor(tensors[f"case::{cid}::expected::params_deriv"], dtype=dtype),
        "value_sum_out": _to_tensor(tensors[f"case::{cid}::expected::value_sum_out"], dtype="float64"),
        "deriv_sum_out": _to_tensor(tensors[f"case::{cid}::expected::deriv_sum_out"], dtype="float64"),
        "self_repair_sum_out": _to_tensor(tensors[f"case::{cid}::expected::self_repair_sum_out"], dtype=dtype),
    }
    got = {
        "input_deriv": input_deriv_t[:, : refs["input_deriv"].shape[1]],
        "params_deriv": params_deriv_t[:, : refs["params_deriv"].shape[1]],
        "value_sum_out": value_sum_out_t[:, : refs["value_sum_out"].shape[1]],
        "deriv_sum_out": deriv_sum_out_t[:, : refs["deriv_sum_out"].shape[1]],
        "self_repair_sum_out": self_repair_sum_out_t[:, : refs["self_repair_sum_out"].shape[1]],
    }
    for key, ref in refs.items():
        _check(f"{cid}::{key}", ref, got[key], atol=float(case["atol"]), rtol=float(case["rtol"]))


def main() -> int:
    try:
        if torch.npu.device_count() == 0:
            print("ERROR: NPU not available.")
            return 1
    except Exception as exc:
        print(f"ERROR: {exc}")
        return 1

    _check_manifest()
    if FAIL:
        print(f"\nResults: {PASS}/{PASS + FAIL} passed, {FAIL} failed")
        return 1

    try:
        lib = _load_lib()
        metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
        tensors = np.load(TENSORS_PATH)
    except Exception as exc:
        _record_fail("runtime_load", str(exc))
        print(f"\nResults: {PASS}/{PASS + FAIL} passed, {FAIL} failed")
        return 1

    print("\n[dispatch_lstm_cabi_baseline_replay]")
    for case in metadata["cases"]:
        if case["op"] == "forward":
            _run_forward_case(lib, tensors, case)
        else:
            _run_backward_case(lib, tensors, case)

    print(f"\nResults: {PASS}/{PASS + FAIL} passed, {FAIL} failed")
    if FAILURES:
        print("\nFailures:")
        for item in FAILURES:
            print(f"- {item}")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
