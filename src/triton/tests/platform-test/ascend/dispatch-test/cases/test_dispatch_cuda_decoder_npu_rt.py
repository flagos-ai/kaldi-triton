#!/usr/bin/env python3
"""cuda_decoder npu_rt A/B test: triton_cuda_decoder.so (3-layer npu_rt) vs
direct JIT kernel launches.

Method:
  1. Replay the module-spec warmup launches through a recording proxy so we
     capture (grid, positional args, constexpr kwargs) for each of the 29
     kernel variants.  The warmups share one workspace (same as the 4-layer
     bridge's _warmup_and_record), so the launches are known-safe.
  2. Call the corresponding ABI function of the npu_rt .so on workspace A.
  3. Replay the captured JIT launch on workspace B (identical contents).
  4. Compare every workspace tensor bit-exactly.

Any ABI-layer defect (arg order, pointer/scalar type, grid formula, variant
selection, hashmap double-pointer handling) makes the two runs diverge.

Usage (dispatch-test framework runs this automatically):
  python3 cases/test_dispatch_cuda_decoder_npu_rt.py \
      [path/to/triton_cuda_decoder.so]
"""

import ctypes
import re
import sys
from pathlib import Path

import torch

TRITON_ROOT = Path(__file__).resolve().parents[5]  # cases -> ... -> tests -> triton
sys.path.insert(0, str(TRITON_ROOT))
sys.path.insert(0, str(TRITON_ROOT / "aot" / "ascend"))

import npu_rt_module_specs as S  # noqa: E402

SO_PATH = (sys.argv[1] if len(sys.argv) > 1 else
           str(TRITON_ROOT / "generated" / "cudadecoder" /
               "triton_cuda_decoder.so"))

_CTYPE_MAP = {
    "int32_t": ctypes.c_int32, "int": ctypes.c_int32,
    "int64_t": ctypes.c_int64, "float": ctypes.c_float, "bool": ctypes.c_bool,
    "void*": ctypes.c_void_p, "uint8_t*": ctypes.c_void_p,
    "int8_t*": ctypes.c_void_p, "int32_t*": ctypes.c_void_p,
    "int64_t*": ctypes.c_void_p, "float*": ctypes.c_void_p,
    "double*": ctypes.c_void_p, "CUstream": ctypes.c_void_p,
}


def parse_header():
    header = (Path(S.__file__).resolve().parent / "header_templates" /
              "cudadecoder" / "triton_cuda_decoder.h").read_text(
                  encoding="utf-8")
    out = {}
    for match in re.finditer(
            r"void\s+(triton_decoder_\w+)\s*\((.*?)\)\s*;", header,
            re.DOTALL):
        name = match.group(1)
        if name.endswith("_init"):
            continue
        params = []
        for item in " ".join(match.group(2).split()).split(","):
            item = item.strip()
            if item:
                ctype, pname = item.rsplit(" ", 1)
                params.append((ctype, pname))
        out[name[len("triton_decoder_"):]] = params
    return out


class Proxy:
    """Records launches made by the spec warmup functions."""

    def __init__(self, real):
        self.real = real
        self.calls = []

    def __getitem__(self, grid):
        proxy = self

        def call(*args, **kwargs):
            proxy.calls.append((grid, args, kwargs))
            return proxy.real[grid](*args, **kwargs)
        return call


def record_variants():
    """Run every warmup through a proxy; return {(vidx): (grid,args,kwargs,fn)}."""
    real_cls = S._DecWs
    holder = {}

    class SharedWs:
        def __init__(self):
            if "ws" not in holder:
                holder["ws"] = real_cls()
            object.__setattr__(self, "_inner", holder["ws"])

        def __getattr__(self, name):
            return getattr(self._inner, name)

    S._DecWs = SharedWs
    recorded = {}
    try:
        for idx, (jit_fn, entry, suffix, constants, warmup, sig_key) in \
                enumerate(S._DEC_VARIANTS):
            proxy = Proxy(jit_fn)
            warmup(proxy, constants)
            torch.npu.synchronize()
            if len(proxy.calls) != 1:
                raise RuntimeError(
                    f"variant {idx} ({entry}_{suffix}): "
                    f"{len(proxy.calls)} launches recorded")
            grid, args, kwargs = proxy.calls[0]
            recorded[idx] = (grid, args, kwargs, jit_fn, constants)
    finally:
        S._DecWs = real_cls
    return holder["ws"], recorded


def ws_get(ws, key):
    if "[" in key:
        base, i = key[:-1].split("[")
        return getattr(ws, base)[int(i)]
    return getattr(ws, key)


def snapshot(ws):
    """Fresh workspace with contents copied from ws (views stay views)."""
    ws2 = type(ws)()
    for name, value in tensor_attrs(ws):
        ws_get(ws2, name).copy_(value)
    return ws2


def tensor_attrs(ws):
    """All tensors in the workspace, including tensors inside lists."""
    out = []
    for name, value in vars(ws).items():
        if isinstance(value, torch.Tensor):
            out.append((name, value))
        elif isinstance(value, (list, tuple)):
            for i, item in enumerate(value):
                if isinstance(item, torch.Tensor):
                    out.append((f"{name}[{i}]", item))
    return out


def bits_equal(ta, tb):
    """Bit-exact compare (NaN != NaN makes torch.equal lie on dtype views)."""
    a = ta.detach().cpu().contiguous()
    b = tb.detach().cpu().contiguous()
    return a.view(torch.uint8).equal(b.view(torch.uint8))


def runtime_arg_names(jit_fn, constants):
    return [n for n in jit_fn.arg_names if n not in constants]


def select_params(abi_name, vidx):
    """Values for ABI-only (grid / variant-select) parameters."""
    p = {}
    if abi_name == "init_decoding_on_device":
        p["max_main_q_end"] = 5  # matches recorded warmup grid (5, nlanes)
    if abi_name == "concatenate_lanes_data":
        p["elem_words"] = 1 if vidx == 6 else 2
    if abi_name in ("get_best_cost_step1", "get_best_cost_step2"):
        p["use_final_probs"] = (vidx in (9, 11))
    if abi_name == "compute_costs_histogram":
        p["use_aux_q"] = (vidx == 14)
    if abi_name in ("post_expand", "expand_arcs"):
        p["is_emitting"] = (vidx in (17, 21))
    return p


def build_abi_values(params, kargs, kanames, extra):
    """Walk ABI params in order, pulling values from captured kernel args."""
    values = []
    ki = 0
    for ctype, pname in params:
        if ctype == "CUstream":
            values.append(0)
            continue
        if pname in extra:
            values.append(extra[pname])
            continue
        kaname = kanames[ki]
        arg = kargs[ki]
        if kaname == "hashmap_values_i32":
            # kernel takes i32 + i64 views of the same buffer back-to-back
            values.append(arg.data_ptr())
            ki += 2
        else:
            if isinstance(arg, torch.Tensor):
                values.append(arg.data_ptr())
            else:
                values.append(arg)
            ki += 1
    return values


def map_tensors(args, tmap):
    return [tmap[id(a)] if isinstance(a, torch.Tensor) else a for a in args]


def main():
    if not torch.npu.is_available():
        raise SystemExit("no NPU device")
    lib = ctypes.CDLL(SO_PATH)
    header_params = parse_header()
    ws_a, recorded = record_variants()

    # ws_b mirrors ws_a; the .so runs on ws_a, the JIT replay on ws_b
    ws_b = snapshot(ws_a)
    tmap = {id(t): ws_get(ws_b, n) for n, t in tensor_attrs(ws_a)}

    passed, failed = 0, 0
    for abi_name, idxs in S._DEC_ABI_VARIANTS.items():
        params = header_params[abi_name]
        fn = getattr(lib, f"triton_decoder_{abi_name}")
        fn.argtypes = [_CTYPE_MAP[c] for c, _ in params]
        for vidx in idxs:
            grid, kargs, kwargs, jit_fn, constants = recorded[vidx]
            kanames = runtime_arg_names(jit_fn, constants)
            if len(kargs) != len(kanames):
                raise RuntimeError(
                    f"{abi_name}[{vidx}]: {len(kargs)} args vs "
                    f"{len(kanames)} runtime arg names")
            extra = select_params(abi_name, vidx)
            values = build_abi_values(params, kargs, kanames, extra)
            # The npu_rt .so launches + syncs the ACL context default stream
            # while torch enqueues the snapshot copies on torch's own stream;
            # sync before the call so both sides see the same inputs.
            torch.npu.synchronize()
            fn(*values)
            # JIT replay on the mirrored workspace
            jit_fn[grid](*map_tensors(kargs, tmap), **kwargs)
            torch.npu.synchronize()

            bad = []
            seen = set()
            for name, ta in tensor_attrs(ws_a):
                key = (ta.data_ptr(), ta.dtype, tuple(ta.shape))
                if key in seen:
                    continue
                seen.add(key)
                tb = ws_get(ws_b, name)
                if not bits_equal(ta, tb):
                    bad.append(name)
            if bad:
                failed += 1
                print(f"[FAIL] {abi_name}[v{vidx}] differing: {sorted(bad)}")
            else:
                passed += 1
                print(f"[PASS] {abi_name}[v{vidx}] "
                      f"({len(kargs)} kernel args, grid={grid})")

    total = passed + failed
    print(f"\ncuda_decoder npu_rt A/B: {passed}/{total} PASS, {failed} FAIL")
    print(f"  .so: {SO_PATH}")
    print(f"  device: {torch.npu.get_device_name(0)}")
    print(f"Results: {passed} passed, {failed} failed")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
