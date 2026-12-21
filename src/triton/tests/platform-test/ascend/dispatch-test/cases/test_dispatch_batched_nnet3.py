#!/usr/bin/env python3
"""Dispatch-test case: batched_nnet3 via the 3-layer npu_rt .so.

Loads generated/cudadecoder/triton_batched_nnet3.so (pure C-ABI, CANN rt;
built by aot/ascend/compile_npu_rt.py) through the shared triton_aot_loader
and validates all 3 ABI functions against the JIT launcher on identical,
seeded fixtures (A/B).  The derived max_frames argument (computed inside the
generated launcher from the assign-table strides) is exercised implicitly by
the .so path.

Slot-assign tensors carry raw device pointers as int64 payloads, mirroring
the kaldi batched-nnet3 contract (_ASSIGN_STRIDE = 6 int64 per slot).
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import torch
import torch_npu  # noqa: F401

ROOT = Path(__file__).resolve().parents[7]
TRITON_ROOT = ROOT / "src" / "triton"
sys.path.insert(0, str(TRITON_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from kernels.cudadecoder.batched_nnet3 import (  # noqa: E402
    build_batch_with_context_kernel_f32,
    build_batch_with_context_context_flush_kernel_f32,
    save_context_from_batch_kernel_f32,
)

from triton_aot_loader import load_triton_module  # noqa: E402

GENERATED = TRITON_ROOT / "generated" / "cudadecoder"
MANIFEST_PATH = GENERATED / "triton_batched_nnet3_npu_rt.json"
COMPILE_SCRIPT = TRITON_ROOT / "aot" / "ascend" / "compile_npu_rt.py"
COMPILE_ARGS = ["--only", "batched_nnet3"]
EXPECTED_SYMBOLS = [
    "triton_build_batch_with_context_f32",
    "triton_build_batch_with_context_context_flush_f32",
    "triton_save_context_from_batch_f32",
]

DEVICE = "npu"
PASS = 0
FAIL = 0


def _check(name: str, ok: bool, detail: str = "") -> None:
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"  PASS  {name}")
    else:
        FAIL += 1
        print(f"  FAIL  {name}: {detail}")


def _ensure_module():
    if not MANIFEST_PATH.exists() or not (GENERATED / "triton_batched_nnet3.so").exists():
        proc = subprocess.run(
            [sys.executable, str(COMPILE_SCRIPT), *COMPILE_ARGS],
            cwd=str(ROOT), capture_output=True, text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr or proc.stdout or f"compile failed: {proc.returncode}")
    payload = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if payload.get("module") != "batched_nnet3":
        raise RuntimeError(f"manifest module mismatch: {payload.get('module')!r}")
    return payload


def _nnet3_case():
    """One independent fixture set (buffers + slot-assign pointing at them)."""
    input_dim, ivector_dim, batch_size = 64, 32, 2
    total_left, total_right = 4, 3
    total_context = total_left + total_right
    max_frames = 16
    ctx = torch.randn(batch_size * total_context, input_dim, device=DEVICE)
    out = torch.zeros(batch_size * max_frames, input_dim, device=DEVICE)
    ivecs = torch.zeros(batch_size, ivector_dim, device=DEVICE)
    feats = torch.randn(batch_size * 8, input_dim, device=DEVICE)
    s0 = torch.randn(ivector_dim, device=DEVICE)
    s1 = torch.randn(ivector_dim, device=DEVICE)

    def mk(fp, ip, ch, nctx, nnew):
        return torch.tensor([ch, nctx, nnew, fp, ip, 0],
                            dtype=torch.int64, device=DEVICE)

    assign = torch.cat([mk(feats.data_ptr(), s0.data_ptr(), 0, 0, 5),
                        mk((feats[8:]).data_ptr(), s1.data_ptr(), 1, 3, 4)])
    assign_flush = torch.cat([mk(feats.data_ptr(), s0.data_ptr(), 0, 5, 0),
                              mk((feats[8:]).data_ptr(), s1.data_ptr(), 1, 4, 0)])
    return dict(input_dim=input_dim, ivector_dim=ivector_dim,
                batch_size=batch_size, total_left=total_left,
                total_right=total_right, total_context=total_context,
                max_frames=max_frames, ctx=ctx, out=out, ivecs=ivecs,
                feats=feats, s0=s0, s1=s1, assign=assign,
                assign_flush=assign_flush,
                ctx_ch=total_context * input_dim, ctx_fr=input_dim,
                bctx_b=max_frames * input_dim, bctx_f=input_dim,
                feat_fr=input_dim, ivec_ld=ivector_dim)


def _call(mod, sym, *vals):
    torch.npu.synchronize()
    getattr(mod, sym)(*vals)
    torch.npu.synchronize()


def main() -> int:
    _ensure_module()
    mod = load_triton_module("triton_batched_nnet3", subdir="cudadecoder")

    import ctypes
    lib = ctypes.CDLL(str(GENERATED / "triton_batched_nnet3.so"))
    missing = [s for s in EXPECTED_SYMBOLS if not hasattr(lib, s)]
    _check("abi_symbols", not missing, f"missing={missing}")

    grid = (1, 16, 2)

    # --- build_batch_with_context ---
    torch.manual_seed(202)
    cj = _nnet3_case()
    torch.manual_seed(202)
    cs = _nnet3_case()
    build_batch_with_context_kernel_f32[grid](
        cj["assign"], cj["ctx"], cj["out"], cj["ivecs"], cj["batch_size"],
        cj["input_dim"], cj["ivector_dim"], cj["total_left"], cj["ctx_ch"],
        cj["ctx_fr"], cj["bctx_b"], cj["bctx_f"], cj["feat_fr"],
        cj["ivec_ld"], cj["max_frames"], BLOCK_D=128, num_warps=2)
    _call(mod, "triton_build_batch_with_context_f32",
          cs["assign"].data_ptr(), cs["ctx"].data_ptr(), cs["out"].data_ptr(),
          cs["ivecs"].data_ptr(), cs["batch_size"], cs["input_dim"],
          cs["ivector_dim"], cs["total_left"], cs["ctx_ch"], cs["ctx_fr"],
          cs["bctx_b"], cs["bctx_f"], cs["feat_fr"], cs["ivec_ld"], 0)
    _check("build_batch_with_context",
           torch.equal(cj["out"], cs["out"]) and torch.equal(cj["ivecs"], cs["ivecs"]))

    # --- build_batch_with_context_context_flush ---
    torch.manual_seed(203)
    cj = _nnet3_case()
    torch.manual_seed(203)
    cs = _nnet3_case()
    build_batch_with_context_context_flush_kernel_f32[grid](
        cj["assign_flush"], cj["ctx"], cj["out"], cj["ivecs"],
        cj["batch_size"], cj["input_dim"], cj["ivector_dim"],
        cj["total_right"], cj["ctx_ch"], cj["ctx_fr"], cj["bctx_b"],
        cj["bctx_f"], cj["ivec_ld"], cj["max_frames"], BLOCK_D=128,
        num_warps=2)
    _call(mod, "triton_build_batch_with_context_context_flush_f32",
          cs["assign_flush"].data_ptr(), cs["ctx"].data_ptr(),
          cs["out"].data_ptr(), cs["ivecs"].data_ptr(), cs["batch_size"],
          cs["input_dim"], cs["ivector_dim"], cs["total_right"], cs["ctx_ch"],
          cs["ctx_fr"], cs["bctx_b"], cs["bctx_f"], cs["ivec_ld"], 0)
    _check("build_batch_with_context_context_flush",
           torch.equal(cj["out"], cs["out"]) and torch.equal(cj["ivecs"], cs["ivecs"]))

    # --- save_context_from_batch ---
    torch.manual_seed(204)
    cj = _nnet3_case()
    torch.manual_seed(204)
    cs = _nnet3_case()
    save_context_from_batch_kernel_f32[grid](
        cj["assign_flush"], cj["ctx"], cj["out"], cj["batch_size"],
        cj["input_dim"], cj["total_left"], cj["total_right"],
        cj["total_context"], cj["ctx_ch"], cj["ctx_fr"], cj["bctx_b"],
        cj["bctx_f"], cj["max_frames"], BLOCK_D=128, num_warps=2)
    _call(mod, "triton_save_context_from_batch_f32",
          cs["assign_flush"].data_ptr(), cs["ctx"].data_ptr(),
          cs["out"].data_ptr(), cs["batch_size"], cs["input_dim"],
          cs["total_left"], cs["total_right"], cs["total_context"],
          cs["ctx_ch"], cs["ctx_fr"], cs["bctx_b"], cs["bctx_f"], 0)
    _check("save_context_from_batch", torch.equal(cj["ctx"], cs["ctx"]))

    print(f"\nResults: {PASS} passed, {FAIL} failed")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    if torch.npu.device_count() == 0:
        print("ERROR: NPU not available.")
        sys.exit(1)
    raise SystemExit(main())
