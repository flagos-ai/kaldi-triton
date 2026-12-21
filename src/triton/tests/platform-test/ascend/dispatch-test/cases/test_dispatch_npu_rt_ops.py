#!/usr/bin/env python3
"""Dispatch-test case: 3-layer npu_rt native operator suite (13 modules).

Compiles cases/native/test_npu_rt_ops2.cc against CANN into a temp dir and
runs it in two modes:

  1. single process with all 13 module .so loaded together -- covers
     cross-.so symbol interposition and heap-layout shifts (this is what
     exposed the spectral host_fn off-by-one that isolated runs masked);
  2. one isolated process per module.

Aggregated totals across both modes are printed in the dispatch-test
convention: ``Results: N passed, M failed``.

The .so under test are the npu_rt (3-layer, pure C-ABI CANN runtime)
artifacts built by ``aot/ascend/compile_npu_rt.py``; the C++ binary loads
them via dlopen and calls the same triton_* ABI the kaldi dispatch layer
uses.
"""

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

CASES = Path(__file__).resolve().parent
TRITON_ROOT = CASES.parents[4]  # cases -> dispatch-test -> ascend -> platform-test -> tests -> triton
GEN = TRITON_ROOT / "generated"
NATIVE_SRC = CASES / "native" / "test_npu_rt_ops2.cc"

MODULES = [
    ("softmax", GEN / "cudamatrix" / "triton_softmax.so"),
    ("reduction", GEN / "cudamatrix" / "triton_reduction.so"),
    ("compress", GEN / "cudamatrix" / "triton_compress.so"),
    ("copy_ops", GEN / "cudamatrix" / "triton_copy_ops.so"),
    ("mat_copy_ext", GEN / "cudamatrix" / "triton_mat_copy_ext.so"),
    ("vec_rowcol", GEN / "cudamatrix" / "triton_vec_rowcol.so"),
    ("ivector", GEN / "cudafeat" / "triton_ivector.so"),
    ("chain_hmm", GEN / "chain" / "triton_chain_hmm.so"),
    ("sparse_ops", GEN / "cudamatrix" / "triton_sparse_ops.so"),
    ("cmvn", GEN / "cudafeat" / "triton_cmvn.so"),
    ("vec_seq_ops", GEN / "cudamatrix" / "triton_vec_seq_ops.so"),
    ("spectral", GEN / "cudafeat" / "triton_spectral.so"),
    ("lstm", GEN / "cudamatrix" / "triton_lstm.so"),
]

_TOTAL_RE = re.compile(r"Total:\s*(\d+)\s+passed,\s*(\d+)\s+failed")


def _cann():
    root = os.environ.get("CANN", "/usr/local/Ascend/cann-8.5.0")
    return Path(root) / "aarch64-linux" / "pkg_inc", Path(root) / "lib64"


def build_binary(out_dir: Path) -> Path:
    if not NATIVE_SRC.exists():
        raise FileNotFoundError(f"missing native test source: {NATIVE_SRC}")
    missing = [str(so) for _, so in MODULES if not so.exists()]
    if missing:
        raise FileNotFoundError(
            "missing npu_rt artifacts (run aot/ascend/compile_npu_rt.py "
            "via compile_all.sh first):\n  " + "\n  ".join(missing))
    cann_inc, cann_lib = _cann()
    binary = out_dir / "test_npu_rt_ops2"
    cmd = [
        "g++", "-O2", "-std=c++17", "-fPIC", str(NATIVE_SRC), "-o", str(binary),
        f"-I{cann_inc}", f"-I{cann_inc / 'profiling'}",
        f"-L{cann_lib}", "-lruntime", "-ldl",
        "-L/usr/local/Ascend/driver/lib64",
        "-L/usr/local/Ascend/driver/lib64/common",
        "-L/usr/local/Ascend/driver/lib64/driver",
        f"-Wl,-rpath,{cann_lib}",
        "-Wl,-rpath,/usr/local/Ascend/driver/lib64",
        "-Wl,-rpath,/usr/local/Ascend/driver/lib64/common",
        "-Wl,-rpath,/usr/local/Ascend/driver/lib64/driver",
    ]
    print(f"[build] {' '.join(cmd[:6])} ...", flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr)
        raise RuntimeError(f"g++ failed with rc={proc.returncode}")
    return binary


def run_mode(binary: Path, label: str, args: list):
    """Run the native binary once; return (passed, failed, rc, output)."""
    print(f"=== npu_rt {label} ===", flush=True)
    proc = subprocess.run([str(binary)] + [str(a) for a in args],
                          capture_output=True, text=True, timeout=1200)
    sys.stdout.write(proc.stdout)
    if proc.stderr:
        sys.stderr.write(proc.stderr)
    match = None
    for match in _TOTAL_RE.finditer(proc.stdout):
        pass  # keep the last "Total:" line
    if match is None:
        return 0, 1, proc.returncode, proc.stdout
    return int(match.group(1)), int(match.group(2)), proc.returncode, proc.stdout


def main() -> int:
    passed, failed = 0, 0
    rc_all = 0
    with tempfile.TemporaryDirectory(prefix="npu_rt_ops_") as tmp:
        binary = build_binary(Path(tmp))
        # 1. single process, all 13 modules (interposition coverage)
        p, f, rc, _ = run_mode(
            binary, "single-process (all 13 modules, interposition)",
            [a for pair in MODULES for a in pair])
        passed += p
        failed += f
        rc_all |= rc
        # 2. isolated per-module runs
        for module, so in MODULES:
            p, f, rc, _ = run_mode(binary, f"isolated: {module}", [module, so])
            passed += p
            failed += f
            rc_all |= rc

    print(f"\nnpu_rt native suite (13 modules x 2 modes): {passed} passed, "
          f"{failed} failed")
    print(f"Results: {passed} passed, {failed} failed")
    return 1 if (failed or rc_all) else 0


if __name__ == "__main__":
    raise SystemExit(main())
