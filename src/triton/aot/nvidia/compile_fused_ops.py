#!/usr/bin/env python3
"""NVIDIA entry point for the CUDA-compatible fused_ops AOT compiler.

The implementation is shared with the T-Head CUDA-compatible launcher.  Both
platforms consume the same Triton kernels and C ABI; keeping a platform-local
entry point lets ``compile_all.sh --platform nvidia`` discover fused_ops and
lets kernel-test invoke it through the normal NVIDIA registry.
"""

from __future__ import annotations

import os
import runpy
import shlex
import subprocess
import sys
from pathlib import Path


TRITON_ROOT = Path(__file__).resolve().parents[2]
GENERATED_DIR = TRITON_ROOT / "generated" / "cudamatrix"
LAUNCHER_SOURCE = GENERATED_DIR / "triton_fused_ops.cc"
DEFAULT_OUTPUT = GENERATED_DIR / "triton_fused_ops.so"


def _argument_value(name: str) -> str | None:
    """Return a value from the delegated compiler's argv, if supplied."""
    argv = sys.argv[1:]
    for index, value in enumerate(argv[:-1]):
        if value == name:
            return argv[index + 1]
    return None


def _link_launcher() -> None:
    """Link the freshly generated CUDA Driver launcher for NVIDIA.

    The other NVIDIA AOT scripts intentionally emit C++ launchers and let the
    kernel-test/build adapter link them.  fused_ops is also consumed directly
    by ``triton_cudamatrix.mk`` through a ``.so`` existence gate, so the
    platform entry point completes that final, local link step.  This keeps a
    clean ``compile_all.sh --platform nvidia`` run self-contained while the
    build adapter remains able to reuse the fresh artifact.
    """
    if not LAUNCHER_SOURCE.is_file():
        raise RuntimeError(f"fused_ops compiler did not generate {LAUNCHER_SOURCE}")

    output = Path(_argument_value("--output-so") or DEFAULT_OUTPUT).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    cuda_root = Path(
        os.environ.get("CUDATKDIR")
        or os.environ.get("CUDA_HOME")
        or os.environ.get("CUDA_PATH")
        or "/usr/local/cuda"
    )
    include_dir = cuda_root / "include"
    lib_dir = cuda_root / "lib64"
    stubs_dir = lib_dir / "stubs"
    cxx = os.environ.get("CXX", "c++")
    command = [
        cxx,
        "-shared",
        "-fPIC",
        "-O2",
        "-std=c++17",
        "-DHAVE_CUDA=1",
        "-I",
        str(GENERATED_DIR),
        "-I",
        str(TRITON_ROOT.parent),
        "-I",
        str(include_dir),
        str(LAUNCHER_SOURCE),
        "-L",
        str(lib_dir),
    ]
    if stubs_dir.is_dir():
        command.extend(["-L", str(stubs_dir)])
    command.extend([
        "-lcuda",
        "-Wl,-rpath," + str(lib_dir),
        "-o",
        str(output),
    ])
    print(f"[AOT] Linking NVIDIA fused_ops launcher: {shlex.join(command)}")
    subprocess.run(command, check=True)
    print(f"[AOT] Written NVIDIA fused_ops shared object: {output}")


def main() -> None:
    os.environ["KALDI_AOT_FUSED_PLATFORM"] = "nvidia"
    implementation = Path(__file__).resolve().parents[1] / "t-head" / "compile_fused_ops.py"
    runpy.run_path(str(implementation), run_name="__main__")
    _link_launcher()


if __name__ == "__main__":
    main()
