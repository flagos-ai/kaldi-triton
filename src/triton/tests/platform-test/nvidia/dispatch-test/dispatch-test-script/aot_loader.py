#!/usr/bin/env python3
"""
aot_loader.py — AOT shared-library compiler and ctypes loader.

Shared utility for the legacy dispatch-test scripts.  Each script:
  1. Calls compile_so(CC_PATH) to get the path to the compiled .so
  2. Calls load_lib(so_path) to get a ctypes.CDLL handle
  3. Declares argtypes / restype on each function
  4. Calls functions via ctypes, then torch.cuda.synchronize(), then compares

Compilation is cached: if the .so is newer than the .cc it is reused.
"""

import ctypes
import os
import subprocess
from pathlib import Path


# ---------------------------------------------------------------------------
# CUDA path detection
# ---------------------------------------------------------------------------

def _find_cuda_inc() -> str:
    for env in ("CUDA_HOME", "CUDA_PATH", "CUDA_TOOLKIT_ROOT_DIR"):
        d = os.environ.get(env)
        if d and (Path(d) / "include" / "cuda.h").exists():
            return str(Path(d) / "include")
    for candidate in ("/usr/local/cuda", "/usr/cuda"):
        if (Path(candidate) / "include" / "cuda.h").exists():
            return str(Path(candidate) / "include")
    try:
        out = subprocess.check_output(
            ["nvcc", "--print-search-dirs"],
            text=True, stderr=subprocess.DEVNULL,
        )
        for line in out.splitlines():
            if "include" in line.lower():
                p = line.split(":", 1)[-1].strip()
                if Path(p).exists():
                    return p
    except Exception:
        pass
    raise RuntimeError(
        "Cannot locate CUDA include directory. "
        "Set CUDA_HOME or CUDA_PATH environment variable."
    )


def _find_cuda_lib() -> str:
    for env in ("CUDA_HOME", "CUDA_PATH", "CUDA_TOOLKIT_ROOT_DIR"):
        d = os.environ.get(env)
        if d:
            for sub in ("lib64", "lib"):
                p = Path(d) / sub
                if list(p.glob("libcuda.so*")):
                    return str(p)
    for candidate in (
        "/usr/local/cuda/lib64", "/usr/local/cuda/lib",
        "/usr/lib/x86_64-linux-gnu", "/usr/lib64",
    ):
        p = Path(candidate)
        if p.exists() and list(p.glob("libcuda.so*")):
            return str(p)
    raise RuntimeError(
        "Cannot locate libcuda.so. "
        "Set CUDA_HOME or CUDA_PATH environment variable."
    )


# ---------------------------------------------------------------------------
# Compiler
# ---------------------------------------------------------------------------

def compile_so(cc_path: Path, force: bool = False) -> Path:
    """Compile cc_path (AOT .cc) to a shared library (.so).

    Skips recompilation if the .so already exists and is newer than the .cc,
    unless force=True.  Returns the Path to the compiled .so.
    """
    cc_path = Path(cc_path)
    if not cc_path.exists():
        raise FileNotFoundError(
            f"AOT generated file not found: {cc_path}\n"
            f"Run the corresponding aot/compile_<module>.py on a GPU machine first."
        )

    so_path = cc_path.with_suffix(".so")
    if not force and so_path.exists() and so_path.stat().st_mtime >= cc_path.stat().st_mtime:
        return so_path

    cuda_inc = _find_cuda_inc()
    cuda_lib = _find_cuda_lib()

    cmd = [
        "g++", "-shared", "-fPIC", "-O2",
        "-DHAVE_CUDA=1",
        f"-I{cuda_inc}",
        str(cc_path),
        f"-L{cuda_lib}", "-lcuda",
        f"-Wl,-rpath,{cuda_lib}",
        "-o", str(so_path),
    ]

    try:
        subprocess.run(cmd, capture_output=True, text=True, check=True)
    except subprocess.CalledProcessError as e:
        raise RuntimeError(
            f"Failed to compile {cc_path.name}:\n"
            f"Command: {' '.join(cmd)}\n"
            f"stdout: {e.stdout}\n"
            f"stderr: {e.stderr}"
        ) from e

    return so_path


def load_lib(so_path: Path) -> ctypes.CDLL:
    """Load a compiled shared library and return its ctypes handle."""
    try:
        return ctypes.CDLL(str(so_path))
    except OSError as e:
        raise RuntimeError(f"Failed to load {so_path}: {e}") from e
