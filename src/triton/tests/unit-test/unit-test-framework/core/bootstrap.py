"""Platform-specific environment bootstrap helpers."""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
import sysconfig
from pathlib import Path


_ASCEND_BOOTSTRAPPED = "UNIT_TEST_ASCEND_BOOTSTRAPPED"


def bootstrap_platform(platform_name: str, argv: list[str] | None = None) -> None:
    normalized = _normalize_platform_name(platform_name)
    if normalized == "ascend":
        _bootstrap_ascend(argv or sys.argv)


def build_platform_env(platform_name: str, src_root: Path) -> dict[str, str]:
    normalized = _normalize_platform_name(platform_name)
    if normalized == "nvidia":
        return _build_triton_runtime_env(src_root)
    if normalized == "ascend":
        return _build_ascend_runtime_env(src_root)
    if normalized == "cambricon":
        return _build_cambricon_runtime_env(src_root)
    if normalized == "hygon":
        return _build_hygon_runtime_env(src_root)
    if normalized in {"mtt", "moore_threads"}:
        return _build_mtt_runtime_env(src_root)
    if normalized == "t-head":
        return _build_thead_runtime_env(src_root)
    return {}


def build_backend_env(backend_name: str, platform_name: str, src_root: Path) -> dict[str, str]:
    normalized = backend_name.strip().lower()
    if normalized == "cuda":
        return {"KALDI_KERNEL_BACKEND": "cuda"}
    if normalized == "triton":
        return build_platform_env(platform_name, src_root)
    return {}


def _normalize_platform_name(platform_name: str) -> str:
    aliases = {
        "cnnl": "cambricon",
        "cnrt": "cambricon",
        "mlu": "cambricon",
        "moore-threads": "moore_threads",
        "musa": "mtt",
        "musa-s5000": "mtt",
        "npu": "ascend",
        "ppu": "t-head",
        "thead": "t-head",
    }
    return aliases.get(platform_name, platform_name)


def _bootstrap_ascend(argv: list[str]) -> None:
    if os.environ.get(_ASCEND_BOOTSTRAPPED) == "1":
        return

    env_updates = _collect_ascend_env_updates()
    os.environ.update(env_updates)
    os.environ[_ASCEND_BOOTSTRAPPED] = "1"

    env_script = _find_first_existing(
        [
            Path("/usr/local/Ascend/cann-8.5.0/set_env.sh"),
            Path("/usr/local/Ascend/ascend-toolkit/set_env.sh"),
            Path("/usr/local/Ascend/ascend-toolkit/latest/set_env.sh"),
        ]
    )

    preferred_python = _discover_ascend_python() or Path(sys.executable)
    target_python = preferred_python.expanduser().resolve()
    quoted_argv = " ".join(shlex.quote(str(item)) for item in argv)

    if env_script is not None:
        command = (
            f"set +u; source {shlex.quote(str(env_script))} >/dev/null 2>&1; "
            f"export {_ASCEND_BOOTSTRAPPED}=1; "
            f"exec {shlex.quote(str(target_python))} {quoted_argv}"
        )
        os.execv("/bin/bash", ["/bin/bash", "-lc", command])

    os.execv(str(target_python), [str(target_python), *argv])


def _build_triton_runtime_env(src_root: Path) -> dict[str, str]:
    updates = {
        "KALDI_KERNEL_BACKEND": "triton",
    }
    _prepend_paths(
        updates,
        "LD_LIBRARY_PATH",
        [
            src_root / "triton" / "generated" / "cudamatrix",
            src_root / "triton" / "generated" / "cudafeat",
            src_root / "triton" / "generated" / "cudadecoder",
            src_root / "triton" / "generated" / "chain",
            src_root / "cudamatrix",
            src_root / "cudafeat",
            src_root / "cudadecoder",
            src_root / "chain",
            src_root / "lib",
        ],
    )
    return updates


def _build_thead_runtime_env(src_root: Path) -> dict[str, str]:
    updates = _build_triton_runtime_env(src_root)
    thead_cuda = Path(os.environ.get("T_HEAD_CUDA_PATH", "/usr/local/PPU_SDK/CUDA_SDK"))
    updates.update(
        {
            "KALDI_PLATFORM_THEAD": "1",
            "T_HEAD_CUDA_PATH": str(thead_cuda),
            "CUDA_HOME": str(thead_cuda),
            "CUDA_PATH": str(thead_cuda),
            "PPU_SDK": str(thead_cuda.parent),
        }
    )
    _prepend_paths(updates, "PATH", [thead_cuda / "bin"])
    _prepend_paths(updates, "LD_LIBRARY_PATH", [thead_cuda / "lib64", thead_cuda / "lib"])
    return updates


def _build_mtt_runtime_env(src_root: Path) -> dict[str, str]:
    updates = _build_triton_runtime_env(src_root)
    musa_home = Path(os.environ.get("MUSA_HOME", "/usr/local/musa"))
    updates["MUSA_HOME"] = str(musa_home)
    _prepend_paths(updates, "PATH", [musa_home / "bin"])
    _prepend_paths(updates, "LD_LIBRARY_PATH", [musa_home / "lib"])
    return updates


def _build_hygon_runtime_env(src_root: Path) -> dict[str, str]:
    updates = _build_triton_runtime_env(src_root)
    dtk_root = Path(
        os.environ.get(
            "DTKROOT",
            os.environ.get("ROCM_PATH", os.environ.get("ROCM_HOME", "/opt/dtk-25.04.2")),
        )
    )
    hyhal_root = Path(os.environ.get("HYHAL_PATH", str(_discover_hygon_hyhal_root(dtk_root))))
    updates.update(
        {
            "DTKROOT": str(dtk_root),
            "ROCM_PATH": str(dtk_root),
            "HIP_PATH": str(dtk_root / "hip"),
            "HYHAL_PATH": str(hyhal_root),
            "TRITON_HIP_LLD_PATH": str(dtk_root / "llvm" / "bin" / "ld.lld"),
        }
    )
    _prepend_paths(
        updates,
        "PATH",
        [
            dtk_root / "bin",
            dtk_root / "llvm" / "bin",
            dtk_root / "hip" / "bin",
            hyhal_root / "bin",
        ],
    )
    _prepend_paths(
        updates,
        "LD_LIBRARY_PATH",
        [
            dtk_root / "dcc" / "gcvm" / "lib",
            dtk_root / "dcc" / "comgr" / "lib",
            dtk_root / "hip" / "lib",
            dtk_root / "llvm" / "lib",
            dtk_root / "lib",
            dtk_root / "lib64",
            dtk_root / "hsa" / "lib",
            hyhal_root / "lib",
            hyhal_root / "lib64",
            hyhal_root / "hsa" / "lib",
            hyhal_root / "rocm_smi" / "lib",
            dtk_root / "opencl" / "lib",
        ],
    )
    return updates


def _discover_hygon_hyhal_root(dtk_root: Path) -> Path:
    candidates = [dtk_root / ".hyhal"]
    try:
        candidates.extend(sorted(dtk_root.glob("dtk-*/.hyhal")))
    except OSError:
        pass
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def _build_ascend_runtime_env(src_root: Path) -> dict[str, str]:
    updates = {
        "KALDI_KERNEL_BACKEND": "triton",
        "KALDI_NPU_ROOT": str(src_root),
    }
    venv_root = _current_virtualenv_root()
    if venv_root is not None:
        updates["VIRTUAL_ENV"] = str(venv_root)
    _prepend_paths(
        updates,
        "PYTHONPATH",
        [
            *_current_python_site_packages(),
            src_root / "triton",
        ],
    )
    _prepend_paths(
        updates,
        "LD_LIBRARY_PATH",
        [
            src_root / "npu" / "generated" / "cudamatrix",
            src_root / "npu" / "generated" / "cudafeat",
            src_root / "npu" / "generated" / "chain",
            src_root / "triton" / "generated" / "cudamatrix",
            src_root / "triton" / "generated" / "cudafeat",
            src_root / "triton" / "generated" / "cudadecoder",
            src_root / "triton" / "generated" / "chain",
            src_root / "cudamatrix",
            src_root / "cudafeat",
            src_root / "cudadecoder",
            src_root / "chain",
            src_root / "lib",
        ],
    )
    return updates


def _current_virtualenv_root() -> Path | None:
    executable = Path(sys.executable).absolute()
    if executable.parent.name != "bin":
        return None
    pyvenv_cfg = executable.parent.parent / "pyvenv.cfg"
    if pyvenv_cfg.exists():
        return executable.parent.parent
    return None


def _current_python_site_packages() -> list[Path]:
    paths = []
    for key in ("purelib", "platlib"):
        value = sysconfig.get_path(key)
        if value:
            paths.append(Path(value))
    return paths


def _build_cambricon_runtime_env(src_root: Path) -> dict[str, str]:
    neuware_home = Path(os.environ.get("NEUWARE_HOME", "/usr/local/neuware"))
    updates = {
        "KALDI_KERNEL_BACKEND": "triton",
        "NEUWARE_HOME": str(neuware_home),
        "PYTHONNOUSERSITE": "1",
    }
    _prepend_paths(
        updates,
        "PATH",
        [
            neuware_home / "bin",
        ],
    )
    _prepend_paths(
        updates,
        "LD_LIBRARY_PATH",
        [
            neuware_home / "lib64",
            src_root / "triton" / "generated" / "cudamatrix",
            src_root / "triton" / "generated" / "cudafeat",
            src_root / "triton" / "generated" / "cudadecoder",
            src_root / "triton" / "generated" / "chain",
            src_root / "cudamatrix",
            src_root / "cudafeat",
            src_root / "cudadecoder",
            src_root / "chain",
            src_root / "lib",
        ],
    )
    return updates


def _collect_ascend_env_updates() -> dict[str, str]:
    updates: dict[str, str] = {}

    env_script = _find_first_existing(
        [
            Path("/usr/local/Ascend/cann-8.5.0/set_env.sh"),
            Path("/usr/local/Ascend/ascend-toolkit/set_env.sh"),
            Path("/usr/local/Ascend/ascend-toolkit/latest/set_env.sh"),
        ]
    )
    if env_script is not None:
        updates.update(_read_env_from_shell_script(env_script))

    cann_root = _find_first_existing(
        [
            Path("/usr/local/Ascend/cann-8.5.0"),
            Path("/usr/local/Ascend/latest"),
            Path("/usr/local/Ascend/ascend-toolkit/latest"),
            Path("/usr/local/Ascend/ascend-toolkit"),
        ]
    )
    if cann_root is not None:
        _prepend_paths(
            updates,
            "PATH",
            [
                cann_root / "bin",
                cann_root / "aarch64-linux" / "bin",
                cann_root / "compiler" / "bin",
                cann_root / "toolkit" / "bin",
            ],
        )
        _prepend_paths(
            updates,
            "LD_LIBRARY_PATH",
            [
                cann_root / "aarch64-linux" / "lib64",
                cann_root / "lib64",
            ],
        )

    return updates


def _read_env_from_shell_script(script_path: Path) -> dict[str, str]:
    command = f"set +u; source '{script_path}'; env -0"
    proc = subprocess.run(
        ["bash", "-lc", command],
        capture_output=True,
        text=False,
        check=False,
    )
    if proc.returncode != 0:
        return {}

    updates: dict[str, str] = {}
    for chunk in proc.stdout.split(b"\0"):
        if not chunk or b"=" not in chunk:
            continue
        key, value = chunk.split(b"=", 1)
        try:
            updates[key.decode("utf-8")] = value.decode("utf-8")
        except UnicodeDecodeError:
            continue
    return updates


def _discover_ascend_python() -> Path | None:
    configured = os.environ.get("UNIT_TEST_ASCEND_PYTHON", "").strip()
    candidates: list[Path] = []
    if configured:
        candidates.append(Path(configured))
    candidates.append(Path("/opt/venv-ascend/bin/python"))
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _prepend_paths(target: dict[str, str], env_key: str, candidates: list[Path]) -> None:
    existing = target.get(env_key, os.environ.get(env_key, ""))
    parts: list[str] = [str(path) for path in candidates if path.exists()]
    if existing:
        parts.append(existing)
    if parts:
        target[env_key] = ":".join(parts)


def _find_first_existing(candidates: list[Path]) -> Path | None:
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None
