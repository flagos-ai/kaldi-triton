"""Platform-specific environment bootstrap helpers."""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
from pathlib import Path


_ASCEND_BOOTSTRAPPED = "KERNEL_TEST_ASCEND_BOOTSTRAPPED"
_CAMBRICON_BOOTSTRAPPED = "KERNEL_TEST_CAMBRICON_BOOTSTRAPPED"
_HYGON_BOOTSTRAPPED = "KERNEL_TEST_HYGON_BOOTSTRAPPED"


def bootstrap_platform(platform_name: str, argv: list[str] | None = None) -> None:
    normalized = _normalize_platform_name(platform_name)
    if normalized == "ascend":
        _bootstrap_ascend(argv or sys.argv)
    if normalized == "cambricon":
        _bootstrap_cambricon(argv or sys.argv)
    if normalized == "hygon":
        _bootstrap_hygon(argv or sys.argv)


def _normalize_platform_name(platform_name: str) -> str:
    aliases = {
        "npu": "ascend",
        "mlu": "cambricon",
        "dcu": "hygon",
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


def _bootstrap_cambricon(argv: list[str]) -> None:
    if os.environ.get(_CAMBRICON_BOOTSTRAPPED) == "1":
        return

    neuware_home = Path(os.environ.get("NEUWARE_HOME", "/usr/local/neuware"))
    updates = {
        "NEUWARE_HOME": str(neuware_home),
        "PYTHONNOUSERSITE": "1",
        "TORCH_DEVICE_BACKEND_AUTOLOAD": "0",
        _CAMBRICON_BOOTSTRAPPED: "1",
    }
    _prepend_paths(updates, "PATH", [neuware_home / "bin"])
    _prepend_paths(updates, "LD_LIBRARY_PATH", [neuware_home / "lib64"])
    os.environ.update(updates)
    os.execv(sys.executable, [sys.executable, *argv])


def _bootstrap_hygon(argv: list[str]) -> None:
    if os.environ.get(_HYGON_BOOTSTRAPPED) == "1":
        return

    from core.platform_env_record import apply_platform_env

    env = os.environ.copy()
    payload = apply_platform_env(env, "hygon", "runtime")
    _prepend_paths(env, "PATH", [Path(item) for item in payload.get("path_entries", [])])
    _prepend_paths(env, "LD_LIBRARY_PATH", [Path(item) for item in payload.get("library_paths", [])])
    env[_HYGON_BOOTSTRAPPED] = "1"
    os.environ.update(env)
    os.execv(sys.executable, [sys.executable, *argv])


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
    configured = os.environ.get("KERNEL_TEST_ASCEND_PYTHON", "").strip()
    candidates: list[Path] = []
    if configured:
        candidates.append(Path(configured))
    configured_fallback = os.environ.get("KALDI_ASCEND_PYTHON", "").strip()
    if configured_fallback:
        candidates.append(Path(configured_fallback))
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
        if str(candidate) and candidate.exists():
            return candidate
    return None
