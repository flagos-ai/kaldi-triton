"""Platform environment loaded from triton-env survey records."""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path


PLATFORM_RECORD_GLOBS = {
    "hygon": "triton-env-survey-bw1000-amd-gfx936-*/platform_env_record.yaml",
    "bw1000-amd-gfx936": "triton-env-survey-bw1000-amd-gfx936-*/platform_env_record.yaml",
    "mtt": "triton-env-survey-musa-s5000-*/platform_env_record.yaml",
    "musa-s5000": "triton-env-survey-musa-s5000-*/platform_env_record.yaml",
}

PLATFORM_FALLBACKS = {
    "hygon": {
        "dtk_root": "/opt/dtk-25.04.2",
        "hyhal_path": "/opt/dtk-25.04.2/.hyhal",
        "python": sys.executable,
    },
    "bw1000-amd-gfx936": {
        "dtk_root": "/opt/dtk-25.04.2",
        "hyhal_path": "/opt/dtk-25.04.2/.hyhal",
        "python": sys.executable,
    },
}


def _discover_dtk_root() -> str:
    """Select the DTK actually installed in the image, not an old survey path."""
    configured = os.environ.get("DTKROOT") or os.environ.get("ROCM_PATH")
    if configured and Path(configured).is_dir():
        return configured
    candidates = sorted(
        [*Path("/opt").glob("dtk-*"), *Path("/opt").glob("rocm*")],
        key=lambda path: path.stat().st_mtime if path.exists() else 0,
        reverse=True,
    )
    for candidate in candidates:
        if (candidate / "bin" / "hipcc").is_file():
            return str(candidate)
    return "/opt/dtk-25.04.2"


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[6]


def _env_key(platform: str) -> str:
    return re.sub(r"[^A-Z0-9]+", "_", platform.upper()).strip("_")


def _default_record_path(platform: str, record_glob: str | None = None) -> Path | None:
    configured_root = os.environ.get("KALDI_SURVEY_ROOT", "").strip()
    if not configured_root:
        return None
    survey_root = Path(configured_root)
    glob_pattern = record_glob or PLATFORM_RECORD_GLOBS.get(platform)
    if not glob_pattern:
        return None
    matches = sorted(survey_root.glob(glob_pattern))
    return matches[-1] if matches else None


def env_record_path(platform: str, record_glob: str | None = None) -> Path | None:
    key = _env_key(platform)
    override = (
        os.environ.get(f"KERNEL_TEST_{key}_ENV_RECORD")
        or os.environ.get(f"KALDI_{key}_ENV_RECORD")
    )
    if platform in {"hygon", "bw1000-amd-gfx936"}:
        override = override or os.environ.get("KERNEL_TEST_HYGON_ENV_RECORD") or os.environ.get("KALDI_HYGON_ENV_RECORD")
    if platform in {"mtt", "musa-s5000"}:
        override = (
            override
            or os.environ.get("KERNEL_TEST_MTT_ENV_RECORD")
            or os.environ.get("KERNEL_TEST_MUSA_S5000_ENV_RECORD")
            or os.environ.get("KALDI_MTT_ENV_RECORD")
            or os.environ.get("KALDI_MUSA_S5000_ENV_RECORD")
        )
    if override:
        return Path(override)
    return _default_record_path(platform, record_glob)


def _strip_scalar(value: str) -> str:
    value = value.strip()
    if "#" in value:
        value = value.split("#", 1)[0].strip()
    if (value.startswith('"') and value.endswith('"')) or (value.startswith("'") and value.endswith("'")):
        value = value[1:-1]
    return value


def _parse_record(path: Path) -> dict[str, object]:
    payload: dict[str, object] = {
        "environment": {"compile": [], "runtime": [], "library_paths": []},
        "toolchain": {},
        "profiler": {},
        "python": {},
    }
    current_top = ""
    current_env_key = ""
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        if not raw_line.strip() or raw_line.lstrip().startswith("#"):
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" "))
        line = raw_line.strip()
        if indent == 0 and line.endswith(":"):
            current_top = line[:-1]
            current_env_key = ""
            continue
        if current_top == "environment":
            if indent == 2 and line.endswith(":"):
                current_env_key = line[:-1]
                continue
            if indent == 4 and line.startswith("- ") and current_env_key:
                env_section = payload["environment"]
                assert isinstance(env_section, dict)
                values = env_section.setdefault(current_env_key, [])
                assert isinstance(values, list)
                values.append(_strip_scalar(line[2:]))
            continue
        if current_top in {"toolchain", "profiler", "python"} and indent == 2 and ":" in line:
            key, value = line.split(":", 1)
            section = payload[current_top]
            assert isinstance(section, dict)
            section[key.strip()] = _strip_scalar(value)
    return payload


def _env_assignments(items: object) -> dict[str, str]:
    env: dict[str, str] = {}
    if not isinstance(items, list):
        return env
    for item in items:
        if not isinstance(item, str) or "=" not in item:
            continue
        key, value = item.split("=", 1)
        env[key] = value
    return env


def _dedupe_paths(paths: list[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for path in paths:
        if not path or path in seen:
            continue
        seen.add(path)
        result.append(path)
    return result


def prepend_env_path(env: dict[str, str], key: str, paths: list[str]) -> None:
    existing = [item for item in env.get(key, "").split(":") if item]
    values = _dedupe_paths([*paths, *existing])
    if values:
        env[key] = ":".join(values)


def _host_cxx_paths() -> dict[str, list[str]]:
    include_root = Path("/usr/include/c++")
    lib_root = Path("/usr/lib/gcc/x86_64-linux-gnu")
    versions = sorted(
        (path.name for path in include_root.glob("*") if path.is_dir()),
        reverse=True,
    )
    for version in versions:
        include_dir = include_root / version
        arch_include_dir = Path("/usr/include/x86_64-linux-gnu/c++") / version
        lib_dir = lib_root / version
        if not (lib_dir / "libstdc++.so").exists() and not (lib_dir / "libstdc++.a").exists():
            continue
        includes = [str(include_dir)]
        if arch_include_dir.exists():
            includes.append(str(arch_include_dir))
        includes.append("/usr/include")
        return {"include": includes, "library": [str(lib_dir)]}
    return {"include": [], "library": []}


def _derived_path_entries(env: dict[str, str], profiler: dict[str, str]) -> list[str]:
    dtk_root = Path(env.get("DTKROOT") or env.get("ROCM_PATH") or "/opt/dtk-25.04.2")
    hyhal_path = Path(env.get("HYHAL_PATH") or "/opt/dtk-25.04.2/.hyhal")
    paths = [
        str(dtk_root / "bin"),
        str(dtk_root / "llvm" / "bin"),
        str(dtk_root / "hip" / "bin"),
        str(dtk_root / "hip" / "bin" / "hipify"),
        str(hyhal_path / "bin"),
        str(dtk_root / "opencl" / "bin"),
    ]
    profiler_path = profiler.get("path")
    if profiler_path:
        paths.append(str(Path(profiler_path).parent))
    return _dedupe_paths(paths)


def _fallback_payload(platform: str, kind: str) -> dict[str, object]:
    fallback = PLATFORM_FALLBACKS.get(platform, {})
    dtk_root = _discover_dtk_root()
    hyhal_path = str(fallback.get("hyhal_path", f"{dtk_root}/.hyhal"))
    env = {
        "ROCM_HOME": dtk_root,
        "ROCM_PATH": dtk_root,
        "HIP_PATH": f"{dtk_root}/hip",
        "DTKROOT": dtk_root,
        "HYHAL_PATH": hyhal_path,
        "TRITON_HIP_LLD_PATH": f"{dtk_root}/llvm/bin/ld.lld",
        "AMDGPU_TARGETS": "gfx906;gfx926;gfx928;gfx936",
    }
    library_paths = [
        f"{dtk_root}/lib",
        f"{dtk_root}/hip/lib",
        f"{dtk_root}/hsa/lib",
        f"{dtk_root}/rocprofiler/lib",
        f"{hyhal_path}/lib",
        f"{hyhal_path}/lib64",
    ]
    profiler = {"path": f"{dtk_root}/rocprofiler/bin/rocprofv2"}
    return {
        "kind": kind,
        "platform": platform,
        "record_path": "",
        "env": env,
        "path_entries": _derived_path_entries(env, profiler),
        "library_paths": library_paths,
        "toolchain": {"hipcc": f"{dtk_root}/bin/hipcc"},
        "profiler": profiler,
        "python": {"interpreter": str(fallback.get("python", ""))},
    }


def load_platform_env(platform: str, kind: str = "runtime", record_glob: str | None = None) -> dict[str, object]:
    """Return env/path data from a platform_env_record.yaml file."""
    path = env_record_path(platform, record_glob)
    if path is None or not path.exists():
        return _fallback_payload(platform, kind)
    record = _parse_record(path)
    environment = record.get("environment", {})
    assert isinstance(environment, dict)
    env = _env_assignments(environment.get(kind))
    if "DTKROOT" not in env and "ROCM_PATH" in env:
        env["DTKROOT"] = env["ROCM_PATH"]
    if "ROCM_PATH" not in env and "DTKROOT" in env:
        env["ROCM_PATH"] = env["DTKROOT"]
    if "ROCM_HOME" not in env and "ROCM_PATH" in env:
        env["ROCM_HOME"] = env["ROCM_PATH"]
    if "HIP_PATH" not in env and "DTKROOT" in env:
        env["HIP_PATH"] = str(Path(env["DTKROOT"]) / "hip")
    library_paths = [str(item) for item in environment.get("library_paths", []) if isinstance(item, str)]
    profiler = {str(k): str(v) for k, v in dict(record.get("profiler", {})).items()}
    toolchain = {str(k): str(v) for k, v in dict(record.get("toolchain", {})).items()}
    python = {str(k): str(v) for k, v in dict(record.get("python", {})).items()}
    return {
        "kind": kind,
        "platform": platform,
        "record_path": str(path),
        "env": env,
        "path_entries": _derived_path_entries(env, profiler),
        "library_paths": _dedupe_paths(library_paths),
        "toolchain": toolchain,
        "profiler": profiler,
        "python": python,
    }


def apply_platform_env(env: dict[str, str], platform: str, kind: str = "runtime") -> dict[str, object]:
    payload = load_platform_env(platform, kind)
    for key, value in dict(payload["env"]).items():
        env.setdefault(str(key), str(value))
    record_path = str(payload.get("record_path") or "")
    env[f"KERNEL_TEST_{_env_key(platform)}_ENV_RECORD"] = record_path
    if platform in {"hygon", "bw1000-amd-gfx936"}:
        env["KERNEL_TEST_HYGON_ENV_RECORD"] = record_path
        host_cxx = _host_cxx_paths()
        prepend_env_path(env, "CPLUS_INCLUDE_PATH", host_cxx["include"])
        prepend_env_path(env, "LIBRARY_PATH", host_cxx["library"])
    if platform in {"mtt", "musa-s5000"}:
        env["KERNEL_TEST_MTT_ENV_RECORD"] = record_path
        env["KERNEL_TEST_MUSA_S5000_ENV_RECORD"] = record_path
    return payload
