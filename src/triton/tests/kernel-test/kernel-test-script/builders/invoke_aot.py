#!/usr/bin/env python3
"""Unified wrapper for invoking platform AOT scripts with a structured output contract."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

KERNEL_TEST_SCRIPT_ROOT = Path(__file__).resolve().parents[1]
if str(KERNEL_TEST_SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(KERNEL_TEST_SCRIPT_ROOT))

from core.platform_env_record import apply_platform_env


def _repo_root_from_script(script: Path) -> Path:
    # .../src/triton/aot/nvidia/compile_x.py -> repo root.
    return script.resolve().parents[4]


def _prepend_env_path(env: dict[str, str], key: str, paths: list[Path]) -> None:
    existing = [item for item in env.get(key, "").split(":") if item]
    parts: list[str] = []
    seen: set[str] = set()
    for path in [str(item) for item in paths if item.exists()] + existing:
        if path in seen:
            continue
        seen.add(path)
        parts.append(path)
    if parts:
        env[key] = ":".join(parts)


def _apply_ascend_compiler_env(env: dict[str, str]) -> None:
    cann_root = Path("/usr/local/Ascend/cann-8.5.0")
    _prepend_env_path(
        env,
        "PATH",
        [
            cann_root / "aarch64-linux" / "bin",
            cann_root / "tools" / "bishengir" / "bin",
            cann_root / "tools" / "bisheng_compiler" / "bin",
        ],
    )


def _apply_cambricon_compiler_env(env: dict[str, str]) -> None:
    neuware_home = Path(env.get("NEUWARE_HOME", "/usr/local/neuware"))
    env["NEUWARE_HOME"] = str(neuware_home)
    env["PYTHONNOUSERSITE"] = "1"
    _prepend_env_path(env, "LD_LIBRARY_PATH", [neuware_home / "lib64"])
    _prepend_env_path(env, "PATH", [neuware_home / "bin"])


def _apply_thead_compiler_env(env: dict[str, str]) -> None:
    thead_cuda = Path(env.get("T_HEAD_CUDA_PATH", "/usr/local/PPU_SDK/CUDA_SDK"))
    env["CUDA_PATH"] = str(thead_cuda)
    # PPU_SDK is required by the T-HEAD Triton backend to locate llvm-irformatter
    # and for the ptxas wrapper to find ppu-llc.
    if "PPU_SDK" not in env:
        env["PPU_SDK"] = str(thead_cuda.parent)
    _prepend_env_path(env, "LD_LIBRARY_PATH", [thead_cuda / "lib64", thead_cuda / "lib"])
    _prepend_env_path(env, "PATH", [thead_cuda / "bin"])


def _apply_hygon_compiler_env(env: dict[str, str]) -> None:
    payload = apply_platform_env(env, "hygon", "compile")
    _prepend_env_path(env, "PATH", [Path(item) for item in payload.get("path_entries", [])])
    _prepend_env_path(env, "LD_LIBRARY_PATH", [Path(item) for item in payload.get("library_paths", [])])
    toolchain = payload.get("toolchain", {})
    if isinstance(toolchain, dict) and toolchain.get("hipcc"):
        # Keep an explicitly supplied, image-discovered compiler (for example
        # DTKROOT=/opt/dtk-26.04.rc4) instead of overwriting it with the
        # historical survey fallback.  AOT scripts use HIPCC as their primary
        # compiler selector, so replacing a valid current path here makes the
        # whole Hygon suite fail before compilation starts.
        configured = env.get("HIPCC")
        if not configured or not Path(configured).exists():
            env["HIPCC"] = str(toolchain["hipcc"])


def _apply_mtt_compiler_env(env: dict[str, str]) -> None:
    musa_home = Path(
        env.get("MUSA_HOME", "")
    )
    env["MUSA_HOME"] = str(musa_home)
    env["MUSA_PATH"] = str(musa_home)
    env["MUSA_LIBDEVICE_PATH"] = str(musa_home / "mtgpu" / "bitcode" / "libdevice.31.bc")
    env["PYTHONNOUSERSITE"] = "1"
    _prepend_env_path(
        env,
        "LD_LIBRARY_PATH",
        [
            Path("/opt/musa-sdk/MCCL_2.1.6/mccl/lib"),
            Path("/opt/musa-sdk/muDNN_3.1.6/mudnn/lib"),
            Path("/opt/mkl/lib"),
            Path("/opt/kaldi-envs/envs-test/lib"),
            Path("/opt/kaldi-envs/envs-test/lib/python3.10/site-packages/triton/_C"),
            Path("/opt/kaldi-envs/triton-musa-s5000/lib/python3.10/site-packages/triton/_C"),
            musa_home / "lib",
        ],
    )
    # Do NOT prepend /opt/musa-sdk/driver_lib: it carries a 4.3.6
    # user-space libmusa.so.4 while the installed kernel driver is 3.3.5;
    # loading it makes every MUSA context init fail with
    # "MUSA driver error: initialization error". The system libmusa.so.4
    # (already resolvable via the inherited LD_LIBRARY_PATH) is the
    # driver-matched one.
    _prepend_env_path(env, "PATH", [musa_home / "bin"])


def _read_make_var(makefile: Path, name: str) -> str | None:
    if not makefile.exists():
        return None
    prefix = f"{name} ="
    assign_prefix = f"{name} :="
    for line in makefile.read_text(encoding="utf-8", errors="ignore").splitlines():
        stripped = line.strip()
        if stripped.startswith(prefix):
            return stripped[len(prefix):].strip()
        if stripped.startswith(assign_prefix):
            return stripped[len(assign_prefix):].strip()
    return None


def _candidate_generated_sources(expected_artifact: Path) -> list[Path]:
    candidates = [expected_artifact.with_suffix(".cc")]
    if expected_artifact.name.startswith("lib"):
        candidates.append(expected_artifact.with_name(expected_artifact.name[3:]).with_suffix(".cc"))
    return candidates


def _build_nvidia_shared_artifact(
    *,
    script: Path,
    expected_artifact: Path,
    platform: str,
) -> dict:
    """Compile NVIDIA generated launcher .cc into the expected .so when stale.

    Most NVIDIA AOT scripts generate C++ launcher sources but do not link the
    shared object themselves. The kernel-test build wrapper is the place that
    turns the freshly generated launcher into the artifact it later loads.
    """
    payload = {
        "attempted": False,
        "needed": False,
        "status": "skipped",
        "reason": "",
        "command": "",
        "returncode": 0,
        "stdout": "",
        "stderr": "",
    }
    if platform not in {"nvidia", "t-head", "mtt"} or expected_artifact.suffix != ".so":
        payload["reason"] = f"not a shared artifact for platform={platform} (suffix={expected_artifact.suffix})"
        return payload

    source = next((item for item in _candidate_generated_sources(expected_artifact) if item.exists()), None)
    if source is None:
        payload["reason"] = "no generated .cc source found for expected artifact"
        return payload

    artifact_is_fresh = (
        expected_artifact.exists()
        and expected_artifact.stat().st_mtime >= source.stat().st_mtime
    )
    if artifact_is_fresh:
        payload["status"] = "fresh"
        payload["reason"] = f"{expected_artifact} is newer than {source}"
        return payload

    repo_root = _repo_root_from_script(script)
    kaldi_mk = repo_root / "src" / "kaldi.mk"
    cxx = os.environ.get("CXX") or _read_make_var(kaldi_mk, "CXX") or "c++"

    if platform == "mtt":
        musa_home = Path(
            os.environ.get("MUSA_HOME")
            or "/opt/musa-sdk/MUSA_Toolkits_4.3.6/musa_toolkits_4.3.6"
        )
        musa_lib = musa_home / "lib"
        musa_driver_lib = Path(os.environ.get("MUSA_DRIVER_LIB", "/opt/musa-sdk/driver_lib"))
        command = [
            cxx,
            "-shared",
            "-fPIC",
            "-std=c++17",
            "-DHAVE_CUDA=1",
            "-I",
            str(source.parent),
            "-I",
            str(repo_root / "src"),
            "-I",
            str(repo_root / "src" / "musa-compat"),
            "-I",
            str(musa_home / "include"),
            "-DKALDI_DOUBLEPRECISION=0",
            str(source),
            "-o",
            str(expected_artifact),
            "-Wl,-soname," + expected_artifact.name,
            "-L",
            str(musa_lib),
            "-L",
            str(musa_driver_lib),
            "-Wl,-rpath," + str(musa_lib),
            "-Wl,-rpath," + str(musa_driver_lib),
            "-lmusa",
        ]
    else:
        cudatk_dir = _read_make_var(kaldi_mk, "CUDATKDIR") or os.environ.get("CUDATKDIR") or os.environ.get("CUDA_PATH") or "/usr/local/cuda"
        cuda_lib64 = Path(cudatk_dir) / "lib64"
        cuda_stubs = cuda_lib64 / "stubs"
        # The t-head launchers share the NVIDIA generator templates, whose
        # combined .cc guards the whole body with `#if HAVE_CUDA` (for example
        # triton_trace_diag.cc); without the define the t-head .so compiles
        # empty and every launcher symbol becomes an undefined reference at
        # the public-lib/binary relink.  Define it for both platforms; the
        # unguarded t-head .cc files ignore the define.
        platform_defines = ["-DHAVE_CUDA=1"] if platform in {"nvidia", "t-head"} else []

        command = [
            cxx,
            "-shared",
            "-fPIC",
            "-std=c++17",
            *platform_defines,
            "-I",
            str(source.parent),
            "-I",
            str(repo_root / "src"),
            "-I",
            str(Path(cudatk_dir) / "include"),
            str(source),
            "-o",
            str(expected_artifact),
            "-Wl,-soname," + expected_artifact.name,
            "-L",
            str(cuda_stubs),
            "-L",
            str(cuda_lib64),
            "-Wl,-rpath," + str(cuda_lib64),
            "-lcuda",
        ]
    payload["attempted"] = True
    payload["needed"] = True
    payload["command"] = shlex.join(command)
    expected_artifact.parent.mkdir(parents=True, exist_ok=True)
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    payload["returncode"] = completed.returncode
    payload["stdout"] = completed.stdout
    payload["stderr"] = completed.stderr
    payload["status"] = "ready" if completed.returncode == 0 else "failed"
    if completed.returncode == 0:
        payload["reason"] = f"built {expected_artifact} from {source}"
    else:
        payload["reason"] = f"failed to build {expected_artifact} from {source}"
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Invoke an AOT compile script and emit a structured manifest")
    parser.add_argument("--platform", required=True, help="Platform name, e.g. nvidia")
    parser.add_argument("--module", required=True, help="Kernel module name")
    parser.add_argument("--target-id", default=None, help="Build target identifier")
    parser.add_argument("--target-kind", default=None, help="Build target kind")
    parser.add_argument("--target-scope", default=None, help="Build target scope")
    parser.add_argument("--build-backend", default=None, help="Build backend type")
    parser.add_argument("--script", required=True, type=Path, help="AOT script path")
    parser.add_argument("--artifact-key", required=True, help="Artifact key produced by the script")
    parser.add_argument("--artifact-type", default="shared-lib", help="Artifact type produced by the script")
    parser.add_argument("--expected-artifact", required=True, type=Path, help="Expected output artifact path")
    parser.add_argument("--output-manifest", required=True, type=Path, help="Structured AOT result manifest path")
    parser.add_argument("--dep", action="append", default=[], help="Upstream dependency key")
    parser.add_argument("--input", action="append", default=[], help="Source/build input path")
    parser.add_argument("--sm", type=int, default=None, help="Optional SM override forwarded to AOT script")
    parser.add_argument("--dry-run", action="store_true", help="Do not execute the AOT script")
    args = parser.parse_args(argv)

    args.output_manifest.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, str(args.script)]
    if args.sm is not None:
        command.extend(["--sm", str(args.sm)])
    if args.script.name == "compile_npu_rt.py":
        # The 3-layer Ascend entrypoint builds every module by default and
        # understands --only <module>; select just this target's module.
        npu_rt_module = {"softmax_norm": "softmax"}.get(args.module, args.module)
        command.extend(["--only", npu_rt_module])
    if args.platform in {"ascend", "npu"}:
        shell_parts = [
            "source /usr/local/Ascend/cann-8.5.0/set_env.sh",
            "export PATH=/usr/local/Ascend/cann-8.5.0/aarch64-linux/bin:/usr/local/Ascend/cann-8.5.0/tools/bishengir/bin:$PATH",
            shlex.join(command),
        ]
        command = ["bash", "-lc", "; ".join(shell_parts)]
    started_at = datetime.now(timezone.utc)
    started_ts = time.perf_counter()
    expected_artifact = args.expected_artifact.resolve()
    command_text = shlex.join(command)

    payload = {
        "schema_version": "1.0",
        "kind": "aot-target-manifest",
        "platform": args.platform,
        "module": args.module,
        "target": {
            "id": args.target_id or f"module.{args.module}",
            "kind": args.target_kind or "kernel-lib",
            "scope": args.target_scope or "module",
            "build_backend": args.build_backend or "triton-aot",
        },
        "script": {
            "path": str(args.script.resolve()),
            "cwd": str(args.script.resolve().parent),
            "exists": args.script.exists(),
        },
        "inputs": [str(Path(item).resolve()) for item in args.input],
        "deps": list(args.dep),
        "invocation": {
            "dry_run": bool(args.dry_run),
            "python_executable": sys.executable,
            "argv": command,
            "command": command_text,
            "cwd": str(args.script.resolve().parent),
        },
        "artifacts": [
            {
                "key": args.artifact_key,
                "type": args.artifact_type,
                "path": str(expected_artifact),
                "dirname": str(expected_artifact.parent),
                "basename": expected_artifact.name,
                "exists": expected_artifact.exists(),
            }
        ],
        "result": {
            "returncode": 0,
            "stdout": "",
            "stderr": "",
            "artifact_exists": expected_artifact.exists(),
            "status": "planned" if args.dry_run else "ready",
        },
        "timings": {
            "started_at": started_at.isoformat(),
            "finished_at": started_at.isoformat(),
            "duration_seconds": 0.0,
        },
    }

    if not args.dry_run:
        env = os.environ.copy()
        # mkl-service injects MKL_THREADING_LAYER=INTEL via setenv() in any parent
        # process that imports numpy from an MKL build (e.g. the kernel-test runner).
        # The AOT compile subprocess imports torch/triton which load libgomp, and
        # mkl-service aborts when it sees both. The compile step needs no MKL
        # threading layer, so drop the inherited value.
        env.pop("MKL_THREADING_LAYER", None)
        if args.platform in {"ascend", "npu"}:
            _apply_ascend_compiler_env(env)
        if args.platform in {"cambricon", "mlu"}:
            _apply_cambricon_compiler_env(env)
        if args.platform in {"t-head", "thead"}:
            _apply_thead_compiler_env(env)
        if args.platform == "hygon":
            _apply_hygon_compiler_env(env)
        if args.platform in {"mtt"}:
            _apply_mtt_compiler_env(env)
        env.update(
            {
                "KERNEL_TEST_PLATFORM": args.platform,
                "KERNEL_TEST_MODULE": args.module,
                "KERNEL_TEST_TARGET_ID": args.target_id or f"module.{args.module}",
                "KERNEL_TEST_ARTIFACT_KEY": args.artifact_key,
                "KERNEL_TEST_ARTIFACT_TYPE": args.artifact_type,
                "KERNEL_TEST_EXPECTED_ARTIFACT": str(expected_artifact),
            }
        )
        src_root = args.script.resolve().parents[2]
        existing_pythonpath = env.get("PYTHONPATH", "")
        pythonpath_parts = [str(src_root)]
        if existing_pythonpath:
            pythonpath_parts.append(existing_pythonpath)
        env["PYTHONPATH"] = ":".join(pythonpath_parts)
        if os.environ.get("KERNEL_TEST_DEBUG_ENV_DUMP"):
            Path(os.environ["KERNEL_TEST_DEBUG_ENV_DUMP"]).write_text(
                "\n".join(f"{k}={v}" for k, v in sorted(env.items())), encoding="utf-8"
            )
        completed = subprocess.run(
            command,
            cwd=args.script.resolve().parent,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        payload["result"]["returncode"] = completed.returncode
        payload["result"]["stdout"] = completed.stdout
        payload["result"]["stderr"] = completed.stderr
        payload["result"]["artifact_exists"] = expected_artifact.exists()
        payload["result"]["status"] = "ready" if completed.returncode == 0 else "failed"
        payload["artifacts"][0]["exists"] = expected_artifact.exists()
        if completed.returncode == 0:
            post_build = _build_nvidia_shared_artifact(
                script=args.script,
                expected_artifact=expected_artifact,
                platform=args.platform,
            )
            payload["post_build"] = post_build
            payload["result"]["artifact_exists"] = expected_artifact.exists()
            payload["artifacts"][0]["exists"] = expected_artifact.exists()
            if post_build["status"] == "failed":
                payload["result"]["returncode"] = post_build["returncode"]
                payload["result"]["status"] = "failed"
                payload["result"]["stderr"] = (
                    payload["result"]["stderr"]
                    + ("\n" if payload["result"]["stderr"] else "")
                    + post_build["stderr"]
                )

    finished_at = datetime.now(timezone.utc)
    payload["timings"] = {
        "started_at": started_at.isoformat(),
        "finished_at": finished_at.isoformat(),
        "duration_seconds": round(time.perf_counter() - started_ts, 6),
    }
    payload["status"] = payload["result"]["status"]

    args.output_manifest.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0 if payload["status"] in {"planned", "ready"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
