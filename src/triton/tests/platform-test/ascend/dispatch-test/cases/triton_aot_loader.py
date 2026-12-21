"""Ascend AOT shared-library loader used by dispatch-test cases."""

import ctypes
import json
import re
from pathlib import Path

def _find_repo_root() -> Path:
    p = Path(__file__).resolve()
    for cand in [p] + list(p.parents):
        if (cand / "src" / "triton" / "generated").exists():
            return cand
    # fallback: keep historical layout guess
    return p.parents[7]


_REPO_ROOT = _find_repo_root()
_GENERATED_DIR = _REPO_ROOT / "src" / "triton" / "generated"


def _canonical_module_name(obj_name: str) -> str:
    if not obj_name.startswith("triton_"):
        raise ValueError(f"Ascend dispatch-test requires triton_<module> name: {obj_name}")
    name = obj_name.removeprefix("triton_")
    if name == "softmax_norm":
        return "softmax"
    if name == "trace_and_diag":
        return "trace_diag"
    return name


def _manifest_name(module_name: str) -> str:
    # 3-layer npu_rt sidecar manifest (compile_npu_rt.py); it carries no
    # artifacts.primary, so the loader falls back to triton_<module>.so,
    # which is the shipping npu_rt artifact.
    if module_name == "softmax":
        return "triton_softmax_npu_rt.json"
    return f"triton_{module_name}_npu_rt.json"


def _candidate_paths(obj_name: str, subdir: str) -> list[Path]:
    module_name = _canonical_module_name(obj_name)
    generated = _GENERATED_DIR / subdir
    manifest = generated / _manifest_name(module_name)
    candidates: list[Path] = []
    if manifest.exists():
        try:
            payload = json.loads(manifest.read_text(encoding="utf-8"))
            primary = payload.get("artifacts", {}).get("primary")
            if primary:
                candidates.append(Path(str(primary)))
        except Exception:
            pass
    candidates.append(generated / f"triton_{module_name}.so")
    return candidates


def _convert_arg(value):
    if isinstance(value, float):
        return ctypes.c_float(value)
    if isinstance(value, int):
        return ctypes.c_void_p(value)
    return value


def _resolve_caller_stream(args):
    """Pass the caller's real stream instead of the NULL placeholder.

    Test cases historically pass 0 as the trailing CUstream argument (the
    4-layer bridge ignored it and did a device-wide sync per call).  The
    3-layer npu_rt .so honors the stream and only syncs that stream, so a
    NULL stream resolves to the ACL context default stream -- which is NOT
    the stream torch_npu enqueues its H2D copies / tensor ops on.  Launching
    on the default stream then races with pending torch-side input writes
    (nondeterministic garbage reads).  Substitute torch's current stream
    handle so launch + sync happen where the caller's work is ordered.
    """
    if not args:
        return args
    last = args[-1]
    if isinstance(last, int) and last == 0:
        try:
            import torch

            handle = torch.npu.current_stream().npu_stream
            if handle:
                return (*args[:-1], handle)
        except Exception:
            pass
    return args


class _AotLibrary:
    def __init__(self, path: Path):
        self._path = path
        self._lib = ctypes.CDLL(str(path))

    @property
    def __file__(self) -> str:
        return str(self._path)

    def __getattr__(self, name: str):
        if not name.startswith("triton_"):
            raise AttributeError(f"{self._path} exposes only triton_* ABI symbols, got {name}")
        try:
            fn = getattr(self._lib, name)
        except AttributeError as exc:
            raise AttributeError(f"{self._path} does not export {name}") from exc
        fn.restype = None

        def _call(*args, _fn=fn):
            return _fn(*[_convert_arg(arg)
                         for arg in _resolve_caller_stream(args)])

        return _call


def load_triton_module(obj_name: str, subdir: str = "cudamatrix"):
    """
    Load the current-platform AOT C-ABI library.

    Args:
        obj_name: module artifact name, e.g. "triton_sparse_ops".
        subdir: generated/ child directory, e.g. "cudamatrix" or "cudafeat".

    Returns:
        Object exposing triton_* C-ABI symbols from triton_<module>.so.
    """
    for so_path in _candidate_paths(obj_name, subdir):
        if so_path.exists():
            if not re.match(r"^triton_[A-Za-z0-9_]+\.so$", so_path.name):
                raise FileNotFoundError(
                    f"unexpected Ascend AOT artifact name: {so_path}; "
                    "dispatch-test expects triton_<module>.so"
                )
            return _AotLibrary(so_path)

    searched = "\n".join(str(path) for path in _candidate_paths(obj_name, subdir))
    raise FileNotFoundError(
        f"missing Ascend AOT shared library for {obj_name}; searched:\n{searched}"
    )
