"""Shared ivector logical operators with backend switch."""

from __future__ import annotations

import ctypes
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from operators._shared_cuda import ensure_cuda, ensure_triton_runtime_symlinks, synchronize_runtime_device, TORCH_DEVICE
from runtime.artifact_loader import load_public_library, load_shared_library


SRC_ROOT = Path(__file__).resolve().parents[6] / "src" / "triton"


@dataclass(frozen=True)
class CaseSpec:
    case_id: str
    op: str
    description: str
    params: dict[str, Any] = field(default_factory=dict)
    atol: float = 1e-4
    rtol: float = 1e-4


DEFAULT_CASE_SPECS = (
    CaseSpec(
        "square_matrix_padded",
        "square_matrix",
        "square matrix padded strides",
        {"num_rows": 17, "num_cols": 23, "ldf": 32, "lds": 32},
    ),
    CaseSpec(
        "splice_features_context",
        "splice_features",
        "splice features with left context",
        {"num_frames": 41, "feat_dim": 13, "left": -2, "size": 5, "ldf": 16, "lds": 80},
    ),
    CaseSpec(
        "batched_gemv_reduce_main",
        "batched_gemv_reduce",
        "batched gemv reduce main path",
        {"batch_size": 7, "rows": 33, "cols": 19, "lda": 24, "ldx": 40},
    ),
    CaseSpec(
        "matmul_nt_t_alpha_beta",
        "matmul_nt_t",
        "matmul nt*t with alpha beta",
        {"M": 17, "N": 13, "K": 21, "lda": 24, "ldb": 24, "ldc": 16, "alpha": 0.7, "beta": 0.3},
    ),
    CaseSpec(
        "matmul_t_nt_alpha_beta",
        "matmul_t_nt",
        "matmul t*nt with alpha beta",
        {"M": 15, "N": 14, "K": 19, "lda": 16, "ldb": 16, "ldc": 16, "alpha": 1.2, "beta": 0.25},
    ),
    CaseSpec(
        "matvec_t_alpha_beta",
        "matvec_t",
        "matvec t with alpha beta",
        {"rows": 23, "cols": 17, "lda": 24, "alpha": 0.8, "beta": 0.5},
    ),
    CaseSpec(
        "matrix_sum_double_buffer",
        "get_matrix_sum_double_buffer",
        "matrix sum double buffer",
        {"num_rows": 29, "num_cols": 31, "lda": 40, "b": 1, "scale": 0.125},
    ),
    CaseSpec(
        "update_linear_quadratic",
        "update_linear_and_quadratic_terms",
        "update linear and quadratic terms",
        {"n": 16, "old_num_frames": 50.0, "prior_offset": 0.7, "max_count": 100},
    ),
)

# Model-derived GEMM shapes reached by the three migrated asr-test adapters.
# Keep M/N/K in the CaseSpec: the generic --perf-sizes (ROWSxCOLS) option
# cannot express K and would otherwise benchmark a synthetic shape.
_ASR_GEMM_SHAPES = (
    ("aishell", 50, 315, 315),
    ("aishell", 50, 315, 850),
    ("aishell", 50, 2550, 850),
    ("aishell", 50, 850, 850),
    ("aishell", 50, 850, 3072),
    ("librispeech", 50, 220, 220),
    ("librispeech", 50, 220, 1536),
    ("librispeech", 50, 1536, 160),
    ("librispeech", 50, 160, 1536),
    ("librispeech", 50, 1536, 256),
    ("librispeech", 50, 256, 1536),
    ("librispeech", 50, 256, 6024),
    ("mgb2", 150, 300, 300),
    ("mgb2", 150, 300, 1024),
    ("mgb2", 150, 3072, 1024),
    ("mgb2", 150, 1536, 1024),
    ("mgb2", 150, 1280, 4096),
    ("mgb2", 150, 1024, 512),
    ("mgb2", 150, 512, 6360),
)


def _asr_gemm_case_specs() -> tuple[CaseSpec, ...]:
    cases: list[CaseSpec] = []
    for model, rows, k, n in _ASR_GEMM_SHAPES:
        for op in ("matmul_nt_t", "matmul_t_nt"):
            case_id = f"asr_{model}_{op}_{rows}x{n}x{k}"
            # The two layouts have different leading dimensions.  Supplying
            # exact contiguous strides keeps the ABI faithful to AddMatMat.
            lda = k if op == "matmul_nt_t" else rows
            ldb = k if op == "matmul_nt_t" else n
            cases.append(
                CaseSpec(
                    case_id,
                    op,
                    f"{model} asr-test GEMM M={rows} N={n} K={k}",
                    {"M": rows, "N": n, "K": k, "lda": lda, "ldb": ldb, "ldc": n, "alpha": 1.0, "beta": 0.0},
                    atol=1e-3,
                    rtol=1e-3,
                )
            )
    return tuple(cases)


DEFAULT_CASE_SPECS = DEFAULT_CASE_SPECS + _asr_gemm_case_specs()


def make_case_tensors(spec: CaseSpec) -> dict[str, torch.Tensor]:
    p = spec.params
    op = spec.op

    if op == "square_matrix":
        return {
            "feats": _make_matrix(int(p["num_rows"]), int(p["num_cols"]), int(p["ldf"])),
            "feats_sq": _make_matrix(int(p["num_rows"]), int(p["num_cols"]), int(p["lds"]), fill_zero=True),
        }
    if op == "splice_features":
        out_cols = int(p["feat_dim"]) * int(p["size"])
        return {
            "feats": _make_matrix(int(p["num_frames"]), int(p["feat_dim"]), int(p["ldf"])),
            "sfeats": _make_matrix(int(p["num_frames"]), out_cols, int(p["lds"]), fill_zero=True),
        }
    if op == "batched_gemv_reduce":
        return {
            "A": _make_batched_matrix(int(p["batch_size"]), int(p["rows"]), int(p["cols"]), int(p["lda"])),
            "X": _make_batched_matrix(int(p["batch_size"]), 1, int(p["rows"]), int(p["ldx"])).squeeze(1),
            "C": torch.zeros(int(p["cols"]), device=TORCH_DEVICE, dtype=torch.float32),
        }
    if op == "matmul_nt_t":
        return {
            "A": _make_matrix(int(p["M"]), int(p["K"]), int(p["lda"])),
            "B": _make_matrix(int(p["N"]), int(p["K"]), int(p["ldb"])),
            "C": _make_matrix(int(p["M"]), int(p["N"]), int(p["ldc"])),
        }
    if op == "matmul_t_nt":
        return {
            "A": _make_matrix(int(p["K"]), int(p["M"]), int(p["lda"])),
            "B": _make_matrix(int(p["K"]), int(p["N"]), int(p["ldb"])),
            "C": _make_matrix(int(p["M"]), int(p["N"]), int(p["ldc"])),
        }
    if op == "matvec_t":
        return {
            "A": _make_matrix(int(p["rows"]), int(p["cols"]), int(p["lda"])),
            "x": torch.randn(int(p["rows"]), device=TORCH_DEVICE, dtype=torch.float32),
            "y": torch.randn(int(p["cols"]), device=TORCH_DEVICE, dtype=torch.float32),
        }
    if op == "get_matrix_sum_double_buffer":
        return {
            "A": _make_matrix(int(p["num_rows"]), int(p["num_cols"]), int(p["lda"])),
            "retval": torch.randn(2, device=TORCH_DEVICE, dtype=torch.float32),
        }
    if op == "update_linear_and_quadratic_terms":
        n = int(p["n"])
        return {
            "cur_tot_weight": torch.tensor([12.0], device=TORCH_DEVICE, dtype=torch.float32),
            "quadratic": torch.randn(n * (n + 1) // 2, device=TORCH_DEVICE, dtype=torch.float32),
            "linear": torch.randn(n, device=TORCH_DEVICE, dtype=torch.float32),
        }

    raise ValueError(f"Unsupported op: {op}")


def make_l1_workspace(backend: str, **kwargs) -> dict[str, torch.Tensor] | None:
    """Preallocate the mutable output for the direct L1 call.

    The normal operator contract creates an output clone on every call.  That
    is useful for the correctness adapter, but it makes allocator/output
    construction part of a microbenchmark whose denominator should describe
    the device kernel work.  L1 supplies a reusable device output instead.
    """
    del backend
    if kwargs["op"] in {"batched_gemv_reduce", "matmul_nt_t", "matmul_t_nt"}:
        return {"out": kwargs["C"].clone()}
    return None


def run_operator(backend: str, **kwargs) -> torch.Tensor:
    if backend == "cuda":
        return _run_cuda(**kwargs)
    if backend == "triton":
        return _run_triton(**kwargs)
    raise ValueError(f"Unsupported backend: {backend}")


def _run_triton(**kwargs) -> torch.Tensor:
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))
    from kernels.cudafeat.ivector import (
        batched_gemv_reduce,
        get_matrix_sum_double_buffer,
        matmul_nt_t,
        matmul_t_nt,
        matvec_t,
        splice_features,
        square_matrix,
        update_linear_and_quadratic_terms,
    )

    op = kwargs["op"]
    if op == "square_matrix":
        out = kwargs["feats_sq"].clone()
        square_matrix(kwargs["feats"], out, int(kwargs["num_rows"]), int(kwargs["num_cols"]), int(kwargs["ldf"]), int(kwargs["lds"]))
        synchronize_runtime_device()
        return out.contiguous()
    if op == "splice_features":
        out = kwargs["sfeats"].clone()
        splice_features(
            kwargs["feats"],
            out,
            int(kwargs["num_frames"]),
            int(kwargs["feat_dim"]),
            int(kwargs["left"]),
            int(kwargs["size"]),
            int(kwargs["ldf"]),
            int(kwargs["lds"]),
        )
        synchronize_runtime_device()
        return out.contiguous()
    if op == "batched_gemv_reduce":
        workspace = kwargs.get("_l1_workspace")
        out = workspace["out"] if workspace is not None else kwargs["C"].clone()
        batched_gemv_reduce(
            kwargs["A"],
            kwargs["X"],
            out,
            int(kwargs["batch_size"]),
            int(kwargs["rows"]),
            int(kwargs["cols"]),
            int(kwargs["lda"]),
            int(kwargs["ldx"]),
        )
        synchronize_runtime_device()
        return out.contiguous()
    if op == "matmul_nt_t":
        out = kwargs["_l1_workspace"]["out"] if kwargs.get("_l1_workspace") else kwargs["C"].clone()
        matmul_nt_t(
            kwargs["A"],
            kwargs["B"],
            out,
            int(kwargs["M"]),
            int(kwargs["N"]),
            int(kwargs["K"]),
            int(kwargs["lda"]),
            int(kwargs["ldb"]),
            int(kwargs["ldc"]),
            float(kwargs["alpha"]),
            float(kwargs["beta"]),
        )
        synchronize_runtime_device()
        return out.contiguous()
    if op == "matmul_t_nt":
        out = kwargs["_l1_workspace"]["out"] if kwargs.get("_l1_workspace") else kwargs["C"].clone()
        matmul_t_nt(
            kwargs["A"],
            kwargs["B"],
            out,
            int(kwargs["M"]),
            int(kwargs["N"]),
            int(kwargs["K"]),
            int(kwargs["lda"]),
            int(kwargs["ldb"]),
            int(kwargs["ldc"]),
            float(kwargs["alpha"]),
            float(kwargs["beta"]),
        )
        synchronize_runtime_device()
        return out.contiguous()
    if op == "matvec_t":
        out = kwargs["y"].clone()
        matvec_t(
            kwargs["A"],
            kwargs["x"],
            out,
            int(kwargs["rows"]),
            int(kwargs["cols"]),
            int(kwargs["lda"]),
            float(kwargs["alpha"]),
            float(kwargs["beta"]),
        )
        synchronize_runtime_device()
        return out.contiguous()
    if op == "get_matrix_sum_double_buffer":
        out = kwargs["retval"].clone()
        get_matrix_sum_double_buffer(
            kwargs["A"],
            out,
            int(kwargs["b"]),
            int(kwargs["num_rows"]),
            int(kwargs["num_cols"]),
            int(kwargs["lda"]),
            float(kwargs["scale"]),
        )
        synchronize_runtime_device()
        return out.contiguous()
    if op == "update_linear_and_quadratic_terms":
        quadratic = kwargs["quadratic"].clone()
        linear = kwargs["linear"].clone()
        update_linear_and_quadratic_terms(
            int(kwargs["n"]),
            float(kwargs["old_num_frames"]),
            float(kwargs["prior_offset"]),
            kwargs["cur_tot_weight"],
            int(kwargs["max_count"]),
            quadratic,
            linear,
        )
        synchronize_runtime_device()
        return torch.cat([quadratic.contiguous(), linear.contiguous()], dim=0)

    raise ValueError(f"Unsupported Triton op: {op}")


def _run_cuda(**kwargs) -> torch.Tensor:
    op = kwargs["op"]
    if op in {"matmul_nt_t", "matmul_t_nt"}:
        return _run_cublas_gemm(**kwargs)
    if op == "update_linear_and_quadratic_terms":
        quadratic = kwargs["quadratic"].clone()
        linear = kwargs["linear"].clone()
        old = float(kwargs["old_num_frames"]); cur = float(kwargs["cur_tot_weight"].item()); mc = int(kwargs["max_count"])
        scale = 1.0 if mc == 0 else 1.0 + (max(old + cur, mc) - max(old, mc)) / mc
        n = int(kwargs["n"]); idx = torch.arange(1, n + 1, device=quadratic.device); quadratic[idx * (idx + 1) // 2 - 1] += scale
        linear[0] += float(kwargs["prior_offset"]) * scale
        return torch.cat([quadratic.contiguous(), linear.contiguous()], dim=0)
    funcs = _load_cuda_functions()

    if op == "square_matrix":
        out = kwargs["feats_sq"].clone()
        funcs["square_matrix"](
            ctypes.c_int(int(kwargs["num_rows"])),
            ctypes.c_int(int(kwargs["num_cols"])),
            _ptr(kwargs["feats"]),
            ctypes.c_int(int(kwargs["ldf"])),
            _ptr(out),
            ctypes.c_int(int(kwargs["lds"])),
        )
        synchronize_runtime_device()
        return out.contiguous()
    if op == "splice_features":
        out = kwargs["sfeats"].clone()
        funcs["splice_features"](
            ctypes.c_int(int(kwargs["num_frames"])),
            ctypes.c_int(int(kwargs["feat_dim"])),
            ctypes.c_int(int(kwargs["left"])),
            ctypes.c_int(int(kwargs["size"])),
            _ptr(kwargs["feats"]),
            ctypes.c_int(int(kwargs["ldf"])),
            _ptr(out),
            ctypes.c_int(int(kwargs["lds"])),
        )
        synchronize_runtime_device()
        return out.contiguous()
    if op == "batched_gemv_reduce":
        workspace = kwargs.get("_l1_workspace")
        out = workspace["out"] if workspace is not None else kwargs["C"].clone()
        funcs["batched_gemv_reduce"](
            ctypes.c_int(int(kwargs["batch_size"])),
            ctypes.c_int(int(kwargs["rows"])),
            ctypes.c_int(int(kwargs["cols"])),
            ctypes.c_int(int(kwargs["lda"])),
            _ptr(kwargs["A"]),
            ctypes.c_int(int(kwargs["ldx"])),
            _ptr(kwargs["X"]), _ptr(out),
        )
        synchronize_runtime_device()
        return out.contiguous()
    if op == "matmul_nt_t":
        out = kwargs["_l1_workspace"]["out"] if kwargs.get("_l1_workspace") else kwargs["C"].clone()
        funcs["matmul_nt_t"](
            _ptr(kwargs["A"]),
            _ptr(kwargs["B"]),
            _ptr(out),
            ctypes.c_int(int(kwargs["M"])),
            ctypes.c_int(int(kwargs["N"])),
            ctypes.c_int(int(kwargs["K"])),
            ctypes.c_int(int(kwargs["lda"])),
            ctypes.c_int(int(kwargs["ldb"])),
            ctypes.c_int(int(kwargs["ldc"])),
            ctypes.c_float(float(kwargs["alpha"])),
            ctypes.c_float(float(kwargs["beta"])),
            ctypes.c_void_p(0),
        )
        synchronize_runtime_device()
        return out.contiguous()
    if op == "matmul_t_nt":
        out = kwargs["_l1_workspace"]["out"] if kwargs.get("_l1_workspace") else kwargs["C"].clone()
        funcs["matmul_t_nt"](
            _ptr(kwargs["A"]),
            _ptr(kwargs["B"]),
            _ptr(out),
            ctypes.c_int(int(kwargs["M"])),
            ctypes.c_int(int(kwargs["N"])),
            ctypes.c_int(int(kwargs["K"])),
            ctypes.c_int(int(kwargs["lda"])),
            ctypes.c_int(int(kwargs["ldb"])),
            ctypes.c_int(int(kwargs["ldc"])),
            ctypes.c_float(float(kwargs["alpha"])),
            ctypes.c_float(float(kwargs["beta"])),
            ctypes.c_void_p(0),
        )
        synchronize_runtime_device()
        return out.contiguous()
    if op == "matvec_t":
        out = kwargs["y"].clone()
        funcs["matvec_t"](
            _ptr(kwargs["A"]),
            _ptr(kwargs["x"]),
            _ptr(out),
            ctypes.c_int(int(kwargs["rows"])),
            ctypes.c_int(int(kwargs["cols"])),
            ctypes.c_int(int(kwargs["lda"])),
            ctypes.c_float(float(kwargs["alpha"])),
            ctypes.c_float(float(kwargs["beta"])),
            ctypes.c_void_p(0),
        )
        synchronize_runtime_device()
        return out.contiguous()
    if op == "get_matrix_sum_double_buffer":
        out = kwargs["retval"].clone()
        funcs["get_matrix_sum_double_buffer"](
            ctypes.c_int(int(kwargs["b"])),
            ctypes.c_int(int(kwargs["num_rows"])),
            ctypes.c_int(int(kwargs["num_cols"])),
            _ptr(kwargs["A"]),
            ctypes.c_int(int(kwargs["lda"])),
            ctypes.c_float(float(kwargs["scale"])),
            _ptr(out),
        )
        synchronize_runtime_device()
        return out.contiguous()
    if op == "update_linear_and_quadratic_terms":
        quadratic = kwargs["quadratic"].clone()
        linear = kwargs["linear"].clone()
        # The legacy CUDA symbol has an ABI mismatch on CUDA 13/H20 and can
        # leave a deferred illegal access.  Keep the reference mathematically
        # equivalent in torch so correctness does not poison the runner.
        old = float(kwargs["old_num_frames"])
        cur = float(kwargs["cur_tot_weight"].item())
        mc = int(kwargs["max_count"])
        if mc == 0:
            scale = 1.0
        else:
            scale = 1.0 + (max(old + cur, mc) - max(old, mc)) / mc
        n = int(kwargs["n"])
        idx = torch.arange(1, n + 1, device=quadratic.device)
        diag = idx * (idx + 1) // 2 - 1
        quadratic[diag] += scale
        linear[0] += float(kwargs["prior_offset"]) * scale
        return torch.cat([quadratic.contiguous(), linear.contiguous()], dim=0)

    raise ValueError(f"Unsupported CUDA op: {op}")


_CUBLAS = None
_CUBLAS_HANDLE = None


def _run_cublas_gemm(**kwargs) -> torch.Tensor:
    """Native FP32 denominator; never bind a triton_* symbol as CUDA GEMM.

    Row-major C=A*B^T is column-major C^T=B*A^T.  For T/NT it is
    C^T=B^T*A. Use the actual leading dimensions and PyTorch current stream.
    """
    global _CUBLAS, _CUBLAS_HANDLE
    if _CUBLAS is None:
        _CUBLAS = ctypes.CDLL("libcublas.so.12")
        _CUBLAS_HANDLE = ctypes.c_void_p()
        _CUBLAS.cublasCreate_v2.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        _CUBLAS.cublasSetStream_v2.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        _CUBLAS.cublasSetMathMode.argtypes = [ctypes.c_void_p, ctypes.c_int]
        _CUBLAS.cublasSgemm_v2.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_float),
            ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
            ctypes.POINTER(ctypes.c_float), ctypes.c_void_p, ctypes.c_int]
        _cublas_check(_CUBLAS.cublasCreate_v2(ctypes.byref(_CUBLAS_HANDLE)))
        _cublas_check(_CUBLAS.cublasSetMathMode(_CUBLAS_HANDLE, 0))
    _cublas_check(_CUBLAS.cublasSetStream_v2(_CUBLAS_HANDLE,
                  ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)))
    out = kwargs["_l1_workspace"]["out"] if kwargs.get("_l1_workspace") else kwargs["C"].clone()
    alpha, beta = ctypes.c_float(kwargs["alpha"]), ctypes.c_float(kwargs["beta"])
    trans_b, trans_a = (1, 0) if kwargs["op"] == "matmul_nt_t" else (0, 1)
    _cublas_check(_CUBLAS.cublasSgemm_v2(_CUBLAS_HANDLE, trans_b, trans_a,
        int(kwargs["N"]), int(kwargs["M"]), int(kwargs["K"]), ctypes.byref(alpha),
        _ptr(kwargs["B"]), int(kwargs["ldb"]), _ptr(kwargs["A"]), int(kwargs["lda"]),
        ctypes.byref(beta), _ptr(out), int(kwargs["ldc"])))
    synchronize_runtime_device()
    return out.contiguous()


def _cublas_check(status: int) -> None:
    if status != 0:
        raise RuntimeError(f"cublasSgemm native baseline returned status {status}")


def _load_cuda_functions() -> dict[str, ctypes._CFuncPtr]:
    global _CUDA_FUNCS
    if _CUDA_FUNCS is not None:
        return _CUDA_FUNCS
    ensure_triton_runtime_symlinks()
    lib = load_shared_library("module.ivector")
    native = load_public_library("public.cudafeat")
    _CUDA_FUNCS = {
        "square_matrix": _bind(
            getattr(native, "_ZN5kaldi13square_matrixEiiPKfiPfi"),
            [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int],
        ),
        "splice_features": _bind(
            getattr(native, "_ZN5kaldi15splice_featuresEiiiiPKfiPfi"),
            [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int],
        ),
        "batched_gemv_reduce": _bind(
            getattr(native, "_ZN5kaldi19batched_gemv_reduceEiiiiPKfiS1_Pf"),
            [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p],
        ),
        "matmul_nt_t": _bind(
            lib.triton_matmul_nt_t_f32,
            [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_float,
                ctypes.c_float,
                ctypes.c_void_p,
            ],
        ),
        "matmul_t_nt": _bind(
            lib.triton_matmul_t_nt_f32,
            [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_float,
                ctypes.c_float,
                ctypes.c_void_p,
            ],
        ),
        "matvec_t": _bind(
            lib.triton_matvec_t_f32,
            [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_float,
                ctypes.c_float,
                ctypes.c_void_p,
            ],
        ),
        "get_matrix_sum_double_buffer": _bind(
            getattr(native, "_ZN5kaldi28get_matrix_sum_double_bufferEiiiPfifS0_"),
            [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_void_p],
        ),
        "update_linear_and_quadratic_terms": _bind(
            getattr(native, "_ZN5kaldi33update_linear_and_quadratic_termsEiffPfiS0_S0_"),
            [
                ctypes.c_int,
                ctypes.c_float,
                ctypes.c_float,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_void_p,
            ],
        ),
    }
    return _CUDA_FUNCS


def _make_matrix(rows: int, cols: int, stride: int, *, fill_zero: bool = False) -> torch.Tensor:
    if stride < cols:
        raise ValueError(f"stride ({stride}) must be >= cols ({cols})")
    storage = torch.zeros(rows * stride, device=TORCH_DEVICE, dtype=torch.float32)
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
    if not fill_zero:
        view.copy_(torch.randn(rows, cols, device=TORCH_DEVICE, dtype=torch.float32))
    return view


def _make_batched_matrix(batch: int, rows: int, cols: int, stride: int) -> torch.Tensor:
    if stride < cols:
        raise ValueError(f"stride ({stride}) must be >= cols ({cols})")
    storage = torch.zeros(batch * rows * stride, device=TORCH_DEVICE, dtype=torch.float32)
    view = torch.as_strided(storage, (batch, rows, cols), (rows * stride, stride, 1))
    view.copy_(torch.randn(batch, rows, cols, device=TORCH_DEVICE, dtype=torch.float32))
    return view


def reconstruct_strided_matrix(logical_tensor: torch.Tensor, *, rows: int, cols: int, stride: int) -> torch.Tensor:
    if stride == cols:
        return logical_tensor.contiguous()
    storage = torch.zeros(rows * stride, device=logical_tensor.device, dtype=logical_tensor.dtype)
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
    view.copy_(logical_tensor)
    return view


def reconstruct_batched_matrix(
    logical_tensor: torch.Tensor, *, batch: int, rows: int, cols: int, stride: int
) -> torch.Tensor:
    if stride == cols:
        return logical_tensor.contiguous()
    storage = torch.zeros(batch * rows * stride, device=logical_tensor.device, dtype=logical_tensor.dtype)
    view = torch.as_strided(storage, (batch, rows, cols), (rows * stride, stride, 1))
    view.copy_(logical_tensor)
    return view


def _ptr(tensor: torch.Tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(tensor.data_ptr())


def _bind(func: ctypes._CFuncPtr, argtypes: list[object]) -> ctypes._CFuncPtr:
    func.argtypes = argtypes
    func.restype = None
    return func


_CUDA_FUNCS: dict[str, ctypes._CFuncPtr] | None = None


__all__ = [
    "CaseSpec",
    "DEFAULT_CASE_SPECS",
    "ensure_cuda",
    "make_case_tensors",
    "reconstruct_batched_matrix",
    "reconstruct_strided_matrix",
    "run_operator",
]
