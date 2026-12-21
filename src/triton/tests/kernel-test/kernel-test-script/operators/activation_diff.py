"""Shared activation_diff logical operators with backend switch."""

from __future__ import annotations

import ctypes
import sys
from dataclasses import dataclass
from pathlib import Path

import torch

from operators._shared_cuda import MatrixDim, dim3, ensure_cuda, load_cuda_library, synchronize_runtime_device, TORCH_DEVICE


REPO_ROOT = Path(__file__).resolve().parents[6]
SRC_ROOT = REPO_ROOT / "src" / "triton"
BLOCK_M = 16
BLOCK_N = 16
DIFF_XENT_BLOCK_Y = 128


@dataclass(frozen=True)
class CaseSpec:
    case_id: str
    op: str
    rows: int
    cols: int
    description: str
    mat_stride: int | None = None
    group_size: int = 1
    power: float = 2.0
    preset: str = "randn"
    atol: float = 1e-4
    rtol: float = 1e-4


DEFAULT_CASE_SPECS = (
    CaseSpec("diff_sigmoid_small", "diff_sigmoid", 4, 8, "diff sigmoid small"),
    CaseSpec("diff_sigmoid_compat", "diff_sigmoid", 100, 111, "diff sigmoid kaldi compat"),
    CaseSpec("diff_sigmoid_padded", "diff_sigmoid", 33, 33, "diff sigmoid padded", mat_stride=64),
    CaseSpec("diff_sigmoid_plateau", "diff_sigmoid", 8, 16, "diff sigmoid plateau", preset="plateau"),
    CaseSpec("diff_tanh_small", "diff_tanh", 4, 8, "diff tanh small"),
    CaseSpec("diff_tanh_compat", "diff_tanh", 100, 111, "diff tanh kaldi compat"),
    CaseSpec("diff_tanh_padded", "diff_tanh", 33, 33, "diff tanh padded", mat_stride=64),
    CaseSpec("diff_tanh_y_zero", "diff_tanh", 4, 8, "diff tanh y zero", preset="y_zero"),
    CaseSpec("parametric_relu_small", "parametric_relu", 4, 8, "parametric relu small"),
    CaseSpec("parametric_relu_compat", "parametric_relu", 64, 128, "parametric relu compat"),
    CaseSpec("parametric_relu_padded", "parametric_relu", 33, 33, "parametric relu padded", mat_stride=64),
    CaseSpec("parametric_relu_identity", "parametric_relu", 8, 16, "parametric relu identity", preset="identity"),
    CaseSpec("diff_parametric_relu_small", "diff_parametric_relu", 4, 8, "diff parametric relu small"),
    CaseSpec("diff_parametric_relu_compat", "diff_parametric_relu", 64, 128, "diff parametric relu compat"),
    CaseSpec("diff_parametric_relu_padded", "diff_parametric_relu", 33, 33, "diff parametric relu padded", mat_stride=64),
    CaseSpec("diff_parametric_relu_all_pos", "diff_parametric_relu", 8, 8, "diff parametric relu all positive", preset="all_pos"),
    CaseSpec("group_pnorm_basic", "group_pnorm", 16, 16, "group pnorm basic", group_size=4, power=2.0, atol=1e-3, rtol=1e-3),
    CaseSpec("group_pnorm_p1", "group_pnorm", 32, 32, "group pnorm p1", group_size=8, power=1.0, atol=1e-3, rtol=1e-3),
    CaseSpec("group_pnorm_kaldi_k5", "group_pnorm", 100, 250, "group pnorm kaldi compat k5", group_size=5, power=1.4, preset="floor_nonneg", atol=1e-3, rtol=1e-3),
    CaseSpec("group_pnorm_kaldi_k6", "group_pnorm", 120, 120, "group pnorm kaldi compat k6", group_size=6, power=2.0, preset="floor_nonneg", atol=1e-3, rtol=1e-3),
    CaseSpec("group_pnorm_gs1", "group_pnorm", 4, 8, "group pnorm group_size 1", group_size=1, power=2.0, atol=1e-4, rtol=1e-4),
    CaseSpec("group_max_basic", "group_max", 16, 16, "group max basic", group_size=4),
    CaseSpec("group_max_floor_relu", "group_max", 100, 250, "group max kaldi compat floor relu", group_size=5, preset="floor_nonneg"),
    CaseSpec("group_max_large", "group_max", 120, 120, "group max large", group_size=8, preset="floor_nonneg"),
    CaseSpec("group_max_gs1", "group_max", 4, 8, "group max group_size 1", group_size=1),
    CaseSpec("group_max_deriv_small", "group_max_deriv", 4, 8, "group max deriv small", group_size=2),
    CaseSpec("group_max_deriv_compat", "group_max_deriv", 128, 160, "group max deriv compat", group_size=5),
    CaseSpec("group_max_deriv_all_equal", "group_max_deriv", 4, 8, "group max deriv all equal", group_size=2, preset="all_equal"),
    CaseSpec("mul_rows_group_mat_small", "mul_rows_group_mat", 16, 16, "mul rows group mat small", group_size=4),
    CaseSpec("mul_rows_group_mat_compat", "mul_rows_group_mat", 150, 150, "mul rows group mat kaldi compat", group_size=5),
    CaseSpec("mul_rows_group_mat_identity", "mul_rows_group_mat", 8, 16, "mul rows group mat identity", group_size=4, preset="identity"),
    CaseSpec("diff_xent_log_small", "diff_xent_log", 8, 4, "diff xent log small", atol=1e-5, rtol=1e-5),
    CaseSpec("diff_xent_mat_small", "diff_xent_mat", 8, 4, "diff xent mat small", atol=1e-5, rtol=1e-5),
    CaseSpec("diff_xent_log_compat", "diff_xent_log", 100, 111, "diff xent log kaldi compat", atol=1e-5, rtol=1e-5),
    CaseSpec("diff_xent_mat_compat", "diff_xent_mat", 100, 111, "diff xent mat kaldi compat", atol=1e-5, rtol=1e-5),
    CaseSpec("diff_xent_log_single_row", "diff_xent_log", 1, 3, "diff xent log single row", preset="single_row", atol=1e-5, rtol=1e-5),
    CaseSpec("diff_xent_mat_single_row", "diff_xent_mat", 1, 3, "diff xent mat single row", preset="single_row", atol=1e-5, rtol=1e-5),
)


def make_case_tensors(spec: CaseSpec) -> dict[str, torch.Tensor]:
    stride = spec.mat_stride or spec.cols
    if spec.op in {"diff_sigmoid", "diff_tanh"}:
        return _make_diff_activation_inputs(spec, stride)
    if spec.op == "parametric_relu":
        return _make_parametric_relu_inputs(spec, stride)
    if spec.op == "diff_parametric_relu":
        return _make_diff_parametric_relu_inputs(spec, stride)
    if spec.op == "group_pnorm":
        return _make_group_inputs(spec, stride)
    if spec.op == "group_max":
        return _make_group_inputs(spec, stride)
    if spec.op == "group_max_deriv":
        return _make_group_max_deriv_inputs(spec, stride)
    if spec.op == "mul_rows_group_mat":
        return _make_mul_rows_group_mat_inputs(spec, stride)
    if spec.op in {"diff_xent_log", "diff_xent_mat"}:
        return _make_diff_xent_inputs(spec, stride)
    raise ValueError(f"Unsupported op: {spec.op}")


def make_l1_workspace(backend: str, **kwargs) -> dict[str, torch.Tensor] | None:
    """Keep group-pnorm output allocation outside the CUDA-event interval."""
    del backend
    if kwargs["op"] == "group_pnorm":
        rows = int(kwargs["rows"])
        out_cols = int(kwargs["cols"]) // int(kwargs["group_size"])
        return {"out": torch.empty((rows, out_cols), device=kwargs["x"].device, dtype=kwargs["x"].dtype)}
    return None


def run_operator(
    backend: str,
    *,
    op: str,
    rows: int,
    cols: int,
    mat_stride: int,
    e: torch.Tensor | None = None,
    y: torch.Tensor | None = None,
    x: torch.Tensor | None = None,
    a: torch.Tensor | None = None,
    b: torch.Tensor | None = None,
    vec: torch.Tensor | None = None,
    maxv: torch.Tensor | None = None,
    vec_tgt: torch.Tensor | None = None,
    group_size: int = 1,
    power: float = 2.0,
    synchronize: bool = True,
    _l1_workspace: dict[str, torch.Tensor] | None = None,
) -> torch.Tensor:
    if backend == "cuda":
        return _run_cuda(
            op=op,
            rows=rows,
            cols=cols,
            mat_stride=mat_stride,
            e=e,
            y=y,
            x=x,
            a=a,
            b=b,
            vec=vec,
            maxv=maxv,
            vec_tgt=vec_tgt,
            group_size=group_size,
            power=power,
            synchronize=synchronize,
            _l1_workspace=_l1_workspace,
        )
    if backend == "triton":
        return _run_triton(
            op=op,
            rows=rows,
            cols=cols,
            mat_stride=mat_stride,
            e=e,
            y=y,
            x=x,
            a=a,
            b=b,
            vec=vec,
            maxv=maxv,
            vec_tgt=vec_tgt,
            group_size=group_size,
            power=power,
            synchronize=synchronize,
            _l1_workspace=_l1_workspace,
        )
    raise ValueError(f"Unsupported backend: {backend}")


def _run_triton(**kwargs) -> torch.Tensor:
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))
    from kernels.cudamatrix.activation_diff import (
        calc_group_max_deriv_triton,
        diff_parametric_relu_triton,
        diff_sigmoid_triton,
        diff_tanh_triton,
        diff_xent_triton,
        group_max_triton,
        group_pnorm_triton,
        mul_rows_group_mat_triton,
        parametric_relu_triton,
    )

    op = kwargs["op"]
    if op == "diff_sigmoid":
        out = diff_sigmoid_triton(kwargs["e"], kwargs["y"])
    elif op == "diff_tanh":
        out = diff_tanh_triton(kwargs["e"], kwargs["y"])
    elif op == "parametric_relu":
        out = parametric_relu_triton(kwargs["x"], kwargs["a"], kwargs["b"])
    elif op == "diff_parametric_relu":
        out = diff_parametric_relu_triton(kwargs["e"], kwargs["y"], kwargs["a"], kwargs["b"])
    elif op == "group_pnorm":
        workspace = kwargs.get("_l1_workspace")
        out = group_pnorm_triton(
            kwargs["x"], kwargs["group_size"], kwargs["power"],
            y=workspace["out"] if workspace is not None else None,
        )
    elif op == "group_max":
        out = group_max_triton(kwargs["x"], kwargs["group_size"])
    elif op == "group_max_deriv":
        out = calc_group_max_deriv_triton(kwargs["vec"], kwargs["maxv"], kwargs["group_size"])
    elif op == "mul_rows_group_mat":
        out = kwargs["y"].clone()
        mul_rows_group_mat_triton(out, kwargs["x"], kwargs["group_size"])
    elif op == "diff_xent_log":
        mat = kwargs["x"].clone()
        out = diff_xent_triton(mat, kwargs["vec_tgt"])
    elif op == "diff_xent_mat":
        out = kwargs["x"].clone()
        diff_xent_triton(out, kwargs["vec_tgt"])
    else:
        raise ValueError(f"Unsupported Triton op: {op}")
    if kwargs.get("synchronize", True):
        synchronize_runtime_device()
    return out.contiguous()


def _run_cuda(**kwargs) -> torch.Tensor:
    funcs = _load_cuda_functions()
    op = kwargs["op"]
    rows = kwargs["rows"]
    cols = kwargs["cols"]
    stride = kwargs["mat_stride"]

    if op in {"diff_sigmoid", "diff_tanh", "parametric_relu", "diff_parametric_relu", "group_max_deriv", "mul_rows_group_mat"}:
        grid = _simple_grid(rows, cols)
        block = dim3(BLOCK_N, BLOCK_M, 1)
    elif op == "group_max":
        grid, block = _group_max_launch(rows, kwargs["group_size"])
    elif op == "group_pnorm":
        out_cols = cols // kwargs["group_size"]
        grid = _simple_grid(rows, out_cols)
        block = dim3(BLOCK_N, BLOCK_M, 1)
    elif op in {"diff_xent_log", "diff_xent_mat"}:
        grid = dim3(1, (rows + DIFF_XENT_BLOCK_Y - 1) // DIFF_XENT_BLOCK_Y, 1)
        block = dim3(1, DIFF_XENT_BLOCK_Y, 1)
    else:
        raise ValueError(f"Unsupported CUDA op: {op}")

    if op == "diff_sigmoid":
        out = _allocate_matrix(rows, cols, stride=stride, device=kwargs["e"].device, dtype=kwargs["e"].dtype)
        funcs["diff_sigmoid"](grid, block, _ptr(out), _ptr(kwargs["e"]), _ptr(kwargs["y"]), MatrixDim(rows, cols, int(out.stride(0))), ctypes.c_int(int(kwargs["e"].stride(0))), ctypes.c_int(int(kwargs["y"].stride(0))))
    elif op == "diff_tanh":
        out = _allocate_matrix(rows, cols, stride=stride, device=kwargs["e"].device, dtype=kwargs["e"].dtype)
        funcs["diff_tanh"](grid, block, _ptr(out), _ptr(kwargs["e"]), _ptr(kwargs["y"]), MatrixDim(rows, cols, int(out.stride(0))), ctypes.c_int(int(kwargs["e"].stride(0))), ctypes.c_int(int(kwargs["y"].stride(0))))
    elif op == "parametric_relu":
        out = _allocate_matrix(rows, cols, stride=stride, device=kwargs["x"].device, dtype=kwargs["x"].dtype)
        funcs["parametric_relu"](grid, block, _ptr(out), _ptr(kwargs["x"]), MatrixDim(rows, cols, int(out.stride(0))), ctypes.c_int(int(kwargs["x"].stride(0))), _ptr(kwargs["a"]), _ptr(kwargs["b"]))
    elif op == "diff_parametric_relu":
        out = _allocate_matrix(rows, cols, stride=stride, device=kwargs["e"].device, dtype=kwargs["e"].dtype)
        funcs["diff_parametric_relu"](grid, block, _ptr(out), _ptr(kwargs["e"]), _ptr(kwargs["y"]), MatrixDim(rows, cols, int(out.stride(0))), ctypes.c_int(int(kwargs["e"].stride(0))), ctypes.c_int(int(kwargs["y"].stride(0))), _ptr(kwargs["a"]), _ptr(kwargs["b"]))
    elif op == "group_pnorm":
        out_cols = cols // kwargs["group_size"]
        workspace = kwargs.get("_l1_workspace")
        out = workspace["out"] if workspace is not None else torch.empty((rows, out_cols), device=kwargs["x"].device, dtype=kwargs["x"].dtype)
        funcs["group_pnorm"](grid, block, _ptr(out), _ptr(kwargs["x"]), MatrixDim(rows, out_cols, int(out.stride(0))), ctypes.c_int(int(kwargs["x"].stride(0))), ctypes.c_int(int(kwargs["group_size"])), ctypes.c_float(float(kwargs["power"])))
    elif op == "group_max":
        out_cols = cols // kwargs["group_size"]
        out = torch.empty((rows, out_cols), device=kwargs["x"].device, dtype=kwargs["x"].dtype)
        funcs["group_max"](grid, block, _ptr(out), _ptr(kwargs["x"]), MatrixDim(rows, out_cols, int(out.stride(0))), ctypes.c_int(int(kwargs["x"].stride(0))), ctypes.c_int(int(kwargs["group_size"])))
    elif op == "group_max_deriv":
        out = _allocate_matrix(rows, cols, stride=stride, device=kwargs["vec"].device, dtype=kwargs["vec"].dtype)
        funcs["calc_group_max_deriv"](grid, block, _ptr(out), _ptr(kwargs["vec"]), _ptr(kwargs["maxv"]), MatrixDim(rows, cols, int(out.stride(0))), ctypes.c_int(int(kwargs["vec"].stride(0))), ctypes.c_int(int(kwargs["maxv"].stride(0))), ctypes.c_int(int(kwargs["group_size"])))
    elif op == "mul_rows_group_mat":
        out = kwargs["y"].clone()
        funcs["mul_rows_group_mat"](grid, block, _ptr(out), _ptr(kwargs["x"]), MatrixDim(rows, cols, int(out.stride(0))), ctypes.c_int(int(kwargs["x"].stride(0))), ctypes.c_int(int(kwargs["group_size"])))
    elif op in {"diff_xent_log", "diff_xent_mat"}:
        mat = kwargs["x"].clone()
        log_post = torch.empty(rows, device=mat.device, dtype=mat.dtype)
        funcs["diff_xent"](grid, block, _ptr(kwargs["vec_tgt"]), _ptr(mat), _ptr(log_post), MatrixDim(rows, cols, int(mat.stride(0))))
        out = log_post if op == "diff_xent_log" else mat
    else:
        raise ValueError(f"Unsupported CUDA op: {op}")
    if kwargs.get("synchronize", True):
        synchronize_runtime_device()
    return out.contiguous()


def _make_diff_activation_inputs(spec: CaseSpec, stride: int) -> dict[str, torch.Tensor]:
    e = _make_strided_matrix(spec.rows, spec.cols, stride=stride)
    y = _make_strided_matrix(spec.rows, spec.cols, stride=stride, preset="sigmoid" if spec.op == "diff_sigmoid" else "tanh")
    if spec.preset == "plateau":
        y.fill_(0.5)
        e.fill_(1.0)
    elif spec.preset == "y_zero":
        y.zero_()
    return {"e": e, "y": y}


def _make_parametric_relu_inputs(spec: CaseSpec, stride: int) -> dict[str, torch.Tensor]:
    x = _make_strided_matrix(spec.rows, spec.cols, stride=stride)
    if spec.preset == "identity":
        a = torch.ones(spec.cols, device=TORCH_DEVICE, dtype=torch.float32)
        b = torch.ones(spec.cols, device=TORCH_DEVICE, dtype=torch.float32)
    else:
        a = torch.rand(spec.cols, device=TORCH_DEVICE, dtype=torch.float32) + 0.5
        b = torch.rand(spec.cols, device=TORCH_DEVICE, dtype=torch.float32) * 0.1
    return {"x": x, "a": a, "b": b}


def _make_diff_parametric_relu_inputs(spec: CaseSpec, stride: int) -> dict[str, torch.Tensor]:
    e = _make_strided_matrix(spec.rows, spec.cols, stride=stride)
    if spec.preset == "all_pos":
        y = _make_strided_matrix(spec.rows, spec.cols, stride=stride, preset="ones")
        a = torch.rand(spec.cols, device=TORCH_DEVICE, dtype=torch.float32) + 1.0
        b = torch.rand(spec.cols, device=TORCH_DEVICE, dtype=torch.float32) * 0.1
    else:
        x = _make_strided_matrix(spec.rows, spec.cols, stride=stride)
        a = torch.rand(spec.cols, device=TORCH_DEVICE, dtype=torch.float32) + 0.5
        b = torch.rand(spec.cols, device=TORCH_DEVICE, dtype=torch.float32) * 0.1
        # Avoid exact zeros in x: they make y == 0, where kaldi's CUDA device
        # kernel (y > 0) and kaldi's CPU reference / Triton (y >= 0) disagree
        # by design.  The gate should compare well-defined inputs only.
        x[x == 0.0] = 1e-20
        y = _allocate_matrix(spec.rows, spec.cols, stride=stride, device=x.device, dtype=x.dtype)
        y.copy_(torch.where(x >= 0.0, a.unsqueeze(0) * x, b.unsqueeze(0) * x))
    return {"e": e, "y": y, "a": a, "b": b}


def _make_group_inputs(spec: CaseSpec, stride: int) -> dict[str, torch.Tensor]:
    x = _make_strided_matrix(spec.rows, spec.cols, stride=stride)
    if spec.preset == "floor_nonneg":
        x.clamp_(min=0.0)
    return {"x": x}


def _make_group_max_deriv_inputs(spec: CaseSpec, stride: int) -> dict[str, torch.Tensor]:
    if spec.preset == "all_equal":
        vec = _make_strided_matrix(spec.rows, spec.cols, stride=stride, preset="ones")
    else:
        vec = _make_strided_matrix(spec.rows, spec.cols, stride=stride)
    groups = spec.cols // spec.group_size
    maxv = vec.contiguous().view(spec.rows, groups, spec.group_size).max(dim=2).values.contiguous()
    return {"vec": vec, "maxv": maxv}


def _make_mul_rows_group_mat_inputs(spec: CaseSpec, stride: int) -> dict[str, torch.Tensor]:
    y = _make_strided_matrix(spec.rows, spec.cols, stride=stride)
    groups = spec.cols // spec.group_size
    if spec.preset == "identity":
        x = torch.ones((spec.rows, groups), device=TORCH_DEVICE, dtype=torch.float32)
    else:
        x = torch.rand((spec.rows, groups), device=TORCH_DEVICE, dtype=torch.float32) + 0.1
    return {"y": y, "x": x}


def _make_diff_xent_inputs(spec: CaseSpec, stride: int) -> dict[str, torch.Tensor]:
    if spec.preset == "single_row":
        x = _allocate_matrix(spec.rows, spec.cols, stride=stride, device=torch.device(TORCH_DEVICE), dtype=torch.float32)
        x.copy_(torch.tensor([[0.1, 0.5, 0.4]], device=TORCH_DEVICE, dtype=torch.float32))
        vec_tgt = torch.tensor([1], device=TORCH_DEVICE, dtype=torch.int32)
        return {"x": x, "vec_tgt": vec_tgt}
    x = _make_prob_matrix(spec.rows, spec.cols, stride=stride)
    vec_tgt = torch.randint(0, spec.cols, (spec.rows,), device=TORCH_DEVICE, dtype=torch.int32)
    return {"x": x, "vec_tgt": vec_tgt}


def _make_prob_matrix(rows: int, cols: int, *, stride: int) -> torch.Tensor:
    mat = _allocate_matrix(rows, cols, stride=stride, device=torch.device(TORCH_DEVICE), dtype=torch.float32)
    mat.copy_(torch.rand(rows, cols, device=TORCH_DEVICE, dtype=torch.float32) + 1e-4)
    return mat


def _make_strided_matrix(rows: int, cols: int, *, stride: int, preset: str = "randn") -> torch.Tensor:
    mat = _allocate_matrix(rows, cols, stride=stride, device=torch.device(TORCH_DEVICE), dtype=torch.float32)
    if preset == "randn":
        mat.copy_(torch.randn(rows, cols, device=TORCH_DEVICE, dtype=torch.float32))
    elif preset == "sigmoid":
        mat.copy_(torch.sigmoid(torch.randn(rows, cols, device=TORCH_DEVICE, dtype=torch.float32)))
    elif preset == "tanh":
        mat.copy_(torch.tanh(torch.randn(rows, cols, device=TORCH_DEVICE, dtype=torch.float32)))
    elif preset == "ones":
        mat.fill_(1.0)
    else:
        raise ValueError(f"Unsupported preset: {preset}")
    return mat


def _allocate_matrix(rows: int, cols: int, *, stride: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if stride < cols:
        raise ValueError(f"stride ({stride}) must be >= cols ({cols})")
    storage = torch.empty(rows * stride, device=device, dtype=dtype)
    return torch.as_strided(storage, (rows, cols), (stride, 1))


def _simple_grid(rows: int, cols: int) -> dim3:
    return dim3((cols + BLOCK_N - 1) // BLOCK_N, (rows + BLOCK_M - 1) // BLOCK_M, 1)


def _group_max_launch(rows: int, group_size: int) -> tuple[dim3, dim3]:
    threads_per_group = 256
    while threads_per_group * 3 // 2 >= group_size:
        threads_per_group >>= 1
    if group_size == 1:
        threads_per_group = 1
    return dim3(rows, 1, 1), dim3(threads_per_group, 256 // threads_per_group, 1)


def _ptr(tensor: torch.Tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(tensor.data_ptr())


_CUDA_FUNCS: dict[str, ctypes._CFuncPtr] | None = None


def _load_cuda_functions() -> dict[str, ctypes._CFuncPtr]:
    global _CUDA_FUNCS
    if _CUDA_FUNCS is not None:
        return _CUDA_FUNCS
    lib = load_cuda_library()
    _CUDA_FUNCS = {
        "diff_sigmoid": _bind(lib.cudaF_diff_sigmoid, [dim3, dim3, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, MatrixDim, ctypes.c_int, ctypes.c_int]),
        "diff_tanh": _bind(lib.cudaF_diff_tanh, [dim3, dim3, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, MatrixDim, ctypes.c_int, ctypes.c_int]),
        "parametric_relu": _bind(lib.cudaF_parametric_relu, [dim3, dim3, ctypes.c_void_p, ctypes.c_void_p, MatrixDim, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]),
        "diff_parametric_relu": _bind(lib.cudaF_diff_parametric_relu, [dim3, dim3, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, MatrixDim, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]),
        "group_pnorm": _bind(lib.cudaF_group_pnorm, [dim3, dim3, ctypes.c_void_p, ctypes.c_void_p, MatrixDim, ctypes.c_int, ctypes.c_int, ctypes.c_float]),
        "group_max": _bind(lib.cudaF_group_max, [dim3, dim3, ctypes.c_void_p, ctypes.c_void_p, MatrixDim, ctypes.c_int, ctypes.c_int]),
        "calc_group_max_deriv": _bind(lib.cudaF_calc_group_max_deriv, [dim3, dim3, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, MatrixDim, ctypes.c_int, ctypes.c_int, ctypes.c_int]),
        "mul_rows_group_mat": _bind(lib.cudaF_mul_rows_group_mat, [dim3, dim3, ctypes.c_void_p, ctypes.c_void_p, MatrixDim, ctypes.c_int, ctypes.c_int]),
        "diff_xent": _bind(lib.cudaF_diff_xent, [dim3, dim3, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, MatrixDim]),
    }
    return _CUDA_FUNCS


def _bind(func: ctypes._CFuncPtr, argtypes: list[object]) -> ctypes._CFuncPtr:
    func.argtypes = argtypes
    func.restype = None
    return func


def reconstruct_strided_matrix(logical_tensor: torch.Tensor, *, rows: int, cols: int, stride: int) -> torch.Tensor:
    if stride == cols:
        return logical_tensor.contiguous()
    storage = torch.zeros(rows * stride, device=logical_tensor.device, dtype=logical_tensor.dtype)
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
    view.copy_(logical_tensor)
    return view


__all__ = [
    "CaseSpec",
    "DEFAULT_CASE_SPECS",
    "ensure_cuda",
    "make_case_tensors",
    "reconstruct_strided_matrix",
    "run_operator",
]
