"""Shared elementwise logical operator with backend switch."""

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

UNARY_OUTPUT_OPS = {
    "log", "exp", "sigmoid", "tanh", "pow", "pow_abs", "floor", "ceiling",
    "exp_limited", "exp_special", "heaviside", "soft_hinge", "ensure_nonzero",
}
INPLACE_SCALAR_OPS = {"add", "scale", "set_const", "invert_elements"}
INPLACE_BINARY_OPS = {"mul", "div", "max", "min", "add_mat"}
VECTOR_OPS = {"vec_apply_exp", "vec_apply_log"}


@dataclass(frozen=True)
class CaseSpec:
    case_id: str
    op: str
    rows: int
    cols: int
    description: str
    scalar: float | None = None
    power: float | None = None
    include_sign: bool = False
    lower_limit: float | None = None
    upper_limit: float | None = None
    epsilon: float | None = None
    mat_preset: str = "signed"
    src_preset: str | None = None
    stride: int | None = None
    src_stride: int | None = None
    atol: float = 1e-4
    rtol: float = 1e-4


DEFAULT_CASE_SPECS = (
    CaseSpec("log_small", "log", 8, 8, "log small positive", mat_preset="positive"),
    CaseSpec("log_padded", "log", 17, 9, "log padded stride", mat_preset="positive", stride=16),
    CaseSpec("log_wide", "log", 33, 65, "log wide positive", mat_preset="positive"),
    CaseSpec("exp_small", "exp", 8, 8, "exp small"),
    CaseSpec("exp_block_boundary", "exp", 31, 17, "exp block boundary"),
    CaseSpec("exp_padded", "exp", 48, 29, "exp padded stride", stride=32),
    CaseSpec("sigmoid_small", "sigmoid", 7, 5, "sigmoid small"),
    CaseSpec("sigmoid_tall", "sigmoid", 64, 17, "sigmoid tall"),
    CaseSpec("sigmoid_padded", "sigmoid", 33, 33, "sigmoid padded stride", stride=40),
    CaseSpec("add_positive", "add", 16, 16, "add positive scalar", scalar=1.25),
    CaseSpec("add_negative", "add", 31, 15, "add negative scalar", scalar=-0.5),
    CaseSpec("add_padded", "add", 20, 12, "add padded stride", scalar=3.0, stride=16),
    CaseSpec("scale_double", "scale", 16, 16, "scale by 2", scalar=2.0),
    CaseSpec("scale_negative", "scale", 33, 17, "scale negative", scalar=-1.5),
    CaseSpec("scale_zero", "scale", 12, 20, "scale zero", scalar=0.0, stride=24),
    CaseSpec("pow_square", "pow", 8, 8, "pow square", power=2.0, mat_preset="positive"),
    CaseSpec("pow_sqrt", "pow", 16, 16, "pow sqrt", power=0.5, mat_preset="positive"),
    CaseSpec("pow_fraction", "pow", 32, 20, "pow fractional", power=1.5, mat_preset="positive", stride=24),
    CaseSpec("pow_abs_unsigned", "pow_abs", 16, 16, "pow abs unsigned", power=2.0),
    CaseSpec("pow_abs_signed", "pow_abs", 17, 9, "pow abs signed", power=1.5, include_sign=True),
    CaseSpec("pow_abs_small_power", "pow_abs", 33, 17, "pow abs small power", power=0.5, include_sign=True, atol=1e-3, rtol=1e-3),
    CaseSpec("floor_zero", "floor", 8, 8, "floor to zero", scalar=0.0),
    CaseSpec("floor_negative", "floor", 16, 16, "floor negative", scalar=-0.75),
    CaseSpec("floor_positive", "floor", 33, 17, "floor positive", scalar=0.5, stride=24),
    CaseSpec("ceiling_one", "ceiling", 8, 8, "ceiling one", scalar=1.0),
    CaseSpec("ceiling_negative", "ceiling", 16, 16, "ceiling negative", scalar=-0.5),
    CaseSpec("ceiling_positive", "ceiling", 20, 33, "ceiling padded", scalar=0.75, stride=40),
    CaseSpec("heaviside_small", "heaviside", 8, 8, "heaviside small"),
    CaseSpec("heaviside_boundary", "heaviside", 31, 17, "heaviside boundary"),
    CaseSpec("heaviside_padded", "heaviside", 40, 11, "heaviside padded", stride=16),
    CaseSpec("soft_hinge_small", "soft_hinge", 8, 8, "soft hinge small", atol=1e-3, rtol=1e-3),
    CaseSpec("soft_hinge_boundary", "soft_hinge", 16, 31, "soft hinge boundary", atol=1e-3, rtol=1e-3),
    CaseSpec("soft_hinge_padded", "soft_hinge", 33, 17, "soft hinge padded", stride=24, atol=1e-3, rtol=1e-3),
    CaseSpec("mul_small", "mul", 8, 8, "mul small", src_preset="signed"),
    CaseSpec("mul_padded", "mul", 16, 31, "mul padded", src_preset="signed", stride=40, src_stride=36),
    CaseSpec("mul_wide", "mul", 33, 65, "mul wide", src_preset="signed"),
    CaseSpec("div_small", "div", 8, 8, "div small", src_preset="positive"),
    CaseSpec("div_padded", "div", 16, 31, "div padded", src_preset="positive", stride=40, src_stride=36),
    CaseSpec("div_wide", "div", 33, 65, "div wide", src_preset="positive"),
    CaseSpec("max_small", "max", 8, 8, "max small", src_preset="signed"),
    CaseSpec("max_padded", "max", 17, 19, "max padded", src_preset="signed", stride=24, src_stride=24),
    CaseSpec("max_wide", "max", 33, 65, "max wide", src_preset="signed"),
    CaseSpec("min_small", "min", 8, 8, "min small", src_preset="signed"),
    CaseSpec("min_padded", "min", 17, 19, "min padded", src_preset="signed", stride=24, src_stride=24),
    CaseSpec("min_wide", "min", 33, 65, "min wide", src_preset="signed"),
    # Formal 179-kernel inventory coverage: one direct public case per
    # previously unrepresented JIT kernel.  Padded cases exercise the ABI
    # stride rather than only a contiguous happy path.
    CaseSpec("tanh_padded", "tanh", 37, 29, "tanh padded", stride=32),
    CaseSpec("exp_limited_bounds", "exp_limited", 41, 23, "exp limited bounds", stride=32, lower_limit=-2.0, upper_limit=1.5),
    CaseSpec("exp_special_signed", "exp_special", 35, 27, "exp special signed", stride=32),
    CaseSpec("invert_elements_positive", "invert_elements", 39, 25, "invert elements positive", mat_preset="positive", stride=32),
    CaseSpec("vec_apply_exp_basic", "vec_apply_exp", 1, 769, "vector exp"),
    CaseSpec("vec_apply_log_mixed", "vec_apply_log", 1, 769, "vector log with non-positive values"),
    CaseSpec("set_const_padded", "set_const", 37, 29, "set const padded", scalar=-0.25, stride=32),
    CaseSpec("add_mat_padded", "add_mat", 37, 29, "add mat padded", scalar=0.75, src_preset="signed", stride=32, src_stride=36),
    CaseSpec("ensure_nonzero_padded", "ensure_nonzero", 37, 29, "ensure nonzero padded", epsilon=0.125, stride=32),
)


def make_case_tensors(spec: CaseSpec) -> dict[str, torch.Tensor]:
    if spec.op in VECTOR_OPS:
        # The 1-D kernels have no MatrixDim ABI; retain rows=1/cols=n in the
        # case descriptor only for the shared L1 workload metadata.
        values = torch.randn(spec.cols, device=TORCH_DEVICE, dtype=torch.float32)
        if spec.op == "vec_apply_log":
            values[::7] = 0.0
            values[1::7] = -1.0
        tensors = {"mat": values}
        if spec.op == "vec_apply_log":
            tensors["flag"] = torch.zeros(1, device=TORCH_DEVICE, dtype=torch.float32)
        return tensors
    mat = _make_matrix(spec.rows, spec.cols, stride=spec.stride, preset=spec.mat_preset)
    tensors = {"mat": mat}
    if spec.op in INPLACE_BINARY_OPS:
        tensors["src"] = _make_matrix(spec.rows, spec.cols, stride=spec.src_stride, preset=spec.src_preset or "signed")
    return tensors


def run_operator(
    backend: str,
    *,
    op: str,
    mat: torch.Tensor,
    rows: int,
    cols: int,
    mat_stride: int,
    src: torch.Tensor | None = None,
    src_stride: int | None = None,
    scalar: float | None = None,
    power: float | None = None,
    include_sign: bool = False,
    lower_limit: float | None = None,
    upper_limit: float | None = None,
    epsilon: float | None = None,
    flag: torch.Tensor | None = None,
    synchronize: bool = True,
) -> torch.Tensor:
    if backend == "cuda":
        return _run_cuda(
            op=op,
            mat=mat,
            rows=rows,
            cols=cols,
            mat_stride=mat_stride,
            src=src,
            src_stride=src_stride,
            scalar=scalar,
            power=power,
            include_sign=include_sign,
            lower_limit=lower_limit,
            upper_limit=upper_limit,
            epsilon=epsilon,
            flag=flag,
            synchronize=synchronize,
        )
    if backend == "triton":
        return _run_triton(
            op=op,
            mat=mat,
            rows=rows,
            cols=cols,
            mat_stride=mat_stride,
            src=src,
            src_stride=src_stride,
            scalar=scalar,
            power=power,
            include_sign=include_sign,
            lower_limit=lower_limit,
            upper_limit=upper_limit,
            epsilon=epsilon,
            flag=flag,
            synchronize=synchronize,
        )
    raise ValueError(f"Unsupported backend: {backend}")


def _run_triton(**kwargs) -> torch.Tensor:
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))

    from kernels.cudamatrix.elementwise_binary import (
        add_scalar_triton,
        div_elements_triton,
        max_elements_triton,
        min_elements_triton,
        mul_elements_triton,
        scale_triton,
        set_const_triton,
        add_mat_triton,
        ensure_nonzero_triton,
    )
    from kernels.cudamatrix.elementwise_unary import (
        ceiling_triton,
        exp_triton,
        exp_limited_triton,
        exp_special_triton,
        floor_triton,
        heaviside_triton,
        log_triton,
        pow_abs_triton,
        pow_triton,
        sigmoid_triton,
        soft_hinge_triton,
        tanh_triton,
        invert_elements_triton,
        vec_apply_exp_triton,
        vec_apply_log_triton,
    )

    op = kwargs["op"]
    mat = kwargs["mat"]
    rows = kwargs["rows"]
    cols = kwargs["cols"]
    mat_stride = kwargs["mat_stride"]

    if op in VECTOR_OPS:
        out = mat.clone()
        if op == "vec_apply_exp":
            vec_apply_exp_triton(out, int(out.numel()))
        else:
            if kwargs["flag"] is None:
                raise ValueError("vec_apply_log requires a device flag buffer")
            vec_apply_log_triton(out, kwargs["flag"], int(out.numel()))
        if kwargs.get("synchronize", True):
            _synchronize(out)
        return out.contiguous()

    if op in UNARY_OUTPUT_OPS:
        out = _allocate_matrix(rows, cols, stride=mat_stride, device=mat.device, dtype=mat.dtype)
        if op == "log":
            log_triton(out, mat, rows, cols, int(out.stride(0)), mat_stride)
        elif op == "exp":
            exp_triton(out, mat, rows, cols, int(out.stride(0)), mat_stride)
        elif op == "sigmoid":
            sigmoid_triton(out, mat, rows, cols, int(out.stride(0)), mat_stride)
        elif op == "tanh":
            tanh_triton(out, mat, rows, cols, int(out.stride(0)), mat_stride)
        elif op == "pow":
            pow_triton(out, mat, rows, cols, int(out.stride(0)), mat_stride, float(kwargs["power"]))
        elif op == "pow_abs":
            pow_abs_triton(out, mat, rows, cols, int(out.stride(0)), mat_stride, float(kwargs["power"]), int(kwargs["include_sign"]))
        elif op == "floor":
            floor_triton(out, mat, rows, cols, int(out.stride(0)), mat_stride, float(kwargs["scalar"]))
        elif op == "ceiling":
            ceiling_triton(out, mat, rows, cols, int(out.stride(0)), mat_stride, float(kwargs["scalar"]))
        elif op == "exp_limited":
            exp_limited_triton(out, mat, rows, cols, int(out.stride(0)), mat_stride, float(kwargs["lower_limit"]), float(kwargs["upper_limit"]))
        elif op == "exp_special":
            exp_special_triton(out, mat, rows, cols, int(out.stride(0)), mat_stride)
        elif op == "heaviside":
            heaviside_triton(out, mat, rows, cols, int(out.stride(0)), mat_stride)
        elif op == "soft_hinge":
            soft_hinge_triton(out, mat, rows, cols, int(out.stride(0)), mat_stride)
        elif op == "ensure_nonzero":
            ensure_nonzero_triton(out, mat, rows, cols, int(out.stride(0)), mat_stride, float(kwargs["epsilon"]))
        else:
            raise ValueError(f"Unsupported Triton unary op: {op}")
        if kwargs.get("synchronize", True):
            _synchronize(out)
        return out.contiguous()

    out = _clone_strided(mat)
    if op == "add":
        add_scalar_triton(out, rows, cols, mat_stride, float(kwargs["scalar"]))
    elif op == "scale":
        scale_triton(out, rows, cols, mat_stride, float(kwargs["scalar"]))
    elif op == "set_const":
        set_const_triton(out, rows, cols, mat_stride, float(kwargs["scalar"]))
    elif op == "invert_elements":
        invert_elements_triton(out, rows, cols, mat_stride)
    elif op == "add_mat":
        add_mat_triton(out, kwargs["src"], rows, cols, mat_stride, int(kwargs["src_stride"]), float(kwargs["scalar"]))
    elif op == "mul":
        mul_elements_triton(out, kwargs["src"], rows, cols, mat_stride, int(kwargs["src_stride"]))
    elif op == "div":
        div_elements_triton(out, kwargs["src"], rows, cols, mat_stride, int(kwargs["src_stride"]))
    elif op == "max":
        max_elements_triton(out, kwargs["src"], rows, cols, mat_stride, int(kwargs["src_stride"]))
    elif op == "min":
        min_elements_triton(out, kwargs["src"], rows, cols, mat_stride, int(kwargs["src_stride"]))
    else:
        raise ValueError(f"Unsupported Triton op: {op}")
    if kwargs.get("synchronize", True):
        _synchronize(out)
    return out.contiguous()


def _run_cuda(**kwargs) -> torch.Tensor:
    funcs = _load_cuda_functions()
    op = kwargs["op"]
    rows = kwargs["rows"]
    cols = kwargs["cols"]
    mat = kwargs["mat"]
    mat_stride = kwargs["mat_stride"]

    if op in VECTOR_OPS:
        out = mat.clone()
        blocks = (int(out.numel()) + 255) // 256
        if op == "vec_apply_exp":
            funcs["vec_apply_exp"](ctypes.c_int(blocks), ctypes.c_int(256), _ptr(out), ctypes.c_int(int(out.numel())))
        else:
            if kwargs["flag"] is None:
                raise ValueError("vec_apply_log requires a device flag buffer")
            funcs["vec_apply_log"](ctypes.c_int(blocks), ctypes.c_int(256), _ptr(out), _ptr(kwargs["flag"]), ctypes.c_int(int(out.numel())))
        if kwargs.get("synchronize", True):
            synchronize_runtime_device()
        return out.contiguous()
    grid = dim3((cols + BLOCK_N - 1) // BLOCK_N, (rows + BLOCK_M - 1) // BLOCK_M, 1)
    block = dim3(BLOCK_N, BLOCK_M, 1)
    mat_dim = MatrixDim(rows, cols, mat_stride)

    if op in UNARY_OUTPUT_OPS:
        out = _allocate_matrix(rows, cols, stride=mat_stride, device=mat.device, dtype=mat.dtype)
        if op == "log":
            funcs["log"](grid, block, _ptr(out), _ptr(mat), mat_dim, ctypes.c_int(mat_stride))
        elif op == "exp":
            funcs["exp"](grid, block, _ptr(out), _ptr(mat), mat_dim, ctypes.c_int(mat_stride))
        elif op == "sigmoid":
            funcs["sigmoid"](grid, block, _ptr(out), _ptr(mat), mat_dim, ctypes.c_int(mat_stride))
        elif op == "tanh":
            funcs["tanh"](grid, block, _ptr(out), _ptr(mat), mat_dim, ctypes.c_int(mat_stride))
        elif op == "pow":
            funcs["pow"](grid, block, _ptr(out), _ptr(mat), ctypes.c_float(float(kwargs["power"])), mat_dim, ctypes.c_int(mat_stride))
        elif op == "pow_abs":
            funcs["pow_abs"](
                grid,
                block,
                _ptr(out),
                _ptr(mat),
                ctypes.c_float(float(kwargs["power"])),
                ctypes.c_bool(bool(kwargs["include_sign"])),
                mat_dim,
                ctypes.c_int(mat_stride),
            )
        elif op == "floor":
            funcs["floor"](grid, block, _ptr(out), _ptr(mat), ctypes.c_float(float(kwargs["scalar"])), mat_dim, ctypes.c_int(mat_stride))
        elif op == "ceiling":
            funcs["ceiling"](grid, block, _ptr(out), _ptr(mat), ctypes.c_float(float(kwargs["scalar"])), mat_dim, ctypes.c_int(mat_stride))
        elif op == "exp_limited":
            funcs["exp_limited"](grid, block, _ptr(out), _ptr(mat), ctypes.c_float(float(kwargs["lower_limit"])), ctypes.c_float(float(kwargs["upper_limit"])), mat_dim, ctypes.c_int(mat_stride))
        elif op == "exp_special":
            funcs["exp_special"](grid, block, _ptr(out), _ptr(mat), mat_dim, ctypes.c_int(mat_stride))
        elif op == "heaviside":
            funcs["heaviside"](grid, block, _ptr(out), _ptr(mat), mat_dim, ctypes.c_int(mat_stride))
        elif op == "soft_hinge":
            funcs["soft_hinge"](grid, block, _ptr(out), _ptr(mat), mat_dim, ctypes.c_int(mat_stride))
        elif op == "ensure_nonzero":
            funcs["ensure_nonzero"](grid, block, _ptr(mat), mat_dim, ctypes.c_float(float(kwargs["epsilon"])), ctypes.c_int(int(out.stride(0))), _ptr(out))
        else:
            raise ValueError(f"Unsupported CUDA unary op: {op}")
        if kwargs.get("synchronize", True):
            synchronize_runtime_device()
        return out.contiguous()

    out = _clone_strided(mat)
    if op == "add":
        funcs["add"](grid, block, _ptr(out), ctypes.c_float(float(kwargs["scalar"])), mat_dim)
    elif op == "scale":
        funcs["scale"](grid, block, _ptr(out), ctypes.c_float(float(kwargs["scalar"])), mat_dim)
    elif op == "set_const":
        funcs["set_const"](grid, block, _ptr(out), ctypes.c_float(float(kwargs["scalar"])), mat_dim)
    elif op == "invert_elements":
        funcs["invert_elements"](grid, block, _ptr(out), mat_dim)
    elif op == "add_mat":
        funcs["add_mat"](grid, block, ctypes.c_float(float(kwargs["scalar"])), _ptr(kwargs["src"]), _ptr(out), mat_dim, ctypes.c_int(int(kwargs["src_stride"])), ctypes.c_int(0))
    elif op in INPLACE_BINARY_OPS:
        src_stride = int(kwargs["src_stride"])
        src = kwargs["src"]
        call = funcs[op]
        call(grid, block, _ptr(out), _ptr(src), mat_dim, ctypes.c_int(src_stride))
    else:
        raise ValueError(f"Unsupported CUDA op: {op}")
    if kwargs.get("synchronize", True):
        synchronize_runtime_device()
    return out.contiguous()


def _make_matrix(rows: int, cols: int, *, stride: int | None, preset: str) -> torch.Tensor:
    stride = stride or cols
    if stride < cols:
        raise ValueError(f"stride ({stride}) must be >= cols ({cols})")
    storage = torch.empty(rows * stride, device=TORCH_DEVICE, dtype=torch.float32)
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
    if preset == "positive":
        values = torch.rand(rows, cols, device=TORCH_DEVICE, dtype=torch.float32) * 2.9 + 0.1
    elif preset == "signed":
        values = torch.rand(rows, cols, device=TORCH_DEVICE, dtype=torch.float32) * 4.0 - 2.0
    else:
        raise ValueError(f"Unsupported preset: {preset}")
    view.copy_(values)
    return view


def _allocate_matrix(rows: int, cols: int, *, stride: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    storage = torch.empty(rows * stride, device=device, dtype=dtype)
    return torch.as_strided(storage, (rows, cols), (stride, 1))


def _clone_strided(mat: torch.Tensor) -> torch.Tensor:
    """Clone a padded-stride view without compacting its layout.

    ``Tensor.clone()`` compacts an ``as_strided`` view to a contiguous
    tensor (row stride == cols).  The in-place elementwise kernels are then
    launched with the *original* ``mat_stride``, addressing beyond the
    compacted storage.  On NVIDIA the out-of-bounds writes land in the
    allocator pool and both backends produce identical garbage (masking the
    bug); on T-Head PPU they fault the device.  Preserve the physical
    stride and backing storage exactly instead.
    """
    if mat.stride(0) == mat.stride(1) * mat.shape[1] and mat.storage_offset() == 0:
        return mat.clone()
    storage_elements = mat.untyped_storage().nbytes() // mat.element_size()
    storage = torch.empty(storage_elements, dtype=mat.dtype, device=mat.device)
    clone = torch.as_strided(storage, mat.size(), mat.stride(), mat.storage_offset())
    clone.copy_(mat)
    return clone


def _ptr(tensor: torch.Tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(tensor.data_ptr())


def _synchronize(tensor: torch.Tensor) -> None:
    if tensor.device.type == "cuda":
        synchronize_runtime_device()
    elif tensor.device.type == "npu":
        torch.npu.synchronize()
    elif tensor.device.type == "mlu":
        torch.mlu.synchronize()


_CUDA_FUNCS: dict[str, ctypes._CFuncPtr] | None = None


def _load_cuda_functions() -> dict[str, ctypes._CFuncPtr]:
    global _CUDA_FUNCS
    if _CUDA_FUNCS is not None:
        return _CUDA_FUNCS

    lib = load_cuda_library()
    funcs = {
        "add": _bind(lib.cudaF_add, [dim3, dim3, ctypes.c_void_p, ctypes.c_float, MatrixDim]),
        "scale": _bind(lib.cudaF_scale, [dim3, dim3, ctypes.c_void_p, ctypes.c_float, MatrixDim]),
        "mul": _bind(lib.cudaF_mul_elements, [dim3, dim3, ctypes.c_void_p, ctypes.c_void_p, MatrixDim, ctypes.c_int]),
        "div": _bind(lib.cudaF_div_elements, [dim3, dim3, ctypes.c_void_p, ctypes.c_void_p, MatrixDim, ctypes.c_int]),
        "max": _bind(lib.cudaF_max, [dim3, dim3, ctypes.c_void_p, ctypes.c_void_p, MatrixDim, ctypes.c_int]),
        "min": _bind(lib.cudaF_min, [dim3, dim3, ctypes.c_void_p, ctypes.c_void_p, MatrixDim, ctypes.c_int]),
        "soft_hinge": _bind(lib.cudaF_soft_hinge, [dim3, dim3, ctypes.c_void_p, ctypes.c_void_p, MatrixDim, ctypes.c_int]),
        "sigmoid": _bind(lib.cudaF_sigmoid, [dim3, dim3, ctypes.c_void_p, ctypes.c_void_p, MatrixDim, ctypes.c_int]),
        "heaviside": _bind(lib.cudaF_heaviside, [dim3, dim3, ctypes.c_void_p, ctypes.c_void_p, MatrixDim, ctypes.c_int]),
        "exp": _bind(lib.cudaF_exp, [dim3, dim3, ctypes.c_void_p, ctypes.c_void_p, MatrixDim, ctypes.c_int]),
        "pow": _bind(lib.cudaF_pow, [dim3, dim3, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float, MatrixDim, ctypes.c_int]),
        "ceiling": _bind(lib.cudaF_ceiling, [dim3, dim3, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float, MatrixDim, ctypes.c_int]),
        "floor": _bind(lib.cudaF_floor, [dim3, dim3, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float, MatrixDim, ctypes.c_int]),
        "log": _bind(lib.cudaF_log, [dim3, dim3, ctypes.c_void_p, ctypes.c_void_p, MatrixDim, ctypes.c_int]),
        "pow_abs": _bind(
            lib.cudaF_pow_abs,
            [dim3, dim3, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float, ctypes.c_bool, MatrixDim, ctypes.c_int],
        ),
        "tanh": _bind(lib.cudaF_tanh, [dim3, dim3, ctypes.c_void_p, ctypes.c_void_p, MatrixDim, ctypes.c_int]),
        "exp_limited": _bind(lib.cudaF_exp_limited, [dim3, dim3, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float, ctypes.c_float, MatrixDim, ctypes.c_int]),
        "exp_special": _bind(lib.cudaF_exp_special, [dim3, dim3, ctypes.c_void_p, ctypes.c_void_p, MatrixDim, ctypes.c_int]),
        "invert_elements": _bind(lib.cudaF_invert_elements, [dim3, dim3, ctypes.c_void_p, MatrixDim]),
        "vec_apply_exp": _bind(lib.cudaF_vec_apply_exp, [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int]),
        "vec_apply_log": _bind(lib.cudaF_vec_apply_log, [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]),
        "set_const": _bind(lib.cudaF_set_const, [dim3, dim3, ctypes.c_void_p, ctypes.c_float, MatrixDim]),
        "add_mat": _bind(lib.cudaF_add_mat, [dim3, dim3, ctypes.c_float, ctypes.c_void_p, ctypes.c_void_p, MatrixDim, ctypes.c_int, ctypes.c_int]),
        "ensure_nonzero": _bind(lib.cudaF_ensure_nonzero, [dim3, dim3, ctypes.c_void_p, MatrixDim, ctypes.c_float, ctypes.c_int, ctypes.c_void_p]),
    }
    _CUDA_FUNCS = funcs
    return funcs


def _bind(func: ctypes._CFuncPtr, argtypes: list[object]) -> ctypes._CFuncPtr:
    func.argtypes = argtypes
    func.restype = None
    return func


def reconstruct_strided_matrix(
    logical_tensor: torch.Tensor,
    *,
    rows: int,
    cols: int,
    stride: int,
) -> torch.Tensor:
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
