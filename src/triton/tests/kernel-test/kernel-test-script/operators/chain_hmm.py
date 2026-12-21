"""Shared chain_hmm logical operators with backend switch."""

from __future__ import annotations

import ctypes
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from operators._shared_cuda import MatrixDim, dim3, ensure_cuda, load_cuda_library, synchronize_runtime_device, TORCH_DEVICE
from runtime.artifact_loader import load_public_library


REPO_ROOT = Path(__file__).resolve().parents[6]
SRC_ROOT = REPO_ROOT / "src" / "triton"
CU1DBLOCK = 256
CU2DBLOCK = 16


@dataclass(frozen=True)
class CaseSpec:
    case_id: str
    op: str
    description: str
    params: dict[str, Any] = field(default_factory=dict)
    atol: float = 1e-4
    rtol: float = 1e-4


DEFAULT_CASE_SPECS = (
    CaseSpec("chain_forward_small", "chain_hmm_forward", "chain hmm forward small", {"num_sequences": 4, "num_hmm_states": 8, "num_pdf": 5, "prob_stride": 8}),
    CaseSpec("chain_forward_padded", "chain_hmm_forward", "chain hmm forward padded stride", {"num_sequences": 17, "num_hmm_states": 12, "num_pdf": 7, "prob_stride": 20}),
    CaseSpec("chain_backward_small", "chain_hmm_backward", "chain hmm backward small", {"num_sequences": 4, "num_hmm_states": 8, "num_pdf": 5, "prob_stride": 8, "deriv_stride": 8}),
    CaseSpec("chain_backward_padded", "chain_hmm_backward", "chain hmm backward padded stride", {"num_sequences": 9, "num_hmm_states": 16, "num_pdf": 6, "prob_stride": 12, "deriv_stride": 14}),
    CaseSpec("penalize_small", "penalize_out_of_range", "penalize out of range small", {"rows": 8, "cols": 16, "in_stride": 20, "out_stride": 20, "limit": 1.5, "scale": 0.2}),
    CaseSpec("penalize_padded", "penalize_out_of_range", "penalize out of range padded", {"rows": 33, "cols": 17, "in_stride": 24, "out_stride": 24, "limit": 2.0, "scale": 0.05}),
)


def make_case_tensors(spec: CaseSpec) -> dict[str, torch.Tensor]:
    p = spec.params
    op = spec.op

    if op in {"chain_hmm_forward", "chain_hmm_backward"}:
        num_sequences = int(p["num_sequences"])
        num_hmm_states = int(p["num_hmm_states"])
        num_pdf = int(p["num_pdf"])
        prob_stride = int(p["prob_stride"])
        (
            bt_pairs,
            bt_hmm_state,
            bt_pdf_id,
            bt_prob,
            ft_pairs,
            ft_hmm_state,
            ft_pdf_id,
            ft_prob,
        ) = _make_simple_hmm(num_hmm_states=num_hmm_states, num_pdf=num_pdf, device=TORCH_DEVICE)

        probs = _make_matrix(num_pdf, num_sequences, stride=prob_stride, positive=True)
        prev_alpha = _make_matrix(num_hmm_states + 1, num_sequences, stride=num_sequences, positive=True)
        prev_alpha[num_hmm_states, :].copy_(torch.rand(num_sequences, device=TORCH_DEVICE, dtype=torch.float32) + 1.0)
        this_alpha = torch.zeros(num_hmm_states, num_sequences, device=TORCH_DEVICE, dtype=torch.float32)

        out = {
            "bt_pairs": bt_pairs,
            "bt_hmm_state": bt_hmm_state,
            "bt_pdf_id": bt_pdf_id,
            "bt_prob": bt_prob,
            "ft_pairs": ft_pairs,
            "ft_hmm_state": ft_hmm_state,
            "ft_pdf_id": ft_pdf_id,
            "ft_prob": ft_prob,
            "probs": probs,
            "prev_alpha": prev_alpha,
            "this_alpha": this_alpha,
        }
        if op == "chain_hmm_backward":
            deriv_stride = int(p.get("deriv_stride", num_sequences))
            next_beta = _make_matrix(num_hmm_states, num_sequences, stride=num_sequences, positive=True)
            this_beta = torch.zeros(num_hmm_states, num_sequences, device=TORCH_DEVICE, dtype=torch.float32)
            log_prob_deriv = _make_matrix(num_pdf, num_sequences, stride=deriv_stride, positive=False)
            out.update(
                {
                    "next_beta": next_beta,
                    "this_beta": this_beta,
                    "log_prob_deriv": log_prob_deriv,
                }
            )
        return out

    if op == "penalize_out_of_range":
        rows = int(p["rows"])
        cols = int(p["cols"])
        in_stride = int(p.get("in_stride", cols))
        out_stride = int(p.get("out_stride", cols))
        in_data = _make_matrix(rows, cols, stride=in_stride, positive=False)
        out_deriv = _make_matrix(rows, cols, stride=out_stride, positive=False) * 0.1
        return {"in_data": in_data, "out_deriv": out_deriv}

    raise ValueError(f"Unsupported op: {op}")


def run_operator(
    backend: str,
    *,
    op: str,
    bt_pairs: torch.Tensor | None = None,
    bt_hmm_state: torch.Tensor | None = None,
    bt_pdf_id: torch.Tensor | None = None,
    bt_prob: torch.Tensor | None = None,
    ft_pairs: torch.Tensor | None = None,
    ft_hmm_state: torch.Tensor | None = None,
    ft_pdf_id: torch.Tensor | None = None,
    ft_prob: torch.Tensor | None = None,
    probs: torch.Tensor | None = None,
    prev_alpha: torch.Tensor | None = None,
    this_alpha: torch.Tensor | None = None,
    next_beta: torch.Tensor | None = None,
    this_beta: torch.Tensor | None = None,
    log_prob_deriv: torch.Tensor | None = None,
    in_data: torch.Tensor | None = None,
    out_deriv: torch.Tensor | None = None,
    num_sequences: int | None = None,
    num_hmm_states: int | None = None,
    num_pdf: int | None = None,
    prob_stride: int | None = None,
    deriv_stride: int | None = None,
    rows: int | None = None,
    cols: int | None = None,
    in_stride: int | None = None,
    out_stride: int | None = None,
    limit: float = 1.5,
    scale: float = 0.2,
) -> torch.Tensor:
    if backend == "cuda":
        return _run_cuda(
            op=op,
            bt_pairs=bt_pairs,
            bt_hmm_state=bt_hmm_state,
            bt_pdf_id=bt_pdf_id,
            bt_prob=bt_prob,
            ft_pairs=ft_pairs,
            ft_hmm_state=ft_hmm_state,
            ft_pdf_id=ft_pdf_id,
            ft_prob=ft_prob,
            probs=probs,
            prev_alpha=prev_alpha,
            this_alpha=this_alpha,
            next_beta=next_beta,
            this_beta=this_beta,
            log_prob_deriv=log_prob_deriv,
            in_data=in_data,
            out_deriv=out_deriv,
            num_sequences=num_sequences,
            num_hmm_states=num_hmm_states,
            prob_stride=prob_stride,
            deriv_stride=deriv_stride,
            rows=rows,
            cols=cols,
            in_stride=in_stride,
            out_stride=out_stride,
            limit=limit,
            scale=scale,
        )
    if backend == "triton":
        return _run_triton(
            op=op,
            bt_pairs=bt_pairs,
            bt_hmm_state=bt_hmm_state,
            bt_pdf_id=bt_pdf_id,
            bt_prob=bt_prob,
            ft_pairs=ft_pairs,
            ft_hmm_state=ft_hmm_state,
            ft_pdf_id=ft_pdf_id,
            ft_prob=ft_prob,
            probs=probs,
            prev_alpha=prev_alpha,
            this_alpha=this_alpha,
            next_beta=next_beta,
            this_beta=this_beta,
            log_prob_deriv=log_prob_deriv,
            in_data=in_data,
            out_deriv=out_deriv,
            num_sequences=num_sequences,
            num_hmm_states=num_hmm_states,
            num_pdf=num_pdf,
            prob_stride=prob_stride,
            deriv_stride=deriv_stride,
            rows=rows,
            cols=cols,
            in_stride=in_stride,
            out_stride=out_stride,
            limit=limit,
            scale=scale,
        )
    raise ValueError(f"Unsupported backend: {backend}")


def _run_triton(**kwargs) -> torch.Tensor:
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))
    from kernels.chain.chain_hmm import (
        chain_hmm_backward_triton,
        chain_hmm_forward_triton,
        penalize_out_of_range_triton,
    )

    op = kwargs["op"]
    if op == "chain_hmm_forward":
        out = kwargs["this_alpha"].clone()
        bt_first = kwargs["bt_pairs"][:, 0].contiguous()
        bt_second = kwargs["bt_pairs"][:, 1].contiguous()
        chain_hmm_forward_triton(
            bt_first,
            bt_second,
            kwargs["bt_hmm_state"],
            kwargs["bt_pdf_id"],
            kwargs["bt_prob"],
            int(kwargs["num_sequences"]),
            int(kwargs["num_hmm_states"]),
            kwargs["probs"],
            int(kwargs["prob_stride"]),
            kwargs["prev_alpha"],
            out,
        )
        synchronize_runtime_device()
        return out.contiguous()

    if op == "chain_hmm_backward":
        out_beta = kwargs["this_beta"].clone()
        out_deriv = kwargs["log_prob_deriv"].clone()
        ft_first = kwargs["ft_pairs"][:, 0].contiguous()
        ft_second = kwargs["ft_pairs"][:, 1].contiguous()
        chain_hmm_backward_triton(
            ft_first,
            ft_second,
            kwargs["ft_hmm_state"],
            kwargs["ft_pdf_id"],
            kwargs["ft_prob"],
            int(kwargs["num_sequences"]),
            int(kwargs["num_hmm_states"]),
            kwargs["probs"],
            int(kwargs["prob_stride"]),
            kwargs["prev_alpha"],
            kwargs["next_beta"],
            out_beta,
            out_deriv,
            int(kwargs["deriv_stride"]),
        )
        synchronize_runtime_device()
        return torch.cat([out_beta.contiguous().flatten(), out_deriv.contiguous().flatten()])

    if op == "penalize_out_of_range":
        out = kwargs["out_deriv"].clone()
        penalize_out_of_range_triton(
            kwargs["in_data"],
            int(kwargs["rows"]),
            int(kwargs["cols"]),
            int(kwargs["in_stride"]),
            float(kwargs["limit"]),
            float(kwargs["scale"]),
            out,
            int(kwargs["out_stride"]),
        )
        synchronize_runtime_device()
        return out.contiguous()

    raise ValueError(f"Unsupported Triton op: {op}")


def _run_cuda(**kwargs) -> torch.Tensor:
    funcs = _load_cuda_functions()
    op = kwargs["op"]

    if op == "chain_hmm_forward":
        out = kwargs["this_alpha"].clone()
        bt_packed = kwargs["bt_pairs"].contiguous()
        trans_packed = _pack_transition_struct(kwargs["bt_prob"], kwargs["bt_pdf_id"], kwargs["bt_hmm_state"])
        block = dim3(min(CU1DBLOCK, int(kwargs["num_sequences"])), 1, 1)
        grid = dim3((int(kwargs["num_sequences"]) + block.x - 1) // block.x, int(kwargs["num_hmm_states"]), 1)
        funcs["chain_hmm_forward"](
            grid,
            block,
            _ptr(bt_packed),
            _ptr(trans_packed),
            ctypes.c_int(int(kwargs["num_sequences"])),
            ctypes.c_int(int(kwargs["num_hmm_states"])),
            _ptr(kwargs["probs"]),
            ctypes.c_int(int(kwargs["prob_stride"])),
            _ptr(kwargs["prev_alpha"]),
            _ptr(out),
        )
        synchronize_runtime_device()
        return out.contiguous()

    if op == "chain_hmm_backward":
        out_beta = kwargs["this_beta"].clone()
        out_deriv = kwargs["log_prob_deriv"].clone()
        ft_packed = kwargs["ft_pairs"].contiguous()
        trans_packed = _pack_transition_struct(kwargs["ft_prob"], kwargs["ft_pdf_id"], kwargs["ft_hmm_state"])
        block = dim3(min(CU1DBLOCK, int(kwargs["num_sequences"])), 1, 1)
        grid = dim3((int(kwargs["num_sequences"]) + block.x - 1) // block.x, int(kwargs["num_hmm_states"]), 1)
        funcs["chain_hmm_backward"](
            grid,
            block,
            _ptr(ft_packed),
            _ptr(trans_packed),
            ctypes.c_int(int(kwargs["num_sequences"])),
            ctypes.c_int(int(kwargs["num_hmm_states"])),
            _ptr(kwargs["probs"]),
            ctypes.c_int(int(kwargs["prob_stride"])),
            _ptr(kwargs["prev_alpha"]),
            _ptr(kwargs["next_beta"]),
            _ptr(out_beta),
            _ptr(out_deriv),
            ctypes.c_int(int(kwargs["deriv_stride"])),
        )
        synchronize_runtime_device()
        return torch.cat([out_beta.contiguous().flatten(), out_deriv.contiguous().flatten()])

    if op == "penalize_out_of_range":
        out = kwargs["out_deriv"].clone()
        block = dim3(CU2DBLOCK, CU2DBLOCK, 1)
        grid = dim3(
            (int(kwargs["cols"]) + CU2DBLOCK - 1) // CU2DBLOCK,
            (int(kwargs["rows"]) + CU2DBLOCK - 1) // CU2DBLOCK,
            1,
        )
        funcs["penalize_out_of_range"](
            grid,
            block,
            ctypes.c_float(float(kwargs["limit"])),
            ctypes.c_float(float(kwargs["scale"])),
            _ptr(kwargs["in_data"]),
            MatrixDim(int(kwargs["rows"]), int(kwargs["cols"]), int(kwargs["in_stride"])),
            ctypes.c_int(int(kwargs["out_stride"])),
            _ptr(out),
        )
        synchronize_runtime_device()
        return out.contiguous()

    raise ValueError(f"Unsupported CUDA op: {op}")


def _load_chain_library():
    global _CHAIN_LIB
    if _CHAIN_LIB is not None:
        return _CHAIN_LIB
    load_cuda_library()
    _CHAIN_LIB = load_public_library("public.chain")
    return _CHAIN_LIB


def _load_cuda_functions() -> dict[str, ctypes._CFuncPtr]:
    global _CUDA_FUNCS
    if _CUDA_FUNCS is not None:
        return _CUDA_FUNCS
    lib = _load_chain_library()
    _CUDA_FUNCS = {
        "chain_hmm_forward": _bind(
            lib.cuda_chain_hmm_forward,
            [dim3, dim3, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p],
        ),
        "chain_hmm_backward": _bind(
            lib.cuda_chain_hmm_backward,
            [dim3, dim3, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int],
        ),
        "penalize_out_of_range": _bind(
            lib.cuda_penalize_out_of_range,
            [dim3, dim3, ctypes.c_float, ctypes.c_float, ctypes.c_void_p, MatrixDim, ctypes.c_int, ctypes.c_void_p],
        ),
    }
    return _CUDA_FUNCS


def _bind(func: ctypes._CFuncPtr, argtypes: list[object]) -> ctypes._CFuncPtr:
    func.argtypes = argtypes
    func.restype = None
    return func


def _make_simple_hmm(*, num_hmm_states: int, num_pdf: int, device: str):
    bt_list: list[list[tuple[int, int, float]]] = [[] for _ in range(num_hmm_states)]
    ft_list: list[list[tuple[int, int, float]]] = [[] for _ in range(num_hmm_states)]

    for h in range(num_hmm_states):
        pdf_id = h % num_pdf
        ft_list[h].append((h, pdf_id, 0.5))
        dst = h + 1 if h < num_hmm_states - 1 else 0
        ft_list[h].append((dst, pdf_id, 0.5))
        bt_list[h].append((h, pdf_id, 0.5))
        bt_list[dst].append((h, pdf_id, 0.5))

    bt_pairs = torch.zeros((num_hmm_states, 2), device=device, dtype=torch.int32)
    ft_pairs = torch.zeros((num_hmm_states, 2), device=device, dtype=torch.int32)
    bt_hmm_state: list[int] = []
    bt_pdf_id: list[int] = []
    bt_prob: list[float] = []
    ft_hmm_state: list[int] = []
    ft_pdf_id: list[int] = []
    ft_prob: list[float] = []

    for h in range(num_hmm_states):
        bt_pairs[h, 0] = len(bt_hmm_state)
        for prev_h, pdf, prob in bt_list[h]:
            bt_hmm_state.append(prev_h)
            bt_pdf_id.append(pdf)
            bt_prob.append(prob)
        bt_pairs[h, 1] = len(bt_hmm_state)

        ft_pairs[h, 0] = len(ft_hmm_state)
        for next_h, pdf, prob in ft_list[h]:
            ft_hmm_state.append(next_h)
            ft_pdf_id.append(pdf)
            ft_prob.append(prob)
        ft_pairs[h, 1] = len(ft_hmm_state)

    return (
        bt_pairs.contiguous(),
        torch.tensor(bt_hmm_state, device=device, dtype=torch.int32),
        torch.tensor(bt_pdf_id, device=device, dtype=torch.int32),
        torch.tensor(bt_prob, device=device, dtype=torch.float32),
        ft_pairs.contiguous(),
        torch.tensor(ft_hmm_state, device=device, dtype=torch.int32),
        torch.tensor(ft_pdf_id, device=device, dtype=torch.int32),
        torch.tensor(ft_prob, device=device, dtype=torch.float32),
    )


def _pack_transition_struct(prob: torch.Tensor, pdf_id: torch.Tensor, hmm_state: torch.Tensor) -> torch.Tensor:
    packed = torch.empty((int(prob.numel()), 3), device=prob.device, dtype=torch.int32)
    packed[:, 0] = prob.to(torch.float32).view(torch.int32)
    packed[:, 1] = pdf_id.to(torch.int32)
    packed[:, 2] = hmm_state.to(torch.int32)
    return packed.contiguous()


def _make_matrix(rows: int, cols: int, *, stride: int | None, positive: bool = False) -> torch.Tensor:
    stride = stride or cols
    if stride < cols:
        raise ValueError(f"stride ({stride}) must be >= cols ({cols})")
    storage = torch.zeros(rows * stride, device=TORCH_DEVICE, dtype=torch.float32)
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
    view.copy_(torch.randn(rows, cols, device=TORCH_DEVICE, dtype=torch.float32))
    if positive:
        view.abs_().add_(0.01)
    return view


def reconstruct_strided_matrix(logical_tensor: torch.Tensor, *, rows: int, cols: int, stride: int) -> torch.Tensor:
    if stride == cols:
        return logical_tensor.contiguous()
    storage = torch.zeros(rows * stride, device=logical_tensor.device, dtype=logical_tensor.dtype)
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
    view.copy_(logical_tensor)
    return view


def _ptr(tensor: torch.Tensor | None) -> ctypes.c_void_p:
    if tensor is None:
        return ctypes.c_void_p(0)
    return ctypes.c_void_p(tensor.data_ptr())


_CHAIN_LIB: ctypes.CDLL | None = None
_CUDA_FUNCS: dict[str, ctypes._CFuncPtr] | None = None


__all__ = [
    "CaseSpec",
    "DEFAULT_CASE_SPECS",
    "ensure_cuda",
    "make_case_tensors",
    "reconstruct_strided_matrix",
    "run_operator",
]
