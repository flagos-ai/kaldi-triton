#!/usr/bin/env python3
"""
Integration test for chain_hmm NPU dispatch.
"""

import sys
import os
from pathlib import Path

import torch
import torch_npu  # noqa

ROOT = Path(__file__).parents[7]
sys.path.insert(0, str(ROOT / "src" / "triton"))
os.environ.setdefault("KALDI_NPU_ROOT", str(ROOT / "src" / "triton"))

SKIP_ALL = False
SKIP_REASON = ""
try:
    from triton_aot_loader import load_triton_module
    mod = load_triton_module("triton_chain_hmm", subdir="chain")
except FileNotFoundError as e:
    SKIP_ALL = True
    SKIP_REASON = f".so not found: {e}"
except Exception as e:
    SKIP_ALL = True
    SKIP_REASON = f"failed to load .so: {e}"

ATOL = 1e-4
DEVICE = "npu"
torch.manual_seed(42)
PASS = 0
FAIL = 0
TESTS = []


def check(name, ref_cpu, out_npu, atol=ATOL):
    if SKIP_ALL:
        print(f"  SKIP  {name}  ({SKIP_REASON})")
        return
    out_cpu = out_npu.cpu().float()
    ref = ref_cpu.float()
    ok = torch.allclose(ref, out_cpu, atol=atol, rtol=atol)
    diff = (out_cpu - ref).abs().max().item()
    global PASS, FAIL
    if ok:
        PASS += 1
        TESTS.append((name, True, ""))
        print(f"  PASS  {name}")
    else:
        FAIL += 1
        TESTS.append((name, False, f"max_diff={diff:.2e}"))
        print(f"  FAIL  {name}: max_diff={diff:.2e}")


def _s():
    return torch.npu.current_stream().npu_stream


def _make_graph(num_hmm_states, num_pdfs, trans_per_state=2):
    bt_first = torch.empty(num_hmm_states, dtype=torch.int32)
    bt_second = torch.empty(num_hmm_states, dtype=torch.int32)
    ft_first = torch.empty(num_hmm_states, dtype=torch.int32)
    ft_second = torch.empty(num_hmm_states, dtype=torch.int32)
    trans_hmm_state = []
    trans_pdf_id = []
    trans_prob = []
    idx = 0
    for h in range(num_hmm_states):
        bt_first[h] = idx
        ft_first[h] = idx
        for k in range(trans_per_state):
            src = (h + k) % num_hmm_states
            pdf = (h * 3 + k) % num_pdfs
            trans_hmm_state.append(src)
            trans_pdf_id.append(pdf)
            trans_prob.append(0.15 + 0.1 * (k + 1))
            idx += 1
        bt_second[h] = idx
        ft_second[h] = idx
    return (
        bt_first, bt_second, ft_first, ft_second,
        torch.tensor(trans_hmm_state, dtype=torch.int32),
        torch.tensor(trans_pdf_id, dtype=torch.int32),
        torch.tensor(trans_prob, dtype=torch.float32),
    )


def test_dispatch_chain_hmm_forward():
    print("\n[dispatch_chain_hmm_forward]")
    cases = [(4, 8, 2), (8, 16, 2), (16, 32, 2), (32, 64, 2), (10, 20, 3)]
    for num_sequences, num_hmm_states, num_pdfs in cases:
        (
            bt_first, bt_second, _, _,
            trans_hmm_state, trans_pdf_id, trans_prob,
        ) = _make_graph(num_hmm_states, num_pdfs)
        probs_cpu = torch.rand(num_pdfs, num_sequences) + 0.1
        prev_alpha_cpu = torch.rand(num_hmm_states + 1, num_sequences) + 0.2
        this_alpha_cpu = torch.zeros(num_hmm_states, num_sequences)
        for h in range(num_hmm_states):
            for s in range(num_sequences):
                total = 0.0
                for t in range(bt_first[h].item(), bt_second[h].item()):
                    total += (
                        prev_alpha_cpu[trans_hmm_state[t].item(), s]
                        * trans_prob[t].item()
                        * probs_cpu[trans_pdf_id[t].item(), s]
                    )
                this_alpha_cpu[h, s] = total / prev_alpha_cpu[num_hmm_states, s]

        bt_first_npu = bt_first.to(DEVICE)
        bt_second_npu = bt_second.to(DEVICE)
        trans_hmm_state_npu = trans_hmm_state.to(DEVICE)
        trans_pdf_id_npu = trans_pdf_id.to(DEVICE)
        trans_prob_npu = trans_prob.to(DEVICE)
        probs_npu = probs_cpu.to(DEVICE)
        prev_alpha_npu = prev_alpha_cpu.to(DEVICE)
        alpha_npu = torch.zeros_like(this_alpha_cpu, device=DEVICE)
        mod.triton_chain_hmm_forward_f32(
            bt_first_npu.data_ptr(), bt_second_npu.data_ptr(),
            trans_hmm_state_npu.data_ptr(), trans_pdf_id_npu.data_ptr(),
            trans_prob_npu.data_ptr(), num_sequences, num_hmm_states,
            probs_npu.data_ptr(), num_sequences,
            prev_alpha_npu.data_ptr(), alpha_npu.data_ptr(), _s()
        )
        check(f"dispatch_chain_hmm_forward S={num_sequences} H={num_hmm_states} P={num_pdfs}", this_alpha_cpu, alpha_npu)


def test_dispatch_chain_hmm_backward():
    print("\n[dispatch_chain_hmm_backward]")
    cases = [(4, 8, 2), (8, 16, 2), (16, 32, 2), (32, 64, 2), (10, 20, 3)]
    for num_sequences, num_hmm_states, num_pdfs in cases:
        (
            _, _, ft_first, ft_second,
            trans_hmm_state, trans_pdf_id, trans_prob,
        ) = _make_graph(num_hmm_states, num_pdfs)
        probs_cpu = torch.rand(num_pdfs, num_sequences) + 0.1
        this_alpha_cpu = torch.rand(num_hmm_states + 1, num_sequences) + 0.2
        next_beta_cpu = torch.rand(num_hmm_states, num_sequences) + 0.3
        this_beta_cpu = torch.zeros(num_hmm_states, num_sequences)
        log_prob_deriv_cpu = torch.zeros(num_pdfs, num_sequences)
        for h in range(num_hmm_states):
            for s in range(num_sequences):
                inv_arbitrary_scale = this_alpha_cpu[num_hmm_states, s]
                occupation_factor = this_alpha_cpu[h, s] / inv_arbitrary_scale
                total = 0.0
                for t in range(ft_first[h].item(), ft_second[h].item()):
                    variable_factor = (
                        trans_prob[t].item()
                        * next_beta_cpu[trans_hmm_state[t].item(), s]
                        * probs_cpu[trans_pdf_id[t].item(), s]
                    )
                    total += variable_factor
                    log_prob_deriv_cpu[trans_pdf_id[t].item(), s] += variable_factor * occupation_factor
                this_beta_cpu[h, s] = total / inv_arbitrary_scale

        ft_first_npu = ft_first.to(DEVICE)
        ft_second_npu = ft_second.to(DEVICE)
        trans_hmm_state_npu = trans_hmm_state.to(DEVICE)
        trans_pdf_id_npu = trans_pdf_id.to(DEVICE)
        trans_prob_npu = trans_prob.to(DEVICE)
        probs_npu = probs_cpu.to(DEVICE)
        this_alpha_npu = this_alpha_cpu.to(DEVICE)
        next_beta_npu = next_beta_cpu.to(DEVICE)
        this_beta_npu = torch.zeros_like(this_beta_cpu, device=DEVICE)
        log_prob_deriv_npu = torch.zeros_like(log_prob_deriv_cpu, device=DEVICE)
        mod.triton_chain_hmm_backward_f32(
            ft_first_npu.data_ptr(), ft_second_npu.data_ptr(),
            trans_hmm_state_npu.data_ptr(), trans_pdf_id_npu.data_ptr(),
            trans_prob_npu.data_ptr(), num_sequences, num_hmm_states,
            probs_npu.data_ptr(), num_sequences,
            this_alpha_npu.data_ptr(), next_beta_npu.data_ptr(),
            this_beta_npu.data_ptr(), log_prob_deriv_npu.data_ptr(),
            num_sequences, _s()
        )
        check(f"dispatch_chain_hmm_backward beta S={num_sequences} H={num_hmm_states} P={num_pdfs}", this_beta_cpu, this_beta_npu)
        check(f"dispatch_chain_hmm_backward deriv S={num_sequences} H={num_hmm_states} P={num_pdfs}", log_prob_deriv_cpu, log_prob_deriv_npu)


def test_dispatch_penalize_out_of_range():
    print("\n[dispatch_penalize_out_of_range]")
    cases = [(10, 8, 20.0, 1.0), (20, 16, 30.0, 2.0), (50, 32, 15.0, 0.5),
             (100, 64, 25.0, 3.0), (33, 20, 10.0, 0.1)]
    for rows, cols, limit, scale in cases:
        log_probs_cpu = torch.randn(rows, cols)
        ref = torch.zeros_like(log_probs_cpu)
        mask_low = log_probs_cpu < -limit
        mask_high = log_probs_cpu > limit
        ref[mask_low] = (-limit - log_probs_cpu[mask_low]) * scale
        ref[mask_high] = (limit - log_probs_cpu[mask_high]) * scale
        log_probs_npu = log_probs_cpu.to(DEVICE)
        out_npu = torch.zeros_like(log_probs_npu)
        mod.triton_penalize_out_of_range_f32(
            log_probs_npu.data_ptr(), rows, cols, cols,
            limit, scale, out_npu.data_ptr(), cols, _s()
        )
        check(f"dispatch_penalize_out_of_range {rows}x{cols}", ref, out_npu)


if __name__ == "__main__":
    try:
        if torch.npu.device_count() == 0:
            print("ERROR: NPU not available.")
            sys.exit(1)
    except Exception as e:
        print(f"ERROR: {e}")
        sys.exit(1)

    if SKIP_ALL:
        print(f"SKIP: {SKIP_REASON}")
        print("Results: 0/0 passed, 0 failed")
        sys.exit(0)

    test_dispatch_chain_hmm_forward()
    test_dispatch_chain_hmm_backward()
    test_dispatch_penalize_out_of_range()

    print(f"\nResults: {PASS}/{PASS+FAIL} passed, {FAIL} failed")
    sys.exit(0 if FAIL == 0 else 1)
