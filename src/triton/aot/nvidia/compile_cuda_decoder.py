#!/usr/bin/env python3
"""AOT compiler for cudadecoder/cuda_decoder Triton kernels."""

import argparse
import re
import sys
from pathlib import Path

TRITON_ROOT = Path(__file__).resolve().parents[2]
ROOT = TRITON_ROOT
sys.path.insert(0, str(TRITON_ROOT))

import torch

from kernels.cudadecoder.cuda_decoder import (
    init_hashmap_kernel,
    initialize_initial_lane_kernel,
    init_decoding_on_device_kernel,
    load_channels_state_in_lanes_kernel,
    save_channels_state_from_lanes_kernel,
    compute_lane_offsets_kernel,
    concatenate_lanes_data_kernel,
    get_best_cost_step1_kernel,
    get_best_cost_step2_kernel,
    get_best_cost_step3_kernel,
    compute_costs_histogram_kernel,
    update_beam_using_histogram_kernel,
    reset_for_frame_and_estimate_cutoff_kernel,
    post_expand_kernel,
    post_contract_and_preprocess_kernel,
    nonemitting_preprocess_and_contract_kernel,
    expand_arcs_kernel,
    fill_hashmap_with_main_q_kernel,
    emitting_preprocess_step1_kernel,
    emitting_preprocess_step2_kernel,
    emitting_preprocess_step3_kernel,
    emitting_preprocess_step4_kernel,
    clear_hashmap_kernel,
)

OUTPUT_DIR = ROOT / "generated" / "cudadecoder"


def extract_ptx(jit_fn):
    compiled = None
    for _, dev_cache in jit_fn.cache.items():
        for _, binary in dev_cache.items():
            compiled = binary
    if compiled is None:
        raise RuntimeError("Kernel not found in Triton cache.")
    ptx = compiled.asm.get("ptx")
    if ptx is None:
        raise RuntimeError("No PTX in compiled kernel.")
    matches = re.findall(r"\.visible\s+\.entry\s+(\w+)", ptx)
    if not matches:
        matches = re.findall(r"\.entry\s+(\w+)", ptx)
    if not matches:
        raise RuntimeError("Failed to extract PTX entry name.")
    kname = matches[0]
    num_warps = getattr(getattr(compiled, "metadata", None), "num_warps", 4)
    return ptx, kname, num_warps * 32


def write_ptx_h(out_path, macro, var, kname, ptx, sm, nthreads):
    esc = ptx.replace("\\", "\\\\").replace('"', '\\"').replace("\n", '\\n"\n    "')
    out_path.write_text(f"""\
// AUTO-GENERATED -- DO NOT EDIT
// sm={sm}, threads_per_block={nthreads}
#pragma once

#define {macro}_KERNEL_NAME  "{kname}"
#define {macro}_SM           {sm}
#define {macro}_NUM_THREADS  {nthreads}

static const char* {var} =
    "{esc}";
""")


def emit_header():
    (OUTPUT_DIR / "triton_cuda_decoder.h").write_text("""\
// AUTO-GENERATED -- DO NOT EDIT
#pragma once

// Platform-neutral CUstream: NVIDIA uses the real type from <cuda.h>;
// on other platforms (Ascend etc.) the launchers treat it as an opaque
// handle and the linker pulls in the platform-specific triton_*.so.
#if defined(HAVE_CUDA) && HAVE_CUDA == 1
#include <cuda.h>
#else
#ifndef CUstream
typedef void* CUstream;
#endif
#endif
#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

void triton_decoder_init_hashmap_init(void);
void triton_decoder_init_hashmap(
    void* d_hashmap_values,
    int hashmap_ncols,
    int max_nlanes,
    int hashmap_capacity,
    CUstream stream);

void triton_decoder_initialize_initial_lane_init(void);
void triton_decoder_initialize_initial_lane(
    int32_t* lane_main_q_narcs_and_end,
    int32_t* lane_main_q_requested,
    int32_t* lane_aux_q_requested,
    int32_t* lane_aux_q_end,
    int32_t* lane_post_expand_aux_q_end,
    int32_t* lane_main_q_n_extra_prev_tokens,
    int32_t* lane_main_q_n_emitting_tokens,
    int32_t* lane_main_q_local_offset,
    int32_t* lane_main_q_global_offset,
    int32_t* lane_min_int_cost,
    int32_t* lane_int_beam,
    int32_t* lane_int_cutoff,
    int32_t* lane_prev_arg_min_int_cost,
    int32_t* aux_q_state_and_cost,
    int32_t* aux_q_info,
    float default_beam,
    int32_t init_state,
    float init_cost,
    CUstream stream);

void triton_decoder_init_decoding_on_device_init(void);
void triton_decoder_init_decoding_on_device(
    int32_t* lane_counters_i32,
    int lane_stride_i32,
    int lane_channel_to_compute_offset_i32,
    int32_t* channel_counters_i32,
    float* channel_counters_f32,
    int channel_stride_i32,
    int ch_prev_main_q_narcs_and_end_offset_i32,
    int ch_prev_main_q_n_extra_prev_tokens_offset_i32,
    int ch_prev_main_q_global_offset_i32,
    int ch_prev_main_q_extra_prev_tokens_global_offset_i32,
    int ch_prev_beam_offset_i32,
    int32_t* main_q_state_and_cost_i32,
    int32_t* main_q_degrees_prefix_sum,
    int32_t* main_q_arc_offsets,
    int main_q_state_and_cost_ncols,
    int main_q_degrees_prefix_sum_ncols,
    int main_q_arc_offsets_ncols,
    int init_ichannel,
    int nlanes,
    float default_beam,
    int max_main_q_end,
    CUstream stream);


void triton_decoder_load_channels_state_in_lanes_init(void);
void triton_decoder_load_channels_state_in_lanes(
    int32_t* lane_counters_i32,
    int lane_stride_i32,
    int lane_channel_to_compute_offset_i32,
    int lane_main_q_narcs_and_end_offset_i32,
    int lane_main_q_n_extra_prev_tokens_offset_i32,
    int lane_main_q_global_offset_i32,
    int lane_main_q_extra_prev_tokens_global_offset_i32,
    int lane_int_beam_offset_i32,
    int lane_adaptive_int_beam_with_validity_index_offset_i32,
    int32_t* channel_counters_i32,
    float* channel_counters_f32,
    int channel_stride_i32,
    int ch_prev_main_q_narcs_and_end_offset_i32,
    int ch_prev_main_q_n_extra_prev_tokens_offset_i32,
    int ch_prev_main_q_global_offset_i32,
    int ch_prev_main_q_extra_prev_tokens_global_offset_i32,
    int ch_prev_beam_offset_i32,
    int adaptive_beam_static_segment,
    int nlanes,
    CUstream stream);

void triton_decoder_save_channels_state_from_lanes_init(void);
void triton_decoder_save_channels_state_from_lanes(
    int32_t* lane_counters_i32,
    int lane_stride_i32,
    int lane_channel_to_compute_offset_i32,
    int lane_main_q_narcs_and_end_offset_i32,
    int lane_main_q_n_extra_prev_tokens_offset_i32,
    int lane_main_q_global_offset_i32,
    int lane_main_q_extra_prev_tokens_global_offset_i32,
    int lane_int_beam_offset_i32,
    int32_t* channel_counters_i32,
    float* channel_counters_f32,
    int channel_stride_i32,
    int ch_prev_main_q_narcs_and_end_offset_i32,
    int ch_prev_main_q_n_extra_prev_tokens_offset_i32,
    int ch_prev_main_q_global_offset_i32,
    int ch_prev_main_q_extra_prev_tokens_global_offset_i32,
    int ch_prev_beam_offset_i32,
    int nlanes,
    CUstream stream);

void triton_decoder_compute_lane_offsets_init(void);
void triton_decoder_compute_lane_offsets(
    int32_t* d_lane_counters_i32,
    int32_t* h_lane_counters_i32,
    int lane_stride_i32,
    int lane_main_q_narcs_and_end_offset_i32,
    int lane_main_q_n_emitting_tokens_offset_i32,
    int lane_main_q_n_extra_prev_tokens_offset_i32,
    int lane_main_q_end_lane_offset_i32,
    int lane_main_q_n_emitting_tokens_lane_offset_i32,
    int lane_main_q_n_extra_prev_tokens_lane_offset_i32,
    int nlanes,
    CUstream stream);

void triton_decoder_concatenate_lanes_data_init(void);
void triton_decoder_concatenate_lanes_data(
    int32_t* src_i32,
    int32_t* concat_i32,
    int32_t* lane_offsets,
    int src_ncols,
    int lane_offsets_stride_i32,
    int nlanes,
    int max_vec_size,
    int elem_words,
    CUstream stream);

void triton_decoder_get_best_cost_step1_init(void);
void triton_decoder_get_best_cost_step1(
    int32_t* lane_counters_i32,
    int32_t* channel_counters_i32,
    int64_t* channel_counters_i64,
    int32_t* main_q_state_and_cost_i32,
    float* final_costs_f32,
    int lane_stride_i32,
    int lane_channel_to_compute_offset_i32,
    int lane_n_within_lattice_beam_offset_i32,
    int channel_stride_i32,
    int ch_prev_main_q_narcs_and_end_offset_i32,
    int ch_min_with_final_offset_i32,
    int ch_min_without_final_offset_i32,
    int main_q_state_and_cost_ncols,
    int final_costs_size,
    float fst_zero,
    int q_limit,
    int nlanes,
    bool use_final_probs,
    CUstream stream);

void triton_decoder_get_best_cost_step2_init(void);
void triton_decoder_get_best_cost_step2(
    int32_t* lane_counters_i32,
    int32_t* channel_counters_i32,
    int64_t* channel_counters_i64,
    int32_t* main_q_state_and_cost_i32,
    float* final_costs_f32,
    int32_t* final_tokens_i32,
    int lane_stride_i32,
    int lane_channel_to_compute_offset_i32,
    int lane_min_int_cost_and_arg_offset_i32,
    int lane_n_within_lattice_beam_offset_i32,
    int lane_has_reached_final_offset_i32,
    int channel_stride_i32,
    int ch_prev_main_q_narcs_and_end_offset_i32,
    int ch_prev_main_q_global_offset_i32,
    int ch_min_with_final_offset_i32,
    int ch_min_without_final_offset_i32,
    int main_q_state_and_cost_ncols,
    int final_tokens_ncols,
    int final_costs_size,
    float lattice_beam,
    float fst_zero,
    int q_limit,
    int nlanes,
    bool use_final_probs,
    CUstream stream);

void triton_decoder_get_best_cost_step3_init(void);
void triton_decoder_get_best_cost_step3(
    int32_t* d_lane_counters_i32,
    int32_t* h_lane_counters_i32,
    int lane_stride_i32,
    int lane_min_int_cost_and_arg_offset_i32,
    int lane_n_within_lattice_beam_offset_i32,
    int lane_has_reached_final_offset_i32,
    int nlanes,
    CUstream stream);

void triton_decoder_compute_costs_histogram_init(void);
void triton_decoder_compute_costs_histogram(
    int32_t* lane_counters_i32,
    uint8_t* lane_counters_u8,
    int32_t* channel_main_q_state_and_cost_i32,
    int32_t* aux_q_state_and_cost_i32,
    int32_t* histograms_i32,
    int lane_stride_i32,
    int lane_channel_to_compute_offset_i32,
    int lane_post_expand_aux_q_end_offset_i32,
    int lane_main_q_narcs_and_end_offset_i32,
    int lane_compute_max_active_offset_bytes,
    int lane_min_histo_cost_offset_i32,
    int lane_max_histo_cost_offset_i32,
    int lane_histo_bin_width_offset_i32,
    int channel_main_q_state_and_cost_ncols,
    int aux_q_state_and_cost_ncols,
    int histograms_ncols,
    int max_active,
    int q_limit,
    int nlanes,
    bool use_aux_q,
    CUstream stream);

void triton_decoder_update_beam_using_histogram_init(void);
void triton_decoder_update_beam_using_histogram(
    int32_t* lane_counters_i32,
    uint8_t* lane_counters_u8,
    int32_t* histograms_i32,
    int lane_stride_i32,
    int lane_compute_max_active_offset_bytes,
    int lane_int_beam_offset_i32,
    int lane_adaptive_int_beam_with_validity_index_offset_i32,
    int lane_int_cutoff_offset_i32,
    int lane_min_int_cost_offset_i32,
    int lane_min_histo_cost_offset_i32,
    int lane_histo_bin_width_offset_i32,
    int histograms_ncols,
    int max_active,
    int nlanes,
    CUstream stream);

void triton_decoder_reset_for_frame_and_estimate_cutoff_init(void);
void triton_decoder_reset_for_frame_and_estimate_cutoff(
    int32_t* lane_counters_i32,
    uint8_t* lane_counters_u8,
    int32_t* channel_counters_i32,
    int32_t* main_q_state_and_cost_i32,
    float* arc_weights_f32,
    int32_t* arc_pdf_ilabels,
    int32_t* arc_e_offsets,
    float* loglikes_f32,
    int32_t* histograms_i32,
    int lane_stride_i32,
    int lane_channel_to_compute_offset_i32,
    int lane_main_q_narcs_and_end_offset_i32,
    int lane_main_q_requested_offset_i32,
    int lane_aux_q_requested_offset_i32,
    int lane_main_q_local_offset_i32,
    int lane_q_overflow_offset_i32,
    int lane_min_int_cost_offset_i32,
    int lane_int_relative_cost_offset_i32,
    int lane_int_beam_offset_i32,
    int lane_int_cutoff_offset_i32,
    int lane_prev_arg_min_int_cost_offset_i32,
    int lane_compute_max_active_offset_bytes,
    int channel_stride_i32,
    int ch_min_with_final_offset_i32,
    int main_q_state_and_cost_ncols,
    int histograms_ncols,
    int arc_offsets_size,
    int arc_weights_size,
    int pdf_ids_size,
    int loglikes_ncols,
    float default_beam,
    float recover_rate,
    int nlanes,
    CUstream stream);

void triton_decoder_post_expand_init(void);
void triton_decoder_post_expand(
    int32_t* d_lane_counters_i32,
    int32_t* h_lane_counters_i32,
    int lane_stride_i32,
    int lane_post_expand_aux_q_end_offset_i32,
    int lane_q_overflow_offset_i32,
    int lane_aux_q_end_offset_i32,
    int lane_aux_q_requested_offset_i32,
    int lane_main_q_narcs_and_end_offset_i32,
    int lane_main_q_requested_offset_i32,
    int lane_main_q_global_offset_i32,
    int lane_main_q_extra_prev_tokens_global_offset_i32,
    int lane_main_q_n_extra_prev_tokens_offset_i32,
    int lane_main_q_local_offset_i32,
    int lane_min_int_cost_offset_i32,
    int lane_int_beam_offset_i32,
    int lane_adaptive_offset_i32,
    int lane_int_cutoff_offset_i32,
    int lane_min_histo_cost_offset_i32,
    int lane_max_histo_cost_offset_i32,
    int lane_histo_bin_width_offset_i32,
    int adaptive_static_segment,
    int nlanes,
    bool is_emitting,
    CUstream stream);

void triton_decoder_post_contract_and_preprocess_init(void);
void triton_decoder_post_contract_and_preprocess(
    int32_t* d_lane_counters_i32,
    int32_t* h_lane_counters_i32,
    int lane_stride_i32,
    int lane_main_q_narcs_and_end_offset_i32,
    int lane_q_overflow_offset_i32,
    int lane_main_q_n_emitting_tokens_offset_i32,
    int nlanes,
    CUstream stream);

void triton_decoder_nonemitting_preprocess_and_contract_init(void);
void triton_decoder_nonemitting_preprocess_and_contract(
    int32_t* lane_counters_i32,
    int32_t* main_q_state_and_cost_i32,
    int32_t* main_q_degrees_prefix_sum,
    int32_t* main_q_arc_offsets,
    float* main_q_acoustic_f32,
    int32_t* main_q_info_i32,
    int32_t* aux_q_state_and_cost_i32,
    int32_t* aux_q_info_i32,
    int32_t* arc_ne_offsets,
    int lane_stride_i32,
    int lane_channel_to_compute_offset_i32,
    int lane_post_expand_aux_q_end_offset_i32,
    int lane_int_cutoff_offset_i32,
    int lane_main_q_requested_offset_i32,
    int lane_main_q_narcs_and_end_offset_i32,
    int lane_q_overflow_offset_i32,
    int main_q_state_and_cost_ncols,
    int degrees_prefix_ncols,
    int main_q_arc_offsets_ncols,
    int main_q_acoustic_ncols,
    int main_q_info_ncols,
    int aux_q_state_and_cost_ncols,
    int aux_q_info_ncols,
    int arc_offsets_size,
    int main_q_capacity,
    int q_limit,
    int nlanes,
    CUstream stream);

void triton_decoder_expand_arcs_init(void);
void triton_decoder_expand_arcs(
    int32_t* lane_counters_i32,
    int32_t* main_q_state_and_cost_i32,
    int32_t* main_q_degrees_prefix_sum,
    int32_t* main_q_arc_offsets,
    int32_t* aux_q_state_and_cost_i32,
    int32_t* aux_q_info_i32,
    int32_t* arc_nextstates,
    float* arc_weights_f32,
    int32_t* arc_pdf_ilabels,
    float* loglikes_f32,
    int lane_stride_i32,
    int lane_channel_to_compute_offset_i32,
    int lane_main_q_local_offset_i32,
    int lane_main_q_narcs_and_end_offset_i32,
    int lane_aux_q_requested_offset_i32,
    int lane_aux_q_end_offset_i32,
    int lane_q_overflow_offset_i32,
    int lane_min_int_cost_offset_i32,
    int lane_int_cutoff_offset_i32,
    int lane_main_q_global_offset_i32,
    int main_q_state_and_cost_ncols,
    int degrees_prefix_ncols,
    int main_q_arc_offsets_ncols,
    int aux_q_state_and_cost_ncols,
    int aux_q_info_ncols,
    int arc_nextstates_size,
    int arc_weights_size,
    int pdf_ids_size,
    int loglikes_ncols,
    int aux_q_capacity,
    int q_limit,
    int nlanes,
    bool is_emitting,
    CUstream stream);

void triton_decoder_fill_hashmap_with_main_q_init(void);
void triton_decoder_fill_hashmap_with_main_q(
    int32_t* lane_counters_i32,
    int32_t* channel_counters_i32,
    int32_t* main_q_state_and_cost_i32,
    int32_t* main_q_state_hash_idx,
    int32_t* main_q_local_idx,
    void* hashmap_values,
    int lane_stride_i32,
    int lane_channel_to_compute_offset_i32,
    int lane_main_q_narcs_and_end_offset_i32,
    int lane_min_int_cost_offset_i32,
    int lane_int_cutoff_offset_i32,
    int lane_prev_arg_min_int_cost_offset_i32,
    int lane_main_q_global_offset_i32,
    int channel_stride_i32,
    int ch_min_without_final_offset_i32,
    int main_q_state_and_cost_ncols,
    int main_q_state_hash_idx_ncols,
    int local_idx_ncols,
    int hashmap_ncols,
    int hashmap_capacity,
    int q_limit,
    int nlanes,
    CUstream stream);

void triton_decoder_emitting_preprocess_step1_init(void);
void triton_decoder_emitting_preprocess_step1(
    int32_t* lane_counters_i32,
    int32_t* main_q_state_and_cost_i32,
    int32_t* main_q_arc_offsets,
    int32_t* main_q_degrees_prefix_sum,
    int32_t* main_q_extra_prev_tokens_prefix_sum,
    int32_t* main_q_block_sums_prefix_sum_i32,
    int32_t* main_q_state_hash_idx,
    void* hashmap_values,
    int32_t* arc_e_offsets,
    float* final_costs_f32,
    int lane_stride_i32,
    int lane_channel_to_compute_offset_i32,
    int lane_main_q_narcs_and_end_offset_i32,
    int lane_int_cutoff_offset_i32,
    int lane_int_relative_cost_offset_i32,
    int main_q_state_and_cost_ncols,
    int main_q_arc_offsets_ncols,
    int degrees_prefix_ncols,
    int extra_prefix_ncols,
    int block_sums_ncols,
    int state_hash_ncols,
    int hashmap_ncols,
    int arc_offsets_size,
    int final_costs_size,
    float fst_zero,
    int q_limit,
    int nlanes,
    CUstream stream);

void triton_decoder_emitting_preprocess_step2_init(void);
void triton_decoder_emitting_preprocess_step2(
    int32_t* lane_counters_i32,
    int32_t* main_q_block_sums_prefix_sum_i32,
    int lane_stride_i32,
    int lane_main_q_narcs_and_end_offset_i32,
    int lane_main_q_n_extra_prev_tokens_offset_i32,
    int block_sums_ncols,
    int nlanes,
    CUstream stream);

void triton_decoder_emitting_preprocess_step3_init(void);
void triton_decoder_emitting_preprocess_step3(
    int32_t* lane_counters_i32,
    int32_t* main_q_degrees_prefix_sum,
    int32_t* main_q_extra_prev_tokens_prefix_sum,
    int32_t* main_q_block_sums_prefix_sum_i32,
    int32_t* main_q_state_hash_idx,
    void* hashmap_values,
    int lane_stride_i32,
    int lane_channel_to_compute_offset_i32,
    int lane_main_q_narcs_and_end_offset_i32,
    int degrees_prefix_ncols,
    int extra_prefix_ncols,
    int block_sums_ncols,
    int state_hash_ncols,
    int hashmap_ncols,
    int q_limit,
    int nlanes,
    CUstream stream);

void triton_decoder_emitting_preprocess_step4_init(void);
void triton_decoder_emitting_preprocess_step4(
    int32_t* lane_counters_i32,
    int32_t* main_q_state_and_cost_i32,
    int32_t* main_q_info_i32,
    float* main_q_acoustic_f32,
    int32_t* main_q_extra_prev_tokens_i32,
    float* main_q_extra_and_acoustic_f32,
    int32_t* main_q_local_idx,
    int32_t* main_q_state_hash_idx,
    void* hashmap_values,
    int lane_stride_i32,
    int lane_channel_to_compute_offset_i32,
    int lane_main_q_narcs_and_end_offset_i32,
    int lane_extra_global_offset_i32,
    int main_q_state_and_cost_ncols,
    int main_q_info_ncols,
    int main_q_acoustic_ncols,
    int extra_prev_tokens_ncols,
    int extra_acoustic_ncols,
    int local_idx_ncols,
    int state_hash_ncols,
    int hashmap_ncols,
    int q_limit,
    int nlanes,
    CUstream stream);

void triton_decoder_clear_hashmap_init(void);
void triton_decoder_clear_hashmap(
    int32_t* lane_counters_i32,
    int32_t* main_q_state_hash_idx,
    void* hashmap_values,
    int lane_stride_i32,
    int lane_main_q_narcs_and_end_offset_i32,
    int main_q_state_hash_idx_ncols,
    int hashmap_ncols,
    int q_limit,
    int nlanes,
    CUstream stream);

#ifdef __cplusplus
}
#endif
""")


def emit_cc():
    out_path = OUTPUT_DIR / "triton_cuda_decoder.cc"
    out_path.write_text("""\
// AUTO-GENERATED -- DO NOT EDIT
#include "triton_decoder_init_hashmap_ptx.h"
#include "triton_decoder_initialize_initial_lane_ptx.h"
#include "triton_decoder_init_decoding_on_device_ptx.h"
#include "triton_decoder_load_channels_state_in_lanes_ptx.h"
#include "triton_decoder_save_channels_state_from_lanes_ptx.h"
#include "triton_decoder_compute_lane_offsets_ptx.h"
#include "triton_decoder_concatenate_lanes_data_w1_ptx.h"
#include "triton_decoder_concatenate_lanes_data_w2_ptx.h"
#include "triton_decoder_get_best_cost_step1_false_ptx.h"
#include "triton_decoder_get_best_cost_step1_true_ptx.h"
#include "triton_decoder_get_best_cost_step2_false_ptx.h"
#include "triton_decoder_get_best_cost_step2_true_ptx.h"
#include "triton_decoder_get_best_cost_step3_ptx.h"
#include "triton_decoder_compute_costs_histogram_main_ptx.h"
#include "triton_decoder_compute_costs_histogram_aux_ptx.h"
#include "triton_decoder_update_beam_using_histogram_ptx.h"
#include "triton_decoder_reset_for_frame_and_estimate_cutoff_ptx.h"
#include "triton_decoder_post_expand_emit_ptx.h"
#include "triton_decoder_post_expand_nonemit_ptx.h"
#include "triton_decoder_post_contract_and_preprocess_ptx.h"
#include "triton_decoder_nonemitting_preprocess_and_contract_ptx.h"
#include "triton_decoder_expand_arcs_emit_ptx.h"
#include "triton_decoder_expand_arcs_nonemit_ptx.h"
#include "triton_decoder_fill_hashmap_with_main_q_ptx.h"
#include "triton_decoder_emitting_preprocess_step1_ptx.h"
#include "triton_decoder_emitting_preprocess_step2_ptx.h"
#include "triton_decoder_emitting_preprocess_step3_ptx.h"
#include "triton_decoder_emitting_preprocess_step4_ptx.h"
#include "triton_decoder_clear_hashmap_ptx.h"
#include "triton_cuda_decoder.h"

#include <cstdio>
#include <cstdlib>
#include <mutex>

#define _TRI_CU_CHECK(call) \\
  do { CUresult _r = (call); \\
    if (_r != CUDA_SUCCESS) { \\
      const char* _e = nullptr; cuGetErrorString(_r, &_e); \\
      fprintf(stderr, "[triton] CUDA Driver error %d: %s at %s:%d\\n", \\
              (int)_r, _e ? _e : "?", __FILE__, __LINE__); abort(); } \\
  } while (0)

static CUmodule g_triton_decoder_init_hashmap_module = nullptr;
static CUfunction g_triton_decoder_init_hashmap_function = nullptr;
static std::once_flag g_triton_decoder_init_hashmap_once;

extern "C" void triton_decoder_init_hashmap_init(void) {
  std::call_once(g_triton_decoder_init_hashmap_once, []() {
    _TRI_CU_CHECK(cuInit(0));
    _TRI_CU_CHECK(cuModuleLoadData(
        &g_triton_decoder_init_hashmap_module,
        kDecoderInitHashmapPTX));
    _TRI_CU_CHECK(cuModuleGetFunction(
        &g_triton_decoder_init_hashmap_function,
        g_triton_decoder_init_hashmap_module,
        TRITON_DECODER_INIT_HASHMAP_KERNEL_NAME));
  });
}

extern "C" void triton_decoder_init_hashmap(
    void* d_hashmap_values,
    int hashmap_ncols,
    int max_nlanes,
    int hashmap_capacity,
    CUstream stream) {
  triton_decoder_init_hashmap_init();
  if (max_nlanes <= 0 || hashmap_capacity <= 0) return;
  constexpr int kBlock = 256;
  unsigned gx = (unsigned)((max_nlanes * hashmap_capacity + kBlock - 1) / kBlock);
  int* d_hashmap_values_i32 = static_cast<int*>(d_hashmap_values);
  unsigned long long* d_hashmap_values_u64 = static_cast<unsigned long long*>(d_hashmap_values);
  void* _a0 = (void*)&d_hashmap_values_i32;
  void* _a1 = (void*)&d_hashmap_values_u64;
  void* _a2 = (void*)&hashmap_ncols;
  void* _a3 = (void*)&max_nlanes;
  void* _a4 = (void*)&hashmap_capacity;
  void* _args[] = {_a0,_a1,_a2,_a3,_a4};
  _TRI_CU_CHECK(cuLaunchKernel(
      g_triton_decoder_init_hashmap_function,
      gx, 1, 1,
      TRITON_DECODER_INIT_HASHMAP_NUM_THREADS, 1, 1,
      0, stream, _args, nullptr));
}

static CUmodule g_triton_decoder_initialize_initial_lane_module = nullptr;
static CUfunction g_triton_decoder_initialize_initial_lane_function = nullptr;
static std::once_flag g_triton_decoder_initialize_initial_lane_once;

extern "C" void triton_decoder_initialize_initial_lane_init(void) {
  std::call_once(g_triton_decoder_initialize_initial_lane_once, []() {
    _TRI_CU_CHECK(cuInit(0));
    _TRI_CU_CHECK(cuModuleLoadData(
        &g_triton_decoder_initialize_initial_lane_module,
        kDecoderInitializeInitialLanePTX));
    _TRI_CU_CHECK(cuModuleGetFunction(
        &g_triton_decoder_initialize_initial_lane_function,
        g_triton_decoder_initialize_initial_lane_module,
        TRITON_DECODER_INITIALIZE_INITIAL_LANE_KERNEL_NAME));
  });
}

extern "C" void triton_decoder_initialize_initial_lane(
    int32_t* lane_main_q_narcs_and_end,
    int32_t* lane_main_q_requested,
    int32_t* lane_aux_q_requested,
    int32_t* lane_aux_q_end,
    int32_t* lane_post_expand_aux_q_end,
    int32_t* lane_main_q_n_extra_prev_tokens,
    int32_t* lane_main_q_n_emitting_tokens,
    int32_t* lane_main_q_local_offset,
    int32_t* lane_main_q_global_offset,
    int32_t* lane_min_int_cost,
    int32_t* lane_int_beam,
    int32_t* lane_int_cutoff,
    int32_t* lane_prev_arg_min_int_cost,
    int32_t* aux_q_state_and_cost,
    int32_t* aux_q_info,
    float default_beam,
    int32_t init_state,
    float init_cost,
    CUstream stream) {
  triton_decoder_initialize_initial_lane_init();
  void* _a0 = (void*)&lane_main_q_narcs_and_end;
  void* _a1 = (void*)&lane_main_q_requested;
  void* _a2 = (void*)&lane_aux_q_requested;
  void* _a3 = (void*)&lane_aux_q_end;
  void* _a4 = (void*)&lane_post_expand_aux_q_end;
  void* _a5 = (void*)&lane_main_q_n_extra_prev_tokens;
  void* _a6 = (void*)&lane_main_q_n_emitting_tokens;
  void* _a7 = (void*)&lane_main_q_local_offset;
  void* _a8 = (void*)&lane_main_q_global_offset;
  void* _a9 = (void*)&lane_min_int_cost;
  void* _a10 = (void*)&lane_int_beam;
  void* _a11 = (void*)&lane_int_cutoff;
  void* _a12 = (void*)&lane_prev_arg_min_int_cost;
  void* _a13 = (void*)&aux_q_state_and_cost;
  void* _a14 = (void*)&aux_q_info;
  void* _a15 = (void*)&default_beam;
  void* _a16 = (void*)&init_state;
  void* _a17 = (void*)&init_cost;
  void* _args[] = {_a0,_a1,_a2,_a3,_a4,_a5,_a6,_a7,_a8,_a9,_a10,_a11,_a12,_a13,_a14,_a15,_a16,_a17};
  _TRI_CU_CHECK(cuLaunchKernel(
      g_triton_decoder_initialize_initial_lane_function,
      1, 1, 1,
      TRITON_DECODER_INITIALIZE_INITIAL_LANE_NUM_THREADS, 1, 1,
      0, stream, _args, nullptr));
}

static CUmodule g_triton_decoder_init_decoding_on_device_module = nullptr;
static CUfunction g_triton_decoder_init_decoding_on_device_function = nullptr;
static std::once_flag g_triton_decoder_init_decoding_on_device_once;

extern "C" void triton_decoder_init_decoding_on_device_init(void) {
  std::call_once(g_triton_decoder_init_decoding_on_device_once, []() {
    _TRI_CU_CHECK(cuInit(0));
    _TRI_CU_CHECK(cuModuleLoadData(
        &g_triton_decoder_init_decoding_on_device_module,
        kDecoderInitDecodingOnDevicePTX));
    _TRI_CU_CHECK(cuModuleGetFunction(
        &g_triton_decoder_init_decoding_on_device_function,
        g_triton_decoder_init_decoding_on_device_module,
        TRITON_DECODER_INIT_DECODING_ON_DEVICE_KERNEL_NAME));
  });
}

extern "C" void triton_decoder_init_decoding_on_device(
    int32_t* lane_counters_i32,
    int lane_stride_i32,
    int lane_channel_to_compute_offset_i32,
    int32_t* channel_counters_i32,
    float* channel_counters_f32,
    int channel_stride_i32,
    int ch_prev_main_q_narcs_and_end_offset_i32,
    int ch_prev_main_q_n_extra_prev_tokens_offset_i32,
    int ch_prev_main_q_global_offset_i32,
    int ch_prev_main_q_extra_prev_tokens_global_offset_i32,
    int ch_prev_beam_offset_i32,
    int32_t* main_q_state_and_cost_i32,
    int32_t* main_q_degrees_prefix_sum,
    int32_t* main_q_arc_offsets,
    int main_q_state_and_cost_ncols,
    int main_q_degrees_prefix_sum_ncols,
    int main_q_arc_offsets_ncols,
    int init_ichannel,
    int nlanes,
    float default_beam,
    int max_main_q_end,
    CUstream stream) {
  triton_decoder_init_decoding_on_device_init();
  if (nlanes <= 0 || max_main_q_end <= 0) return;
  constexpr int kBlock = 256;
  unsigned gx = (unsigned)((max_main_q_end + kBlock - 1) / kBlock);
  unsigned gy = (unsigned)nlanes;
  void* _a0 = (void*)&lane_counters_i32;
  void* _a1 = (void*)&lane_stride_i32;
  void* _a2 = (void*)&lane_channel_to_compute_offset_i32;
  void* _a3 = (void*)&channel_counters_i32;
  void* _a4 = (void*)&channel_counters_f32;
  void* _a5 = (void*)&channel_stride_i32;
  void* _a6 = (void*)&ch_prev_main_q_narcs_and_end_offset_i32;
  void* _a7 = (void*)&ch_prev_main_q_n_extra_prev_tokens_offset_i32;
  void* _a8 = (void*)&ch_prev_main_q_global_offset_i32;
  void* _a9 = (void*)&ch_prev_main_q_extra_prev_tokens_global_offset_i32;
  void* _a10 = (void*)&ch_prev_beam_offset_i32;
  void* _a11 = (void*)&main_q_state_and_cost_i32;
  void* _a12 = (void*)&main_q_degrees_prefix_sum;
  void* _a13 = (void*)&main_q_arc_offsets;
  void* _a14 = (void*)&main_q_state_and_cost_ncols;
  void* _a15 = (void*)&main_q_degrees_prefix_sum_ncols;
  void* _a16 = (void*)&main_q_arc_offsets_ncols;
  void* _a17 = (void*)&init_ichannel;
  void* _a18 = (void*)&nlanes;
  void* _a19 = (void*)&default_beam;
  void* _args[] = {_a0,_a1,_a2,_a3,_a4,_a5,_a6,_a7,_a8,_a9,_a10,_a11,_a12,_a13,_a14,_a15,_a16,_a17,_a18,_a19};
  _TRI_CU_CHECK(cuLaunchKernel(
      g_triton_decoder_init_decoding_on_device_function,
      gx, gy, 1,
      TRITON_DECODER_INIT_DECODING_ON_DEVICE_NUM_THREADS, 1, 1,
      0, stream, _args, nullptr));
}
static CUmodule g_triton_decoder_load_channels_state_in_lanes_module = nullptr;
static CUfunction g_triton_decoder_load_channels_state_in_lanes_function = nullptr;
static std::once_flag g_triton_decoder_load_channels_state_in_lanes_once;

extern "C" void triton_decoder_load_channels_state_in_lanes_init(void) {
  std::call_once(g_triton_decoder_load_channels_state_in_lanes_once, []() {
    _TRI_CU_CHECK(cuInit(0));
    _TRI_CU_CHECK(cuModuleLoadData(
        &g_triton_decoder_load_channels_state_in_lanes_module,
        kDecoderLoadChannelsStateInLanesPTX));
    _TRI_CU_CHECK(cuModuleGetFunction(
        &g_triton_decoder_load_channels_state_in_lanes_function,
        g_triton_decoder_load_channels_state_in_lanes_module,
        TRITON_DECODER_LOAD_CHANNELS_STATE_IN_LANES_KERNEL_NAME));
  });
}

extern "C" void triton_decoder_load_channels_state_in_lanes(
    int32_t* lane_counters_i32,
    int lane_stride_i32,
    int lane_channel_to_compute_offset_i32,
    int lane_main_q_narcs_and_end_offset_i32,
    int lane_main_q_n_extra_prev_tokens_offset_i32,
    int lane_main_q_global_offset_i32,
    int lane_main_q_extra_prev_tokens_global_offset_i32,
    int lane_int_beam_offset_i32,
    int lane_adaptive_int_beam_with_validity_index_offset_i32,
    int32_t* channel_counters_i32,
    float* channel_counters_f32,
    int channel_stride_i32,
    int ch_prev_main_q_narcs_and_end_offset_i32,
    int ch_prev_main_q_n_extra_prev_tokens_offset_i32,
    int ch_prev_main_q_global_offset_i32,
    int ch_prev_main_q_extra_prev_tokens_global_offset_i32,
    int ch_prev_beam_offset_i32,
    int adaptive_beam_static_segment,
    int nlanes,
    CUstream stream) {
  triton_decoder_load_channels_state_in_lanes_init();
  if (nlanes <= 0) return;
  void* _a0 = (void*)&lane_counters_i32;
  void* _a1 = (void*)&lane_stride_i32;
  void* _a2 = (void*)&lane_channel_to_compute_offset_i32;
  void* _a3 = (void*)&lane_main_q_narcs_and_end_offset_i32;
  void* _a4 = (void*)&lane_main_q_n_extra_prev_tokens_offset_i32;
  void* _a5 = (void*)&lane_main_q_global_offset_i32;
  void* _a6 = (void*)&lane_main_q_extra_prev_tokens_global_offset_i32;
  void* _a7 = (void*)&lane_int_beam_offset_i32;
  void* _a8 = (void*)&lane_adaptive_int_beam_with_validity_index_offset_i32;
  void* _a9 = (void*)&channel_counters_i32;
  void* _a10 = (void*)&channel_counters_f32;
  void* _a11 = (void*)&channel_stride_i32;
  void* _a12 = (void*)&ch_prev_main_q_narcs_and_end_offset_i32;
  void* _a13 = (void*)&ch_prev_main_q_n_extra_prev_tokens_offset_i32;
  void* _a14 = (void*)&ch_prev_main_q_global_offset_i32;
  void* _a15 = (void*)&ch_prev_main_q_extra_prev_tokens_global_offset_i32;
  void* _a16 = (void*)&ch_prev_beam_offset_i32;
  void* _a17 = (void*)&adaptive_beam_static_segment;
  void* _a18 = (void*)&nlanes;
  void* _args[] = {_a0,_a1,_a2,_a3,_a4,_a5,_a6,_a7,_a8,_a9,_a10,_a11,_a12,_a13,_a14,_a15,_a16,_a17,_a18};
  _TRI_CU_CHECK(cuLaunchKernel(
      g_triton_decoder_load_channels_state_in_lanes_function,
      (unsigned)nlanes, 1, 1,
      TRITON_DECODER_LOAD_CHANNELS_STATE_IN_LANES_NUM_THREADS, 1, 1,
      0, stream, _args, nullptr));
}

static CUmodule g_triton_decoder_save_channels_state_from_lanes_module = nullptr;
static CUfunction g_triton_decoder_save_channels_state_from_lanes_function = nullptr;
static std::once_flag g_triton_decoder_save_channels_state_from_lanes_once;

extern "C" void triton_decoder_save_channels_state_from_lanes_init(void) {
  std::call_once(g_triton_decoder_save_channels_state_from_lanes_once, []() {
    _TRI_CU_CHECK(cuInit(0));
    _TRI_CU_CHECK(cuModuleLoadData(
        &g_triton_decoder_save_channels_state_from_lanes_module,
        kDecoderSaveChannelsStateFromLanesPTX));
    _TRI_CU_CHECK(cuModuleGetFunction(
        &g_triton_decoder_save_channels_state_from_lanes_function,
        g_triton_decoder_save_channels_state_from_lanes_module,
        TRITON_DECODER_SAVE_CHANNELS_STATE_FROM_LANES_KERNEL_NAME));
  });
}

extern "C" void triton_decoder_save_channels_state_from_lanes(
    int32_t* lane_counters_i32,
    int lane_stride_i32,
    int lane_channel_to_compute_offset_i32,
    int lane_main_q_narcs_and_end_offset_i32,
    int lane_main_q_n_extra_prev_tokens_offset_i32,
    int lane_main_q_global_offset_i32,
    int lane_main_q_extra_prev_tokens_global_offset_i32,
    int lane_int_beam_offset_i32,
    int32_t* channel_counters_i32,
    float* channel_counters_f32,
    int channel_stride_i32,
    int ch_prev_main_q_narcs_and_end_offset_i32,
    int ch_prev_main_q_n_extra_prev_tokens_offset_i32,
    int ch_prev_main_q_global_offset_i32,
    int ch_prev_main_q_extra_prev_tokens_global_offset_i32,
    int ch_prev_beam_offset_i32,
    int nlanes,
    CUstream stream) {
  triton_decoder_save_channels_state_from_lanes_init();
  if (nlanes <= 0) return;
  void* _a0 = (void*)&lane_counters_i32;
  void* _a1 = (void*)&lane_stride_i32;
  void* _a2 = (void*)&lane_channel_to_compute_offset_i32;
  void* _a3 = (void*)&lane_main_q_narcs_and_end_offset_i32;
  void* _a4 = (void*)&lane_main_q_n_extra_prev_tokens_offset_i32;
  void* _a5 = (void*)&lane_main_q_global_offset_i32;
  void* _a6 = (void*)&lane_main_q_extra_prev_tokens_global_offset_i32;
  void* _a7 = (void*)&lane_int_beam_offset_i32;
  void* _a8 = (void*)&channel_counters_i32;
  void* _a9 = (void*)&channel_counters_f32;
  void* _a10 = (void*)&channel_stride_i32;
  void* _a11 = (void*)&ch_prev_main_q_narcs_and_end_offset_i32;
  void* _a12 = (void*)&ch_prev_main_q_n_extra_prev_tokens_offset_i32;
  void* _a13 = (void*)&ch_prev_main_q_global_offset_i32;
  void* _a14 = (void*)&ch_prev_main_q_extra_prev_tokens_global_offset_i32;
  void* _a15 = (void*)&ch_prev_beam_offset_i32;
  void* _a16 = (void*)&nlanes;
  void* _args[] = {_a0,_a1,_a2,_a3,_a4,_a5,_a6,_a7,_a8,_a9,_a10,_a11,_a12,_a13,_a14,_a15,_a16};
  _TRI_CU_CHECK(cuLaunchKernel(
      g_triton_decoder_save_channels_state_from_lanes_function,
      (unsigned)nlanes, 1, 1,
      TRITON_DECODER_SAVE_CHANNELS_STATE_FROM_LANES_NUM_THREADS, 1, 1,
      0, stream, _args, nullptr));
}

static CUmodule g_triton_decoder_compute_lane_offsets_module = nullptr;
static CUfunction g_triton_decoder_compute_lane_offsets_function = nullptr;
static std::once_flag g_triton_decoder_compute_lane_offsets_once;

extern "C" void triton_decoder_compute_lane_offsets_init(void) {
  std::call_once(g_triton_decoder_compute_lane_offsets_once, []() {
    _TRI_CU_CHECK(cuInit(0));
    _TRI_CU_CHECK(cuModuleLoadData(
        &g_triton_decoder_compute_lane_offsets_module,
        kDecoderComputeLaneOffsetsPTX));
    _TRI_CU_CHECK(cuModuleGetFunction(
        &g_triton_decoder_compute_lane_offsets_function,
        g_triton_decoder_compute_lane_offsets_module,
        TRITON_DECODER_COMPUTE_LANE_OFFSETS_KERNEL_NAME));
  });
}

extern "C" void triton_decoder_compute_lane_offsets(
    int32_t* d_lane_counters_i32,
    int32_t* h_lane_counters_i32,
    int lane_stride_i32,
    int lane_main_q_narcs_and_end_offset_i32,
    int lane_main_q_n_emitting_tokens_offset_i32,
    int lane_main_q_n_extra_prev_tokens_offset_i32,
    int lane_main_q_end_lane_offset_i32,
    int lane_main_q_n_emitting_tokens_lane_offset_i32,
    int lane_main_q_n_extra_prev_tokens_lane_offset_i32,
    int nlanes,
    CUstream stream) {
  triton_decoder_compute_lane_offsets_init();
  if (nlanes < 0) return;
  constexpr int kBlock = 1024;
  if (nlanes >= kBlock) {
    fprintf(stderr, "[triton] cuda_decoder compute_lane_offsets supports nlanes < %d, got %d\\n", kBlock, nlanes);
    abort();
  }
  void* _a0 = (void*)&d_lane_counters_i32;
  void* _a1 = (void*)&h_lane_counters_i32;
  void* _a2 = (void*)&lane_stride_i32;
  void* _a3 = (void*)&lane_main_q_narcs_and_end_offset_i32;
  void* _a4 = (void*)&lane_main_q_n_emitting_tokens_offset_i32;
  void* _a5 = (void*)&lane_main_q_n_extra_prev_tokens_offset_i32;
  void* _a6 = (void*)&lane_main_q_end_lane_offset_i32;
  void* _a7 = (void*)&lane_main_q_n_emitting_tokens_lane_offset_i32;
  void* _a8 = (void*)&lane_main_q_n_extra_prev_tokens_lane_offset_i32;
  void* _a9 = (void*)&nlanes;
  void* _args[] = {_a0,_a1,_a2,_a3,_a4,_a5,_a6,_a7,_a8,_a9};
  _TRI_CU_CHECK(cuLaunchKernel(
      g_triton_decoder_compute_lane_offsets_function,
      1, 1, 1,
      TRITON_DECODER_COMPUTE_LANE_OFFSETS_NUM_THREADS, 1, 1,
      0, stream, _args, nullptr));
}

static CUmodule g_triton_decoder_concatenate_lanes_data_w1_module = nullptr;
static CUfunction g_triton_decoder_concatenate_lanes_data_w1_function = nullptr;
static std::once_flag g_triton_decoder_concatenate_lanes_data_w1_once;
static CUmodule g_triton_decoder_concatenate_lanes_data_w2_module = nullptr;
static CUfunction g_triton_decoder_concatenate_lanes_data_w2_function = nullptr;
static std::once_flag g_triton_decoder_concatenate_lanes_data_w2_once;

extern "C" void triton_decoder_concatenate_lanes_data_init(void) {
  std::call_once(g_triton_decoder_concatenate_lanes_data_w1_once, []() {
    _TRI_CU_CHECK(cuInit(0));
    _TRI_CU_CHECK(cuModuleLoadData(
        &g_triton_decoder_concatenate_lanes_data_w1_module,
        kDecoderConcatenateLanesDataW1PTX));
    _TRI_CU_CHECK(cuModuleGetFunction(
        &g_triton_decoder_concatenate_lanes_data_w1_function,
        g_triton_decoder_concatenate_lanes_data_w1_module,
        TRITON_DECODER_CONCATENATE_LANES_DATA_W1_KERNEL_NAME));
  });
  std::call_once(g_triton_decoder_concatenate_lanes_data_w2_once, []() {
    _TRI_CU_CHECK(cuInit(0));
    _TRI_CU_CHECK(cuModuleLoadData(
        &g_triton_decoder_concatenate_lanes_data_w2_module,
        kDecoderConcatenateLanesDataW2PTX));
    _TRI_CU_CHECK(cuModuleGetFunction(
        &g_triton_decoder_concatenate_lanes_data_w2_function,
        g_triton_decoder_concatenate_lanes_data_w2_module,
        TRITON_DECODER_CONCATENATE_LANES_DATA_W2_KERNEL_NAME));
  });
}

extern "C" void triton_decoder_concatenate_lanes_data(
    int32_t* src_i32,
    int32_t* concat_i32,
    int32_t* lane_offsets,
    int src_ncols,
    int lane_offsets_stride_i32,
    int nlanes,
    int max_vec_size,
    int elem_words,
    CUstream stream) {
  triton_decoder_concatenate_lanes_data_init();
  if (nlanes <= 0 || max_vec_size <= 0) return;
  constexpr int kBlock = 256;
  CUfunction fn = nullptr;
  int num_threads = 0;
  if (elem_words == 1) {
    fn = g_triton_decoder_concatenate_lanes_data_w1_function;
    num_threads = TRITON_DECODER_CONCATENATE_LANES_DATA_W1_NUM_THREADS;
  } else if (elem_words == 2) {
    fn = g_triton_decoder_concatenate_lanes_data_w2_function;
    num_threads = TRITON_DECODER_CONCATENATE_LANES_DATA_W2_NUM_THREADS;
  } else {
    fprintf(stderr, "[triton] cuda_decoder concatenate_lanes_data unsupported elem_words=%d\\n", elem_words);
    abort();
  }
  unsigned gx = (unsigned)((max_vec_size + kBlock - 1) / kBlock);
  unsigned gy = (unsigned)nlanes;
  void* _a0 = (void*)&src_i32;
  void* _a1 = (void*)&concat_i32;
  void* _a2 = (void*)&lane_offsets;
  void* _a3 = (void*)&src_ncols;
  void* _a4 = (void*)&lane_offsets_stride_i32;
  void* _a5 = (void*)&nlanes;
  void* _a6 = (void*)&max_vec_size;
  void* _args[] = {_a0,_a1,_a2,_a3,_a4,_a5,_a6};
  _TRI_CU_CHECK(cuLaunchKernel(
      fn,
      gx, gy, 1,
      num_threads, 1, 1,
      0, stream, _args, nullptr));
}

static CUmodule g_triton_decoder_get_best_cost_step1_false_module = nullptr;
static CUfunction g_triton_decoder_get_best_cost_step1_false_function = nullptr;
static std::once_flag g_triton_decoder_get_best_cost_step1_false_once;
static CUmodule g_triton_decoder_get_best_cost_step1_true_module = nullptr;
static CUfunction g_triton_decoder_get_best_cost_step1_true_function = nullptr;
static std::once_flag g_triton_decoder_get_best_cost_step1_true_once;

extern "C" void triton_decoder_get_best_cost_step1_init(void) {
  std::call_once(g_triton_decoder_get_best_cost_step1_false_once, []() {
    _TRI_CU_CHECK(cuInit(0));
    _TRI_CU_CHECK(cuModuleLoadData(&g_triton_decoder_get_best_cost_step1_false_module, kDecoderGetBestCostStep1FalsePTX));
    _TRI_CU_CHECK(cuModuleGetFunction(&g_triton_decoder_get_best_cost_step1_false_function, g_triton_decoder_get_best_cost_step1_false_module, TRITON_DECODER_GET_BEST_COST_STEP1_FALSE_KERNEL_NAME));
  });
  std::call_once(g_triton_decoder_get_best_cost_step1_true_once, []() {
    _TRI_CU_CHECK(cuInit(0));
    _TRI_CU_CHECK(cuModuleLoadData(&g_triton_decoder_get_best_cost_step1_true_module, kDecoderGetBestCostStep1TruePTX));
    _TRI_CU_CHECK(cuModuleGetFunction(&g_triton_decoder_get_best_cost_step1_true_function, g_triton_decoder_get_best_cost_step1_true_module, TRITON_DECODER_GET_BEST_COST_STEP1_TRUE_KERNEL_NAME));
  });
}

extern "C" void triton_decoder_get_best_cost_step1(
    int32_t* lane_counters_i32, int32_t* channel_counters_i32,
    int64_t* channel_counters_i64, int32_t* main_q_state_and_cost_i32, float* final_costs_f32,
    int lane_stride_i32, int lane_channel_to_compute_offset_i32,
    int lane_n_within_lattice_beam_offset_i32, int channel_stride_i32,
    int ch_prev_main_q_narcs_and_end_offset_i32,
    int ch_min_with_final_offset_i32, int ch_min_without_final_offset_i32,
    int main_q_state_and_cost_ncols, int final_costs_size, float fst_zero,
    int q_limit, int nlanes, bool use_final_probs, CUstream stream) {
  triton_decoder_get_best_cost_step1_init();
  if (nlanes <= 0 || q_limit <= 0) return;
  constexpr int kBlock = 256;
  unsigned gx = (unsigned)((q_limit + kBlock - 1) / kBlock);
  CUfunction fn = use_final_probs ? g_triton_decoder_get_best_cost_step1_true_function : g_triton_decoder_get_best_cost_step1_false_function;
  int num_threads = use_final_probs ? TRITON_DECODER_GET_BEST_COST_STEP1_TRUE_NUM_THREADS : TRITON_DECODER_GET_BEST_COST_STEP1_FALSE_NUM_THREADS;
  void* _a0 = (void*)&lane_counters_i32; void* _a1 = (void*)&channel_counters_i32; void* _a2 = (void*)&channel_counters_i64;
  void* _a3 = (void*)&main_q_state_and_cost_i32; void* _a4 = (void*)&final_costs_f32;
  void* _a5 = (void*)&lane_stride_i32; void* _a6 = (void*)&lane_channel_to_compute_offset_i32;
  void* _a7 = (void*)&lane_n_within_lattice_beam_offset_i32; void* _a8 = (void*)&channel_stride_i32;
  void* _a9 = (void*)&ch_prev_main_q_narcs_and_end_offset_i32; void* _a10 = (void*)&ch_min_with_final_offset_i32;
  void* _a11 = (void*)&ch_min_without_final_offset_i32; void* _a12 = (void*)&main_q_state_and_cost_ncols;
  void* _a13 = (void*)&final_costs_size; void* _a14 = (void*)&fst_zero; void* _a15 = (void*)&q_limit; void* _a16 = (void*)&nlanes;
  void* _args[] = {_a0,_a1,_a2,_a3,_a4,_a5,_a6,_a7,_a8,_a9,_a10,_a11,_a12,_a13,_a14,_a15,_a16};
  _TRI_CU_CHECK(cuLaunchKernel(fn, gx, (unsigned)nlanes, 1, num_threads, 1, 1, 0, stream, _args, nullptr));
}

static CUmodule g_triton_decoder_get_best_cost_step2_false_module = nullptr;
static CUfunction g_triton_decoder_get_best_cost_step2_false_function = nullptr;
static std::once_flag g_triton_decoder_get_best_cost_step2_false_once;
static CUmodule g_triton_decoder_get_best_cost_step2_true_module = nullptr;
static CUfunction g_triton_decoder_get_best_cost_step2_true_function = nullptr;
static std::once_flag g_triton_decoder_get_best_cost_step2_true_once;

extern "C" void triton_decoder_get_best_cost_step2_init(void) {
  std::call_once(g_triton_decoder_get_best_cost_step2_false_once, []() {
    _TRI_CU_CHECK(cuInit(0));
    _TRI_CU_CHECK(cuModuleLoadData(&g_triton_decoder_get_best_cost_step2_false_module, kDecoderGetBestCostStep2FalsePTX));
    _TRI_CU_CHECK(cuModuleGetFunction(&g_triton_decoder_get_best_cost_step2_false_function, g_triton_decoder_get_best_cost_step2_false_module, TRITON_DECODER_GET_BEST_COST_STEP2_FALSE_KERNEL_NAME));
  });
  std::call_once(g_triton_decoder_get_best_cost_step2_true_once, []() {
    _TRI_CU_CHECK(cuInit(0));
    _TRI_CU_CHECK(cuModuleLoadData(&g_triton_decoder_get_best_cost_step2_true_module, kDecoderGetBestCostStep2TruePTX));
    _TRI_CU_CHECK(cuModuleGetFunction(&g_triton_decoder_get_best_cost_step2_true_function, g_triton_decoder_get_best_cost_step2_true_module, TRITON_DECODER_GET_BEST_COST_STEP2_TRUE_KERNEL_NAME));
  });
}

extern "C" void triton_decoder_get_best_cost_step2(
    int32_t* lane_counters_i32, int32_t* channel_counters_i32,
    int64_t* channel_counters_i64, int32_t* main_q_state_and_cost_i32, float* final_costs_f32,
    int32_t* final_tokens_i32, int lane_stride_i32,
    int lane_channel_to_compute_offset_i32,
    int lane_min_int_cost_and_arg_offset_i32,
    int lane_n_within_lattice_beam_offset_i32,
    int lane_has_reached_final_offset_i32, int channel_stride_i32,
    int ch_prev_main_q_narcs_and_end_offset_i32,
    int ch_prev_main_q_global_offset_i32,
    int ch_min_with_final_offset_i32, int ch_min_without_final_offset_i32,
    int main_q_state_and_cost_ncols, int final_tokens_ncols,
    int final_costs_size, float lattice_beam, float fst_zero,
    int q_limit, int nlanes, bool use_final_probs, CUstream stream) {
  triton_decoder_get_best_cost_step2_init();
  if (nlanes <= 0 || q_limit <= 0) return;
  constexpr int kBlock = 256;
  unsigned gx = (unsigned)((q_limit + kBlock - 1) / kBlock);
  CUfunction fn = use_final_probs ? g_triton_decoder_get_best_cost_step2_true_function : g_triton_decoder_get_best_cost_step2_false_function;
  int num_threads = use_final_probs ? TRITON_DECODER_GET_BEST_COST_STEP2_TRUE_NUM_THREADS : TRITON_DECODER_GET_BEST_COST_STEP2_FALSE_NUM_THREADS;
  void* _a0=(void*)&lane_counters_i32; void* _a1=(void*)&channel_counters_i32; void* _a2=(void*)&channel_counters_i64;
  void* _a3=(void*)&main_q_state_and_cost_i32; void* _a4=(void*)&final_costs_f32; void* _a5=(void*)&final_tokens_i32; void* _a6=(void*)&lane_stride_i32;
  void* _a7=(void*)&lane_channel_to_compute_offset_i32; void* _a8=(void*)&lane_min_int_cost_and_arg_offset_i32;
  void* _a9=(void*)&lane_n_within_lattice_beam_offset_i32; void* _a10=(void*)&lane_has_reached_final_offset_i32;
  void* _a11=(void*)&channel_stride_i32; void* _a12=(void*)&ch_prev_main_q_narcs_and_end_offset_i32;
  void* _a13=(void*)&ch_prev_main_q_global_offset_i32; void* _a14=(void*)&ch_min_with_final_offset_i32;
  void* _a15=(void*)&ch_min_without_final_offset_i32; void* _a16=(void*)&main_q_state_and_cost_ncols;
  void* _a17=(void*)&final_tokens_ncols; void* _a18=(void*)&final_costs_size; void* _a19=(void*)&lattice_beam;
  void* _a20=(void*)&fst_zero; void* _a21=(void*)&q_limit; void* _a22=(void*)&nlanes;
  void* _args[] = {_a0,_a1,_a2,_a3,_a4,_a5,_a6,_a7,_a8,_a9,_a10,_a11,_a12,_a13,_a14,_a15,_a16,_a17,_a18,_a19,_a20,_a21,_a22};
  _TRI_CU_CHECK(cuLaunchKernel(fn, gx, (unsigned)nlanes, 1, num_threads, 1, 1, 0, stream, _args, nullptr));
}

static CUmodule g_triton_decoder_get_best_cost_step3_module = nullptr;
static CUfunction g_triton_decoder_get_best_cost_step3_function = nullptr;
static std::once_flag g_triton_decoder_get_best_cost_step3_once;

extern "C" void triton_decoder_get_best_cost_step3_init(void) {
  std::call_once(g_triton_decoder_get_best_cost_step3_once, []() {
    _TRI_CU_CHECK(cuInit(0));
    _TRI_CU_CHECK(cuModuleLoadData(
        &g_triton_decoder_get_best_cost_step3_module,
        kDecoderGetBestCostStep3PTX));
    _TRI_CU_CHECK(cuModuleGetFunction(
        &g_triton_decoder_get_best_cost_step3_function,
        g_triton_decoder_get_best_cost_step3_module,
        TRITON_DECODER_GET_BEST_COST_STEP3_KERNEL_NAME));
  });
}

extern "C" void triton_decoder_get_best_cost_step3(
    int32_t* d_lane_counters_i32,
    int32_t* h_lane_counters_i32,
    int lane_stride_i32,
    int lane_min_int_cost_and_arg_offset_i32,
    int lane_n_within_lattice_beam_offset_i32,
    int lane_has_reached_final_offset_i32,
    int nlanes,
    CUstream stream) {
  triton_decoder_get_best_cost_step3_init();
  if (nlanes <= 0) return;
  void* _a0 = (void*)&d_lane_counters_i32;
  void* _a1 = (void*)&h_lane_counters_i32;
  void* _a2 = (void*)&lane_stride_i32;
  void* _a3 = (void*)&lane_min_int_cost_and_arg_offset_i32;
  void* _a4 = (void*)&lane_n_within_lattice_beam_offset_i32;
  void* _a5 = (void*)&lane_has_reached_final_offset_i32;
  void* _a6 = (void*)&nlanes;
  void* _args[] = {_a0,_a1,_a2,_a3,_a4,_a5,_a6};
  _TRI_CU_CHECK(cuLaunchKernel(
      g_triton_decoder_get_best_cost_step3_function,
      (unsigned)nlanes, 1, 1,
      TRITON_DECODER_GET_BEST_COST_STEP3_NUM_THREADS, 1, 1,
      0, stream, _args, nullptr));
}

static CUmodule g_triton_decoder_compute_costs_histogram_main_module = nullptr;
static CUfunction g_triton_decoder_compute_costs_histogram_main_function = nullptr;
static std::once_flag g_triton_decoder_compute_costs_histogram_main_once;
static CUmodule g_triton_decoder_compute_costs_histogram_aux_module = nullptr;
static CUfunction g_triton_decoder_compute_costs_histogram_aux_function = nullptr;
static std::once_flag g_triton_decoder_compute_costs_histogram_aux_once;

extern "C" void triton_decoder_compute_costs_histogram_init(void) {
  std::call_once(g_triton_decoder_compute_costs_histogram_main_once, []() {
    _TRI_CU_CHECK(cuInit(0));
    _TRI_CU_CHECK(cuModuleLoadData(
        &g_triton_decoder_compute_costs_histogram_main_module,
        kDecoderComputeCostsHistogramMainPTX));
    _TRI_CU_CHECK(cuModuleGetFunction(
        &g_triton_decoder_compute_costs_histogram_main_function,
        g_triton_decoder_compute_costs_histogram_main_module,
        TRITON_DECODER_COMPUTE_COSTS_HISTOGRAM_MAIN_KERNEL_NAME));
  });
  std::call_once(g_triton_decoder_compute_costs_histogram_aux_once, []() {
    _TRI_CU_CHECK(cuInit(0));
    _TRI_CU_CHECK(cuModuleLoadData(
        &g_triton_decoder_compute_costs_histogram_aux_module,
        kDecoderComputeCostsHistogramAuxPTX));
    _TRI_CU_CHECK(cuModuleGetFunction(
        &g_triton_decoder_compute_costs_histogram_aux_function,
        g_triton_decoder_compute_costs_histogram_aux_module,
        TRITON_DECODER_COMPUTE_COSTS_HISTOGRAM_AUX_KERNEL_NAME));
  });
}

extern "C" void triton_decoder_compute_costs_histogram(
    int32_t* lane_counters_i32,
    uint8_t* lane_counters_u8,
    int32_t* channel_main_q_state_and_cost_i32,
    int32_t* aux_q_state_and_cost_i32,
    int32_t* histograms_i32,
    int lane_stride_i32,
    int lane_channel_to_compute_offset_i32,
    int lane_post_expand_aux_q_end_offset_i32,
    int lane_main_q_narcs_and_end_offset_i32,
    int lane_compute_max_active_offset_bytes,
    int lane_min_histo_cost_offset_i32,
    int lane_max_histo_cost_offset_i32,
    int lane_histo_bin_width_offset_i32,
    int channel_main_q_state_and_cost_ncols,
    int aux_q_state_and_cost_ncols,
    int histograms_ncols,
    int max_active,
    int q_limit,
    int nlanes,
    bool use_aux_q,
    CUstream stream) {
  triton_decoder_compute_costs_histogram_init();
  if (nlanes <= 0 || q_limit <= 0) return;
  constexpr int kBlock = 256;
  unsigned gx = (unsigned)((q_limit + kBlock - 1) / kBlock);
  unsigned gy = (unsigned)nlanes;
  CUfunction fn = use_aux_q ? g_triton_decoder_compute_costs_histogram_aux_function
                            : g_triton_decoder_compute_costs_histogram_main_function;
  int num_threads = use_aux_q ? TRITON_DECODER_COMPUTE_COSTS_HISTOGRAM_AUX_NUM_THREADS
                              : TRITON_DECODER_COMPUTE_COSTS_HISTOGRAM_MAIN_NUM_THREADS;
  void* _a0 = (void*)&lane_counters_i32;
  void* _a1 = (void*)&lane_counters_u8;
  void* _a2 = (void*)&channel_main_q_state_and_cost_i32;
  void* _a3 = (void*)&aux_q_state_and_cost_i32;
  void* _a4 = (void*)&histograms_i32;
  void* _a5 = (void*)&lane_stride_i32;
  void* _a6 = (void*)&lane_channel_to_compute_offset_i32;
  void* _a7 = (void*)&lane_post_expand_aux_q_end_offset_i32;
  void* _a8 = (void*)&lane_main_q_narcs_and_end_offset_i32;
  void* _a9 = (void*)&lane_compute_max_active_offset_bytes;
  void* _a10 = (void*)&lane_min_histo_cost_offset_i32;
  void* _a11 = (void*)&lane_max_histo_cost_offset_i32;
  void* _a12 = (void*)&lane_histo_bin_width_offset_i32;
  void* _a13 = (void*)&channel_main_q_state_and_cost_ncols;
  void* _a14 = (void*)&aux_q_state_and_cost_ncols;
  void* _a15 = (void*)&histograms_ncols;
  void* _a16 = (void*)&max_active;
  void* _a17 = (void*)&q_limit;
  void* _a18 = (void*)&nlanes;
  void* _args[] = {_a0,_a1,_a2,_a3,_a4,_a5,_a6,_a7,_a8,_a9,_a10,_a11,_a12,_a13,_a14,_a15,_a16,_a17,_a18};
  _TRI_CU_CHECK(cuLaunchKernel(
      fn,
      gx, gy, 1,
      num_threads, 1, 1,
      0, stream, _args, nullptr));
}

static CUmodule g_triton_decoder_update_beam_using_histogram_module = nullptr;
static CUfunction g_triton_decoder_update_beam_using_histogram_function = nullptr;
static std::once_flag g_triton_decoder_update_beam_using_histogram_once;

extern "C" void triton_decoder_update_beam_using_histogram_init(void) {
  std::call_once(g_triton_decoder_update_beam_using_histogram_once, []() {
    _TRI_CU_CHECK(cuInit(0));
    _TRI_CU_CHECK(cuModuleLoadData(
        &g_triton_decoder_update_beam_using_histogram_module,
        kDecoderUpdateBeamUsingHistogramPTX));
    _TRI_CU_CHECK(cuModuleGetFunction(
        &g_triton_decoder_update_beam_using_histogram_function,
        g_triton_decoder_update_beam_using_histogram_module,
        TRITON_DECODER_UPDATE_BEAM_USING_HISTOGRAM_KERNEL_NAME));
  });
}

extern "C" void triton_decoder_update_beam_using_histogram(
    int32_t* lane_counters_i32,
    uint8_t* lane_counters_u8,
    int32_t* histograms_i32,
    int lane_stride_i32,
    int lane_compute_max_active_offset_bytes,
    int lane_int_beam_offset_i32,
    int lane_adaptive_int_beam_with_validity_index_offset_i32,
    int lane_int_cutoff_offset_i32,
    int lane_min_int_cost_offset_i32,
    int lane_min_histo_cost_offset_i32,
    int lane_histo_bin_width_offset_i32,
    int histograms_ncols,
    int max_active,
    int nlanes,
    CUstream stream) {
  triton_decoder_update_beam_using_histogram_init();
  if (nlanes <= 0) return;
  void* _a0 = (void*)&lane_counters_i32;
  void* _a1 = (void*)&lane_counters_u8;
  void* _a2 = (void*)&histograms_i32;
  void* _a3 = (void*)&lane_stride_i32;
  void* _a4 = (void*)&lane_compute_max_active_offset_bytes;
  void* _a5 = (void*)&lane_int_beam_offset_i32;
  void* _a6 = (void*)&lane_adaptive_int_beam_with_validity_index_offset_i32;
  void* _a7 = (void*)&lane_int_cutoff_offset_i32;
  void* _a8 = (void*)&lane_min_int_cost_offset_i32;
  void* _a9 = (void*)&lane_min_histo_cost_offset_i32;
  void* _a10 = (void*)&lane_histo_bin_width_offset_i32;
  void* _a11 = (void*)&histograms_ncols;
  void* _a12 = (void*)&max_active;
  void* _a13 = (void*)&nlanes;
  void* _args[] = {_a0,_a1,_a2,_a3,_a4,_a5,_a6,_a7,_a8,_a9,_a10,_a11,_a12,_a13};
  _TRI_CU_CHECK(cuLaunchKernel(
      g_triton_decoder_update_beam_using_histogram_function,
      (unsigned)nlanes, 1, 1,
      TRITON_DECODER_UPDATE_BEAM_USING_HISTOGRAM_NUM_THREADS, 1, 1,
      0, stream, _args, nullptr));
}

static CUmodule g_triton_decoder_clear_hashmap_module = nullptr;
static CUfunction g_triton_decoder_clear_hashmap_function = nullptr;
static std::once_flag g_triton_decoder_clear_hashmap_once;

extern "C" void triton_decoder_clear_hashmap_init(void) {
  std::call_once(g_triton_decoder_clear_hashmap_once, []() {
    _TRI_CU_CHECK(cuInit(0));
    _TRI_CU_CHECK(cuModuleLoadData(
        &g_triton_decoder_clear_hashmap_module,
        kDecoderClearHashmapPTX));
    _TRI_CU_CHECK(cuModuleGetFunction(
        &g_triton_decoder_clear_hashmap_function,
        g_triton_decoder_clear_hashmap_module,
        TRITON_DECODER_CLEAR_HASHMAP_KERNEL_NAME));
  });
}

extern "C" void triton_decoder_clear_hashmap(
    int32_t* lane_counters_i32,
    int32_t* main_q_state_hash_idx,
    void* hashmap_values,
    int lane_stride_i32,
    int lane_main_q_narcs_and_end_offset_i32,
    int main_q_state_hash_idx_ncols,
    int hashmap_ncols,
    int q_limit,
    int nlanes,
    CUstream stream) {
  triton_decoder_clear_hashmap_init();
  if (nlanes <= 0 || q_limit <= 0) return;
  constexpr int kBlock = 256;
  unsigned gx = (unsigned)((q_limit + kBlock - 1) / kBlock);
  unsigned gy = (unsigned)nlanes;
  int32_t* hashmap_values_i32 = static_cast<int32_t*>(hashmap_values);
  unsigned long long* hashmap_values_u64 = static_cast<unsigned long long*>(hashmap_values);
  void* _a0 = (void*)&lane_counters_i32;
  void* _a1 = (void*)&main_q_state_hash_idx;
  void* _a2 = (void*)&hashmap_values_i32;
  void* _a3 = (void*)&hashmap_values_u64;
  void* _a4 = (void*)&lane_stride_i32;
  void* _a5 = (void*)&lane_main_q_narcs_and_end_offset_i32;
  void* _a6 = (void*)&main_q_state_hash_idx_ncols;
  void* _a7 = (void*)&hashmap_ncols;
  void* _a8 = (void*)&q_limit;
  void* _a9 = (void*)&nlanes;
  void* _args[] = {_a0,_a1,_a2,_a3,_a4,_a5,_a6,_a7,_a8,_a9};
  _TRI_CU_CHECK(cuLaunchKernel(
      g_triton_decoder_clear_hashmap_function,
      gx, gy, 1,
      TRITON_DECODER_CLEAR_HASHMAP_NUM_THREADS, 1, 1,
      0, stream, _args, nullptr));
}

""")
    extra = """\
static CUmodule g_triton_decoder_reset_for_frame_and_estimate_cutoff_module = nullptr;
static CUfunction g_triton_decoder_reset_for_frame_and_estimate_cutoff_function = nullptr;
static std::once_flag g_triton_decoder_reset_for_frame_and_estimate_cutoff_once;

extern "C" void triton_decoder_reset_for_frame_and_estimate_cutoff_init(void) {
  std::call_once(g_triton_decoder_reset_for_frame_and_estimate_cutoff_once, []() {
    _TRI_CU_CHECK(cuInit(0));
    _TRI_CU_CHECK(cuModuleLoadData(
        &g_triton_decoder_reset_for_frame_and_estimate_cutoff_module,
        kDecoderResetForFrameAndEstimateCutoffPTX));
    _TRI_CU_CHECK(cuModuleGetFunction(
        &g_triton_decoder_reset_for_frame_and_estimate_cutoff_function,
        g_triton_decoder_reset_for_frame_and_estimate_cutoff_module,
        TRITON_DECODER_RESET_FOR_FRAME_AND_ESTIMATE_CUTOFF_KERNEL_NAME));
  });
}

extern "C" void triton_decoder_reset_for_frame_and_estimate_cutoff(
    int32_t* lane_counters_i32,
    uint8_t* lane_counters_u8,
    int32_t* channel_counters_i32,
    int32_t* main_q_state_and_cost_i32,
    float* arc_weights_f32,
    int32_t* arc_pdf_ilabels,
    int32_t* arc_e_offsets,
    float* loglikes_f32,
    int32_t* histograms_i32,
    int lane_stride_i32,
    int lane_channel_to_compute_offset_i32,
    int lane_main_q_narcs_and_end_offset_i32,
    int lane_main_q_requested_offset_i32,
    int lane_aux_q_requested_offset_i32,
    int lane_main_q_local_offset_i32,
    int lane_q_overflow_offset_i32,
    int lane_min_int_cost_offset_i32,
    int lane_int_relative_cost_offset_i32,
    int lane_int_beam_offset_i32,
    int lane_int_cutoff_offset_i32,
    int lane_prev_arg_min_int_cost_offset_i32,
    int lane_compute_max_active_offset_bytes,
    int channel_stride_i32,
    int ch_min_with_final_offset_i32,
    int main_q_state_and_cost_ncols,
    int histograms_ncols,
    int arc_offsets_size,
    int arc_weights_size,
    int pdf_ids_size,
    int loglikes_ncols,
    float default_beam,
    float recover_rate,
    int nlanes,
    CUstream stream) {
  triton_decoder_reset_for_frame_and_estimate_cutoff_init();
  if (nlanes <= 0) return;
  void* _a0 = (void*)&lane_counters_i32;
  void* _a1 = (void*)&lane_counters_u8;
  void* _a2 = (void*)&channel_counters_i32;
  void* _a3 = (void*)&main_q_state_and_cost_i32;
  void* _a4 = (void*)&arc_weights_f32;
  void* _a5 = (void*)&arc_pdf_ilabels;
  void* _a6 = (void*)&arc_e_offsets;
  void* _a7 = (void*)&loglikes_f32;
  void* _a8 = (void*)&histograms_i32;
  void* _a9 = (void*)&lane_stride_i32;
  void* _a10 = (void*)&lane_channel_to_compute_offset_i32;
  void* _a11 = (void*)&lane_main_q_narcs_and_end_offset_i32;
  void* _a12 = (void*)&lane_main_q_requested_offset_i32;
  void* _a13 = (void*)&lane_aux_q_requested_offset_i32;
  void* _a14 = (void*)&lane_main_q_local_offset_i32;
  void* _a15 = (void*)&lane_q_overflow_offset_i32;
  void* _a16 = (void*)&lane_min_int_cost_offset_i32;
  void* _a17 = (void*)&lane_int_relative_cost_offset_i32;
  void* _a18 = (void*)&lane_int_beam_offset_i32;
  void* _a19 = (void*)&lane_int_cutoff_offset_i32;
  void* _a20 = (void*)&lane_prev_arg_min_int_cost_offset_i32;
  void* _a21 = (void*)&lane_compute_max_active_offset_bytes;
  void* _a22 = (void*)&channel_stride_i32;
  void* _a23 = (void*)&ch_min_with_final_offset_i32;
  void* _a24 = (void*)&main_q_state_and_cost_ncols;
  void* _a25 = (void*)&histograms_ncols;
  void* _a26 = (void*)&arc_offsets_size;
  void* _a27 = (void*)&arc_weights_size;
  void* _a28 = (void*)&pdf_ids_size;
  void* _a29 = (void*)&loglikes_ncols;
  void* _a30 = (void*)&default_beam;
  void* _a31 = (void*)&recover_rate;
  void* _a32 = (void*)&nlanes;
  void* _args[] = {_a0,_a1,_a2,_a3,_a4,_a5,_a6,_a7,_a8,_a9,_a10,_a11,_a12,_a13,_a14,_a15,_a16,_a17,_a18,_a19,_a20,_a21,_a22,_a23,_a24,_a25,_a26,_a27,_a28,_a29,_a30,_a31,_a32};
  _TRI_CU_CHECK(cuLaunchKernel(
      g_triton_decoder_reset_for_frame_and_estimate_cutoff_function,
      (unsigned)nlanes, 1, 1,
      TRITON_DECODER_RESET_FOR_FRAME_AND_ESTIMATE_CUTOFF_NUM_THREADS, 1, 1,
      0, stream, _args, nullptr));
}

static CUmodule g_triton_decoder_post_expand_emit_module = nullptr;
static CUfunction g_triton_decoder_post_expand_emit_function = nullptr;
static std::once_flag g_triton_decoder_post_expand_emit_once;
static CUmodule g_triton_decoder_post_expand_nonemit_module = nullptr;
static CUfunction g_triton_decoder_post_expand_nonemit_function = nullptr;
static std::once_flag g_triton_decoder_post_expand_nonemit_once;

extern "C" void triton_decoder_post_expand_init(void) {
  std::call_once(g_triton_decoder_post_expand_emit_once, []() {
    _TRI_CU_CHECK(cuInit(0));
    _TRI_CU_CHECK(cuModuleLoadData(
        &g_triton_decoder_post_expand_emit_module,
        kDecoderPostExpandEmitPTX));
    _TRI_CU_CHECK(cuModuleGetFunction(
        &g_triton_decoder_post_expand_emit_function,
        g_triton_decoder_post_expand_emit_module,
        TRITON_DECODER_POST_EXPAND_EMIT_KERNEL_NAME));
  });
  std::call_once(g_triton_decoder_post_expand_nonemit_once, []() {
    _TRI_CU_CHECK(cuInit(0));
    _TRI_CU_CHECK(cuModuleLoadData(
        &g_triton_decoder_post_expand_nonemit_module,
        kDecoderPostExpandNonemitPTX));
    _TRI_CU_CHECK(cuModuleGetFunction(
        &g_triton_decoder_post_expand_nonemit_function,
        g_triton_decoder_post_expand_nonemit_module,
        TRITON_DECODER_POST_EXPAND_NONEMIT_KERNEL_NAME));
  });
}

extern "C" void triton_decoder_post_expand(
    int32_t* d_lane_counters_i32,
    int32_t* h_lane_counters_i32,
    int lane_stride_i32,
    int lane_post_expand_aux_q_end_offset_i32,
    int lane_q_overflow_offset_i32,
    int lane_aux_q_end_offset_i32,
    int lane_aux_q_requested_offset_i32,
    int lane_main_q_narcs_and_end_offset_i32,
    int lane_main_q_requested_offset_i32,
    int lane_main_q_global_offset_i32,
    int lane_main_q_extra_prev_tokens_global_offset_i32,
    int lane_main_q_n_extra_prev_tokens_offset_i32,
    int lane_main_q_local_offset_i32,
    int lane_min_int_cost_offset_i32,
    int lane_int_beam_offset_i32,
    int lane_adaptive_offset_i32,
    int lane_int_cutoff_offset_i32,
    int lane_min_histo_cost_offset_i32,
    int lane_max_histo_cost_offset_i32,
    int lane_histo_bin_width_offset_i32,
    int adaptive_static_segment,
    int nlanes,
    bool is_emitting,
    CUstream stream) {
  triton_decoder_post_expand_init();
  if (nlanes <= 0) return;
  CUfunction fn = is_emitting ? g_triton_decoder_post_expand_emit_function
                              : g_triton_decoder_post_expand_nonemit_function;
  int num_threads = is_emitting ? TRITON_DECODER_POST_EXPAND_EMIT_NUM_THREADS
                                : TRITON_DECODER_POST_EXPAND_NONEMIT_NUM_THREADS;
  void* _a0 = (void*)&d_lane_counters_i32;
  void* _a1 = (void*)&h_lane_counters_i32;
  void* _a2 = (void*)&lane_stride_i32;
  void* _a3 = (void*)&lane_post_expand_aux_q_end_offset_i32;
  void* _a4 = (void*)&lane_q_overflow_offset_i32;
  void* _a5 = (void*)&lane_aux_q_end_offset_i32;
  void* _a6 = (void*)&lane_aux_q_requested_offset_i32;
  void* _a7 = (void*)&lane_main_q_narcs_and_end_offset_i32;
  void* _a8 = (void*)&lane_main_q_requested_offset_i32;
  void* _a9 = (void*)&lane_main_q_global_offset_i32;
  void* _a10 = (void*)&lane_main_q_extra_prev_tokens_global_offset_i32;
  void* _a11 = (void*)&lane_main_q_n_extra_prev_tokens_offset_i32;
  void* _a12 = (void*)&lane_main_q_local_offset_i32;
  void* _a13 = (void*)&lane_min_int_cost_offset_i32;
  void* _a14 = (void*)&lane_int_beam_offset_i32;
  void* _a15 = (void*)&lane_adaptive_offset_i32;
  void* _a16 = (void*)&lane_int_cutoff_offset_i32;
  void* _a17 = (void*)&lane_min_histo_cost_offset_i32;
  void* _a18 = (void*)&lane_max_histo_cost_offset_i32;
  void* _a19 = (void*)&lane_histo_bin_width_offset_i32;
  void* _a20 = (void*)&adaptive_static_segment;
  void* _a21 = (void*)&nlanes;
  void* _args[] = {_a0,_a1,_a2,_a3,_a4,_a5,_a6,_a7,_a8,_a9,_a10,_a11,_a12,_a13,_a14,_a15,_a16,_a17,_a18,_a19,_a20,_a21};
  _TRI_CU_CHECK(cuLaunchKernel(
      fn,
      (unsigned)nlanes, 1, 1,
      num_threads, 1, 1,
      0, stream, _args, nullptr));
}

static CUmodule g_triton_decoder_post_contract_and_preprocess_module = nullptr;
static CUfunction g_triton_decoder_post_contract_and_preprocess_function = nullptr;
static std::once_flag g_triton_decoder_post_contract_and_preprocess_once;

extern "C" void triton_decoder_post_contract_and_preprocess_init(void) {
  std::call_once(g_triton_decoder_post_contract_and_preprocess_once, []() {
    _TRI_CU_CHECK(cuInit(0));
    _TRI_CU_CHECK(cuModuleLoadData(
        &g_triton_decoder_post_contract_and_preprocess_module,
        kDecoderPostContractAndPreprocessPTX));
    _TRI_CU_CHECK(cuModuleGetFunction(
        &g_triton_decoder_post_contract_and_preprocess_function,
        g_triton_decoder_post_contract_and_preprocess_module,
        TRITON_DECODER_POST_CONTRACT_AND_PREPROCESS_KERNEL_NAME));
  });
}

extern "C" void triton_decoder_post_contract_and_preprocess(
    int32_t* d_lane_counters_i32,
    int32_t* h_lane_counters_i32,
    int lane_stride_i32,
    int lane_main_q_narcs_and_end_offset_i32,
    int lane_q_overflow_offset_i32,
    int lane_main_q_n_emitting_tokens_offset_i32,
    int nlanes,
    CUstream stream) {
  triton_decoder_post_contract_and_preprocess_init();
  if (nlanes <= 0) return;
  void* _a0 = (void*)&d_lane_counters_i32;
  void* _a1 = (void*)&h_lane_counters_i32;
  void* _a2 = (void*)&lane_stride_i32;
  void* _a3 = (void*)&lane_main_q_narcs_and_end_offset_i32;
  void* _a4 = (void*)&lane_q_overflow_offset_i32;
  void* _a5 = (void*)&lane_main_q_n_emitting_tokens_offset_i32;
  void* _a6 = (void*)&nlanes;
  void* _args[] = {_a0,_a1,_a2,_a3,_a4,_a5,_a6};
  _TRI_CU_CHECK(cuLaunchKernel(
      g_triton_decoder_post_contract_and_preprocess_function,
      (unsigned)nlanes, 1, 1,
      TRITON_DECODER_POST_CONTRACT_AND_PREPROCESS_NUM_THREADS, 1, 1,
      0, stream, _args, nullptr));
}

static CUmodule g_triton_decoder_nonemitting_preprocess_and_contract_module = nullptr;
static CUfunction g_triton_decoder_nonemitting_preprocess_and_contract_function = nullptr;
static std::once_flag g_triton_decoder_nonemitting_preprocess_and_contract_once;

extern "C" void triton_decoder_nonemitting_preprocess_and_contract_init(void) {
  std::call_once(g_triton_decoder_nonemitting_preprocess_and_contract_once, []() {
    _TRI_CU_CHECK(cuInit(0));
    _TRI_CU_CHECK(cuModuleLoadData(
        &g_triton_decoder_nonemitting_preprocess_and_contract_module,
        kDecoderNonemittingPreprocessAndContractPTX));
    _TRI_CU_CHECK(cuModuleGetFunction(
        &g_triton_decoder_nonemitting_preprocess_and_contract_function,
        g_triton_decoder_nonemitting_preprocess_and_contract_module,
        TRITON_DECODER_NONEMITTING_PREPROCESS_AND_CONTRACT_KERNEL_NAME));
  });
}

extern "C" void triton_decoder_nonemitting_preprocess_and_contract(
    int32_t* lane_counters_i32,
    int32_t* main_q_state_and_cost_i32,
    int32_t* main_q_degrees_prefix_sum,
    int32_t* main_q_arc_offsets,
    float* main_q_acoustic_f32,
    int32_t* main_q_info_i32,
    int32_t* aux_q_state_and_cost_i32,
    int32_t* aux_q_info_i32,
    int32_t* arc_ne_offsets,
    int lane_stride_i32,
    int lane_channel_to_compute_offset_i32,
    int lane_post_expand_aux_q_end_offset_i32,
    int lane_int_cutoff_offset_i32,
    int lane_main_q_requested_offset_i32,
    int lane_main_q_narcs_and_end_offset_i32,
    int lane_q_overflow_offset_i32,
    int main_q_state_and_cost_ncols,
    int degrees_prefix_ncols,
    int main_q_arc_offsets_ncols,
    int main_q_acoustic_ncols,
    int main_q_info_ncols,
    int aux_q_state_and_cost_ncols,
    int aux_q_info_ncols,
    int arc_offsets_size,
    int main_q_capacity,
    int q_limit,
    int nlanes,
    CUstream stream) {
  triton_decoder_nonemitting_preprocess_and_contract_init();
  if (nlanes <= 0 || q_limit <= 0) return;
  constexpr int kBlock = 256;
  unsigned gx = (unsigned)((q_limit + kBlock - 1) / kBlock);
  unsigned gy = (unsigned)nlanes;
  void* _a0 = (void*)&lane_counters_i32;
  void* _a1 = (void*)&main_q_state_and_cost_i32;
  void* _a2 = (void*)&main_q_degrees_prefix_sum;
  void* _a3 = (void*)&main_q_arc_offsets;
  void* _a4 = (void*)&main_q_acoustic_f32;
  void* _a5 = (void*)&main_q_info_i32;
  void* _a6 = (void*)&aux_q_state_and_cost_i32;
  void* _a7 = (void*)&aux_q_info_i32;
  void* _a8 = (void*)&arc_ne_offsets;
  void* _a9 = (void*)&lane_stride_i32;
  void* _a10 = (void*)&lane_channel_to_compute_offset_i32;
  void* _a11 = (void*)&lane_post_expand_aux_q_end_offset_i32;
  void* _a12 = (void*)&lane_int_cutoff_offset_i32;
  void* _a13 = (void*)&lane_main_q_requested_offset_i32;
  void* _a14 = (void*)&lane_main_q_narcs_and_end_offset_i32;
  void* _a15 = (void*)&lane_q_overflow_offset_i32;
  void* _a16 = (void*)&main_q_state_and_cost_ncols;
  void* _a17 = (void*)&degrees_prefix_ncols;
  void* _a18 = (void*)&main_q_arc_offsets_ncols;
  void* _a19 = (void*)&main_q_acoustic_ncols;
  void* _a20 = (void*)&main_q_info_ncols;
  void* _a21 = (void*)&aux_q_state_and_cost_ncols;
  void* _a22 = (void*)&aux_q_info_ncols;
  void* _a23 = (void*)&arc_offsets_size;
  void* _a24 = (void*)&main_q_capacity;
  void* _a25 = (void*)&q_limit;
  void* _a26 = (void*)&nlanes;
  void* _args[] = {_a0,_a1,_a2,_a3,_a4,_a5,_a6,_a7,_a8,_a9,_a10,_a11,_a12,_a13,_a14,_a15,_a16,_a17,_a18,_a19,_a20,_a21,_a22,_a23,_a24,_a25,_a26};
  _TRI_CU_CHECK(cuLaunchKernel(
      g_triton_decoder_nonemitting_preprocess_and_contract_function,
      gx, gy, 1,
      TRITON_DECODER_NONEMITTING_PREPROCESS_AND_CONTRACT_NUM_THREADS, 1, 1,
      0, stream, _args, nullptr));
}

static CUmodule g_triton_decoder_expand_arcs_emit_module = nullptr;
static CUfunction g_triton_decoder_expand_arcs_emit_function = nullptr;
static std::once_flag g_triton_decoder_expand_arcs_emit_once;
static CUmodule g_triton_decoder_expand_arcs_nonemit_module = nullptr;
static CUfunction g_triton_decoder_expand_arcs_nonemit_function = nullptr;
static std::once_flag g_triton_decoder_expand_arcs_nonemit_once;

extern "C" void triton_decoder_expand_arcs_init(void) {
  std::call_once(g_triton_decoder_expand_arcs_emit_once, []() {
    _TRI_CU_CHECK(cuInit(0));
    _TRI_CU_CHECK(cuModuleLoadData(
        &g_triton_decoder_expand_arcs_emit_module,
        kDecoderExpandArcsEmitPTX));
    _TRI_CU_CHECK(cuModuleGetFunction(
        &g_triton_decoder_expand_arcs_emit_function,
        g_triton_decoder_expand_arcs_emit_module,
        TRITON_DECODER_EXPAND_ARCS_EMIT_KERNEL_NAME));
  });
  std::call_once(g_triton_decoder_expand_arcs_nonemit_once, []() {
    _TRI_CU_CHECK(cuInit(0));
    _TRI_CU_CHECK(cuModuleLoadData(
        &g_triton_decoder_expand_arcs_nonemit_module,
        kDecoderExpandArcsNonemitPTX));
    _TRI_CU_CHECK(cuModuleGetFunction(
        &g_triton_decoder_expand_arcs_nonemit_function,
        g_triton_decoder_expand_arcs_nonemit_module,
        TRITON_DECODER_EXPAND_ARCS_NONEMIT_KERNEL_NAME));
  });
}

extern "C" void triton_decoder_expand_arcs(
    int32_t* lane_counters_i32,
    int32_t* main_q_state_and_cost_i32,
    int32_t* main_q_degrees_prefix_sum,
    int32_t* main_q_arc_offsets,
    int32_t* aux_q_state_and_cost_i32,
    int32_t* aux_q_info_i32,
    int32_t* arc_nextstates,
    float* arc_weights_f32,
    int32_t* arc_pdf_ilabels,
    float* loglikes_f32,
    int lane_stride_i32,
    int lane_channel_to_compute_offset_i32,
    int lane_main_q_local_offset_i32,
    int lane_main_q_narcs_and_end_offset_i32,
    int lane_aux_q_requested_offset_i32,
    int lane_aux_q_end_offset_i32,
    int lane_q_overflow_offset_i32,
    int lane_min_int_cost_offset_i32,
    int lane_int_cutoff_offset_i32,
    int lane_main_q_global_offset_i32,
    int main_q_state_and_cost_ncols,
    int degrees_prefix_ncols,
    int main_q_arc_offsets_ncols,
    int aux_q_state_and_cost_ncols,
    int aux_q_info_ncols,
    int arc_nextstates_size,
    int arc_weights_size,
    int pdf_ids_size,
    int loglikes_ncols,
    int aux_q_capacity,
    int q_limit,
    int nlanes,
    bool is_emitting,
    CUstream stream) {
  triton_decoder_expand_arcs_init();
  if (nlanes <= 0 || q_limit <= 0) return;
  constexpr int kBlock = 256;
  unsigned gx = (unsigned)((q_limit + kBlock - 1) / kBlock);
  unsigned gy = (unsigned)nlanes;
  CUfunction fn = is_emitting ? g_triton_decoder_expand_arcs_emit_function
                              : g_triton_decoder_expand_arcs_nonemit_function;
  void* _a0 = (void*)&lane_counters_i32;
  void* _a1 = (void*)&main_q_state_and_cost_i32;
  void* _a2 = (void*)&main_q_degrees_prefix_sum;
  void* _a3 = (void*)&main_q_arc_offsets;
  void* _a4 = (void*)&aux_q_state_and_cost_i32;
  void* _a5 = (void*)&aux_q_info_i32;
  void* _a6 = (void*)&arc_nextstates;
  void* _a7 = (void*)&arc_weights_f32;
  void* _a8 = (void*)&arc_pdf_ilabels;
  void* _a9 = (void*)&loglikes_f32;
  void* _a10 = (void*)&lane_stride_i32;
  void* _a11 = (void*)&lane_channel_to_compute_offset_i32;
  void* _a12 = (void*)&lane_main_q_local_offset_i32;
  void* _a13 = (void*)&lane_main_q_narcs_and_end_offset_i32;
  void* _a14 = (void*)&lane_aux_q_requested_offset_i32;
  void* _a15 = (void*)&lane_aux_q_end_offset_i32;
  void* _a16 = (void*)&lane_q_overflow_offset_i32;
  void* _a17 = (void*)&lane_min_int_cost_offset_i32;
  void* _a18 = (void*)&lane_int_cutoff_offset_i32;
  void* _a19 = (void*)&lane_main_q_global_offset_i32;
  void* _a20 = (void*)&main_q_state_and_cost_ncols;
  void* _a21 = (void*)&degrees_prefix_ncols;
  void* _a22 = (void*)&main_q_arc_offsets_ncols;
  void* _a23 = (void*)&aux_q_state_and_cost_ncols;
  void* _a24 = (void*)&aux_q_info_ncols;
  void* _a25 = (void*)&arc_nextstates_size;
  void* _a26 = (void*)&arc_weights_size;
  void* _a27 = (void*)&pdf_ids_size;
  void* _a28 = (void*)&loglikes_ncols;
  void* _a29 = (void*)&aux_q_capacity;
  void* _a30 = (void*)&q_limit;
  void* _a31 = (void*)&nlanes;
  void* _args[] = {_a0,_a1,_a2,_a3,_a4,_a5,_a6,_a7,_a8,_a9,_a10,_a11,_a12,_a13,_a14,_a15,_a16,_a17,_a18,_a19,_a20,_a21,_a22,_a23,_a24,_a25,_a26,_a27,_a28,_a29,_a30,_a31};
  _TRI_CU_CHECK(cuLaunchKernel(
      fn,
      gx, gy, 1,
      is_emitting ? TRITON_DECODER_EXPAND_ARCS_EMIT_NUM_THREADS
                  : TRITON_DECODER_EXPAND_ARCS_NONEMIT_NUM_THREADS,
      1, 1,
      0, stream, _args, nullptr));
}

static CUmodule g_triton_decoder_fill_hashmap_with_main_q_module = nullptr;
static CUfunction g_triton_decoder_fill_hashmap_with_main_q_function = nullptr;
static std::once_flag g_triton_decoder_fill_hashmap_with_main_q_once;

extern "C" void triton_decoder_fill_hashmap_with_main_q_init(void) {
  std::call_once(g_triton_decoder_fill_hashmap_with_main_q_once, []() {
    _TRI_CU_CHECK(cuInit(0));
    _TRI_CU_CHECK(cuModuleLoadData(
        &g_triton_decoder_fill_hashmap_with_main_q_module,
        kDecoderFillHashmapWithMainQPTX));
    _TRI_CU_CHECK(cuModuleGetFunction(
        &g_triton_decoder_fill_hashmap_with_main_q_function,
        g_triton_decoder_fill_hashmap_with_main_q_module,
        TRITON_DECODER_FILL_HASHMAP_WITH_MAIN_Q_KERNEL_NAME));
  });
}

extern "C" void triton_decoder_fill_hashmap_with_main_q(
    int32_t* lane_counters_i32,
    int32_t* channel_counters_i32,
    int32_t* main_q_state_and_cost_i32,
    int32_t* main_q_state_hash_idx,
    int32_t* main_q_local_idx,
    void* hashmap_values,
    int lane_stride_i32,
    int lane_channel_to_compute_offset_i32,
    int lane_main_q_narcs_and_end_offset_i32,
    int lane_min_int_cost_offset_i32,
    int lane_int_cutoff_offset_i32,
    int lane_prev_arg_min_int_cost_offset_i32,
    int lane_main_q_global_offset_i32,
    int channel_stride_i32,
    int ch_min_without_final_offset_i32,
    int main_q_state_and_cost_ncols,
    int main_q_state_hash_idx_ncols,
    int local_idx_ncols,
    int hashmap_ncols,
    int hashmap_capacity,
    int q_limit,
    int nlanes,
    CUstream stream) {
  triton_decoder_fill_hashmap_with_main_q_init();
  if (nlanes <= 0 || q_limit <= 0) return;
  constexpr int kBlock = 256;
  unsigned gx = (unsigned)((q_limit + kBlock - 1) / kBlock);
  unsigned gy = (unsigned)nlanes;
  int32_t* hashmap_values_i32 = static_cast<int32_t*>(hashmap_values);
  unsigned long long* hashmap_values_u64 = static_cast<unsigned long long*>(hashmap_values);
  void* _a0 = (void*)&lane_counters_i32;
  void* _a1 = (void*)&channel_counters_i32;
  void* _a2 = (void*)&main_q_state_and_cost_i32;
  void* _a3 = (void*)&main_q_state_hash_idx;
  void* _a4 = (void*)&main_q_local_idx;
  void* _a5 = (void*)&hashmap_values_i32;
  void* _a6 = (void*)&hashmap_values_u64;
  void* _a7 = (void*)&lane_stride_i32;
  void* _a8 = (void*)&lane_channel_to_compute_offset_i32;
  void* _a9 = (void*)&lane_main_q_narcs_and_end_offset_i32;
  void* _a10 = (void*)&lane_min_int_cost_offset_i32;
  void* _a11 = (void*)&lane_int_cutoff_offset_i32;
  void* _a12 = (void*)&lane_prev_arg_min_int_cost_offset_i32;
  void* _a13 = (void*)&lane_main_q_global_offset_i32;
  void* _a14 = (void*)&channel_stride_i32;
  void* _a15 = (void*)&ch_min_without_final_offset_i32;
  void* _a16 = (void*)&main_q_state_and_cost_ncols;
  void* _a17 = (void*)&main_q_state_hash_idx_ncols;
  void* _a18 = (void*)&local_idx_ncols;
  void* _a19 = (void*)&hashmap_ncols;
  void* _a20 = (void*)&hashmap_capacity;
  void* _a21 = (void*)&q_limit;
  void* _a22 = (void*)&nlanes;
  void* _args[] = {_a0,_a1,_a2,_a3,_a4,_a5,_a6,_a7,_a8,_a9,_a10,_a11,_a12,_a13,_a14,_a15,_a16,_a17,_a18,_a19,_a20,_a21,_a22};
  _TRI_CU_CHECK(cuLaunchKernel(
      g_triton_decoder_fill_hashmap_with_main_q_function,
      gx, gy, 1,
      TRITON_DECODER_FILL_HASHMAP_WITH_MAIN_Q_NUM_THREADS, 1, 1,
      0, stream, _args, nullptr));
}

static CUmodule g_triton_decoder_emitting_preprocess_step1_module = nullptr;
static CUfunction g_triton_decoder_emitting_preprocess_step1_function = nullptr;
static std::once_flag g_triton_decoder_emitting_preprocess_step1_once;

extern "C" void triton_decoder_emitting_preprocess_step1_init(void) {
  std::call_once(g_triton_decoder_emitting_preprocess_step1_once, []() {
    _TRI_CU_CHECK(cuInit(0));
    _TRI_CU_CHECK(cuModuleLoadData(
        &g_triton_decoder_emitting_preprocess_step1_module,
        kDecoderEmittingPreprocessStep1PTX));
    _TRI_CU_CHECK(cuModuleGetFunction(
        &g_triton_decoder_emitting_preprocess_step1_function,
        g_triton_decoder_emitting_preprocess_step1_module,
        TRITON_DECODER_EMITTING_PREPROCESS_STEP1_KERNEL_NAME));
  });
}

extern "C" void triton_decoder_emitting_preprocess_step1(
    int32_t* lane_counters_i32,
    int32_t* main_q_state_and_cost_i32,
    int32_t* main_q_arc_offsets,
    int32_t* main_q_degrees_prefix_sum,
    int32_t* main_q_extra_prev_tokens_prefix_sum,
    int32_t* main_q_block_sums_prefix_sum_i32,
    int32_t* main_q_state_hash_idx,
    void* hashmap_values,
    int32_t* arc_e_offsets,
    float* final_costs_f32,
    int lane_stride_i32,
    int lane_channel_to_compute_offset_i32,
    int lane_main_q_narcs_and_end_offset_i32,
    int lane_int_cutoff_offset_i32,
    int lane_int_relative_cost_offset_i32,
    int main_q_state_and_cost_ncols,
    int main_q_arc_offsets_ncols,
    int degrees_prefix_ncols,
    int extra_prefix_ncols,
    int block_sums_ncols,
    int state_hash_ncols,
    int hashmap_ncols,
    int arc_offsets_size,
    int final_costs_size,
    float fst_zero,
    int q_limit,
    int nlanes,
    CUstream stream) {
  triton_decoder_emitting_preprocess_step1_init();
  if (nlanes <= 0 || q_limit <= 0) return;
  constexpr int kBlock = 256;
  unsigned gx = (unsigned)((q_limit + kBlock - 1) / kBlock);
  unsigned gy = (unsigned)nlanes;
  int32_t* hashmap_values_i32 = static_cast<int32_t*>(hashmap_values);
  unsigned long long* hashmap_values_u64 = static_cast<unsigned long long*>(hashmap_values);
  void* _a0 = (void*)&lane_counters_i32;
  void* _a1 = (void*)&main_q_state_and_cost_i32;
  void* _a2 = (void*)&main_q_arc_offsets;
  void* _a3 = (void*)&main_q_degrees_prefix_sum;
  void* _a4 = (void*)&main_q_extra_prev_tokens_prefix_sum;
  void* _a5 = (void*)&main_q_block_sums_prefix_sum_i32;
  void* _a6 = (void*)&main_q_state_hash_idx;
  void* _a7 = (void*)&hashmap_values_i32;
  void* _a8 = (void*)&hashmap_values_u64;
  void* _a9 = (void*)&arc_e_offsets;
  void* _a10 = (void*)&final_costs_f32;
  void* _a11 = (void*)&lane_stride_i32;
  void* _a12 = (void*)&lane_channel_to_compute_offset_i32;
  void* _a13 = (void*)&lane_main_q_narcs_and_end_offset_i32;
  void* _a14 = (void*)&lane_int_cutoff_offset_i32;
  void* _a15 = (void*)&lane_int_relative_cost_offset_i32;
  void* _a16 = (void*)&main_q_state_and_cost_ncols;
  void* _a17 = (void*)&main_q_arc_offsets_ncols;
  void* _a18 = (void*)&degrees_prefix_ncols;
  void* _a19 = (void*)&extra_prefix_ncols;
  void* _a20 = (void*)&block_sums_ncols;
  void* _a21 = (void*)&state_hash_ncols;
  void* _a22 = (void*)&hashmap_ncols;
  void* _a23 = (void*)&arc_offsets_size;
  void* _a24 = (void*)&final_costs_size;
  void* _a25 = (void*)&fst_zero;
  void* _a26 = (void*)&q_limit;
  void* _a27 = (void*)&nlanes;
  void* _args[] = {_a0,_a1,_a2,_a3,_a4,_a5,_a6,_a7,_a8,_a9,_a10,_a11,_a12,_a13,_a14,_a15,_a16,_a17,_a18,_a19,_a20,_a21,_a22,_a23,_a24,_a25,_a26,_a27};
  _TRI_CU_CHECK(cuLaunchKernel(
      g_triton_decoder_emitting_preprocess_step1_function,
      gx, gy, 1,
      TRITON_DECODER_EMITTING_PREPROCESS_STEP1_NUM_THREADS, 1, 1,
      0, stream, _args, nullptr));
}

static CUmodule g_triton_decoder_emitting_preprocess_step2_module = nullptr;
static CUfunction g_triton_decoder_emitting_preprocess_step2_function = nullptr;
static std::once_flag g_triton_decoder_emitting_preprocess_step2_once;

extern "C" void triton_decoder_emitting_preprocess_step2_init(void) {
  std::call_once(g_triton_decoder_emitting_preprocess_step2_once, []() {
    _TRI_CU_CHECK(cuInit(0));
    _TRI_CU_CHECK(cuModuleLoadData(
        &g_triton_decoder_emitting_preprocess_step2_module,
        kDecoderEmittingPreprocessStep2PTX));
    _TRI_CU_CHECK(cuModuleGetFunction(
        &g_triton_decoder_emitting_preprocess_step2_function,
        g_triton_decoder_emitting_preprocess_step2_module,
        TRITON_DECODER_EMITTING_PREPROCESS_STEP2_KERNEL_NAME));
  });
}

extern "C" void triton_decoder_emitting_preprocess_step2(
    int32_t* lane_counters_i32,
    int32_t* main_q_block_sums_prefix_sum_i32,
    int lane_stride_i32,
    int lane_main_q_narcs_and_end_offset_i32,
    int lane_main_q_n_extra_prev_tokens_offset_i32,
    int block_sums_ncols,
    int nlanes,
    CUstream stream) {
  triton_decoder_emitting_preprocess_step2_init();
  if (nlanes <= 0) return;
  void* _a0 = (void*)&lane_counters_i32;
  void* _a1 = (void*)&main_q_block_sums_prefix_sum_i32;
  void* _a2 = (void*)&lane_stride_i32;
  void* _a3 = (void*)&lane_main_q_narcs_and_end_offset_i32;
  void* _a4 = (void*)&lane_main_q_n_extra_prev_tokens_offset_i32;
  void* _a5 = (void*)&block_sums_ncols;
  void* _a6 = (void*)&nlanes;
  void* _args[] = {_a0,_a1,_a2,_a3,_a4,_a5,_a6};
  _TRI_CU_CHECK(cuLaunchKernel(
      g_triton_decoder_emitting_preprocess_step2_function,
      (unsigned)nlanes, 1, 1,
      TRITON_DECODER_EMITTING_PREPROCESS_STEP2_NUM_THREADS, 1, 1,
      0, stream, _args, nullptr));
}

static CUmodule g_triton_decoder_emitting_preprocess_step3_module = nullptr;
static CUfunction g_triton_decoder_emitting_preprocess_step3_function = nullptr;
static std::once_flag g_triton_decoder_emitting_preprocess_step3_once;

extern "C" void triton_decoder_emitting_preprocess_step3_init(void) {
  std::call_once(g_triton_decoder_emitting_preprocess_step3_once, []() {
    _TRI_CU_CHECK(cuInit(0));
    _TRI_CU_CHECK(cuModuleLoadData(
        &g_triton_decoder_emitting_preprocess_step3_module,
        kDecoderEmittingPreprocessStep3PTX));
    _TRI_CU_CHECK(cuModuleGetFunction(
        &g_triton_decoder_emitting_preprocess_step3_function,
        g_triton_decoder_emitting_preprocess_step3_module,
        TRITON_DECODER_EMITTING_PREPROCESS_STEP3_KERNEL_NAME));
  });
}

extern "C" void triton_decoder_emitting_preprocess_step3(
    int32_t* lane_counters_i32,
    int32_t* main_q_degrees_prefix_sum,
    int32_t* main_q_extra_prev_tokens_prefix_sum,
    int32_t* main_q_block_sums_prefix_sum_i32,
    int32_t* main_q_state_hash_idx,
    void* hashmap_values,
    int lane_stride_i32,
    int lane_channel_to_compute_offset_i32,
    int lane_main_q_narcs_and_end_offset_i32,
    int degrees_prefix_ncols,
    int extra_prefix_ncols,
    int block_sums_ncols,
    int state_hash_ncols,
    int hashmap_ncols,
    int q_limit,
    int nlanes,
    CUstream stream) {
  triton_decoder_emitting_preprocess_step3_init();
  if (nlanes <= 0 || q_limit <= 0) return;
  constexpr int kBlock = 256;
  unsigned gx = (unsigned)((q_limit + kBlock - 1) / kBlock);
  unsigned gy = (unsigned)nlanes;
  unsigned long long* hashmap_values_u64 = static_cast<unsigned long long*>(hashmap_values);
  void* _a0 = (void*)&lane_counters_i32;
  void* _a1 = (void*)&main_q_degrees_prefix_sum;
  void* _a2 = (void*)&main_q_extra_prev_tokens_prefix_sum;
  void* _a3 = (void*)&main_q_block_sums_prefix_sum_i32;
  void* _a4 = (void*)&main_q_state_hash_idx;
  void* _a5 = (void*)&hashmap_values_u64;
  void* _a6 = (void*)&lane_stride_i32;
  void* _a7 = (void*)&lane_channel_to_compute_offset_i32;
  void* _a8 = (void*)&lane_main_q_narcs_and_end_offset_i32;
  void* _a9 = (void*)&degrees_prefix_ncols;
  void* _a10 = (void*)&extra_prefix_ncols;
  void* _a11 = (void*)&block_sums_ncols;
  void* _a12 = (void*)&state_hash_ncols;
  void* _a13 = (void*)&hashmap_ncols;
  void* _a14 = (void*)&q_limit;
  void* _a15 = (void*)&nlanes;
  void* _args[] = {_a0,_a1,_a2,_a3,_a4,_a5,_a6,_a7,_a8,_a9,_a10,_a11,_a12,_a13,_a14,_a15};
  _TRI_CU_CHECK(cuLaunchKernel(
      g_triton_decoder_emitting_preprocess_step3_function,
      gx, gy, 1,
      TRITON_DECODER_EMITTING_PREPROCESS_STEP3_NUM_THREADS, 1, 1,
      0, stream, _args, nullptr));
}

static CUmodule g_triton_decoder_emitting_preprocess_step4_module = nullptr;
static CUfunction g_triton_decoder_emitting_preprocess_step4_function = nullptr;
static std::once_flag g_triton_decoder_emitting_preprocess_step4_once;

extern "C" void triton_decoder_emitting_preprocess_step4_init(void) {
  std::call_once(g_triton_decoder_emitting_preprocess_step4_once, []() {
    _TRI_CU_CHECK(cuInit(0));
    _TRI_CU_CHECK(cuModuleLoadData(
        &g_triton_decoder_emitting_preprocess_step4_module,
        kDecoderEmittingPreprocessStep4PTX));
    _TRI_CU_CHECK(cuModuleGetFunction(
        &g_triton_decoder_emitting_preprocess_step4_function,
        g_triton_decoder_emitting_preprocess_step4_module,
        TRITON_DECODER_EMITTING_PREPROCESS_STEP4_KERNEL_NAME));
  });
}

extern "C" void triton_decoder_emitting_preprocess_step4(
    int32_t* lane_counters_i32,
    int32_t* main_q_state_and_cost_i32,
    int32_t* main_q_info_i32,
    float* main_q_acoustic_f32,
    int32_t* main_q_extra_prev_tokens_i32,
    float* main_q_extra_and_acoustic_f32,
    int32_t* main_q_local_idx,
    int32_t* main_q_state_hash_idx,
    void* hashmap_values,
    int lane_stride_i32,
    int lane_channel_to_compute_offset_i32,
    int lane_main_q_narcs_and_end_offset_i32,
    int lane_extra_global_offset_i32,
    int main_q_state_and_cost_ncols,
    int main_q_info_ncols,
    int main_q_acoustic_ncols,
    int extra_prev_tokens_ncols,
    int extra_acoustic_ncols,
    int local_idx_ncols,
    int state_hash_ncols,
    int hashmap_ncols,
    int q_limit,
    int nlanes,
    CUstream stream) {
  triton_decoder_emitting_preprocess_step4_init();
  if (nlanes <= 0 || q_limit <= 0) return;
  constexpr int kBlock = 256;
  unsigned gx = (unsigned)((q_limit + kBlock - 1) / kBlock);
  unsigned gy = (unsigned)nlanes;
  int32_t* hashmap_values_i32 = static_cast<int32_t*>(hashmap_values);
  unsigned long long* hashmap_values_u64 = static_cast<unsigned long long*>(hashmap_values);
  void* _a0 = (void*)&lane_counters_i32;
  void* _a1 = (void*)&main_q_state_and_cost_i32;
  void* _a2 = (void*)&main_q_info_i32;
  void* _a3 = (void*)&main_q_acoustic_f32;
  void* _a4 = (void*)&main_q_extra_prev_tokens_i32;
  void* _a5 = (void*)&main_q_extra_and_acoustic_f32;
  void* _a6 = (void*)&main_q_local_idx;
  void* _a7 = (void*)&main_q_state_hash_idx;
  void* _a8 = (void*)&hashmap_values_i32;
  void* _a9 = (void*)&hashmap_values_u64;
  void* _a10 = (void*)&lane_stride_i32;
  void* _a11 = (void*)&lane_channel_to_compute_offset_i32;
  void* _a12 = (void*)&lane_main_q_narcs_and_end_offset_i32;
  void* _a13 = (void*)&lane_extra_global_offset_i32;
  void* _a14 = (void*)&main_q_state_and_cost_ncols;
  void* _a15 = (void*)&main_q_info_ncols;
  void* _a16 = (void*)&main_q_acoustic_ncols;
  void* _a17 = (void*)&extra_prev_tokens_ncols;
  void* _a18 = (void*)&extra_acoustic_ncols;
  void* _a19 = (void*)&local_idx_ncols;
  void* _a20 = (void*)&state_hash_ncols;
  void* _a21 = (void*)&hashmap_ncols;
  void* _a22 = (void*)&q_limit;
  void* _a23 = (void*)&nlanes;
  void* _args[] = {_a0,_a1,_a2,_a3,_a4,_a5,_a6,_a7,_a8,_a9,_a10,_a11,_a12,_a13,_a14,_a15,_a16,_a17,_a18,_a19,_a20,_a21,_a22,_a23};
  _TRI_CU_CHECK(cuLaunchKernel(
      g_triton_decoder_emitting_preprocess_step4_function,
      gx, gy, 1,
      TRITON_DECODER_EMITTING_PREPROCESS_STEP4_NUM_THREADS, 1, 1,
      0, stream, _args, nullptr));
}

"""
    text = out_path.read_text()
    marker = "static CUmodule g_triton_decoder_clear_hashmap_module = nullptr;"
    if marker not in text:
        raise RuntimeError("Failed to locate clear_hashmap launcher marker")
    out_path.write_text(text.replace(marker, extra + marker, 1))


def warmup_and_emit(sm: int):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda"

    max_nlanes = 4
    hashmap_capacity = 17
    hashmap_ncols = 23
    values_u64 = torch.empty((max_nlanes, hashmap_ncols, 2), device=device, dtype=torch.int64)
    values_i32 = values_u64.view(torch.int32)
    grid = ((max_nlanes * hashmap_capacity + 255) // 256,)
    init_hashmap_kernel[grid](
        values_i32, values_u64, hashmap_ncols, max_nlanes, hashmap_capacity, BLOCK=256
    )
    torch.cuda.synchronize()
    ptx, kname, nth = extract_ptx(init_hashmap_kernel)
    write_ptx_h(
        OUTPUT_DIR / "triton_decoder_init_hashmap_ptx.h",
        "TRITON_DECODER_INIT_HASHMAP",
        "kDecoderInitHashmapPTX",
        kname,
        ptx,
        sm,
        nth,
    )

    scalars = [torch.empty(1, device=device, dtype=torch.int32) for _ in range(12)]
    main_q_narcs_and_end = torch.empty(2, device=device, dtype=torch.int32)
    aux_q_state_and_cost = torch.empty(2, device=device, dtype=torch.int32)
    aux_q_info = torch.empty(2, device=device, dtype=torch.int32)
    initialize_initial_lane_kernel[(1,)](
        main_q_narcs_and_end,
        scalars[0],  # main_q_requested
        scalars[1],  # aux_q_requested
        scalars[2],  # aux_q_end
        scalars[3],  # post_expand_aux_q_end
        scalars[4],  # main_q_n_extra_prev_tokens
        scalars[5],  # main_q_n_emitting_tokens
        scalars[6],  # main_q_local_offset
        scalars[7],  # main_q_global_offset
        scalars[8],  # min_int_cost
        scalars[9],  # int_beam
        scalars[10], # int_cutoff
        scalars[11], # prev_arg_min_int_cost
        aux_q_state_and_cost,
        aux_q_info,
        12.5,
        3,
        1.25,
    )
    torch.cuda.synchronize()
    ptx, kname, nth = extract_ptx(initialize_initial_lane_kernel)
    write_ptx_h(
        OUTPUT_DIR / "triton_decoder_initialize_initial_lane_ptx.h",
        "TRITON_DECODER_INITIALIZE_INITIAL_LANE",
        "kDecoderInitializeInitialLanePTX",
        kname,
        ptx,
        sm,
        nth,
    )

    nlanes = 2
    num_channels = 4
    init_ichannel = 0
    init_main_q_end = 5
    lane_stride_i32 = 16
    channel_stride_i32 = 16
    lane_counters = torch.zeros(nlanes, lane_stride_i32, device=device, dtype=torch.int32)
    channel_counters = torch.zeros(num_channels, channel_stride_i32, device=device, dtype=torch.int32)
    channel_counters_i64 = channel_counters.view(torch.int64)
    channel_counters_f32 = channel_counters.view(torch.float32)
    main_q_state_and_cost = torch.zeros(num_channels, 8, 2, device=device, dtype=torch.int32)
    main_q_degrees_prefix_sum = torch.zeros(num_channels, 8, device=device, dtype=torch.int32)
    main_q_arc_offsets = torch.zeros(num_channels, 8, device=device, dtype=torch.int32)
    channel_counters[init_ichannel, 0] = 7
    channel_counters[init_ichannel, 1] = init_main_q_end
    channel_counters[init_ichannel, 2] = 3
    grid = ((init_main_q_end + 255) // 256, nlanes)
    init_decoding_on_device_kernel[grid](
        lane_counters,
        lane_stride_i32,
        0,
        channel_counters,
        channel_counters_f32,
        channel_stride_i32,
        0,
        2,
        3,
        4,
        5,
        main_q_state_and_cost,
        main_q_degrees_prefix_sum,
        main_q_arc_offsets,
        8,
        8,
        8,
        init_ichannel,
        nlanes,
        12.5,
        BLOCK=256,
    )
    torch.cuda.synchronize()
    ptx, kname, nth = extract_ptx(init_decoding_on_device_kernel)
    write_ptx_h(
        OUTPUT_DIR / "triton_decoder_init_decoding_on_device_ptx.h",
        "TRITON_DECODER_INIT_DECODING_ON_DEVICE",
        "kDecoderInitDecodingOnDevicePTX",
        kname,
        ptx,
        sm,
        nth,
    )


    load_channels_state_in_lanes_kernel[(nlanes,)](
        lane_counters,
        lane_stride_i32,
        0,
        2,
        6,
        9,
        10,
        12,
        13,
        channel_counters,
        channel_counters_f32,
        channel_stride_i32,
        0,
        2,
        3,
        4,
        5,
        4,
        nlanes,
    )
    torch.cuda.synchronize()
    ptx, kname, nth = extract_ptx(load_channels_state_in_lanes_kernel)
    write_ptx_h(
        OUTPUT_DIR / "triton_decoder_load_channels_state_in_lanes_ptx.h",
        "TRITON_DECODER_LOAD_CHANNELS_STATE_IN_LANES",
        "kDecoderLoadChannelsStateInLanesPTX",
        kname,
        ptx,
        sm,
        nth,
    )


    save_channels_state_from_lanes_kernel[(nlanes,)](
        lane_counters,
        lane_stride_i32,
        0,
        2,
        6,
        9,
        10,
        12,
        channel_counters,
        channel_counters_f32,
        channel_stride_i32,
        0,
        2,
        3,
        4,
        5,
        nlanes,
    )
    torch.cuda.synchronize()
    ptx, kname, nth = extract_ptx(save_channels_state_from_lanes_kernel)
    write_ptx_h(
        OUTPUT_DIR / "triton_decoder_save_channels_state_from_lanes_ptx.h",
        "TRITON_DECODER_SAVE_CHANNELS_STATE_FROM_LANES",
        "kDecoderSaveChannelsStateFromLanesPTX",
        kname,
        ptx,
        sm,
        nth,
    )


    h_lane_counters = torch.zeros_like(lane_counters)
    compute_lane_offsets_kernel[(1,)](
        lane_counters,
        h_lane_counters,
        lane_stride_i32,
        2,
        7,
        6,
        14,
        15,
        16,
        nlanes,
        BLOCK=1024,
    )
    torch.cuda.synchronize()
    ptx, kname, nth = extract_ptx(compute_lane_offsets_kernel)
    write_ptx_h(
        OUTPUT_DIR / "triton_decoder_compute_lane_offsets_ptx.h",
        "TRITON_DECODER_COMPUTE_LANE_OFFSETS",
        "kDecoderComputeLaneOffsetsPTX",
        kname,
        ptx,
        sm,
        nth,
    )

    src_w1 = torch.arange(nlanes * 8, device=device, dtype=torch.int32).reshape(nlanes, 8)
    dst_w1 = torch.empty(16, device=device, dtype=torch.int32)
    lane_offsets = torch.tensor([0, 3, 7], device=device, dtype=torch.int32)
    concatenate_lanes_data_kernel[((4 + 255) // 256, nlanes)](
        src_w1,
        dst_w1,
        lane_offsets,
        8,
        1,
        nlanes,
        4,
        ELEM_WORDS=1,
        BLOCK=256,
    )
    torch.cuda.synchronize()
    ptx, kname, nth = extract_ptx(concatenate_lanes_data_kernel)
    write_ptx_h(
        OUTPUT_DIR / "triton_decoder_concatenate_lanes_data_w1_ptx.h",
        "TRITON_DECODER_CONCATENATE_LANES_DATA_W1",
        "kDecoderConcatenateLanesDataW1PTX",
        kname,
        ptx,
        sm,
        nth,
    )

    src_w2 = torch.arange(nlanes * 8 * 2, device=device, dtype=torch.int32).reshape(nlanes, 8, 2)
    dst_w2 = torch.empty(16, 2, device=device, dtype=torch.int32)
    concatenate_lanes_data_kernel[((4 + 255) // 256, nlanes)](
        src_w2,
        dst_w2,
        lane_offsets,
        8,
        1,
        nlanes,
        4,
        ELEM_WORDS=2,
        BLOCK=256,
    )
    torch.cuda.synchronize()
    ptx, kname, nth = extract_ptx(concatenate_lanes_data_kernel)
    write_ptx_h(
        OUTPUT_DIR / "triton_decoder_concatenate_lanes_data_w2_ptx.h",
        "TRITON_DECODER_CONCATENATE_LANES_DATA_W2",
        "kDecoderConcatenateLanesDataW2PTX",
        kname,
        ptx,
        sm,
        nth,
    )

    final_costs = torch.zeros(16, device=device, dtype=torch.float32)
    final_tokens = torch.zeros(nlanes, 8, 2, device=device, dtype=torch.int32)
    for use_final, suffix, macro_suffix, var_suffix in (
        (False, "false", "FALSE", "False"),
        (True, "true", "TRUE", "True"),
    ):
        get_best_cost_step1_kernel[((8 + 255) // 256, nlanes)](
            lane_counters,
            channel_counters,
            channel_counters_i64,
            main_q_state_and_cost,
            final_costs,
            lane_stride_i32,
            0,
            18,
            channel_stride_i32,
            0,
            6,
            8,
            8,
            16,
            0.0,
            8,
            nlanes,
            USE_FINAL_PROBS=use_final,
            BLOCK=256,
        )
        torch.cuda.synchronize()
        ptx, kname, nth = extract_ptx(get_best_cost_step1_kernel)
        write_ptx_h(
            OUTPUT_DIR / f"triton_decoder_get_best_cost_step1_{suffix}_ptx.h",
            f"TRITON_DECODER_GET_BEST_COST_STEP1_{macro_suffix}",
            f"kDecoderGetBestCostStep1{var_suffix}PTX",
            kname,
            ptx,
            sm,
            nth,
        )

        get_best_cost_step2_kernel[((8 + 255) // 256, nlanes)](
            lane_counters,
            channel_counters,
            channel_counters_i64,
            main_q_state_and_cost,
            final_costs,
            final_tokens,
            lane_stride_i32,
            0,
            16,
            18,
            19,
            channel_stride_i32,
            0,
            3,
            6,
            8,
            8,
            8,
            16,
            10.0,
            0.0,
            8,
            nlanes,
            USE_FINAL_PROBS=use_final,
            BLOCK=256,
        )
        torch.cuda.synchronize()
        ptx, kname, nth = extract_ptx(get_best_cost_step2_kernel)
        write_ptx_h(
            OUTPUT_DIR / f"triton_decoder_get_best_cost_step2_{suffix}_ptx.h",
            f"TRITON_DECODER_GET_BEST_COST_STEP2_{macro_suffix}",
            f"kDecoderGetBestCostStep2{var_suffix}PTX",
            kname,
            ptx,
            sm,
            nth,
        )

    get_best_cost_step3_kernel[(nlanes,)](
        lane_counters,
        h_lane_counters,
        lane_stride_i32,
        12,
        14,
        15,
        nlanes,
    )
    torch.cuda.synchronize()
    ptx, kname, nth = extract_ptx(get_best_cost_step3_kernel)
    write_ptx_h(
        OUTPUT_DIR / "triton_decoder_get_best_cost_step3_ptx.h",
        "TRITON_DECODER_GET_BEST_COST_STEP3",
        "kDecoderGetBestCostStep3PTX",
        kname,
        ptx,
        sm,
        nth,
    )

    histograms = torch.zeros(nlanes, 256, device=device, dtype=torch.int32)
    lane_counters_u8 = lane_counters.view(torch.uint8)
    main_q_hist = torch.zeros(num_channels, 8, 2, device=device, dtype=torch.int32)
    aux_q_hist = torch.zeros(nlanes, 8, 2, device=device, dtype=torch.int32)
    compute_costs_histogram_kernel[((8 + 255) // 256, nlanes)](
        lane_counters,
        lane_counters_u8,
        main_q_hist,
        aux_q_hist,
        histograms,
        lane_stride_i32,
        0,
        5,
        2,
        73,
        8,
        9,
        10,
        8,
        8,
        256,
        2,
        8,
        nlanes,
        USE_AUX_Q=False,
        BLOCK=256,
    )
    torch.cuda.synchronize()
    ptx, kname, nth = extract_ptx(compute_costs_histogram_kernel)
    write_ptx_h(
        OUTPUT_DIR / "triton_decoder_compute_costs_histogram_main_ptx.h",
        "TRITON_DECODER_COMPUTE_COSTS_HISTOGRAM_MAIN",
        "kDecoderComputeCostsHistogramMainPTX",
        kname,
        ptx,
        sm,
        nth,
    )

    compute_costs_histogram_kernel[((8 + 255) // 256, nlanes)](
        lane_counters,
        lane_counters_u8,
        main_q_hist,
        aux_q_hist,
        histograms,
        lane_stride_i32,
        0,
        5,
        2,
        73,
        8,
        9,
        10,
        8,
        8,
        256,
        2,
        8,
        nlanes,
        USE_AUX_Q=True,
        BLOCK=256,
    )
    torch.cuda.synchronize()
    ptx, kname, nth = extract_ptx(compute_costs_histogram_kernel)
    write_ptx_h(
        OUTPUT_DIR / "triton_decoder_compute_costs_histogram_aux_ptx.h",
        "TRITON_DECODER_COMPUTE_COSTS_HISTOGRAM_AUX",
        "kDecoderComputeCostsHistogramAuxPTX",
        kname,
        ptx,
        sm,
        nth,
    )

    update_beam_using_histogram_kernel[(nlanes,)](
        lane_counters,
        lane_counters_u8,
        histograms,
        lane_stride_i32,
        73,
        12,
        13,
        15,
        11,
        8,
        10,
        256,
        2,
        nlanes,
        BLOCK=256,
    )
    torch.cuda.synchronize()
    ptx, kname, nth = extract_ptx(update_beam_using_histogram_kernel)
    write_ptx_h(
        OUTPUT_DIR / "triton_decoder_update_beam_using_histogram_ptx.h",
        "TRITON_DECODER_UPDATE_BEAM_USING_HISTOGRAM",
        "kDecoderUpdateBeamUsingHistogramPTX",
        kname,
        ptx,
        sm,
        nth,
    )

    arc_weights = torch.zeros(16, device=device, dtype=torch.float32)
    arc_pdf = torch.zeros(16, device=device, dtype=torch.int32)
    arc_offsets = torch.zeros(17, device=device, dtype=torch.int32)
    loglikes = torch.zeros(nlanes, 8, device=device, dtype=torch.float32)
    reset_for_frame_and_estimate_cutoff_kernel[(nlanes,)](
        lane_counters,
        lane_counters_u8,
        channel_counters,
        main_q_state_and_cost,
        arc_weights,
        arc_pdf,
        arc_offsets,
        loglikes,
        histograms,
        lane_stride_i32,
        0,
        2,
        3,
        4,
        9,
        8,
        11,
        12,
        13,
        15,
        19,
        73,
        channel_stride_i32,
        5,
        8,
        256,
        17,
        16,
        16,
        8,
        12.5,
        1.1,
        nlanes,
        BLOCK=256,
    )
    torch.cuda.synchronize()
    ptx, kname, nth = extract_ptx(reset_for_frame_and_estimate_cutoff_kernel)
    write_ptx_h(
        OUTPUT_DIR / "triton_decoder_reset_for_frame_and_estimate_cutoff_ptx.h",
        "TRITON_DECODER_RESET_FOR_FRAME_AND_ESTIMATE_CUTOFF",
        "kDecoderResetForFrameAndEstimateCutoffPTX",
        kname,
        ptx,
        sm,
        nth,
    )

    for is_emit, suffix, macro_suffix, var_suffix in (
        (True, "emit", "EMIT", "Emit"),
        (False, "nonemit", "NONEMIT", "Nonemit"),
    ):
        post_expand_kernel[(nlanes,)](
            lane_counters,
            h_lane_counters,
            lane_stride_i32,
            5,
            8,
            4,
            3,
            2,
            3,
            9,
            10,
            6,
            9,
            11,
            12,
            13,
            15,
            8,
            9,
            10,
            4,
            nlanes,
            IS_EMITTING=is_emit,
        )
        torch.cuda.synchronize()
        ptx, kname, nth = extract_ptx(post_expand_kernel)
        write_ptx_h(
            OUTPUT_DIR / f"triton_decoder_post_expand_{suffix}_ptx.h",
            f"TRITON_DECODER_POST_EXPAND_{macro_suffix}",
            f"kDecoderPostExpand{var_suffix}PTX",
            kname,
            ptx,
            sm,
            nth,
        )

    post_contract_and_preprocess_kernel[(nlanes,)](
        lane_counters,
        h_lane_counters,
        lane_stride_i32,
        2,
        8,
        7,
        nlanes,
    )
    torch.cuda.synchronize()
    ptx, kname, nth = extract_ptx(post_contract_and_preprocess_kernel)
    write_ptx_h(
        OUTPUT_DIR / "triton_decoder_post_contract_and_preprocess_ptx.h",
        "TRITON_DECODER_POST_CONTRACT_AND_PREPROCESS",
        "kDecoderPostContractAndPreprocessPTX",
        kname,
        ptx,
        sm,
        nth,
    )

    main_q_state_and_cost_arcs = torch.zeros(num_channels, 8, 2, device=device, dtype=torch.int32)
    main_q_degrees_prefix_sum_arcs = torch.zeros(num_channels, 8, device=device, dtype=torch.int32)
    main_q_arc_offsets_arcs = torch.zeros(num_channels, 8, device=device, dtype=torch.int32)
    main_q_acoustic_arcs = torch.zeros(nlanes, 8, device=device, dtype=torch.float32)
    main_q_info_arcs = torch.zeros(nlanes, 8, 2, device=device, dtype=torch.int32)
    aux_q_state_and_cost_arcs = torch.zeros(nlanes, 8, 2, device=device, dtype=torch.int32)
    aux_q_info_arcs = torch.zeros(nlanes, 8, 2, device=device, dtype=torch.int32)
    arc_ne_offsets = torch.zeros(17, device=device, dtype=torch.int32)
    lane_counters_arcs = torch.zeros(nlanes, lane_stride_i32, device=device, dtype=torch.int32)
    lane_counters_arcs[:, 0] = 0  # lane_channel_to_compute

    nonemitting_preprocess_and_contract_kernel[((8 + 255) // 256, nlanes)](
        lane_counters_arcs,
        main_q_state_and_cost_arcs,
        main_q_degrees_prefix_sum_arcs,
        main_q_arc_offsets_arcs,
        main_q_acoustic_arcs,
        main_q_info_arcs,
        aux_q_state_and_cost_arcs,
        aux_q_info_arcs,
        arc_ne_offsets,
        lane_stride_i32,
        0,
        2,
        3,
        4,
        5,
        7,
        8,
        8,
        8,
        8,
        8,
        8,
        8,
        arc_ne_offsets.numel(),
        8,
        8,
        nlanes,
        BLOCK=256,
    )
    torch.cuda.synchronize()
    ptx, kname, nth = extract_ptx(nonemitting_preprocess_and_contract_kernel)
    write_ptx_h(
        OUTPUT_DIR / "triton_decoder_nonemitting_preprocess_and_contract_ptx.h",
        "TRITON_DECODER_NONEMITTING_PREPROCESS_AND_CONTRACT",
        "kDecoderNonemittingPreprocessAndContractPTX",
        kname,
        ptx,
        sm,
        nth,
    )

    arc_nextstates = torch.zeros(16, device=device, dtype=torch.int32)
    arc_weights = torch.zeros(16, device=device, dtype=torch.float32)
    arc_pdf_ids = torch.zeros(16, device=device, dtype=torch.int32)
    loglikes_arcs = torch.zeros(nlanes, 8, device=device, dtype=torch.float32)
    for is_emit, suffix, macro_suffix, var_suffix in (
        (True, "emit", "EMIT", "Emit"),
        (False, "nonemit", "NONEMIT", "Nonemit"),
    ):
        expand_arcs_kernel[((8 + 255) // 256, nlanes)](
            lane_counters_arcs,
            main_q_state_and_cost_arcs,
            main_q_degrees_prefix_sum_arcs,
            main_q_arc_offsets_arcs,
            aux_q_state_and_cost_arcs,
            aux_q_info_arcs,
            arc_nextstates,
            arc_weights,
            arc_pdf_ids,
            loglikes_arcs,
            lane_stride_i32,
            0,
            2,
            5,
            6,
            4,
            7,
            8,
            3,
            9,
            8,
            8,
            8,
            8,
            8,
            arc_nextstates.numel(),
            arc_weights.numel(),
            arc_pdf_ids.numel(),
            loglikes_arcs.shape[1],
            8,
            8,
            nlanes,
            IS_EMITTING=is_emit,
            BLOCK=256,
        )
        torch.cuda.synchronize()
        ptx, kname, nth = extract_ptx(expand_arcs_kernel)
        write_ptx_h(
            OUTPUT_DIR / f"triton_decoder_expand_arcs_{suffix}_ptx.h",
            f"TRITON_DECODER_EXPAND_ARCS_{macro_suffix}",
            f"kDecoderExpandArcs{var_suffix}PTX",
            kname,
            ptx,
            sm,
            nth,
        )

    state_hash_idx = torch.zeros(nlanes, 8, device=device, dtype=torch.int32)
    local_idx = torch.zeros(nlanes, 8, device=device, dtype=torch.int32)
    fill_hashmap_with_main_q_kernel[((8 + 255) // 256, nlanes)](
        lane_counters,
        channel_counters,
        main_q_state_and_cost,
        state_hash_idx,
        local_idx,
        values_i32,
        values_u64,
        lane_stride_i32,
        0,
        2,
        11,
        15,
        19,
        9,
        channel_stride_i32,
        7,
        8,
        8,
        8,
        hashmap_ncols,
        hashmap_capacity,
        8,
        nlanes,
        BLOCK=256,
    )
    torch.cuda.synchronize()
    ptx, kname, nth = extract_ptx(fill_hashmap_with_main_q_kernel)
    write_ptx_h(
        OUTPUT_DIR / "triton_decoder_fill_hashmap_with_main_q_ptx.h",
        "TRITON_DECODER_FILL_HASHMAP_WITH_MAIN_Q",
        "kDecoderFillHashmapWithMainQPTX",
        kname,
        ptx,
        sm,
        nth,
    )

    main_q_arc_offsets = torch.zeros(num_channels, 8, device=device, dtype=torch.int32)
    main_q_degrees_prefix_sum = torch.zeros(num_channels, 8, device=device, dtype=torch.int32)
    main_q_extra_prev_tokens_prefix_sum = torch.zeros(nlanes, 8, device=device, dtype=torch.int32)
    main_q_block_sums_prefix_sum = torch.zeros(nlanes, 8, 2, device=device, dtype=torch.int32)
    main_q_info = torch.zeros(nlanes, 8, 2, device=device, dtype=torch.int32)
    main_q_acoustic = torch.zeros(nlanes, 8, device=device, dtype=torch.float32)
    main_q_extra_prev_tokens = torch.zeros(nlanes, 8, 2, device=device, dtype=torch.int32)
    main_q_extra_and_acoustic = torch.zeros(nlanes, 8, 2, device=device, dtype=torch.float32)
    arc_e_offsets = torch.tensor([0, 1, 3, 4, 4, 4], device=device, dtype=torch.int32)

    emitting_preprocess_step1_kernel[((8 + 255) // 256, nlanes)](
        lane_counters,
        main_q_state_and_cost,
        main_q_arc_offsets,
        main_q_degrees_prefix_sum,
        main_q_extra_prev_tokens_prefix_sum,
        main_q_block_sums_prefix_sum,
        state_hash_idx,
        values_i32,
        values_u64,
        arc_e_offsets,
        final_costs,
        lane_stride_i32,
        0,
        2,
        15,
        12,
        8,
        8,
        8,
        8,
        8,
        8,
        hashmap_ncols,
        arc_e_offsets.numel(),
        final_costs.numel(),
        0.0,
        8,
        nlanes,
        BLOCK=256,
    )
    torch.cuda.synchronize()
    ptx, kname, nth = extract_ptx(emitting_preprocess_step1_kernel)
    write_ptx_h(
        OUTPUT_DIR / "triton_decoder_emitting_preprocess_step1_ptx.h",
        "TRITON_DECODER_EMITTING_PREPROCESS_STEP1",
        "kDecoderEmittingPreprocessStep1PTX",
        kname,
        ptx,
        sm,
        nth,
    )

    emitting_preprocess_step2_kernel[(nlanes,)](
        lane_counters,
        main_q_block_sums_prefix_sum,
        lane_stride_i32,
        2,
        6,
        8,
        nlanes,
        BLOCK=256,
    )
    torch.cuda.synchronize()
    ptx, kname, nth = extract_ptx(emitting_preprocess_step2_kernel)
    write_ptx_h(
        OUTPUT_DIR / "triton_decoder_emitting_preprocess_step2_ptx.h",
        "TRITON_DECODER_EMITTING_PREPROCESS_STEP2",
        "kDecoderEmittingPreprocessStep2PTX",
        kname,
        ptx,
        sm,
        nth,
    )

    emitting_preprocess_step3_kernel[((8 + 255) // 256, nlanes)](
        lane_counters,
        main_q_degrees_prefix_sum,
        main_q_extra_prev_tokens_prefix_sum,
        main_q_block_sums_prefix_sum,
        state_hash_idx,
        values_u64,
        lane_stride_i32,
        0,
        2,
        8,
        8,
        8,
        8,
        hashmap_ncols,
        8,
        nlanes,
        BLOCK=256,
    )
    torch.cuda.synchronize()
    ptx, kname, nth = extract_ptx(emitting_preprocess_step3_kernel)
    write_ptx_h(
        OUTPUT_DIR / "triton_decoder_emitting_preprocess_step3_ptx.h",
        "TRITON_DECODER_EMITTING_PREPROCESS_STEP3",
        "kDecoderEmittingPreprocessStep3PTX",
        kname,
        ptx,
        sm,
        nth,
    )

    emitting_preprocess_step4_kernel[((8 + 255) // 256, nlanes)](
        lane_counters,
        main_q_state_and_cost,
        main_q_info,
        main_q_acoustic,
        main_q_extra_prev_tokens,
        main_q_extra_and_acoustic,
        local_idx,
        state_hash_idx,
        values_i32,
        values_u64,
        lane_stride_i32,
        0,
        2,
        10,
        8,
        8,
        8,
        8,
        8,
        8,
        8,
        hashmap_ncols,
        8,
        nlanes,
        BLOCK=256,
    )
    torch.cuda.synchronize()
    ptx, kname, nth = extract_ptx(emitting_preprocess_step4_kernel)
    write_ptx_h(
        OUTPUT_DIR / "triton_decoder_emitting_preprocess_step4_ptx.h",
        "TRITON_DECODER_EMITTING_PREPROCESS_STEP4",
        "kDecoderEmittingPreprocessStep4PTX",
        kname,
        ptx,
        sm,
        nth,
    )

    clear_hashmap_kernel[((8 + 255) // 256, nlanes)](
        lane_counters,
        state_hash_idx,
        values_i32,
        values_u64,
        lane_stride_i32,
        2,
        8,
        hashmap_ncols,
        8,
        nlanes,
        BLOCK=256,
    )
    torch.cuda.synchronize()
    ptx, kname, nth = extract_ptx(clear_hashmap_kernel)
    write_ptx_h(
        OUTPUT_DIR / "triton_decoder_clear_hashmap_ptx.h",
        "TRITON_DECODER_CLEAR_HASHMAP",
        "kDecoderClearHashmapPTX",
        kname,
        ptx,
        sm,
        nth,
    )

    emit_header()
    emit_cc()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sm", type=int, default=None)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available")
    major, minor = torch.cuda.get_device_capability()
    sm = args.sm or (major * 10 + minor)
    warmup_and_emit(sm)
    print(f"[AOT] Generated cuda_decoder launchers in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
