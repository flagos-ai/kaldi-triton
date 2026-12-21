#!/usr/bin/env python3
"""Cambricon MLU offline C ABI AOT compiler for cudadecoder/cuda_decoder."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


TRITON_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from compile_elementwise import (  # noqa: E402
    KernelSpec,
    _build_env,
    _compile_kernel,
    _compile_launcher_object,
    _file_record,
    _link_shared_object,
)


OUTPUT_DIR = TRITON_ROOT / "generated" / "cudadecoder"
DEFAULT_STAGE_DIR = OUTPUT_DIR / "triton_cuda_decoder_obj"
DEFAULT_SO = OUTPUT_DIR / "triton_cuda_decoder.so"
DEFAULT_MANIFEST = OUTPUT_DIR / "triton_cuda_decoder_manifest.json"
SOURCE = TRITON_ROOT / "kernels" / "cudadecoder" / "cuda_decoder.py"
NVIDIA_REFERENCE = TRITON_ROOT / "aot" / "nvidia" / "compile_cuda_decoder.py"


@dataclass(frozen=True)
class VariantSpec:
    object_name: str
    kernel_name: str
    signature: str

    @property
    def device_name(self) -> str:
        return f"{self.object_name}_dev"


KERNEL_SPECS = (
    VariantSpec("init_hashmap_kernel", "init_hashmap_kernel", "*i32,*i64,i32,i32,i32,256"),
    VariantSpec(
        "initialize_initial_lane_kernel",
        "initialize_initial_lane_kernel",
        "*i32,*i32,*i32,*i32,*i32,*i32,*i32,*i32,*i32,*i32,*i32,*i32,*i32,*i32,*i32,fp32,i32,fp32",
    ),
    VariantSpec(
        "init_decoding_on_device_kernel",
        "init_decoding_on_device_kernel",
        "*i32,i32,i32,*i32,*fp32,i32,i32,i32,i32,i32,i32,*i32,*i32,*i32,i32,i32,i32,i32,i32,fp32,256",
    ),
    VariantSpec(
        "load_channels_state_in_lanes_kernel",
        "load_channels_state_in_lanes_kernel",
        "*i32,i32,i32,i32,i32,i32,i32,i32,i32,*i32,*fp32,i32,i32,i32,i32,i32,i32,i32,i32",
    ),
    VariantSpec(
        "save_channels_state_from_lanes_kernel",
        "save_channels_state_from_lanes_kernel",
        "*i32,i32,i32,i32,i32,i32,i32,i32,*i32,*fp32,i32,i32,i32,i32,i32,i32,i32",
    ),
    VariantSpec(
        "compute_lane_offsets_kernel",
        "compute_lane_offsets_kernel",
        "*i32,*i32,i32,i32,i32,i32,i32,i32,i32,i32,1024",
    ),
    VariantSpec(
        "concatenate_lanes_data_kernel_w1",
        "concatenate_lanes_data_kernel",
        "*i32,*i32,*i32,i32,i32,i32,i32,1,256",
    ),
    VariantSpec(
        "concatenate_lanes_data_kernel_w2",
        "concatenate_lanes_data_kernel",
        "*i32,*i32,*i32,i32,i32,i32,i32,2,256",
    ),
    VariantSpec(
        "get_best_cost_step1_kernel_false",
        "get_best_cost_step1_kernel",
        "*i32,*i32,*i64,*i32,*fp32,i32,i32,i32,i32,i32,i32,i32,i32,i32,fp32,i32,i32,0,256",
    ),
    VariantSpec(
        "get_best_cost_step1_kernel_true",
        "get_best_cost_step1_kernel",
        "*i32,*i32,*i64,*i32,*fp32,i32,i32,i32,i32,i32,i32,i32,i32,i32,fp32,i32,i32,1,256",
    ),
    VariantSpec(
        "get_best_cost_step2_kernel_false",
        "get_best_cost_step2_kernel",
        "*i32,*i32,*i64,*i32,*fp32,*i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,fp32,fp32,i32,i32,0,256",
    ),
    VariantSpec(
        "get_best_cost_step2_kernel_true",
        "get_best_cost_step2_kernel",
        "*i32,*i32,*i64,*i32,*fp32,*i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,fp32,fp32,i32,i32,1,256",
    ),
    VariantSpec(
        "get_best_cost_step3_kernel",
        "get_best_cost_step3_kernel",
        "*i32,*i32,i32,i32,i32,i32,i32",
    ),
    VariantSpec(
        "compute_costs_histogram_kernel_main",
        "compute_costs_histogram_kernel",
        "*i32,*i8,*i32,*i32,*i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,0,256",
    ),
    VariantSpec(
        "compute_costs_histogram_kernel_aux",
        "compute_costs_histogram_kernel",
        "*i32,*i8,*i32,*i32,*i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,1,256",
    ),
    VariantSpec(
        "update_beam_using_histogram_kernel",
        "update_beam_using_histogram_kernel",
        "*i32,*i8,*i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,256",
    ),
    VariantSpec(
        "fill_hashmap_with_main_q_kernel",
        "fill_hashmap_with_main_q_kernel",
        "*i32,*i32,*i32,*i32,*i32,*i32,*i64,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,256",
    ),
    VariantSpec(
        "emitting_preprocess_step1_kernel",
        "emitting_preprocess_step1_kernel",
        "*i32,*i32,*i32,*i32,*i32,*i32,*i32,*i32,*i64,*i32,*fp32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,fp32,i32,i32,256",
    ),
    VariantSpec(
        "emitting_preprocess_step2_kernel",
        "emitting_preprocess_step2_kernel",
        "*i32,*i32,i32,i32,i32,i32,i32,256",
    ),
    VariantSpec(
        "emitting_preprocess_step3_kernel",
        "emitting_preprocess_step3_kernel",
        "*i32,*i32,*i32,*i32,*i32,*i64,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,256",
    ),
    VariantSpec(
        "emitting_preprocess_step4_kernel",
        "emitting_preprocess_step4_kernel",
        "*i32,*i32,*i32,*fp32,*i32,*fp32,*i32,*i32,*i32,*i64,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,256",
    ),
    VariantSpec(
        "reset_for_frame_and_estimate_cutoff_kernel",
        "reset_for_frame_and_estimate_cutoff_kernel",
        "*i32,*i8,*i32,*i32,*fp32,*i32,*i32,*fp32,*i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,fp32,fp32,i32,256",
    ),
    VariantSpec(
        "post_expand_kernel_emit",
        "post_expand_kernel",
        "*i32,*i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,1",
    ),
    VariantSpec(
        "post_expand_kernel_nonemit",
        "post_expand_kernel",
        "*i32,*i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,0",
    ),
    VariantSpec(
        "post_contract_and_preprocess_kernel",
        "post_contract_and_preprocess_kernel",
        "*i32,*i32,i32,i32,i32,i32,i32",
    ),
    VariantSpec(
        "nonemitting_preprocess_and_contract_kernel",
        "nonemitting_preprocess_and_contract_kernel",
        "*i32,*i32,*i32,*i32,*fp32,*i32,*i32,*i32,*i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,256",
    ),
    VariantSpec(
        "expand_arcs_kernel_emit",
        "expand_arcs_kernel",
        "*i32,*i32,*i32,*i32,*i32,*i32,*i32,*fp32,*i32,*fp32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,1,256",
    ),
    VariantSpec(
        "expand_arcs_kernel_nonemit",
        "expand_arcs_kernel",
        "*i32,*i32,*i32,*i32,*i32,*i32,*i32,*fp32,*i32,*fp32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,0,256",
    ),
    VariantSpec(
        "clear_hashmap_kernel",
        "clear_hashmap_kernel",
        "*i32,*i32,*i32,*i64,i32,i32,i32,i32,i32,i32,256",
    ),
)


def _prepare_source(stage_dir: Path, spec: VariantSpec) -> Path:
    text = SOURCE.read_text(encoding="utf-8")
    text = text.replace(
        '_COMPAT_PATH = Path(__file__).resolve().parents[1] / "compat.py"',
        f'_COMPAT_PATH = Path("{TRITON_ROOT / "kernels" / "compat.py"}")',
    )
    text = text.replace(
        """    if pid_x == 0:
        tl.store(lane_counters_i32 + lane_base + lane_n_within_lattice_beam_offset_i32, 0, mask=active_lane)
""",
        """    tl.store(
        lane_counters_i32 + lane_base + lane_n_within_lattice_beam_offset_i32,
        0,
        mask=active_lane & (pid_x == 0),
    )
""",
    )
    text = text.replace(
        """    if pid_x == 0:
        tl.store(lane_counters_i32 + lane_base + lane_min_int_cost_and_arg_offset_i32 + 0, min_cost_to_use, mask=active_lane)
        tl.store(lane_counters_i32 + lane_base + lane_has_reached_final_offset_i32, tl.cast(has_reached_final, tl.int32), mask=active_lane)
""",
        """    tl.store(
        lane_counters_i32 + lane_base + lane_min_int_cost_and_arg_offset_i32 + 0,
        min_cost_to_use,
        mask=active_lane & (pid_x == 0),
    )
    tl.store(
        lane_counters_i32 + lane_base + lane_has_reached_final_offset_i32,
        tl.cast(has_reached_final, tl.int32),
        mask=active_lane & (pid_x == 0),
    )
""",
    )
    text = text.replace(
        """    if pid_x == 0:
        cutoff_i = tl.load(lane_counters_i32 + lane_base + lane_int_cutoff_offset_i32, mask=active_lane, other=_INT_MAX)
        cutoff_rel = _ordered_int_to_float(cutoff_i) - min_cost
        tl.store(lane_counters_i32 + lane_base + lane_int_cutoff_offset_i32, _float_to_ordered_int(cutoff_rel), mask=active_lane)
""",
        """    cutoff_i = tl.load(
        lane_counters_i32 + lane_base + lane_int_cutoff_offset_i32,
        mask=active_lane & (pid_x == 0),
        other=_INT_MAX,
    )
    cutoff_rel = _ordered_int_to_float(cutoff_i) - min_cost
    tl.store(
        lane_counters_i32 + lane_base + lane_int_cutoff_offset_i32,
        _float_to_ordered_int(cutoff_rel),
        mask=active_lane & (pid_x == 0),
    )
""",
    )
    text = text.replace(
        """    if tl.program_id(0) >= 0:
        first = active_lane
        tl.store(lane_counters_i32 + lane_base + lane_q_overflow_offset_i32, 0, mask=first)
        tl.store(lane_counters_i32 + lane_base + lane_aux_q_requested_offset_i32, 0, mask=first)
        tl.store(lane_counters_i32 + lane_base + lane_main_q_requested_offset_i32, 0, mask=first)
        tl.store(lane_counters_i32 + lane_base + lane_main_q_local_offset_i32, 0, mask=first)
        tl.store(lane_counters_i32 + lane_base + lane_min_int_cost_offset_i32, _INT_MAX, mask=first)
        tl.store(lane_counters_i32 + lane_base + lane_int_relative_cost_offset_i32, _INT_MAX, mask=first)
        tl.store(lane_counters_i32 + lane_base + lane_int_cutoff_offset_i32, _INT_MAX, mask=first)
        tl.store(lane_counters_i32 + lane_base + lane_int_beam_offset_i32, _float_to_ordered_int(new_beam), mask=first)
        tl.store(lane_counters_u8 + ilane * lane_stride_i32 * 4 + lane_compute_max_active_offset_bytes, 0, mask=first)
        tl.store(channel_counters_i32 + ichannel * channel_stride_i32 + ch_min_with_final_offset_i32 + 0, _INT_MAX, mask=first)
""",
        """    first = active_lane
    tl.store(lane_counters_i32 + lane_base + lane_q_overflow_offset_i32, 0, mask=first)
    tl.store(lane_counters_i32 + lane_base + lane_aux_q_requested_offset_i32, 0, mask=first)
    tl.store(lane_counters_i32 + lane_base + lane_main_q_requested_offset_i32, 0, mask=first)
    tl.store(lane_counters_i32 + lane_base + lane_main_q_local_offset_i32, 0, mask=first)
    tl.store(lane_counters_i32 + lane_base + lane_min_int_cost_offset_i32, _INT_MAX, mask=first)
    tl.store(lane_counters_i32 + lane_base + lane_int_relative_cost_offset_i32, _INT_MAX, mask=first)
    tl.store(lane_counters_i32 + lane_base + lane_int_cutoff_offset_i32, _INT_MAX, mask=first)
    tl.store(lane_counters_i32 + lane_base + lane_int_beam_offset_i32, _float_to_ordered_int(new_beam), mask=first)
    tl.store(lane_counters_u8 + ilane * lane_stride_i32 * 4 + lane_compute_max_active_offset_bytes, 0, mask=first)
    tl.store(channel_counters_i32 + ichannel * channel_stride_i32 + ch_min_with_final_offset_i32 + 0, _INT_MAX, mask=first)
""",
    )
    text = text.replace(f"def {spec.kernel_name}(", f"def {spec.object_name}(", 1)
    out = stage_dir / f"{spec.object_name}_mlu_aot.py"
    out.write_text(text, encoding="utf-8")
    return out


def _write_combined_header(path: Path) -> None:
    ref = NVIDIA_REFERENCE.read_text(encoding="utf-8")
    start = ref.index("void triton_decoder_init_hashmap_init(void);")
    end = ref.index('#ifdef __cplusplus\n}\n#endif\n"""')
    body = ref[start:end].rstrip()
    path.write_text(
        "// AUTO-GENERATED -- DO NOT EDIT\n"
        "// Cambricon MLU launcher declarations for cudadecoder/cuda_decoder.\n"
        "#pragma once\n\n"
        "#if defined(HAVE_CUDA) && HAVE_CUDA == 1\n"
        "#include <cuda.h>\n"
        "#else\n"
        "#ifndef CUstream\n"
        "typedef void* CUstream;\n"
        "#endif\n"
        "#endif\n"
        "#include <stdbool.h>\n"
        "#include <stdint.h>\n\n"
        "#ifdef __cplusplus\n"
        'extern "C" {\n'
        "#endif\n\n"
        f"{body}\n\n"
        "#ifdef __cplusplus\n"
        "}  // extern \"C\"\n"
        "#endif\n",
        encoding="utf-8",
    )


def _launcher_source() -> str:
    return r'''
// AUTO-GENERATED -- DO NOT EDIT
#include <cnrt.h>
#include <stdbool.h>
#include <stdint.h>

#include "init_hashmap_kernel.h"
#include "initialize_initial_lane_kernel.h"
#include "init_decoding_on_device_kernel.h"
#include "load_channels_state_in_lanes_kernel.h"
#include "save_channels_state_from_lanes_kernel.h"
#include "compute_lane_offsets_kernel.h"
#include "concatenate_lanes_data_kernel_w1.h"
#include "concatenate_lanes_data_kernel_w2.h"
#include "get_best_cost_step1_kernel_false.h"
#include "get_best_cost_step1_kernel_true.h"
#include "get_best_cost_step2_kernel_false.h"
#include "get_best_cost_step2_kernel_true.h"
#include "get_best_cost_step3_kernel.h"
#include "compute_costs_histogram_kernel_main.h"
#include "compute_costs_histogram_kernel_aux.h"
#include "update_beam_using_histogram_kernel.h"
#include "fill_hashmap_with_main_q_kernel.h"
#include "emitting_preprocess_step1_kernel.h"
#include "emitting_preprocess_step2_kernel.h"
#include "emitting_preprocess_step3_kernel.h"
#include "emitting_preprocess_step4_kernel.h"
#include "reset_for_frame_and_estimate_cutoff_kernel.h"
#include "post_expand_kernel_emit.h"
#include "post_expand_kernel_nonemit.h"
#include "post_contract_and_preprocess_kernel.h"
#include "nonemitting_preprocess_and_contract_kernel.h"
#include "expand_arcs_kernel_emit.h"
#include "expand_arcs_kernel_nonemit.h"
#include "clear_hashmap_kernel.h"

namespace {
inline cnrtQueue_t queue_from_stream(void* stream) {
  return reinterpret_cast<cnrtQueue_t>(stream);
}

inline cnrtDim3_t grid3(int x, int y = 1, int z = 1) {
  cnrtDim3_t dim = {
      static_cast<unsigned int>(x > 0 ? x : 1),
      static_cast<unsigned int>(y > 0 ? y : 1),
      static_cast<unsigned int>(z > 0 ? z : 1)};
  return dim;
}

inline int div_up(int value, int block) {
  return value <= 0 ? 1 : (value + block - 1) / block;
}
}  // namespace

extern "C" void triton_decoder_init_hashmap_init(void) {}
extern "C" void triton_decoder_initialize_initial_lane_init(void) {}
extern "C" void triton_decoder_init_decoding_on_device_init(void) {}
extern "C" void triton_decoder_load_channels_state_in_lanes_init(void) {}
extern "C" void triton_decoder_save_channels_state_from_lanes_init(void) {}
extern "C" void triton_decoder_compute_lane_offsets_init(void) {}
extern "C" void triton_decoder_concatenate_lanes_data_init(void) {}
extern "C" void triton_decoder_get_best_cost_step1_init(void) {}
extern "C" void triton_decoder_get_best_cost_step2_init(void) {}
extern "C" void triton_decoder_get_best_cost_step3_init(void) {}
extern "C" void triton_decoder_compute_costs_histogram_init(void) {}
extern "C" void triton_decoder_update_beam_using_histogram_init(void) {}
extern "C" void triton_decoder_reset_for_frame_and_estimate_cutoff_init(void) {}
extern "C" void triton_decoder_post_expand_init(void) {}
extern "C" void triton_decoder_post_contract_and_preprocess_init(void) {}
extern "C" void triton_decoder_nonemitting_preprocess_and_contract_init(void) {}
extern "C" void triton_decoder_expand_arcs_init(void) {}
extern "C" void triton_decoder_fill_hashmap_with_main_q_init(void) {}
extern "C" void triton_decoder_emitting_preprocess_step1_init(void) {}
extern "C" void triton_decoder_emitting_preprocess_step2_init(void) {}
extern "C" void triton_decoder_emitting_preprocess_step3_init(void) {}
extern "C" void triton_decoder_emitting_preprocess_step4_init(void) {}
extern "C" void triton_decoder_clear_hashmap_init(void) {}

extern "C" void triton_decoder_init_hashmap(
    void* d_hashmap_values,
    int hashmap_ncols,
    int max_nlanes,
    int hashmap_capacity,
    void* stream) {
  if (max_nlanes <= 0 || hashmap_capacity <= 0) return;
  cnrtDim3_t dim = grid3(div_up(max_nlanes * hashmap_capacity, 256));
  init_hashmap_kernel(
      queue_from_stream(stream), &dim,
      static_cast<int32_t*>(d_hashmap_values),
      static_cast<int64_t*>(d_hashmap_values),
      hashmap_ncols,
      max_nlanes,
      hashmap_capacity);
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
    void* stream) {
  cnrtDim3_t dim = grid3(1);
  initialize_initial_lane_kernel(
      queue_from_stream(stream), &dim,
      lane_main_q_narcs_and_end,
      lane_main_q_requested,
      lane_aux_q_requested,
      lane_aux_q_end,
      lane_post_expand_aux_q_end,
      lane_main_q_n_extra_prev_tokens,
      lane_main_q_n_emitting_tokens,
      lane_main_q_local_offset,
      lane_main_q_global_offset,
      lane_min_int_cost,
      lane_int_beam,
      lane_int_cutoff,
      lane_prev_arg_min_int_cost,
      aux_q_state_and_cost,
      aux_q_info,
      default_beam,
      init_state,
      init_cost);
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
    void* stream) {
  cnrtDim3_t dim = grid3(div_up(main_q_state_and_cost_ncols, 256), nlanes);
  init_decoding_on_device_kernel(
      queue_from_stream(stream), &dim,
      lane_counters_i32,
      lane_stride_i32,
      lane_channel_to_compute_offset_i32,
      channel_counters_i32,
      channel_counters_f32,
      channel_stride_i32,
      ch_prev_main_q_narcs_and_end_offset_i32,
      ch_prev_main_q_n_extra_prev_tokens_offset_i32,
      ch_prev_main_q_global_offset_i32,
      ch_prev_main_q_extra_prev_tokens_global_offset_i32,
      ch_prev_beam_offset_i32,
      main_q_state_and_cost_i32,
      main_q_degrees_prefix_sum,
      main_q_arc_offsets,
      main_q_state_and_cost_ncols,
      main_q_degrees_prefix_sum_ncols,
      main_q_arc_offsets_ncols,
      init_ichannel,
      nlanes,
      default_beam);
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
    void* stream) {
  cnrtDim3_t dim = grid3(nlanes);
  load_channels_state_in_lanes_kernel(
      queue_from_stream(stream), &dim,
      lane_counters_i32, lane_stride_i32, lane_channel_to_compute_offset_i32,
      lane_main_q_narcs_and_end_offset_i32, lane_main_q_n_extra_prev_tokens_offset_i32,
      lane_main_q_global_offset_i32, lane_main_q_extra_prev_tokens_global_offset_i32,
      lane_int_beam_offset_i32, lane_adaptive_int_beam_with_validity_index_offset_i32,
      channel_counters_i32, channel_counters_f32, channel_stride_i32,
      ch_prev_main_q_narcs_and_end_offset_i32, ch_prev_main_q_n_extra_prev_tokens_offset_i32,
      ch_prev_main_q_global_offset_i32, ch_prev_main_q_extra_prev_tokens_global_offset_i32,
      ch_prev_beam_offset_i32, adaptive_beam_static_segment, nlanes);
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
    void* stream) {
  cnrtDim3_t dim = grid3(nlanes);
  save_channels_state_from_lanes_kernel(
      queue_from_stream(stream), &dim,
      lane_counters_i32, lane_stride_i32, lane_channel_to_compute_offset_i32,
      lane_main_q_narcs_and_end_offset_i32, lane_main_q_n_extra_prev_tokens_offset_i32,
      lane_main_q_global_offset_i32, lane_main_q_extra_prev_tokens_global_offset_i32,
      lane_int_beam_offset_i32, channel_counters_i32, channel_counters_f32,
      channel_stride_i32, ch_prev_main_q_narcs_and_end_offset_i32,
      ch_prev_main_q_n_extra_prev_tokens_offset_i32, ch_prev_main_q_global_offset_i32,
      ch_prev_main_q_extra_prev_tokens_global_offset_i32, ch_prev_beam_offset_i32, nlanes);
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
    void* stream) {
  cnrtDim3_t dim = grid3(1);
  compute_lane_offsets_kernel(
      queue_from_stream(stream), &dim,
      d_lane_counters_i32, h_lane_counters_i32, lane_stride_i32,
      lane_main_q_narcs_and_end_offset_i32, lane_main_q_n_emitting_tokens_offset_i32,
      lane_main_q_n_extra_prev_tokens_offset_i32, lane_main_q_end_lane_offset_i32,
      lane_main_q_n_emitting_tokens_lane_offset_i32, lane_main_q_n_extra_prev_tokens_lane_offset_i32,
      nlanes);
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
    void* stream) {
  cnrtDim3_t dim = grid3(div_up(max_vec_size, 256), nlanes);
  if (elem_words == 1) {
    concatenate_lanes_data_kernel_w1(
        queue_from_stream(stream), &dim, src_i32, concat_i32, lane_offsets,
        src_ncols, lane_offsets_stride_i32, nlanes, max_vec_size);
    return;
  }
  if (elem_words == 2) {
    concatenate_lanes_data_kernel_w2(
        queue_from_stream(stream), &dim, src_i32, concat_i32, lane_offsets,
        src_ncols, lane_offsets_stride_i32, nlanes, max_vec_size);
  }
}

extern "C" void triton_decoder_get_best_cost_step1(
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
    void* stream) {
  cnrtDim3_t dim = grid3(div_up(q_limit, 256), nlanes);
  if (use_final_probs) {
    get_best_cost_step1_kernel_true(
        queue_from_stream(stream), &dim, lane_counters_i32, channel_counters_i32,
        channel_counters_i64, main_q_state_and_cost_i32, final_costs_f32,
        lane_stride_i32, lane_channel_to_compute_offset_i32, lane_n_within_lattice_beam_offset_i32,
        channel_stride_i32, ch_prev_main_q_narcs_and_end_offset_i32, ch_min_with_final_offset_i32,
        ch_min_without_final_offset_i32, main_q_state_and_cost_ncols, final_costs_size,
        fst_zero, q_limit, nlanes);
  } else {
    get_best_cost_step1_kernel_false(
        queue_from_stream(stream), &dim, lane_counters_i32, channel_counters_i32,
        channel_counters_i64, main_q_state_and_cost_i32, final_costs_f32,
        lane_stride_i32, lane_channel_to_compute_offset_i32, lane_n_within_lattice_beam_offset_i32,
        channel_stride_i32, ch_prev_main_q_narcs_and_end_offset_i32, ch_min_with_final_offset_i32,
        ch_min_without_final_offset_i32, main_q_state_and_cost_ncols, final_costs_size,
        fst_zero, q_limit, nlanes);
  }
}

extern "C" void triton_decoder_get_best_cost_step2(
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
    void* stream) {
  cnrtDim3_t dim = grid3(div_up(q_limit, 256), nlanes);
  if (use_final_probs) {
    get_best_cost_step2_kernel_true(
        queue_from_stream(stream), &dim, lane_counters_i32, channel_counters_i32,
        channel_counters_i64, main_q_state_and_cost_i32, final_costs_f32, final_tokens_i32,
        lane_stride_i32, lane_channel_to_compute_offset_i32, lane_min_int_cost_and_arg_offset_i32,
        lane_n_within_lattice_beam_offset_i32, lane_has_reached_final_offset_i32,
        channel_stride_i32, ch_prev_main_q_narcs_and_end_offset_i32, ch_prev_main_q_global_offset_i32,
        ch_min_with_final_offset_i32, ch_min_without_final_offset_i32, main_q_state_and_cost_ncols,
        final_tokens_ncols, final_costs_size, lattice_beam, fst_zero, q_limit, nlanes);
  } else {
    get_best_cost_step2_kernel_false(
        queue_from_stream(stream), &dim, lane_counters_i32, channel_counters_i32,
        channel_counters_i64, main_q_state_and_cost_i32, final_costs_f32, final_tokens_i32,
        lane_stride_i32, lane_channel_to_compute_offset_i32, lane_min_int_cost_and_arg_offset_i32,
        lane_n_within_lattice_beam_offset_i32, lane_has_reached_final_offset_i32,
        channel_stride_i32, ch_prev_main_q_narcs_and_end_offset_i32, ch_prev_main_q_global_offset_i32,
        ch_min_with_final_offset_i32, ch_min_without_final_offset_i32, main_q_state_and_cost_ncols,
        final_tokens_ncols, final_costs_size, lattice_beam, fst_zero, q_limit, nlanes);
  }
}

extern "C" void triton_decoder_get_best_cost_step3(
    int32_t* d_lane_counters_i32,
    int32_t* h_lane_counters_i32,
    int lane_stride_i32,
    int lane_min_int_cost_and_arg_offset_i32,
    int lane_n_within_lattice_beam_offset_i32,
    int lane_has_reached_final_offset_i32,
    int nlanes,
    void* stream) {
  cnrtDim3_t dim = grid3(nlanes);
  get_best_cost_step3_kernel(
      queue_from_stream(stream), &dim, d_lane_counters_i32, h_lane_counters_i32,
      lane_stride_i32, lane_min_int_cost_and_arg_offset_i32,
      lane_n_within_lattice_beam_offset_i32, lane_has_reached_final_offset_i32, nlanes);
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
    void* stream) {
  cnrtDim3_t dim = grid3(div_up(q_limit, 256), nlanes);
  if (use_aux_q) {
    compute_costs_histogram_kernel_aux(
        queue_from_stream(stream), &dim, lane_counters_i32, reinterpret_cast<int8_t*>(lane_counters_u8),
        channel_main_q_state_and_cost_i32, aux_q_state_and_cost_i32, histograms_i32,
        lane_stride_i32, lane_channel_to_compute_offset_i32, lane_post_expand_aux_q_end_offset_i32,
        lane_main_q_narcs_and_end_offset_i32, lane_compute_max_active_offset_bytes,
        lane_min_histo_cost_offset_i32, lane_max_histo_cost_offset_i32, lane_histo_bin_width_offset_i32,
        channel_main_q_state_and_cost_ncols, aux_q_state_and_cost_ncols, histograms_ncols,
        max_active, q_limit, nlanes);
  } else {
    compute_costs_histogram_kernel_main(
        queue_from_stream(stream), &dim, lane_counters_i32, reinterpret_cast<int8_t*>(lane_counters_u8),
        channel_main_q_state_and_cost_i32, aux_q_state_and_cost_i32, histograms_i32,
        lane_stride_i32, lane_channel_to_compute_offset_i32, lane_post_expand_aux_q_end_offset_i32,
        lane_main_q_narcs_and_end_offset_i32, lane_compute_max_active_offset_bytes,
        lane_min_histo_cost_offset_i32, lane_max_histo_cost_offset_i32, lane_histo_bin_width_offset_i32,
        channel_main_q_state_and_cost_ncols, aux_q_state_and_cost_ncols, histograms_ncols,
        max_active, q_limit, nlanes);
  }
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
    void* stream) {
  cnrtDim3_t dim = grid3(nlanes);
  update_beam_using_histogram_kernel(
      queue_from_stream(stream), &dim, lane_counters_i32, reinterpret_cast<int8_t*>(lane_counters_u8),
      histograms_i32, lane_stride_i32, lane_compute_max_active_offset_bytes,
      lane_int_beam_offset_i32, lane_adaptive_int_beam_with_validity_index_offset_i32,
      lane_int_cutoff_offset_i32, lane_min_int_cost_offset_i32, lane_min_histo_cost_offset_i32,
      lane_histo_bin_width_offset_i32, histograms_ncols, max_active, nlanes);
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
    void* stream) {
  cnrtDim3_t dim = grid3(nlanes);
  reset_for_frame_and_estimate_cutoff_kernel(
      queue_from_stream(stream), &dim, lane_counters_i32, reinterpret_cast<int8_t*>(lane_counters_u8),
      channel_counters_i32, main_q_state_and_cost_i32, arc_weights_f32, arc_pdf_ilabels,
      arc_e_offsets, loglikes_f32, histograms_i32, lane_stride_i32,
      lane_channel_to_compute_offset_i32, lane_main_q_narcs_and_end_offset_i32,
      lane_main_q_requested_offset_i32, lane_aux_q_requested_offset_i32,
      lane_main_q_local_offset_i32, lane_q_overflow_offset_i32, lane_min_int_cost_offset_i32,
      lane_int_relative_cost_offset_i32, lane_int_beam_offset_i32, lane_int_cutoff_offset_i32,
      lane_prev_arg_min_int_cost_offset_i32, lane_compute_max_active_offset_bytes, channel_stride_i32,
      ch_min_with_final_offset_i32, main_q_state_and_cost_ncols, histograms_ncols,
      arc_offsets_size, arc_weights_size, pdf_ids_size, loglikes_ncols,
      default_beam, recover_rate, nlanes);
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
    void* stream) {
  cnrtDim3_t dim = grid3(nlanes);
  if (is_emitting) {
    post_expand_kernel_emit(
        queue_from_stream(stream), &dim, d_lane_counters_i32, h_lane_counters_i32,
        lane_stride_i32, lane_post_expand_aux_q_end_offset_i32, lane_q_overflow_offset_i32,
        lane_aux_q_end_offset_i32, lane_aux_q_requested_offset_i32, lane_main_q_narcs_and_end_offset_i32,
        lane_main_q_requested_offset_i32, lane_main_q_global_offset_i32,
        lane_main_q_extra_prev_tokens_global_offset_i32, lane_main_q_n_extra_prev_tokens_offset_i32,
        lane_main_q_local_offset_i32, lane_min_int_cost_offset_i32, lane_int_beam_offset_i32,
        lane_adaptive_offset_i32, lane_int_cutoff_offset_i32, lane_min_histo_cost_offset_i32,
        lane_max_histo_cost_offset_i32, lane_histo_bin_width_offset_i32, adaptive_static_segment, nlanes);
  } else {
    post_expand_kernel_nonemit(
        queue_from_stream(stream), &dim, d_lane_counters_i32, h_lane_counters_i32,
        lane_stride_i32, lane_post_expand_aux_q_end_offset_i32, lane_q_overflow_offset_i32,
        lane_aux_q_end_offset_i32, lane_aux_q_requested_offset_i32, lane_main_q_narcs_and_end_offset_i32,
        lane_main_q_requested_offset_i32, lane_main_q_global_offset_i32,
        lane_main_q_extra_prev_tokens_global_offset_i32, lane_main_q_n_extra_prev_tokens_offset_i32,
        lane_main_q_local_offset_i32, lane_min_int_cost_offset_i32, lane_int_beam_offset_i32,
        lane_adaptive_offset_i32, lane_int_cutoff_offset_i32, lane_min_histo_cost_offset_i32,
        lane_max_histo_cost_offset_i32, lane_histo_bin_width_offset_i32, adaptive_static_segment, nlanes);
  }
}

extern "C" void triton_decoder_post_contract_and_preprocess(
    int32_t* d_lane_counters_i32,
    int32_t* h_lane_counters_i32,
    int lane_stride_i32,
    int lane_main_q_narcs_and_end_offset_i32,
    int lane_q_overflow_offset_i32,
    int lane_main_q_n_emitting_tokens_offset_i32,
    int nlanes,
    void* stream) {
  cnrtDim3_t dim = grid3(nlanes);
  post_contract_and_preprocess_kernel(
      queue_from_stream(stream), &dim, d_lane_counters_i32, h_lane_counters_i32,
      lane_stride_i32, lane_main_q_narcs_and_end_offset_i32, lane_q_overflow_offset_i32,
      lane_main_q_n_emitting_tokens_offset_i32, nlanes);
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
    void* stream) {
  cnrtDim3_t dim = grid3(div_up(q_limit, 256), nlanes);
  nonemitting_preprocess_and_contract_kernel(
      queue_from_stream(stream), &dim, lane_counters_i32, main_q_state_and_cost_i32,
      main_q_degrees_prefix_sum, main_q_arc_offsets, main_q_acoustic_f32, main_q_info_i32,
      aux_q_state_and_cost_i32, aux_q_info_i32, arc_ne_offsets, lane_stride_i32,
      lane_channel_to_compute_offset_i32, lane_post_expand_aux_q_end_offset_i32,
      lane_int_cutoff_offset_i32, lane_main_q_requested_offset_i32,
      lane_main_q_narcs_and_end_offset_i32, lane_q_overflow_offset_i32,
      main_q_state_and_cost_ncols, degrees_prefix_ncols, main_q_arc_offsets_ncols,
      main_q_acoustic_ncols, main_q_info_ncols, aux_q_state_and_cost_ncols,
      aux_q_info_ncols, arc_offsets_size, main_q_capacity, q_limit, nlanes);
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
    void* stream) {
  cnrtDim3_t dim = grid3(div_up(q_limit, 256), nlanes);
  if (is_emitting) {
    expand_arcs_kernel_emit(
        queue_from_stream(stream), &dim, lane_counters_i32, main_q_state_and_cost_i32,
        main_q_degrees_prefix_sum, main_q_arc_offsets, aux_q_state_and_cost_i32,
        aux_q_info_i32, arc_nextstates, arc_weights_f32, arc_pdf_ilabels, loglikes_f32,
        lane_stride_i32, lane_channel_to_compute_offset_i32, lane_main_q_local_offset_i32,
        lane_main_q_narcs_and_end_offset_i32, lane_aux_q_requested_offset_i32,
        lane_aux_q_end_offset_i32, lane_q_overflow_offset_i32, lane_min_int_cost_offset_i32,
        lane_int_cutoff_offset_i32, lane_main_q_global_offset_i32, main_q_state_and_cost_ncols,
        degrees_prefix_ncols, main_q_arc_offsets_ncols, aux_q_state_and_cost_ncols,
        aux_q_info_ncols, arc_nextstates_size, arc_weights_size, pdf_ids_size,
        loglikes_ncols, aux_q_capacity, q_limit, nlanes);
  } else {
    expand_arcs_kernel_nonemit(
        queue_from_stream(stream), &dim, lane_counters_i32, main_q_state_and_cost_i32,
        main_q_degrees_prefix_sum, main_q_arc_offsets, aux_q_state_and_cost_i32,
        aux_q_info_i32, arc_nextstates, arc_weights_f32, arc_pdf_ilabels, loglikes_f32,
        lane_stride_i32, lane_channel_to_compute_offset_i32, lane_main_q_local_offset_i32,
        lane_main_q_narcs_and_end_offset_i32, lane_aux_q_requested_offset_i32,
        lane_aux_q_end_offset_i32, lane_q_overflow_offset_i32, lane_min_int_cost_offset_i32,
        lane_int_cutoff_offset_i32, lane_main_q_global_offset_i32, main_q_state_and_cost_ncols,
        degrees_prefix_ncols, main_q_arc_offsets_ncols, aux_q_state_and_cost_ncols,
        aux_q_info_ncols, arc_nextstates_size, arc_weights_size, pdf_ids_size,
        loglikes_ncols, aux_q_capacity, q_limit, nlanes);
  }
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
    void* stream) {
  cnrtDim3_t dim = grid3(div_up(q_limit, 256), nlanes);
  fill_hashmap_with_main_q_kernel(
      queue_from_stream(stream), &dim, lane_counters_i32, channel_counters_i32,
      main_q_state_and_cost_i32, main_q_state_hash_idx, main_q_local_idx,
      static_cast<int32_t*>(hashmap_values), static_cast<int64_t*>(hashmap_values),
      lane_stride_i32, lane_channel_to_compute_offset_i32, lane_main_q_narcs_and_end_offset_i32,
      lane_min_int_cost_offset_i32, lane_int_cutoff_offset_i32,
      lane_prev_arg_min_int_cost_offset_i32, lane_main_q_global_offset_i32,
      channel_stride_i32, ch_min_without_final_offset_i32, main_q_state_and_cost_ncols,
      main_q_state_hash_idx_ncols, local_idx_ncols, hashmap_ncols, hashmap_capacity, q_limit, nlanes);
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
    void* stream) {
  cnrtDim3_t dim = grid3(div_up(q_limit, 256), nlanes);
  emitting_preprocess_step1_kernel(
      queue_from_stream(stream), &dim, lane_counters_i32, main_q_state_and_cost_i32,
      main_q_arc_offsets, main_q_degrees_prefix_sum, main_q_extra_prev_tokens_prefix_sum,
      main_q_block_sums_prefix_sum_i32, main_q_state_hash_idx, static_cast<int32_t*>(hashmap_values),
      static_cast<int64_t*>(hashmap_values), arc_e_offsets, final_costs_f32, lane_stride_i32,
      lane_channel_to_compute_offset_i32, lane_main_q_narcs_and_end_offset_i32,
      lane_int_cutoff_offset_i32, lane_int_relative_cost_offset_i32,
      main_q_state_and_cost_ncols, main_q_arc_offsets_ncols, degrees_prefix_ncols,
      extra_prefix_ncols, block_sums_ncols, state_hash_ncols, hashmap_ncols,
      arc_offsets_size, final_costs_size, fst_zero, q_limit, nlanes);
}

extern "C" void triton_decoder_emitting_preprocess_step2(
    int32_t* lane_counters_i32,
    int32_t* main_q_block_sums_prefix_sum_i32,
    int lane_stride_i32,
    int lane_main_q_narcs_and_end_offset_i32,
    int lane_main_q_n_extra_prev_tokens_offset_i32,
    int block_sums_ncols,
    int nlanes,
    void* stream) {
  cnrtDim3_t dim = grid3(nlanes);
  emitting_preprocess_step2_kernel(
      queue_from_stream(stream), &dim, lane_counters_i32, main_q_block_sums_prefix_sum_i32,
      lane_stride_i32, lane_main_q_narcs_and_end_offset_i32,
      lane_main_q_n_extra_prev_tokens_offset_i32, block_sums_ncols, nlanes);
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
    void* stream) {
  cnrtDim3_t dim = grid3(div_up(q_limit, 256), nlanes);
  emitting_preprocess_step3_kernel(
      queue_from_stream(stream), &dim, lane_counters_i32, main_q_degrees_prefix_sum,
      main_q_extra_prev_tokens_prefix_sum, main_q_block_sums_prefix_sum_i32, main_q_state_hash_idx,
      static_cast<int64_t*>(hashmap_values), lane_stride_i32, lane_channel_to_compute_offset_i32,
      lane_main_q_narcs_and_end_offset_i32, degrees_prefix_ncols, extra_prefix_ncols,
      block_sums_ncols, state_hash_ncols, hashmap_ncols, q_limit, nlanes);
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
    void* stream) {
  cnrtDim3_t dim = grid3(div_up(q_limit, 256), nlanes);
  emitting_preprocess_step4_kernel(
      queue_from_stream(stream), &dim, lane_counters_i32, main_q_state_and_cost_i32, main_q_info_i32,
      main_q_acoustic_f32, main_q_extra_prev_tokens_i32, main_q_extra_and_acoustic_f32,
      main_q_local_idx, main_q_state_hash_idx, static_cast<int32_t*>(hashmap_values),
      static_cast<int64_t*>(hashmap_values), lane_stride_i32, lane_channel_to_compute_offset_i32,
      lane_main_q_narcs_and_end_offset_i32, lane_extra_global_offset_i32,
      main_q_state_and_cost_ncols, main_q_info_ncols, main_q_acoustic_ncols,
      extra_prev_tokens_ncols, extra_acoustic_ncols, local_idx_ncols, state_hash_ncols,
      hashmap_ncols, q_limit, nlanes);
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
    void* stream) {
  cnrtDim3_t dim = grid3(div_up(q_limit, 256), nlanes);
  clear_hashmap_kernel(
      queue_from_stream(stream), &dim, lane_counters_i32, main_q_state_hash_idx,
      static_cast<int32_t*>(hashmap_values), static_cast<int64_t*>(hashmap_values),
      lane_stride_i32, lane_main_q_narcs_and_end_offset_i32, main_q_state_hash_idx_ncols,
      hashmap_ncols, q_limit, nlanes);
}
'''


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", default="mtp_592")
    parser.add_argument("--sm", type=int, default=None)
    parser.add_argument("--num-warps", type=int, default=1)
    parser.add_argument("--num-stages", type=int, default=0)
    parser.add_argument("--kernel", default="all")
    parser.add_argument("--stage-dir", type=Path, default=None)
    parser.add_argument("--output-so", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--python-executable", type=Path, default=Path(sys.executable))
    args = parser.parse_args(argv)

    arch = f"mtp_{args.sm}" if args.sm is not None else args.arch
    stage_dir = args.stage_dir
    if stage_dir is None and os.environ.get("KERNEL_TEST_STAGE_DIR"):
        stage_dir = Path(os.environ["KERNEL_TEST_STAGE_DIR"])
    stage_dir = (stage_dir or DEFAULT_STAGE_DIR).resolve()

    output_so = args.output_so
    if output_so is None and os.environ.get("KERNEL_TEST_EXPECTED_ARTIFACT"):
        output_so = Path(os.environ["KERNEL_TEST_EXPECTED_ARTIFACT"])
    output_so = (output_so or DEFAULT_SO).resolve()

    manifest_path = args.manifest or output_so.with_suffix(".json")
    if args.manifest is None and output_so == DEFAULT_SO:
        manifest_path = DEFAULT_MANIFEST
    manifest_path = manifest_path.resolve()

    selected = list(KERNEL_SPECS)
    if args.kernel != "all":
        selected = [item for item in selected if item.object_name == args.kernel or item.kernel_name == args.kernel]
        if not selected:
            raise ValueError(f"Unknown kernel: {args.kernel}")

    stage_dir.mkdir(parents=True, exist_ok=True)
    output_so.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    env = _build_env()

    print(f"[MLU AOT] target={arch} kernels={len(selected)} output={output_so}")

    kernel_records: list[dict[str, Any]] = []
    link_objects: list[Path] = []
    failures: list[dict[str, Any]] = []

    for spec in selected:
        prepared = _prepare_source(stage_dir, spec)
        compile_spec = KernelSpec(spec.object_name, spec.device_name, prepared, spec.signature)
        record = _compile_kernel(
            spec=compile_spec,
            stage_dir=stage_dir,
            arch=arch,
            num_warps=args.num_warps,
            num_stages=args.num_stages,
            python_executable=args.python_executable,
            env=env,
        )
        record["family"] = spec.kernel_name
        record["prepared_source"] = _file_record(prepared)
        kernel_records.append(record)
        if record["status"] == "ready":
            link_objects.append(Path(record["object"]["path"]))
        else:
            failures.append({"name": spec.object_name, "status": record["status"], "stderr": record.get("stderr", "")})

    combined_header = OUTPUT_DIR / "triton_cuda_decoder.h"
    _write_combined_header(combined_header)

    launcher_record: dict[str, Any]
    if not failures:
        launcher_record = _compile_launcher_object(
            source_text=_launcher_source(),
            stage_dir=stage_dir,
            object_name="triton_cuda_decoder_launcher",
            env=env,
        )
        if launcher_record["status"] == "ready":
            link_objects.append(Path(launcher_record["object"]["path"]))
        else:
            failures.append({"name": "launcher", "status": launcher_record["status"], "stderr": launcher_record.get("stderr", "")})
    else:
        launcher_record = {"status": "skipped", "reason": "one or more kernel objects failed"}

    link_record = (
        _link_shared_object(output_so=output_so, object_paths=link_objects, env=env)
        if launcher_record["status"] == "ready"
        else {"status": "skipped", "reason": "launcher unavailable", "artifact": _file_record(output_so)}
    )
    if link_record["status"] != "ready":
        failures.append({"name": "link", "status": link_record["status"], "stderr": link_record.get("stderr", "")})

    payload = {
        "schema_version": "1.0",
        "kind": "cambricon-mlu-aot",
        "module": "cuda_decoder",
        "platform": "cambricon",
        "runtime_device": "mlu",
        "status": "ready" if not failures else "failed",
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(),
        "source": str(SOURCE),
        "arch": arch,
        "num_warps": args.num_warps,
        "num_stages": args.num_stages,
        "stage_dir": str(stage_dir),
        "artifacts": {"primary": str(output_so)},
        "shared_library": _file_record(output_so),
        "combined_header": _file_record(combined_header),
        "launcher": launcher_record,
        "link": link_record,
        "kernels": kernel_records,
        "kernel_count": len(kernel_records),
        "compiled_count": len([record for record in kernel_records if record["status"] == "ready"]),
        "failed_count": len(failures),
        "failure_count": len(failures),
        "failures": failures,
    }
    manifest_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[MLU AOT] manifest={manifest_path}")
    print(f"[MLU AOT] status={payload['status']}")
    return 0 if payload["status"] == "ready" else 1


if __name__ == "__main__":
    raise SystemExit(main())
