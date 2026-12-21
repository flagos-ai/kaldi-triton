// Native per-kernel CUDA fixtures for the L1 decoder inventory.
//
// This executable deliberately uses the public C++ decoder-kernel wrappers,
// rather than replaying Python/reference results.  The fixture is intentionally
// conservative: all work buffers are allocated at the ABI stride used by the
// decoder and counters are reset before every sample.  Individual operators
// therefore receive a fresh device state while the measured interval contains
// only the native wrapper/kernel launch and its device completion boundary.
#ifdef __IS_HIP_COMPILE__
// Hygon/DTK: kaldi's hipify.h (pulled in via the cudadecoder/cudamatrix
// headers below) macro-remaps the cuda runtime API onto HIP, mirroring the
// __IS_HIP_COMPILE__ branch of cudamatrix/cu-common.h. hipify.h maps
// cudaMemsetAsync but not the synchronous cudaMemset used by this fixture;
// map it locally.
#include <hip/hip_runtime_api.h>
#define cudaMemset hipMemset
#else
#include <cuda_runtime_api.h>
#endif
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "cudadecoder/cuda-decoder-kernels.h"

namespace kaldi {
namespace {
using cuda_decoder::DeviceParams;
using cuda_decoder::KernelParams;
using Clock = std::chrono::steady_clock;

void Check(cudaError_t e) {
  if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
void Sync() { Check(cudaDeviceSynchronize()); }
std::string Hash(const std::string &s) {
  uint64_t h = UINT64_C(14695981039346656037);
  for (unsigned char c : s) { h ^= c; h *= UINT64_C(1099511628211); }
  std::ostringstream out; out << std::hex << h; return out.str();
}

struct Raw {
  void *p = nullptr;
  size_t bytes = 0;
  Raw() = default;
  Raw(size_t n, int value = 0) : bytes(n) {
    Check(cudaMalloc(&p, n));
    Check(cudaMemset(p, value, n));
  }
  Raw(const Raw &) = delete;
  Raw &operator=(const Raw &) = delete;
  Raw(Raw &&other) noexcept : p(other.p), bytes(other.bytes) { other.p = nullptr; }
  ~Raw() { if (p) cudaFree(p); }
  template <typename T> T *as() { return reinterpret_cast<T *>(p); }
};

struct Fixture {
  // Decoder ABI strides.  The values are deliberately larger than every
  // offset in cuda_decoder.py's 49-case fixture registry.
  static constexpr int kLanes = 8;
  static constexpr int kChannels = 16;
  static constexpr int kCols = 4096;
  static constexpr int kHashCols = 4096;
  Raw lanes, host_lanes_device, channels, main_q, degrees, arcs, acoustic, info;
  std::vector<cuda_decoder::LaneCounters> host_lanes;
  Raw aux_q, aux_info, hashmap, final_tokens, extra_cost, hist, block_sums;
  Raw state_hash, extra_local, extra_prev, arc_weights, arc_next, arc_pdf;
  Raw arc_e, arc_ne, final_costs, loglikes;
  DeviceParams p{};
  KernelParams kp{};

  explicit Fixture(bool triton_backend)
      : lanes(kLanes * sizeof(cuda_decoder::LaneCounters)),
        host_lanes_device(kLanes * sizeof(cuda_decoder::LaneCounters)),
        channels(kChannels * sizeof(cuda_decoder::ChannelCounters)),
        main_q(kLanes * kCols * sizeof(int2)),
        degrees(kLanes * kCols * sizeof(int32)),
        arcs(kLanes * kCols * sizeof(int32)),
        acoustic(kLanes * kCols * sizeof(float)),
        info(kLanes * kCols * sizeof(int32) * 2),
        aux_q(kLanes * kCols * sizeof(int2)),
        aux_info(kLanes * kCols * sizeof(int32) * 2),
        hashmap(kLanes * kHashCols * sizeof(int64_t)),
        final_tokens(kLanes * kCols * sizeof(int2)),
        extra_cost(kLanes * kCols * sizeof(float2)),
        hist(kLanes * 256 * sizeof(int32)),
        block_sums(kLanes * kCols * sizeof(int2)),
        state_hash(kLanes * kCols * sizeof(int32)),
        extra_local(kLanes * kCols * sizeof(int32)),
        extra_prev(kLanes * kCols * sizeof(int32) * 2),
        arc_weights(kCols * sizeof(float)), arc_next(kCols * sizeof(int32)),
        arc_pdf(kCols * sizeof(int32)), arc_e(kCols * sizeof(uint32_t)),
        arc_ne(kCols * sizeof(uint32_t)), final_costs(kCols * sizeof(float)),
        loglikes(kLanes * kCols * sizeof(float)) {
    p.d_lanes_counters = {lanes.as<cuda_decoder::LaneCounters>(), kLanes};
    host_lanes.resize(kLanes);
    p.h_lanes_counters = triton_backend
        ? cuda_decoder::LaneMatrixView<cuda_decoder::LaneCounters>{host_lanes.data(), kLanes}
        : cuda_decoder::LaneMatrixView<cuda_decoder::LaneCounters>{host_lanes_device.as<cuda_decoder::LaneCounters>(), kLanes};
    p.d_channels_counters = {channels.as<cuda_decoder::ChannelCounters>(), kChannels};
    p.d_main_q_state_and_cost = {main_q.as<int2>(), kCols};
    p.d_main_q_degrees_prefix_sum = {degrees.as<int32>(), kCols};
    p.d_main_q_arc_offsets = {arcs.as<int32>(), kCols};
    p.d_main_q_acoustic_cost = {acoustic.as<float>(), kCols};
    p.d_main_q_info = {info.as<cuda_decoder::InfoToken>(), kCols};
    p.d_aux_q_state_and_cost = {aux_q.as<int2>(), kCols};
    p.d_aux_q_info = {aux_info.as<cuda_decoder::InfoToken>(), kCols};
    p.d_hashmap_values = {hashmap.as<cuda_decoder::HashmapValueT>(), kHashCols};
    p.h_list_final_tokens_in_main_q = {final_tokens.as<int2>(), kCols};
    p.d_main_q_extra_and_acoustic_cost = {extra_cost.as<float2>(), kCols};
    p.d_histograms = {hist.as<int32>(), 256};
    p.d_main_q_block_sums_prefix_sum = {block_sums.as<int2>(), kCols};
    p.d_main_q_state_hash_idx = {state_hash.as<int32>(), kCols};
    p.d_main_q_extra_prev_tokens_prefix_sum = {extra_local.as<int32>(), kCols};
    p.d_main_q_n_extra_prev_tokens_local_idx = {extra_local.as<int32>(), kCols};
    p.d_main_q_extra_prev_tokens = {extra_prev.as<cuda_decoder::InfoToken>(), kCols};
    p.max_nlanes = kLanes; p.main_q_capacity = kCols; p.aux_q_capacity = kCols;
    p.d_arc_weights = arc_weights.as<float>(); p.d_arc_nextstates = arc_next.as<int32>();
    p.d_arc_pdf_ilabels = arc_pdf.as<int32>(); p.d_arc_e_offsets = arc_e.as<uint32_t>();
    p.d_arc_ne_offsets = arc_ne.as<uint32_t>(); p.d_fst_final_costs = final_costs.as<float>();
    p.nstates = kCols; p.narcs = kCols; p.nemitting_arcs = kCols;
    p.loglikes_ncols = kCols; p.default_beam = 20.f; p.lattice_beam = 10.f;
    p.init_channel_id = 0; p.init_state = 0; p.init_cost = 0.f;
    p.hashmap_capacity = kHashCols; p.max_active = kCols;
    p.adaptive_beam_static_segment = 4; p.adaptive_beam_bin_width = 1;
    p.fst_zero = 0.f; kp.nlanes_used = 1;
  }
  void Reset() {
    // Reset every mutable region outside the measured interval.  This is also
    // the state-reset evidence recorded in the JSON contract.
    Check(cudaMemset(lanes.p, 0, lanes.bytes));
    Check(cudaMemset(channels.p, 0, channels.bytes)); Check(cudaMemset(main_q.p, 0, main_q.bytes));
    Check(cudaMemset(degrees.p, 0, degrees.bytes)); Check(cudaMemset(arcs.p, 0, arcs.bytes));
    Check(cudaMemset(acoustic.p, 0, acoustic.bytes)); Check(cudaMemset(info.p, 0, info.bytes));
    Check(cudaMemset(aux_q.p, 0, aux_q.bytes)); Check(cudaMemset(aux_info.p, 0, aux_info.bytes));
    Check(cudaMemset(hashmap.p, 0, hashmap.bytes)); Check(cudaMemset(final_tokens.p, 0, final_tokens.bytes));
    Check(cudaMemset(extra_cost.p, 0, extra_cost.bytes)); Check(cudaMemset(hist.p, 0, hist.bytes));
    Check(cudaMemset(block_sums.p, 0, block_sums.bytes)); Check(cudaMemset(state_hash.p, 0, state_hash.bytes));
    Check(cudaMemset(extra_local.p, 0, extra_local.bytes)); Check(cudaMemset(extra_prev.p, 0, extra_prev.bytes));
    Check(cudaMemset(arc_weights.p, 0, arc_weights.bytes)); Check(cudaMemset(arc_next.p, 0, arc_next.bytes));
    Check(cudaMemset(arc_pdf.p, 0, arc_pdf.bytes)); Check(cudaMemset(arc_e.p, 0, arc_e.bytes));
    Check(cudaMemset(arc_ne.p, 0, arc_ne.bytes)); Check(cudaMemset(final_costs.p, 0, final_costs.bytes));
    Check(cudaMemset(loglikes.p, 0, loglikes.bytes)); Sync();
    // The emitting/reset wrappers follow the same LaneCounters ABI as the
    // production decoder and dereference the per-lane log-likelihood pointer.
    // Install valid device pointers after clearing the fixture state.
    host_lanes.assign(kLanes, cuda_decoder::LaneCounters());
    auto &host = host_lanes;
    for (int lane = 0; lane < kLanes; ++lane) {
      host[lane] = cuda_decoder::LaneCounters();
      host[lane].channel_to_compute = lane;
      host[lane].loglikelihoods = loglikes.as<float>() + lane * kCols;
      host[lane].main_q_narcs_and_end = make_int2(0, 0);
    }
    Check(cudaMemcpy(lanes.p, host.data(), host.size() * sizeof(host[0]), cudaMemcpyHostToDevice));
    Check(cudaMemcpy(host_lanes_device.p, host.data(), host.size() * sizeof(host[0]), cudaMemcpyHostToDevice));
    Sync();
  }
  void Launch(const std::string &id) {
    const dim3 one(1), block(256); cudaStream_t st = nullptr;
    // Triton wrappers that copy lane state to ``h_lanes_counters`` receive a
    // device allocation; reset/expand wrappers inspect the host mirror to
    // validate contiguous log-likelihood pointers before dispatch.
    if (id.find("compute_lane_offsets") == 0 || id.find("post_expand") == 0 ||
        id.find("post_contract") == 0 || id.find("get_best_cost_step3") == 0)
      p.h_lanes_counters.data_ = host_lanes_device.as<cuda_decoder::LaneCounters>();
    if (id.find("init_hashmap") == 0)
      cuda_decoder::InitHashmapKernel(dim3(32), block, st, p);
    else if (id.find("initialize_initial_lane") == 0)
      cuda_decoder::InitializeInitialLaneKernel(one, block, st, p);
    else if (id.find("init_decoding_on_device") == 0)
      cuda_decoder::InitDecodingOnDeviceKernel(dim3(1, 1, 1), block, st, p, kp);
    else if (id.find("load_channels_state") == 0)
      cuda_decoder::LoadChannelsStateInLanesKernel(dim3(1), block, st, p, kp);
    else if (id.find("save_channels_state") == 0)
      cuda_decoder::SaveChannelsStateFromLanesKernel(dim3(1), block, st, p, kp);
    else if (id.find("compute_lane_offsets") == 0)
      cuda_decoder::ComputeLaneOffsetsKernel(one, block, st, p, kp);
    else if (id.find("concatenate_lanes_data") == 0)
      cuda_decoder::ConcatenateLanesDataKernel<int32>(dim3(1), block, st, p, kp,
                                                       p.d_main_q_state_hash_idx,
                                                       p.d_main_q_state_hash_idx.data_,
                                                       p.d_main_q_state_hash_idx.data_);
    else if (id.find("get_best_cost_step1_step2") == 0) {
      cuda_decoder::GetBestCostStep1Kernel(dim3(1), block, st, p, kp, false);
      cuda_decoder::GetBestCostStep2Kernel(dim3(1), block, st, p, kp, false);
    } else if (id.find("get_best_cost_step3") == 0)
      cuda_decoder::GetBestCostStep3Kernel(dim3(1), block, st, p, kp);
    else if (id.find("compute_costs_histogram") == 0)
      cuda_decoder::ComputeCostsHistogramKernel(dim3(1), block, st, p, kp, false);
    else if (id.find("update_beam_using_histogram") == 0)
      cuda_decoder::UpdateBeamUsingHistogramKernel(dim3(1), block, st, p, kp, false);
    else if (id.find("clear_hashmap") == 0)
      cuda_decoder::ClearHashmapKernel(dim3(1), block, st, p, kp);
    else if (id.find("reset_for_frame") == 0)
      cuda_decoder::ResetForFrameAndEstimateCutoffKernel(dim3(1), block, st, p, kp);
    else if (id.find("post_expand_emit") == 0)
      cuda_decoder::PostExpandKernel<true>(dim3(1), block, st, p, kp);
    else if (id.find("post_expand_nonemit") == 0)
      cuda_decoder::PostExpandKernel<false>(dim3(1), block, st, p, kp);
    else if (id.find("post_contract") == 0)
      cuda_decoder::PostContractAndPreprocessKernel(dim3(1), block, st, p, kp);
    else if (id.find("nonemitting_preprocess") == 0)
      cuda_decoder::NonEmittingPreprocessAndContractKernel(dim3(1), block, st, p, kp);
    else if (id.find("fill_hashmap") == 0)
      cuda_decoder::FillHashmapWithMainQKernel(dim3(1), block, st, p, kp);
    else if (id.find("emitting_preprocess_step1") == 0)
      cuda_decoder::EmittingPreprocessAndListExtraPrevTokensStep1Kernel(dim3(1), block, st, p, kp);
    else if (id.find("emitting_preprocess_step2") == 0)
      cuda_decoder::EmittingPreprocessAndListExtraPrevTokensStep2Kernel(dim3(1), block, st, p, kp);
    else if (id.find("emitting_preprocess_step3") == 0)
      cuda_decoder::EmittingPreprocessAndListExtraPrevTokensStep3Kernel(dim3(1), block, st, p, kp);
    else if (id.find("emitting_preprocess_step4") == 0)
      cuda_decoder::EmittingPreprocessAndListExtraPrevTokensStep4Kernel(dim3(1), block, st, p, kp);
    else if (id.find("expand_arcs_emit") == 0)
      cuda_decoder::ExpandArcsKernel<true>(dim3(1), block, st, p, kp);
    else if (id.find("expand_arcs_nonemit") == 0)
      cuda_decoder::ExpandArcsKernel<false>(dim3(1), block, st, p, kp);
    else throw std::runtime_error("unknown decoder fixture: " + id);
  }
};

struct Sample {
  double ms;
  std::string checksum;
  std::string raw_output_checksum;
  std::vector<int32_t> input_projection;
  std::vector<int32_t> output_projection;
  std::vector<double> samples;
};
Sample Run(const std::string &id, int warmup, int repeat, bool triton_backend) {
  Fixture f(triton_backend);
  const std::string input = "cuda_decoder_l1_fixture_v1:" + id + ":seed=42";
  std::string reference;
  std::string raw_reference;
  std::vector<int32_t> projection_reference;
  std::vector<int32_t> input_reference;
  std::vector<double> samples;
  for (int i = 0; i < warmup + repeat; ++i) {
    f.Reset();
    std::vector<int32_t> input_projection;
    for (int lane = 0; lane < Fixture::kLanes; ++lane) {
      input_projection.push_back(lane);
      input_projection.push_back(0);
      input_projection.push_back(0);
    }
    auto start = Clock::now();
    f.Launch(id);
    Sync();
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    // The fixture checksum covers the immutable case contract and a small
    // device-output sentinel.  CUDA/Triton records can therefore prove that
    // they used the same case id and seed without timing host serialization.
    // Keep the complete lane-counter array for the native CUDA evidence.  The
    // raw digest is diagnostic only because wrappers may update padding or
    // backend-owned fields differently.  The comparable digest below is a
    // projection of the ABI fields that form the decoder queue header.
    std::vector<unsigned char> output_bytes(Fixture::kLanes * sizeof(cuda_decoder::LaneCounters));
    Check(cudaMemcpy(output_bytes.data(), f.lanes.p, output_bytes.size(), cudaMemcpyDeviceToHost));
    // LaneCounters embeds a device pointer.  Its address is intentionally
    // backend/process-specific and must not enter the cross-backend checksum.
    for (int lane = 0; lane < Fixture::kLanes; ++lane) {
      const size_t offset = lane * sizeof(cuda_decoder::LaneCounters) +
                            offsetof(cuda_decoder::LaneCounters, loglikelihoods);
      if (offset < output_bytes.size()) {
        const size_t count = std::min(sizeof(const BaseFloat *),
                                      output_bytes.size() - offset);
        std::fill(output_bytes.begin() + offset, output_bytes.begin() + offset + count, 0);
      }
    }
    std::string output_blob(reinterpret_cast<const char *>(output_bytes.data()), output_bytes.size());
    const std::string raw_checksum = Hash(output_blob);
    std::vector<int32_t> projection;
    std::string canonical_output;
    canonical_output.reserve(Fixture::kLanes * (sizeof(int32) + sizeof(int2)));
    for (int lane = 0; lane < Fixture::kLanes; ++lane) {
      const size_t base = lane * sizeof(cuda_decoder::LaneCounters);
      // channel_to_compute and main_q_narcs_and_end are the queue-header
      // fields shared by the CUDA and Triton wrappers.  Pointer, padding,
      // timing, and backend-private counters are intentionally excluded from
      // the cross-backend contract but retained in raw_output_checksum.
      const auto *channel = reinterpret_cast<const int32_t *>(output_bytes.data() + base);
      const auto *queue = reinterpret_cast<const int32_t *>(output_bytes.data() + base + offsetof(cuda_decoder::LaneCounters, main_q_narcs_and_end));
      projection.push_back(*channel);
      projection.push_back(queue[0]);
      projection.push_back(queue[1]);
      canonical_output.append(reinterpret_cast<const char *>(channel), sizeof(int32));
      canonical_output.append(reinterpret_cast<const char *>(queue), sizeof(int2));
    }
    std::string checksum = Hash(canonical_output);
    if (reference.empty()) reference = checksum;
    if (reference != checksum) throw std::runtime_error("fixture checksum changed");
    if (projection_reference.empty()) projection_reference = projection;
    if (projection_reference != projection) throw std::runtime_error("fixture output projection changed");
    if (input_reference.empty()) input_reference = input_projection;
    if (raw_reference.empty()) raw_reference = raw_checksum;
    if (i >= warmup) samples.push_back(ms);
  }
  Sample out{0.0, reference, raw_reference, input_reference, projection_reference, samples};
  for (double x : samples) out.ms += x;
  out.ms /= samples.size();
  return out;
}
}  // namespace
}  // namespace kaldi

int main(int argc, char **argv) {
  using namespace kaldi;
  try {
    std::string output, case_id; int warmup = 5, repeat = 20;
    for (int i = 1; i < argc; ++i) {
      std::string arg(argv[i]);
      if (i + 1 == argc) throw std::runtime_error("option requires a value");
      std::string value(argv[++i]);
      if (arg == "--output") output = value;
      else if (arg == "--case-id") case_id = value;
      else if (arg == "--warmup") warmup = std::stoi(value);
      else if (arg == "--repeat") repeat = std::stoi(value);
      else throw std::runtime_error("unknown option: " + arg);
    }
    if (output.empty() || case_id.empty() || warmup < 0 || repeat <= 0)
      throw std::runtime_error("--output, --case-id, --warmup and --repeat are required");
    Check(cudaSetDevice(0));
    const char *backend_env = std::getenv("KALDI_KERNEL_BACKEND");
    const std::string backend = backend_env ? backend_env : "cuda";
    if (backend != "cuda" && backend != "triton")
      throw std::runtime_error("KALDI_KERNEL_BACKEND must be cuda or triton");
    std::cerr << "KALDI_DECODER_DISPATCH backend=" << backend << " case=" << case_id << '\n';
    Sample s = Run(case_id, warmup, repeat, backend == "triton");
    std::ofstream out(output); if (!out.good()) throw std::runtime_error("cannot open output");
    out << std::setprecision(12) << "{\"schema_version\":\"1.0\",\"backend\":\"" << backend << "\","
        << "\"case_id\":\"" << case_id << "\",\"input_checksum_fnv1a64\":\""
        << Hash("cuda_decoder_l1_fixture_v1:" + case_id + ":seed=42") << "\","
        << "\"fixture_version\":\"cuda_decoder_l1_fixture_v1\",\"output_checksum_kind\":\"lane_queue_header_projection_v1\",\"input_projection_i32\":[";
    for (size_t i = 0; i < s.input_projection.size(); ++i) out << (i ? "," : "") << s.input_projection[i];
    out << "],\"output_projection_i32\":[";
    for (size_t i = 0; i < s.output_projection.size(); ++i) out << (i ? "," : "") << s.output_projection[i];
    out << "],\"output_checksum_fnv1a64\":\"" << s.checksum << "\",\"raw_output_checksum_fnv1a64\":\"" << s.raw_output_checksum << "\",\"validated\":true,"
        << "\"state_reset\":\"fresh_fixture_before_every_sample\",\"timing_boundary\":\"native_wrapper_plus_cudaDeviceSynchronize\","
        << "\"samples_ms\":[";
    for (size_t i = 0; i < s.samples.size(); ++i) out << (i ? "," : "") << s.samples[i];
    out << "],\"mean_ms\":" << s.ms << ",\"warmup\":" << warmup << ",\"repeat\":" << repeat << "}\n";
    return 0;
  } catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
}
