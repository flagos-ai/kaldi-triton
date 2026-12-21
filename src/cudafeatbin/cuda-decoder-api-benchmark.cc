// L2 real CudaDecoder API flow; same executable and inputs for both backends.
#ifdef __IS_HIP_COMPILE__
// Hygon/DTK: kaldi's hipify.h (pulled in via the cudamatrix headers below)
// macro-remaps cudaDeviceSynchronize and the nvtxRange* calls onto HIP and
// roctx, mirroring the __IS_HIP_COMPILE__ branch of cudamatrix/cu-common.h.
#include <hip/hip_runtime_api.h>
#include <roctracer/roctx.h>
#else
#include <cuda_runtime_api.h>
#include <nvtx3/nvToolsExt.h>
#endif
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include "base/kaldi-common.h"
#include "cudadecoder/cuda-decoder.h"
#include "cudadecoder/cuda-fst.h"
#include "cudamatrix/cu-device.h"
#include "cudamatrix/cu-kernel-backend.h"
#include "cudamatrix/cu-matrix.h"
#include "fst/fstlib.h"
#include "lat/kaldi-lattice.h"

extern "C" int KaldiCudaDecoderRuntimeDispatchVersion();
namespace kaldi {
namespace {
using cuda_decoder::CudaDecoder;
using cuda_decoder::CudaDecoderConfig;
using cuda_decoder::CudaFst;
using Clock = std::chrono::steady_clock;
struct Range {
  explicit Range(const char *s) { nvtxRangePushA(s); }
  ~Range() { nvtxRangePop(); }
};
void Sync() { CU_SAFE_CALL(cudaDeviceSynchronize()); }
double Ms(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
std::string Hash(const std::string &s) {
  uint64_t h = UINT64_C(14695981039346656037);
  for (unsigned char c : s) { h ^= c; h *= UINT64_C(1099511628211); }
  std::ostringstream out; out << std::hex << h; return out.str();
}
// Layered branching+merging FST: each frame has two epsilon branches and two
// emitting arcs. Dyadic weights and unique winners avoid ambiguous tie paths.
fst::StdVectorFst MakeGraph(int frames, int pdfs) {
  fst::StdVectorFst graph;
  for (int i = 0; i <= 3 * frames; ++i) graph.AddState();
  graph.SetStart(0);
  for (int f = 0; f < frames; ++f) {
    int label = 1 + f % (pdfs - 1), st = 3 * f;
    graph.AddArc(st, fst::StdArc(0, 0, .125f, st + 1));
    graph.AddArc(st, fst::StdArc(0, 0, .5f, st + 2));
    graph.AddArc(st + 1, fst::StdArc(label, 100 + f, .25f, st + 3));
    graph.AddArc(st + 2, fst::StdArc(label, 100 + f, .75f, st + 3));
  }
  graph.SetFinal(3 * frames, .125f);
  return graph;
}
std::string CanonicalInput(const fst::StdVectorFst &graph,
                           const Matrix<BaseFloat> &likes) {
  std::ostringstream s; s << std::setprecision(9);
  for (int st = 0; st < graph.NumStates(); ++st) {
    s << "s:" << st << ':' << graph.Final(st).Value() << ';';
    for (fst::ArcIterator<fst::StdVectorFst> it(graph, st); !it.Done(); it.Next()) {
      const auto &a = it.Value();
      s << a.ilabel << ',' << a.olabel << ',' << a.weight.Value() << ',' << a.nextstate << ';';
    }
  }
  for (int r = 0; r < likes.NumRows(); ++r)
    for (int c = 0; c < likes.NumCols(); ++c) s << likes(r, c) << ',';
  return s.str();
}
std::string CanonicalBest(const std::vector<Lattice> &paths, int frames) {
  std::ostringstream out; out << std::setprecision(9);
  for (size_t channel = 0; channel < paths.size(); ++channel) {
    const auto &path = paths[channel];
    KALDI_ASSERT(path.Start() != fst::kNoStateId);
    int st = path.Start(), word = 0, traversed = 0;
    out << "channel:" << channel << ';';
    while (true) {
      ++traversed;  // KALDI_ASSERT may evaluate its condition twice.
      KALDI_ASSERT(traversed <= path.NumStates());
      const auto final = path.Final(st);
      if (final != LatticeWeight::Zero()) {
        out << "final:" << final.Value1() << ',' << final.Value2() << ';';
        break;
      }
      KALDI_ASSERT(path.NumArcs(st) == 1);
      fst::ArcIterator<Lattice> iter(path, st);
      const auto a = iter.Value();
      if (a.olabel) { KALDI_ASSERT(a.olabel == 100 + word); ++word; }
      KALDI_ASSERT(std::isfinite(a.weight.Value1()) && std::isfinite(a.weight.Value2()));
      out << a.ilabel << ',' << a.olabel << ',' << a.weight.Value1() << ',' << a.weight.Value2() << ';';
      st = a.nextstate;
    }
    KALDI_ASSERT(word == frames);
  }
  return out.str();
}
struct Sample { double ms; std::string canonical; };
Sample Run(const std::string &mode, const CudaFst &fst,
           const CudaDecoderConfig &cfg, const CuMatrix<BaseFloat> &likes,
           int frames, int lanes) {
  // Fresh state for EVERY warmup/repeat; construction and input upload are
  // outside all three timing windows. No Python or CPU-reference denominator.
  CudaDecoder decoder(fst, cfg, lanes, lanes);
  std::vector<int32> channels(lanes);
  std::vector<std::pair<int32, const BaseFloat *>> assignments(lanes);
  std::vector<Lattice> paths(lanes);
  std::vector<Lattice *> out(lanes);
  for (int c = 0; c < lanes; ++c) { channels[c] = c; out[c] = &paths[c]; }
  Sync();
  auto start = Clock::now();
  {
    Range r("L2::InitDecoding"); decoder.InitDecoding(channels);
  }
  if (mode == "AdvanceDecoding_sequence") { Sync(); start = Clock::now(); }
  {
    Range r("L2::AdvanceDecoding_sequence");
    for (int f = 0; f < frames; ++f) {
      for (int c = 0; c < lanes; ++c)
        assignments[c] = {c, likes.Data() + (f * lanes + c) * likes.Stride()};
      decoder.AdvanceDecoding(assignments);
    }
  }
  double elapsed = 0;
  if (mode == "AdvanceDecoding_sequence") { Sync(); elapsed = Ms(start); }
  if (mode == "GetBestPath_after_AdvanceDecoding") { Sync(); start = Clock::now(); }
  {
    Range r("L2::GetBestPath"); decoder.GetBestPath(channels, out, true);
  }
  Sync();  // covers compute_st_, copy_st_, and default stream before stopping
  if (mode != "AdvanceDecoding_sequence") elapsed = Ms(start);
  for (int c = 0; c < lanes; ++c) KALDI_ASSERT(decoder.NumFramesDecoded(c) == frames);
  // Validation + serialization deliberately outside timed region for ALL modes.
  return {elapsed, CanonicalBest(paths, frames)};
}
}  // namespace
}  // namespace kaldi

int main(int argc, char **argv) {
  using namespace kaldi;
  try {
    std::string output;
    int warmup = 5, repeat = 20, frames = 50, lanes = 1, pdfs = 32;
    for (int i = 1; i < argc; ++i) {
      std::string arg(argv[i]);
      if (i + 1 == argc) throw std::runtime_error("option requires a value");
      std::string v(argv[++i]);
      if (arg == "--output") output = v;
      else if (arg == "--warmup") warmup = std::stoi(v);
      else if (arg == "--repeat") repeat = std::stoi(v);
      else if (arg == "--frames") frames = std::stoi(v);
      else if (arg == "--lanes") lanes = std::stoi(v);
      else throw std::runtime_error("unknown option: " + arg);
    }
    KALDI_ASSERT(!output.empty() && warmup >= 0 && repeat > 0 && frames > 0 && lanes > 0);
    const char *env = std::getenv("KALDI_KERNEL_BACKEND");
    KALDI_ASSERT(env && (std::string(env) == "cuda" || std::string(env) == "triton"));
    std::string backend(env);
    KALDI_ASSERT(KaldiCudaDecoderRuntimeDispatchVersion() == 1);
    CuDevice::Instantiate().SelectGpuId("yes");
    KALDI_ASSERT(CuDevice::Instantiate().Enabled());
    auto graph = MakeGraph(frames, pdfs);
    Matrix<BaseFloat> cpu_likes(frames * lanes, pdfs);
    for (int r = 0; r < cpu_likes.NumRows(); ++r)
      for (int p = 0; p < pdfs; ++p) cpu_likes(r, p) = -((r * 7 + p * 3) % 31) / 16.f;
    const auto input = CanonicalInput(graph, cpu_likes);
    CuMatrix<BaseFloat> likes(cpu_likes);
    cuda_decoder::CudaFst cuda_fst(graph);
    cuda_decoder::CudaDecoderConfig config;
    config.default_beam = 20.f; config.lattice_beam = 10.f;
    config.max_active = 256; config.main_q_capacity = 2048; config.aux_q_capacity = 4096;
    config.ComputeConfig();
    std::ofstream out(output); KALDI_ASSERT(out.good());
    out << std::setprecision(12)
        << "{\"schema_version\":\"2.0\",\"backend\":\"" << backend
        << "\",\"dispatch_version\":1,\"warmup\":" << warmup << ",\"repeat\":" << repeat
        << ",\"input\":{\"fixture\":\"layered_branch_merge_v1\",\"seed\":42,\"frames\":" << frames
        << ",\"lanes\":" << lanes << ",\"pdfs\":" << pdfs << ",\"fst_states\":" << graph.NumStates()
        << ",\"fst_arcs\":" << frames * 4 << ",\"input_checksum_fnv1a64\":\"" << Hash(input)
        << "\"},\"state_reset\":\"fresh_CudaDecoder_per_sample\","
        << "\"clock\":\"steady_clock_with_cudaDeviceSynchronize\","
        << "\"excluded\":[\"FST construction/upload\",\"likelihood upload\",\"decoder construction/destruction\",\"output validation\"],"
        << "\"workloads\":[\n";
    const std::vector<std::string> modes = {"AdvanceDecoding_sequence", "GetBestPath_after_AdvanceDecoding", "FullDecoderFlow"};
    for (size_t m = 0; m < modes.size(); ++m) {
      // Canonical output is scoped to a workload.  Advance-only timing and
      // GetBestPath/FullDecoderFlow have different measured API boundaries.
      std::string reference;
      out << (m ? "," : "") << "{\"workload\":\"" << modes[m] << "\",\"samples\":[\n";
      for (int i = 0; i < warmup + repeat; ++i) {
        Sample s;
        { Range r(modes[m].c_str()); s = Run(modes[m], cuda_fst, config, likes, frames, lanes); }
        if (reference.empty()) reference = s.canonical;
        KALDI_ASSERT(reference == s.canonical);
        out << (i ? "," : "") << "{\"iteration\":" << i << ",\"warmup\":" << (i < warmup ? "true" : "false")
            << ",\"latency_ms\":" << s.ms << ",\"output_checksum_fnv1a64\":\"" << Hash(s.canonical)
            << "\",\"canonical_best_path\":\"" << s.canonical << "\",\"validated\":true}\n";
        out.flush();
      }
      out << "]}";
    }
    out << "]}\n";
    return 0;
  } catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
}
