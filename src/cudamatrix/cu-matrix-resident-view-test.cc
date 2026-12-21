// Tests shared host/device authority through packed and reshaped views.
#include "cudamatrix/cu-matrix.h"
#include "cudamatrix/cu-device.h"
#include "util/common-utils.h"

int main(int argc, char* argv[]) {
  using namespace kaldi;
  ParseOptions po("Verify resident reshape/prefix aliasing\n");
  std::string use_gpu = "optional";
  po.Register("use-gpu", &use_gpu, "yes/no/optional");
  po.Read(argc, argv);
#if KALDI_HAS_ACCELERATOR
  CuDevice::Instantiate().SelectGpuId(use_gpu);
  const bool accelerator = CuDevice::Instantiate().Enabled();
#else
  const bool accelerator = false;
#endif
  Matrix<BaseFloat> input(6, 8), observed(6, 8);
  for (int r = 0; r < 6; ++r)
    for (int c = 0; c < 8; ++c) input(r, c) = r * 8 + c;
  // ContiguousReshape()/PackedPrefixView() reinterpret the row-major buffer as
  // one packed block, so the owner must actually be packed.  CUDA-compatible
  // builds (including t-head) allocate with MallocPitch by default, whose pitch
  // is driver-aligned (e.g. 8 columns -> 64-float stride); request packed rows
  // explicitly instead of relying on the platform's default allocation.
  CuMatrix<BaseFloat> parent(6, 8, kUndefined, kStrideEqualNumCols);
  parent.CopyFromMat(input);
  KALDI_ASSERT(parent.Stride() == parent.NumCols());
  parent.Scale(2.0);
  // This view must see the new device values without downloading to host.
  auto reshaped = parent.ContiguousReshape(12, 4);
  reshaped.Add(1.0);
  parent.CopyToMat(&observed);
  for (int r = 0; r < 6; ++r)
    for (int c = 0; c < 8; ++c)
      KALDI_ASSERT(observed(r, c) == 2 * input(r, c) + 1);
  // A packed prefix overwrites only its own region; the parent's remainder
  // and dimensions are retained. Nested writes share the same dirty state.
  auto prefix = parent.PackedPrefixView(3, 8);
  prefix.Set(7.0);
  auto nested = prefix.ContiguousReshape(6, 4);
  nested.Scale(-1.0);
  parent.CopyToMat(&observed);
  KALDI_ASSERT(parent.NumRows() == 6 && parent.NumCols() == 8);
  for (int r = 0; r < 6; ++r)
    for (int c = 0; c < 8; ++c)
      KALDI_ASSERT(observed(r, c) == (r < 3 ? -7.0 : 2 * input(r, c) + 1));
  CuMatrix<BaseFloat> empty;
  auto zero = empty.ContiguousReshape(0, 0);
  KALDI_ASSERT(zero.NumRows() == 0 && zero.NumCols() == 0);
  std::cout << "PASS resident reshape/prefix/nested authority; accelerator="
            << accelerator << std::endl;
  return 0;
}
