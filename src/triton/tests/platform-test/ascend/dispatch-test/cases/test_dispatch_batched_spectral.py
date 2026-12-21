#!/usr/bin/env python3
"""Integration tests for batched_spectral."""
import sys
import torch
import torch_npu
from pathlib import Path

ROOT = Path(__file__).parents[7]
TRITON_ROOT = ROOT / "src" / "triton"
sys.path.insert(0, str(TRITON_ROOT))

print("Integration Tests: batched_spectral Dispatch Layer")
print("=" * 60)

manifest_path = TRITON_ROOT / "generated" / "cudafeat" / "triton_batched_spectral_npu_rt.json"
if not manifest_path.exists():
    print(f"FAIL: manifest not found at {manifest_path}")
    sys.exit(1)
print(f"PASS: Manifest found: {manifest_path.name}")

# Test kernel execution through the shared wrapper. This is the real validation
# path for batched_spectral today; do not treat missing artifacts as soft pass.
try:
    from kernels.cudafeat.batched_spectral import batched_power_spectrum
    torch.manual_seed(42)
    A_in = torch.randn(2, 258, dtype=torch.float32, device='npu')
    A_out = torch.zeros(2, 129, dtype=torch.float32, device='npu')
    batched_power_spectrum(A_in, A_out, 256, 258, 129, use_power=True)
    torch.npu.synchronize()
    print("PASS: Kernel execution passed")
except Exception as e:
    print(f"FAIL: Kernel execution failed: {e}")
    sys.exit(1)

print("=" * 60)
print("Integration tests completed")
print("Results: 1/1 passed, 0 failed")
sys.exit(0)
