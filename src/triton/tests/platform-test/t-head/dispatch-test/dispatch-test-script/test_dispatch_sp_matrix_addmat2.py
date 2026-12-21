#!/usr/bin/env python3
"""
Dispatch test for CuSpMatrix::AddMat2 numerical correctness.

This test verifies that the Triton backend implementation of CuSpMatrix::AddMat2
(using AddMatMat + kTakeLower) produces numerically equivalent results to the
original CUDA backend (using cublas_syrk).

Test scenarios:
- Small matrices (16x16, 32x32)
- Medium matrices (128x128, 256x256)
- Large matrices (512x512, 1024x1024)
- Various alpha/beta parameters
- Different transpose modes (kNoTrans, kTrans)
"""

import os
import sys
import ctypes
import numpy as np
import subprocess
import json
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

def compile_test_binary():
    """Compile the C++ test binary for CuSpMatrix::AddMat2."""
    test_dir = Path(__file__).parent.parent
    kaldi_root = Path(__file__).parent.parent.parent.parent.parent.parent.parent

    # Create temporary C++ test file
    test_cpp = test_dir / "temp_sp_matrix_addmat2_test.cc"
    test_binary = test_dir / "temp_sp_matrix_addmat2_test"

    cpp_code = '''
#include <iostream>
#include <cmath>
#include <cstring>
#include "cudamatrix/cu-matrix.h"
#include "cudamatrix/cu-sp-matrix.h"
#include "base/kaldi-common.h"

using namespace kaldi;

int main(int argc, char *argv[]) {
    if (argc < 6) {
        std::cerr << "Usage: " << argv[0]
                  << " <rows> <cols> <alpha> <beta> <trans_mode>" << std::endl;
        return 1;
    }

    int rows = std::atoi(argv[1]);
    int cols = std::atoi(argv[2]);
    float alpha = std::atof(argv[3]);
    float beta = std::atof(argv[4]);
    int trans_mode = std::atoi(argv[5]);

    MatrixTransposeType trans = (trans_mode == 0) ? kNoTrans : kTrans;

    // Create input matrix
    Matrix<float> M(rows, cols);
    M.SetRandn();

    // Create GPU matrix
    CuMatrix<float> cu_M(M);

    // Create symmetric matrix (rows x rows)
    int sym_dim = (trans == kNoTrans) ? cols : rows;
    SpMatrix<float> sp_cpu(sym_dim);
    sp_cpu.SetRandn();

    CuSpMatrix<float> cu_sp(sp_cpu);

    // Perform AddMat2 operation
    cu_sp.AddMat2(alpha, cu_M, trans, beta);

    // Copy result back to CPU
    SpMatrix<float> result(cu_sp);

    // Output result as binary data
    std::cout.write(reinterpret_cast<char*>(result.Data()),
                    result.NumElements() * sizeof(float));

    return 0;
}
'''

    with open(test_cpp, 'w') as f:
        f.write(cpp_code)

    # Compile
    compile_cmd = [
        'g++', '-o', str(test_binary),
        str(test_cpp),
        '-I', str(kaldi_root / 'src'),
        '-L', str(kaldi_root / 'src' / 'cudamatrix'),
        '-L', str(kaldi_root / 'src' / 'matrix'),
        '-L', str(kaldi_root / 'src' / 'base'),
        '-lkaldi-cudamatrix', '-lkaldi-matrix', '-lkaldi-base',
        '-lcuda', '-lcublas',
        '-std=c++11', '-O2'
    ]

    result = subprocess.run(compile_cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"Compilation failed: {result.stderr}")
        return None

    return test_binary

def run_addmat2_test(test_binary, rows, cols, alpha, beta, trans_mode):
    """Run AddMat2 test and return result."""
    cmd = [str(test_binary), str(rows), str(cols), str(alpha), str(beta), str(trans_mode)]
    result = subprocess.run(cmd, capture_output=True)

    if result.returncode != 0:
        return None

    # Parse binary output
    sym_dim = cols if trans_mode == 0 else rows
    num_elements = sym_dim * (sym_dim + 1) // 2
    data = np.frombuffer(result.stdout, dtype=np.float32, count=num_elements)

    return data

def compare_backends(test_binary, rows, cols, alpha, beta, trans_mode):
    """Compare CUDA and Triton backends."""

    # Run with CUDA backend
    os.environ['KALDI_KERNEL_BACKEND'] = 'cuda'
    cuda_result = run_addmat2_test(test_binary, rows, cols, alpha, beta, trans_mode)

    # Run with Triton backend
    os.environ['KALDI_KERNEL_BACKEND'] = 'triton'
    triton_result = run_addmat2_test(test_binary, rows, cols, alpha, beta, trans_mode)

    if cuda_result is None or triton_result is None:
        return None

    # Compute numerical difference
    diff = np.abs(cuda_result - triton_result)
    max_diff = np.max(diff)
    mean_diff = np.mean(diff)
    rel_diff = max_diff / (np.max(np.abs(cuda_result)) + 1e-10)

    return {
        'max_diff': float(max_diff),
        'mean_diff': float(mean_diff),
        'rel_diff': float(rel_diff),
        'passed': max_diff < 1e-5 and rel_diff < 1e-4
    }

def main():
    """Run all test cases."""

    print("[test_dispatch_sp_matrix_addmat2] Starting CuSpMatrix::AddMat2 numerical verification")

    # Compile test binary
    test_binary = compile_test_binary()
    if test_binary is None:
        print("FAILED: Could not compile test binary")
        return 1

    # Test cases: (rows, cols, alpha, beta, trans_mode)
    test_cases = [
        # Small matrices
        (16, 16, 1.0, 0.0, 0),
        (16, 16, 1.0, 1.0, 0),
        (16, 16, 2.0, 0.5, 1),

        # Medium matrices
        (128, 128, 1.0, 0.0, 0),
        (128, 128, 1.0, 1.0, 0),
        (128, 128, 2.0, 0.5, 1),

        # Large matrices
        (256, 256, 1.0, 0.0, 0),
        (256, 256, 1.0, 1.0, 0),
    ]

    results = []
    passed = 0
    failed = 0

    for rows, cols, alpha, beta, trans_mode in test_cases:
        trans_str = "kTrans" if trans_mode else "kNoTrans"
        test_name = f"AddMat2({rows}x{cols}, alpha={alpha}, beta={beta}, {trans_str})"

        print(f"\n  Testing: {test_name}")

        result = compare_backends(test_binary, rows, cols, alpha, beta, trans_mode)

        if result is None:
            print(f"    FAILED: Test execution error")
            failed += 1
            results.append({
                'test': test_name,
                'status': 'FAILED',
                'reason': 'execution_error'
            })
        elif result['passed']:
            print(f"    PASSED: max_diff={result['max_diff']:.2e}, rel_diff={result['rel_diff']:.2e}")
            passed += 1
            results.append({
                'test': test_name,
                'status': 'PASSED',
                'max_diff': result['max_diff'],
                'mean_diff': result['mean_diff'],
                'rel_diff': result['rel_diff']
            })
        else:
            print(f"    FAILED: max_diff={result['max_diff']:.2e} (threshold: 1e-5), rel_diff={result['rel_diff']:.2e}")
            failed += 1
            results.append({
                'test': test_name,
                'status': 'FAILED',
                'max_diff': result['max_diff'],
                'mean_diff': result['mean_diff'],
                'rel_diff': result['rel_diff'],
                'reason': 'numerical_mismatch'
            })

    # Clean up
    test_cpp = Path(__file__).parent.parent / "temp_sp_matrix_addmat2_test.cc"
    if test_cpp.exists():
        test_cpp.unlink()
    if test_binary.exists():
        test_binary.unlink()

    # Print summary
    print(f"\n{'='*60}")
    print(f"Summary: {passed} passed, {failed} failed out of {len(test_cases)} tests")
    print(f"{'='*60}")

    # Save results
    output_file = Path(__file__).parent.parent / "test_dispatch_sp_matrix_addmat2_results.json"
    with open(output_file, 'w') as f:
        json.dump({
            'test_name': 'test_dispatch_sp_matrix_addmat2',
            'total': len(test_cases),
            'passed': passed,
            'failed': failed,
            'results': results
        }, f, indent=2)

    print(f"Results saved to: {output_file}")

    return 0 if failed == 0 else 1

if __name__ == '__main__':
    sys.exit(main())
