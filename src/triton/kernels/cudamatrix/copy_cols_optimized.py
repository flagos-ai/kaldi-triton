"""Device-only CopyCols for NPU/MLU; negative indices produce exact zeros.

Load a contiguous source row and gather within the local vector, rather than
issuing a small indirect global-memory tile for every 16x16 output region.
The public C ABI and all other copy/index operators are unchanged.
"""
import triton
import triton.language as tl


@triton.jit
def copy_cols_dense_kernel_f32(dst, src, index, rows, cols, ds, ss,
                               BS: tl.constexpr, BD: tl.constexpr):
    c = tl.program_id(1) * BD + tl.arange(0, BD)
    ix = tl.load(index + c, mask=c < cols, other=-1)
    # Masking a load alone must not form an address before the allocation.
    safe = tl.maximum(ix, 0)
    s = tl.arange(0, BS)
    for r in range(tl.program_id(0), rows, tl.num_programs(0)):
        dense = tl.load(src + r.to(tl.int64) * ss + s, mask=s < ss, other=0.0)
        values = tl.gather(dense, safe, axis=0)
        values = tl.where(ix >= 0, values, 0.0)
        tl.store(dst + r.to(tl.int64) * ds + c, values, mask=c < cols)


@triton.jit
def copy_cols_bounded_kernel_f32(dst, src, index, rows, cols, ds, ss,
                                 BM: tl.constexpr, BN: tl.constexpr):
    # Unusually wide source rows use a bounded grid instead of allocating an
    # unbounded on-chip row vector. Indirect loads retain their validity mask.
    n = tl.cdiv(cols, BN)
    total = tl.cdiv(rows, BM) * n
    for tile in range(tl.program_id(0), total, tl.num_programs(0)):
        r = (tile // n) * BM + tl.arange(0, BM)
        c = (tile % n) * BN + tl.arange(0, BN)
        ix = tl.load(index + c, mask=c < cols, other=-1)
        safe = tl.maximum(ix, 0)
        values = tl.load(src + r.to(tl.int64)[:, None] * ss + safe[None, :],
                         mask=(r[:, None] < rows) & (c[None, :] < cols) &
                              (ix[None, :] >= 0), other=0.0)
        tl.store(dst + r.to(tl.int64)[:, None] * ds + c, values,
                 mask=(r[:, None] < rows) & (c[None, :] < cols))


def launch_copy_cols(dst, src, index, rows, cols, ds, ss):
    if rows <= 0 or cols <= 0:
        return
    if rows * cols < 8192:
        from kernels.cudamatrix.copy_ops import copy_cols_kernel_f32
        copy_cols_kernel_f32[(triton.cdiv(rows, 16), triton.cdiv(cols, 16))](
            dst, src, index, rows, cols, ds, ss, BLOCK_M=16, BLOCK_N=16)
        return
    # Explicit logical-task mapping adds local buffers on Ascend. Keep its
    # widest-row variant within the device's UB budget.
    bd = 1024 if cols <= 1024 or (dst.device.type == 'npu' and ss > 8192) else 4096
    column_tiles = triton.cdiv(cols, bd)
    if ss <= 16384 and column_tiles <= 65535:
        programs = 32 if dst.device.type == 'npu' or ss > 4096 else 128
        row_programs = min(rows, programs, 65535 // column_tiles)
        copy_cols_dense_kernel_f32[(row_programs, column_tiles)](
            dst, src, index, rows, cols, ds, ss,
            BS=triton.next_power_of_2(ss), BD=bd)
    else:
        copy_cols_bounded_kernel_f32[(128,)](
            dst, src, index, rows, cols, ds, ss, BM=16, BN=16)


@triton.jit
def copy_cols_dense_s256_n1024(dst, src, index, rows, cols, ds, ss):
    copy_cols_dense_kernel_f32(dst, src, index, rows, cols, ds, ss, BS=256, BD=1024)


@triton.jit
def copy_cols_dense_s256_n4096(dst, src, index, rows, cols, ds, ss):
    copy_cols_dense_kernel_f32(dst, src, index, rows, cols, ds, ss, BS=256, BD=4096)


@triton.jit
def copy_cols_dense_s512_n1024(dst, src, index, rows, cols, ds, ss):
    copy_cols_dense_kernel_f32(dst, src, index, rows, cols, ds, ss, BS=512, BD=1024)


@triton.jit
def copy_cols_dense_s512_n4096(dst, src, index, rows, cols, ds, ss):
    copy_cols_dense_kernel_f32(dst, src, index, rows, cols, ds, ss, BS=512, BD=4096)


@triton.jit
def copy_cols_dense_s1024_n1024(dst, src, index, rows, cols, ds, ss):
    copy_cols_dense_kernel_f32(dst, src, index, rows, cols, ds, ss, BS=1024, BD=1024)


@triton.jit
def copy_cols_dense_s1024_n4096(dst, src, index, rows, cols, ds, ss):
    copy_cols_dense_kernel_f32(dst, src, index, rows, cols, ds, ss, BS=1024, BD=4096)


@triton.jit
def copy_cols_dense_s2048_n1024(dst, src, index, rows, cols, ds, ss):
    copy_cols_dense_kernel_f32(dst, src, index, rows, cols, ds, ss, BS=2048, BD=1024)


@triton.jit
def copy_cols_dense_s2048_n4096(dst, src, index, rows, cols, ds, ss):
    copy_cols_dense_kernel_f32(dst, src, index, rows, cols, ds, ss, BS=2048, BD=4096)


@triton.jit
def copy_cols_dense_s4096_n1024(dst, src, index, rows, cols, ds, ss):
    copy_cols_dense_kernel_f32(dst, src, index, rows, cols, ds, ss, BS=4096, BD=1024)


@triton.jit
def copy_cols_dense_s4096_n4096(dst, src, index, rows, cols, ds, ss):
    copy_cols_dense_kernel_f32(dst, src, index, rows, cols, ds, ss, BS=4096, BD=4096)


@triton.jit
def copy_cols_dense_s8192_n1024(dst, src, index, rows, cols, ds, ss):
    copy_cols_dense_kernel_f32(dst, src, index, rows, cols, ds, ss, BS=8192, BD=1024)


@triton.jit
def copy_cols_dense_s8192_n4096(dst, src, index, rows, cols, ds, ss):
    copy_cols_dense_kernel_f32(dst, src, index, rows, cols, ds, ss, BS=8192, BD=4096)


@triton.jit
def copy_cols_dense_s16384_n1024(dst, src, index, rows, cols, ds, ss):
    copy_cols_dense_kernel_f32(dst, src, index, rows, cols, ds, ss, BS=16384, BD=1024)


@triton.jit
def copy_cols_dense_s16384_n4096(dst, src, index, rows, cols, ds, ss):
    copy_cols_dense_kernel_f32(dst, src, index, rows, cols, ds, ss, BS=16384, BD=4096)
