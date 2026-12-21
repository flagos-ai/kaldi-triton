"""Copy up to 128 independent, strided FP32 matrices in one launch.

Descriptor fields are src address, dst address, rows, cols, src stride,
dst stride (int64).  Pointer values remain device addresses throughout.
"""
import triton
import triton.language as tl


@triton.jit
def batch_copy_mats_kernel_f32(Descriptors, BLOCK: tl.constexpr,
                             DESCRIPTOR_WORDS: tl.constexpr = 6):
    matrix = tl.program_id(0)
    tile = tl.program_id(1)
    desc = Descriptors + matrix * DESCRIPTOR_WORDS
    src = tl.load(desc + 0).to(tl.pointer_type(tl.float32))
    dst = tl.load(desc + 1).to(tl.pointer_type(tl.float32))
    rows = tl.load(desc + 2).to(tl.int32)
    cols = tl.load(desc + 3).to(tl.int32)
    ldi = tl.load(desc + 4).to(tl.int32)
    ldo = tl.load(desc + 5).to(tl.int32)
    if tile * BLOCK < rows * cols:
        offsets = tile * BLOCK + tl.arange(0, BLOCK)
        row = offsets // tl.maximum(cols, 1)
        col = offsets % tl.maximum(cols, 1)
        valid = offsets < rows * cols
        values = tl.load(src + row * ldi + col, mask=valid, other=0)
        tl.store(dst + row * ldo + col, values, mask=valid)
