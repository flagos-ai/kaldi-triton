"""Ascend batched copy: preserve the existing 16x16 rectangular access."""
import triton
import triton.language as tl

@triton.jit
def batch_copy_mats_kernel_f32(Descriptors,BLOCK_M:tl.constexpr,BLOCK_N:tl.constexpr):
    matrix=tl.program_id(0)
    tile=tl.program_id(1)
    desc=Descriptors+matrix*8
    src=tl.load(desc).to(tl.pointer_type(tl.float32))
    dst=tl.load(desc+1).to(tl.pointer_type(tl.float32))
    rows=tl.load(desc+2).to(tl.int32)
    cols=tl.load(desc+3).to(tl.int32)
    ldi=tl.load(desc+4).to(tl.int32)
    ldo=tl.load(desc+5).to(tl.int32)
    if (rows>0)&(cols>0):
        tiles_c=tl.cdiv(cols,BLOCK_N)
        if tile<tl.cdiv(rows,BLOCK_M)*tiles_c:
            r=(tile//tiles_c)*BLOCK_M+tl.arange(0,BLOCK_M)
            c=(tile%tiles_c)*BLOCK_N+tl.arange(0,BLOCK_N)
            mask=(r[:,None]<rows)&(c[None,:]<cols)
            value=tl.load(src+r[:,None]*ldi+c[None,:],mask=mask,other=0)
            tl.store(dst+r[:,None]*ldo+c[None,:],value,mask=mask)
