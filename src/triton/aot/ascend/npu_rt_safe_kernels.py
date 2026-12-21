"""NPU-runtime-only lowerings; keep shared CUDA/JIT kernel sources unchanged."""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['row_length', 'ldi', 'ldo'])
def batched_power_spectrum_kernel_f32(
    A_in_ptr, A_out_ptr, row_length, ldi, ldo,
    use_power: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    half = row_length // 2
    src = A_in_ptr + row * ldi
    dst = A_out_ptr + row * ldo
    # A single masked vector store includes both endpoints. The original
    # mixed scalar/vector stores to the same output row lose writes on the
    # installed Ascend backend, including without logical-task mapping.
    for start in range(0, half + 1, BLOCK):
        index = start + tl.arange(0, BLOCK)
        valid = index <= half
        # The Nyquist source is explicitly row_length, including the edge
        # cases accepted by the original ABI.
        offset = tl.where(index == half, row_length, 2 * index)
        real = tl.load(src + offset, mask=valid, other=0.)
        interior = valid & (index > 0) & (index < half)
        imag = tl.load(src + 2 * index + 1, mask=interior, other=0.)
        value = real * real + imag * imag
        if not use_power:
            # Preserve abs() at the real endpoints: sqrt(real*real) can
            # overflow/underflow even when abs(real) is representable.
            value = tl.where(interior, tl.sqrt(value), tl.abs(real))
        tl.store(dst + index, value, mask=valid)


def runtime_kernel(jit_fn):
    if (jit_fn.__module__ == 'kernels.cudafeat.batched_spectral' and
            jit_fn.__name__ == 'batched_power_spectrum_kernel_f32'):
        return batched_power_spectrum_kernel_f32
    return jit_fn
