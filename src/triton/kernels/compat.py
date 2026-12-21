"""Small compatibility helpers for shared Triton kernels."""

import triton


def kaldi_jit(*jit_args, **jit_kwargs):
    """
    Wrap ``triton.jit`` so shared kernels can request optional kwargs such as
    ``do_not_specialize`` while still importing on backends that do not support
    them.
    """

    if jit_args and callable(jit_args[0]) and len(jit_args) == 1 and not jit_kwargs:
        return triton.jit(jit_args[0])

    def decorator(fn):
        try:
            return triton.jit(*jit_args, **jit_kwargs)(fn)
        except TypeError:
            return triton.jit(fn)

    return decorator
