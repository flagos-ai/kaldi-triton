"""Persistent, layout-specialized Triton inference operations (FP32)."""
import triton
import triton.language as tl

@triton.jit(do_not_specialize=['rows'])
def dense_tile_bn(X, S, B, Y, rows, C: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    NC: tl.constexpr = tl.cdiv(C, BN)
    for tile in range(tl.program_id(0), tl.cdiv(rows, BM) * NC, tl.num_programs(0)):
        r = (tile // NC) * BM + tl.arange(0, BM)
        col = (tile % NC) * BN + tl.arange(0, BN)
        mask = (r[:, None] < rows) & (col[None, :] < C)
        scale = tl.load(S + col, col < C, other=1.)
        bias = tl.load(B + col, col < C, other=0.)
        x = tl.load(X + r[:, None] * C + col[None, :], mask, other=0.)
        tl.store(Y + r[:, None] * C + col[None, :], x * scale[None, :] + bias[None, :], mask)


@triton.jit(do_not_specialize=['rows', 'alpha', 'beta'])
def dense_broadcast(X, V, Y, rows, alpha, beta,
                    C: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, COPY: tl.constexpr):
    NC: tl.constexpr = tl.cdiv(C, BN)
    for tile in range(tl.program_id(0), tl.cdiv(rows, BM) * NC, tl.num_programs(0)):
        r = (tile // NC) * BM + tl.arange(0, BM)
        col = (tile % NC) * BN + tl.arange(0, BN)
        mask = (r[:, None] < rows) & (col[None, :] < C)
        v = tl.load(V + col, col < C, other=0.)
        if COPY:
            z = tl.broadcast_to(v[None, :], (BM, BN))
        else:
            x = tl.load(X + r[:, None] * C + col[None, :], mask, other=0.)
            z = alpha * v[None, :] + beta * x
        tl.store(Y + r[:, None] * C + col[None, :], z, mask)


@triton.jit(do_not_specialize=['rows', 'scalar', 'alpha', 'beta'])
def dense_element(X, V, Y, rows, scalar, alpha, beta,
                  C: tl.constexpr, BLOCK: tl.constexpr, OP: tl.constexpr):
    lane = tl.arange(0, BLOCK)
    for tile in range(tl.program_id(0), tl.cdiv(rows * C, BLOCK), tl.num_programs(0)):
        i = tile * BLOCK + lane
        valid = i < rows * C
        if OP == 0:
            z = tl.load(X + i, valid, other=0.) * scalar
        elif OP == 1:
            x = tl.load(X + i, valid, other=0.)
            z = tl.where(x > scalar, x, scalar)
        elif OP == 2:
            x = tl.load(X + i, valid, other=0.)
            y = tl.load(Y + i, valid, other=0.)
            z = alpha * x + beta * y
        elif OP == 3:
            z = tl.load(V + i % C, valid, other=0.)
        else:
            x = tl.load(X + i, valid, other=0.)
            v = tl.load(V + i % C, valid, other=0.)
            z = alpha * v + beta * x
        tl.store(Y + i, z, valid)


@triton.jit(do_not_specialize=['rows', 'scalar', 'alpha', 'beta'])
def dense_element_exact_floor(X, V, Y, rows, scalar, alpha, beta,
                  C: tl.constexpr, BLOCK: tl.constexpr, OP: tl.constexpr):
    lane = tl.arange(0, BLOCK)
    for tile in range(tl.program_id(0), tl.cdiv(rows * C, BLOCK), tl.num_programs(0)):
        i = tile * BLOCK + lane
        valid = i < rows * C
        if OP == 0:
            z = tl.load(X + i, valid, other=0.) * scalar
        elif OP == 1:
            x = tl.load(X + i, valid, other=0.)
            # Integer selection prevents a backend max rewrite from retaining
            # -0 when Kaldi's comparison selects a +0 floor.
            bits = tl.where(x > scalar, x.to(tl.int32, bitcast=True),
                            scalar.to(tl.int32, bitcast=True))
            z = bits.to(tl.float32, bitcast=True)
        elif OP == 2:
            x = tl.load(X + i, valid, other=0.)
            y = tl.load(Y + i, valid, other=0.)
            z = alpha * x + beta * y
        elif OP == 3:
            z = tl.load(V + i % C, valid, other=0.)
        else:
            x = tl.load(X + i, valid, other=0.)
            v = tl.load(V + i % C, valid, other=0.)
            z = alpha * v + beta * x
        tl.store(Y + i, z, valid)
