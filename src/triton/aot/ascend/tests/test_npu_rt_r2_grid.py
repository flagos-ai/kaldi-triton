"""Regression tests for generated C ABI launchers with oversized grids and CPU references.

Each of the 11 added modules executes >65535 logical tasks. Check every
output, including padding, without using the transformed JIT as an oracle.
Run after compile_npu_rt.py; optional argv[1] selects the evidence JSON.
"""
from pathlib import Path
import ctypes as ct
import gc
import json
import sys

import torch
import torch_npu  # noqa: F401

ASCEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ASCEND))
import compile_npu_rt as codegen
import npu_rt_module_specs as specs

GENERATED = ASCEND.parents[1] / 'generated'
RESULTS = []
LIBS = {}


def call(module, operation, **values):
    group, builder = next((g, b) for m, g, b in codegen.BATCH_MODULES if m == module)
    _, abis = getattr(specs, builder)()
    abi = next(a for a in abis if a.abi_name == operation)
    if module not in LIBS:
        LIBS[module] = ct.CDLL(str(GENERATED/group/('triton_'+module+'.so')))
    lib = LIBS[module]
    fn = getattr(lib, 'triton_'+operation)
    ctypes = []
    args = []
    for typ, name in abi.params:
        value = values.get(name) if name == 'stream' else values[name]
        if '*' in typ or typ == 'CUstream':
            ctypes.append(ct.c_void_p)
            args.append(value.data_ptr() if isinstance(value, torch.Tensor) else value)
        else:
            ctypes.append({'int':ct.c_int, 'int32_t':ct.c_int32, 'float':ct.c_float,
                           'bool':ct.c_bool}[typ])
            args.append(value)
    fn.argtypes = ctypes
    fn.restype = None
    torch.npu.synchronize()
    fn(*args)
    torch.npu.synchronize()


def equal(actual, expected, atol=0):
    actual = actual.cpu()
    expected = torch.as_tensor(expected, dtype=actual.dtype).expand_as(actual)
    if atol:
        assert torch.allclose(actual, expected, atol=atol, rtol=atol), float((actual-expected).abs().max())
    else:
        assert torch.equal(actual, expected), float((actual-expected).abs().max())


def npu(value):
    return torch.as_tensor(value).npu()


def lanes(count, frames):
    x = torch.zeros(count, 7, dtype=torch.int32)
    x[:, 0] = torch.arange(count)
    x[:, 3] = frames
    return x.npu()


def test_add_diag():
    rows, cols, stride = 65537, 1024, 1027
    a = torch.full((rows, stride), 99.).npu()
    a[:, :cols] = 2.
    b = torch.full((rows, stride), 3.).npu()
    v = torch.full((rows,), 4.).npu()
    call('add_diag_vec_mat', 'add_diag_vec_mat_f32', mat=a, mat2=b, vec=v,
         alpha=.5, beta=.25, rows=rows, cols=cols, mat_stride=stride,
         mat2_row_stride=stride, mat2_col_stride=1)
    equal(a[:, :cols], 6.5); equal(a[:, cols:], 99.)
    return (65537, 1, 1)


def test_grad():
    rows, cols, stride = 65537, 3, 5
    iv = torch.ones(rows, stride).npu()
    od = torch.tensor([1., 2., 3., 0., 0.]).repeat(rows, 1).npu()
    out = torch.full((rows, stride), 99.).npu(); out[:, :cols] = 0.
    call('grad_ops', 'diff_normalize_per_row_f32', id=out, iv=iv, od=od,
         rows=rows, cols=cols, id_stride=stride, iv_stride=stride,
         od_stride=stride, target_rms=1., add_log_stddev=0, in_place=0)
    equal(out[:, :cols], [-1., 0., 1.], 1e-5); equal(out[:, cols:], 99.)
    return (rows, 1, 1)


def test_training():
    rows, cols, stride = 65537, 3, 5
    a = torch.tensor([1., 4., 2., 99., 99.]).repeat(rows, 1).npu()
    value = torch.zeros(rows).npu(); idx = torch.zeros(rows, dtype=torch.int32).npu()
    call('training_ops', 'find_row_max_id_f32', mat=a, vec_val=value, vec_id=idx,
         rows=rows, cols=cols, stride=stride)
    equal(value, 4.); equal(idx, 1)
    # Every logical task increments the shared flag once. This catches lost
    # or repeated tasks in addition to checking the retained invalid values.
    dim = 65537 * 128
    v = torch.ones(dim).npu(); invalid = torch.full((dim,), -1.).npu()
    flag = torch.zeros(1, dtype=torch.int32).npu()
    call('training_ops', 'set_bias_params_f32', v=v, a=invalid,
         param_1=.05, param_2=2., param_3=1., flag=flag, dim=dim)
    equal(flag, 65537); equal(v, 1.)
    return (65537, 1, 1)


def test_trace():
    rows, cols, stride = 65537, 3, 5
    m = torch.ones(rows, stride).npu(); n = torch.full((rows, stride), 2.).npu()
    out = torch.full((rows,), 1.).npu()
    call('trace_diag', 'add_diag_mat_mat_MNT_f32', v=out, M=m, N=n,
         alpha=.5, beta=.25, rows=rows, cols=cols, M_stride=stride, N_stride=stride)
    equal(out, 3.25)
    return (rows, 1, 1)


def test_indexed():
    count = 65537
    triples = torch.zeros(count, 3, dtype=torch.int32)
    triples[:, 2] = torch.tensor(.25).view(torch.int32)
    out = torch.zeros(1, 3).npu()
    call('indexed_ops', 'matrix_add_elements_f32', data=out, rows=1, cols=1,
         stride=3, alpha=2., x_data=triples.npu(), num_elements=count)
    equal(out, [[count*.5, 0., 0.]])
    return (count, 1, 1)


def test_reduce():
    rows, cols, stride = 65537, 3, 5
    a = torch.zeros(rows, stride); a[:, :cols] = 1.
    out = torch.zeros(1).npu()
    call('reduction_ext', 'frobenius_norm_f32', result=out, mat=a.npu(),
         rows=rows, cols=cols, mat_stride=stride)
    equal(out, rows*cols)
    return (rows, 1, 1)


def test_activation():
    rows, cols, stride = 65537, 3, 5
    y = torch.full((rows, stride), .25).npu()
    e = torch.full((rows, stride), 2.).npu()
    out = torch.full((rows, stride), 99.).npu()
    call('activation_diff', 'diff_sigmoid_f32', eout=out, e=e, y=y,
         rows=rows, cols=cols, y_stride=stride, e_stride=stride, eout_stride=stride)
    equal(out[:, :cols], .375); equal(out[:, cols:], 99.)
    return (rows, 1, 1)


def test_cmvn():
    count, dim, chunk, fragments = 257, 257, 2, 4
    desc = lanes(count, chunk)
    data = torch.ones(count, chunk, dim).npu()
    stats = torch.zeros(count, dim, fragments, 2).npu()
    for start, reference in [(0, [1., 2., 0., 0.]), (2, [1., 2., 3., 4.]),
                             (4, [5., 6., 3., 4.])]:
        desc[:, 4] = start
        call('batched_cmvn', 'batched_compute_cmvn_stats_f32', lanes_data=desc,
             in_data=data, ldi=dim, stridei=chunk*dim, stats_data=stats,
             lds=dim*fragments*2, feat_dim=dim, chunk_size=chunk,
             stats_coarsening_factor=1, cmn_window=2, num_fragments=fragments,
             num_lanes=count)
        equal(stats[..., 0], reference); equal(stats[..., 1], reference)
    return (dim, count, 1)


def test_spectral():
    rows = 65537
    data = torch.tensor([2., 3., 4., 5., 6., 0.]).repeat(rows, 1).npu()
    out = torch.full((rows, 5), 99.).npu()
    for power in [True, False]:
        call('batched_spectral', 'batched_power_spectrum_f32', A_in=data,
             A_out=out, total_rows=rows, row_length=4, ldi=6, ldo=5, use_power=power)
        ref = torch.tensor([4., 41., 36.])
        equal(out[:, :3], ref if power else ref.sqrt(), 1e-5)
        equal(out[:, 3:], 99.)
    # Magnitude endpoints must retain abs() semantics without squaring a
    # large finite value. Also retain the original explicit Nyquist offset.
    for length in [4, 5]:
        special = torch.tensor([-1e20, 0., 3., 4., -2e20, -3e20]).repeat(257, 1).npu()
        dst = torch.full((257, 5), 99.).npu()
        call('batched_spectral', 'batched_power_spectrum_f32', A_in=special,
             A_out=dst, total_rows=257, row_length=length, ldi=6, ldo=5, use_power=False)
        equal(dst[:, :3], [1e20, 5., 2e20 if length == 4 else 3e20], 1e-5)
        equal(dst[:, 3:], 99.)
    from test_npu_rt_spectral_flags import test_flags
    test_flags(call)
    return (rows, 1, 1)


def test_ivector():
    count = 65537
    data = torch.arange(count, dtype=torch.float32).remainder(17).reshape(count, 1).repeat(1, 3).npu()
    out = torch.full((count, 3), 99.).npu()
    call('batched_ivector', 'batched_square_matrix_f32', feats=data, ldf=1,
         stridef=3, feats_sq=out, lds=1, strides=3,
         chunk_frames=1, num_cols=1, num_lanes=count)
    equal(out[:, :1], data[:, :1].cpu().square()); equal(out[:, 1:], 99.)
    return (1, 1, count)


def test_nnet3():
    batch, frames, dim, stride = 257, 129, 257, 260
    context = torch.full((batch, frames, stride), 99.).npu()
    data = torch.arange(frames, dtype=torch.float32).reshape(1, frames, 1).expand(batch, frames, stride).contiguous().npu()
    desc = torch.zeros(batch, 6, dtype=torch.int64)
    desc[:, 0] = torch.arange(batch); desc[:, 1] = frames
    call('batched_nnet3', 'save_context_from_batch_f32',
         d_batch_slot_assignement=desc.npu(), d_all_context_frames=context,
         d_batch_with_context=data, batch_size=batch, input_dim=dim,
         total_nnet_left_context=frames, total_nnet_right_context=0,
         total_nnet_context=frames, d_all_context_frames_channel_stride=frames*stride,
         d_all_context_frames_frame_stride=stride,
         d_batch_with_context_batch_stride=frames*stride,
         d_batch_with_context_frame_stride=stride)
    equal(context[:, :, :dim], torch.arange(frames,dtype=torch.float32).reshape(1,frames,1))
    equal(context[:, :, dim:], 99.)
    return (3, frames, batch)


def main():
    for module, fn in [('add_diag_vec_mat',test_add_diag), ('grad_ops',test_grad),
                       ('training_ops',test_training), ('trace_diag',test_trace),
                       ('indexed_ops',test_indexed), ('reduction_ext',test_reduce),
                       ('activation_diff',test_activation), ('batched_cmvn',test_cmvn),
                       ('batched_spectral',test_spectral), ('batched_ivector',test_ivector),
                       ('batched_nnet3',test_nnet3)]:
        grid = fn()
        assert grid[0]*grid[1]*grid[2] > 65535
        RESULTS.append({'module':module,'grid':grid,'full_output_and_padding_checked':True})
        print('PASS',module,'grid',grid,flush=True)
        gc.collect(); torch.npu.empty_cache()
    result = {'status':'PASS','cases':RESULTS}
    if len(sys.argv)>1: Path(sys.argv[1]).write_text(json.dumps(result,indent=2))
    print('Results: 11 passed, 0 failed')


if __name__ == '__main__': main()
