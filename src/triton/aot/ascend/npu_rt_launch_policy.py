"""Explicit logical-task loops for independently tiled npu_rt kernels.

The installed automatic blockify path repeats the first tile in an inplace
scaling regression. Disable that pass and generate an explicit strided loop.
Keep an audited scope; the state-machine decoder, early-return kernels and
custom host ABIs retain their original protocol and reject oversized grids.
"""
import os
import ast
import hashlib
from pathlib import Path
from contextlib import contextmanager

INDEPENDENT_MODULES = frozenset({
    'kernels.cudamatrix.copy_cols_optimized',
    'kernels.cudamatrix.elementwise_unary',
    'kernels.cudamatrix.elementwise_binary',
    'kernels.cudamatrix.fused_ops',
    'kernels.cudamatrix.copy_ops',
    'kernels.cudamatrix.vec_rowcol',
    # These math kernels partition outputs by program ID, or use atomic
    # reductions; there is no in-kernel wait for another program. Inter-kernel
    # dependencies remain ordered by the existing per-call stream sync.
    'kernels.cudamatrix.softmax_norm',
    'kernels.cudamatrix.reduction',
    'kernels.cudamatrix.compress',
    'kernels.cudamatrix.mat_copy_ext',
    'kernels.cudamatrix.batch_copy_npu',
    'kernels.cudamatrix.sparse_ops',
    'kernels.cudamatrix.vec_seq_ops',
    'kernels.cudafeat.cmvn',
    'kernels.cudafeat.spectral',
    # These kernels use disjoint outputs or atomic reductions initialized by the
    # caller before launch. No program spins on another program's progress.
    'kernels.cudamatrix.add_diag_vec_mat',
    'kernels.cudamatrix.grad_ops',
    'kernels.cudamatrix.training_ops',
    'kernels.cudamatrix.trace_and_diag',
    'kernels.cudamatrix.indexed_ops',
    'kernels.cudamatrix.reduction_ext',
    'kernels.cudamatrix.activation_diff',
    # Lane/channel buffers are disjoint under the existing ABI contract:
    # one active lane (or batch slot) per channel. A task's sequential frame
    # loop stays inside the logical-task loop; inter-kernel sync is unchanged.
    'kernels.cudafeat.batched_cmvn',
    'kernels.cudafeat.batched_spectral',
    'kernels.cudafeat.batched_ivector',
    'kernels.cudadecoder.batched_nnet3',
})
INDEPENDENT_GEMMS = frozenset({'matmul_nt_t_kernel', 'matmul_t_nt_kernel',
                               # Shape-specialized sibling of
                               # matmul_nt_t_kernel with grouped tiling.
                               # It MUST be mapped like the generic variant:
                               # the triton_matmul_nt_t_f32 ABI emits one args
                               # struct, and the explicit logical-task loop is
                               # what adds the three trailing grid arguments to
                               # it. Mapping also keeps every launch under the
                               # unmapped 65535-block ceiling.
                               'matmul_nt_t_grouped_kernel'})


def supports_block_mapping(jit_fn):
    module = jit_fn.__module__
    if jit_fn.__name__.startswith('copy_col_from_mat_'):
        return False  # custom host ABI; keep its original argument layout
    return (module in INDEPENDENT_MODULES or
            (module == 'npu_rt_safe_kernels' and
             jit_fn.__name__ == 'batched_power_spectrum_kernel_f32') or
            (module == 'kernels.cudafeat.ivector' and
             jit_fn.__name__ in INDEPENDENT_GEMMS))


@contextmanager
def compilation_mapping_policy(jit_fn, enabled=None):
    if enabled is None:
        enabled = supports_block_mapping(jit_fn)
    names = ['TRITON_ALL_BLOCKS_PARALLEL', 'TRITON_CACHE_DIR']
    previous = {name: os.environ.get(name) for name in names}
    # Installed auto-blockify repeats the first tile for some inplace kernels.
    # Use our explicit logical-task loop, never the backend's automatic pass.
    os.environ[names[0]] = '0'
    # Prevent reuse of binaries compiled before compile/launch mapping parity
    # was introduced. Each function has a fixed policy within this cache.
    cache = previous[names[1]] or os.path.expanduser('~/.triton/cache')
    os.environ[names[1]] = os.path.join(cache, 'kaldi-npu-rt-explicit-loop-v3')
    try:
        yield enabled
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def logical_task_kernel(jit_fn, output_dir):
    """Preserve math body; replace program IDs with one-to-one logical IDs.

    Add three runtime grid arguments. The compiler's implicit grid is the
    physical launch grid; the explicit arguments retain the caller's grid.
    Kernels with early returns or dynamic program-id axes stay unmapped.
    """
    if not supports_block_mapping(jit_fn):
        return jit_fn, ()
    tree = ast.parse(jit_fn.src)
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef))
    if any(isinstance(n, ast.Return) for n in ast.walk(node)):
        return jit_fn, ()
    import triton
    names = ['_kaldi_rt_grid_x', '_kaldi_rt_grid_y', '_kaldi_rt_grid_z']
    indices = tuple(range(len(node.args.args), len(node.args.args) + 3))
    for name in names:
        node.args.args.append(ast.arg(arg=name))
    class IDs(ast.NodeTransformer):
        def visit_Call(self, call):
            if (isinstance(call.func, ast.Attribute) and
                isinstance(call.func.value, ast.Name) and
                call.func.value.id == 'tl' and
                call.func.attr in ('program_id', 'num_programs')):
                axis = call.args[0] if call.args else next(k.value for k in call.keywords if k.arg == 'axis')
                if not isinstance(axis, ast.Constant) or axis.value not in (0, 1, 2):
                    raise ValueError('dynamic program-id axis is unsupported')
                if call.func.attr == 'num_programs':
                    expr = names[axis.value]
                else:
                    expr = [
                        '(_kaldi_rt_pid % _kaldi_rt_grid_x).to(tl.int32)',
                        '((_kaldi_rt_pid // _kaldi_rt_grid_x) % _kaldi_rt_grid_y).to(tl.int32)',
                        '(_kaldi_rt_pid // _kaldi_rt_grid_x // _kaldi_rt_grid_y).to(tl.int32)',
                    ][axis.value]
                return ast.copy_location(ast.parse(expr,mode='eval').body,call)
            return self.generic_visit(call)
    doc=[]
    if node.body and isinstance(node.body[0],ast.Expr) and isinstance(node.body[0].value,ast.Constant) and isinstance(node.body[0].value.value,str):
        doc=[node.body.pop(0)]
    try:
        body=[IDs().visit(n) for n in node.body]
    except ValueError:
        return jit_fn, ()
    loop=ast.parse('for _kaldi_rt_pid in tl.range(tl.program_id(0).to(tl.int64), _kaldi_rt_grid_x.to(tl.int64) * _kaldi_rt_grid_y.to(tl.int64) * _kaldi_rt_grid_z.to(tl.int64), tl.num_programs(0).to(tl.int64)):\n    pass').body[0]
    loop.body=body;node.body=doc+[loop]
    runtime=[a.arg for a in node.args.args if not (a.annotation and ast.unparse(a.annotation).endswith('constexpr'))]
    node.decorator_list=[ast.parse('triton.jit(do_not_specialize='+repr(runtime)+')',mode='eval').body]
    ast.fix_missing_locations(tree)
    source=ast.unparse(tree)+'\n'
    path=Path(output_dir)/'logical-task-sources'/('loop-'+hashlib.sha256(source.encode()).hexdigest()+'.py')
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(source)
    namespace=dict(jit_fn.fn.__globals__);namespace['triton']=triton
    exec(compile(source,str(path),'exec'),namespace)
    kernel=namespace[node.name]
    class Launcher:
        __module__=jit_fn.__module__
        __name__=jit_fn.__name__
        @property
        def cache(self):return kernel.cache
        @property
        def arg_names(self):return kernel.arg_names
        def __getitem__(self,grid):
            def launch(*args,**kwargs):
                logical=grid(kwargs) if callable(grid) else grid
                logical=tuple(logical)+(1,)*(3-len(logical))
                kwargs.update(dict(zip(names,logical)))
                return kernel[(min(20,logical[0]*logical[1]*logical[2]),1,1)](*args,**kwargs)
            return launch
    return Launcher(),indices
