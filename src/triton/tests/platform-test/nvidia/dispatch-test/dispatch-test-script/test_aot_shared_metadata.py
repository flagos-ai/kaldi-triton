"""CPU-only regression for NVIDIA AOT shared-memory launch contracts."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

AOT = Path(__file__).resolve().parents[5] / 'aot' / 'nvidia'


def load_generator(name):
    spec = importlib.util.spec_from_file_location(name, AOT / f'compile_{name}.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize('name', ['reduction', 'softmax', 'reduction_ext',
                                 'activation_diff', 'training_ops'])
@pytest.mark.parametrize('shared', [0, 16, 1088, 4096])
def test_extract_preserves_shared_bytes(name, shared):
    mod = load_generator(name)
    compiled = SimpleNamespace(asm={'ptx': '.visible .entry test_kernel() {}'},
                               metadata=SimpleNamespace(num_warps=4, shared=shared))
    jit = SimpleNamespace(cache={0: {'key': compiled}})
    result = mod.extract_ptx(jit)
    assert result[1:3] == ('test_kernel', 128)
    assert result[-1] == shared


@pytest.mark.parametrize('name,launcher', [
    ('activation_diff', 'launcher_2d_3ptr'),
    ('activation_diff', 'launcher_group_pnorm'),
    ('activation_diff', 'launcher_group_max'),
    ('reduction_ext', 'launcher_frobenius'),
    ('reduction_ext', 'launcher_mat_cols_mode'),
    ('reduction_ext', 'launcher_mat_rows_mode'),
    ('reduction_ext', 'launcher_group_mode'),
    ('reduction_ext', 'launcher_vec_mode'),
])
def test_launcher_uses_metadata(name, launcher):
    mod = load_generator(name)
    cc = getattr(mod, launcher)('test_fn', 'kTestPTX', 'TEST_KERNEL_NAME', 128, 1088)
    assert '128, 1, 1, 1088, stream, _args' in cc


@pytest.mark.parametrize('name', ['reduction', 'training_ops'])
def test_generic_launcher_uses_metadata(name):
    mod = load_generator(name)
    cc = mod.make_launcher('test_fn', 'kTestPTX', 'test_kernel', 128,
                           [('float*', 'x')], ['x'], ('1', '1', '1'), 16)
    assert '128, 1, 1, 16, stream, _args' in cc
