"""Opt-in, model-shaped inference fixtures; the legacy full suite is unchanged.

Selected by the scoped manifest, not by a global replacement of DEFAULT cases.
Frames are representative chunk sizes, NOT runtime-traced nnet matrix rows.
"""
from dataclasses import replace, asdict
import os

MODULES = frozenset({'ivector', 'elementwise', 'vec_rowcol', 'softmax_norm', 'lstm', 'batched_nnet3', 'cuda_decoder'})
ACTIVATIONS = ((50, 850), (50, 1536), (50, 256), (150, 1024))
BIAS = ((50,315),(50,850),(50,3072),(50,220),(50,1536),(50,160),(50,256),(50,6024),
        (150,300),(150,1024),(150,4096),(150,512),(150,6360))
LOGSOFTMAX = ((50,3072),(50,6024),(150,6360))


def enabled():
    return os.environ.get('KALDI_PERF_SCOPE') == 'asr-test'


def specs(module, operator):
    all_specs = operator.DEFAULT_CASE_SPECS
    if not enabled():
        return all_specs
    if module not in MODULES:
        raise ValueError(f'{module} outside asr-test scope')
    if module == 'ivector':
        return tuple(s for s in all_specs if s.case_id.startswith('asr_'))
    if module == 'lstm':
        return tuple(s for s in all_specs if s.case_id == 'forward_f32_mgb2')
    plans = {
        'elementwise': (('heaviside', ACTIVATIONS), ('mul', ACTIVATIONS)),
        'vec_rowcol': (('add_vec_to_rows', BIAS), ('mul_cols_vec', ACTIVATIONS)),
        'softmax_norm': (('normalize_per_row', ACTIVATIONS), ('log_softmax', LOGSOFTMAX)),
    }
    if module in plans:
        result = []
        for op, shapes in plans[module]:
            base = next(s for s in all_specs if s.op == op)
            for rows, cols in shapes:
                fields = {'rows': rows, 'cols': cols,
                    'case_id': f'asr_{op}_{rows}x{cols}',
                    'description': f'asr representative {op} {rows}x{cols}'}
                for name in base.__dataclass_fields__:
                    if name == 'stride' or name.endswith('_stride'):
                        fields[name] = None
                if module == 'vec_rowcol':
                    fields.update(alpha=1., beta=1.)
                result.append(replace(base, **fields))
        return tuple(result)
    if module == 'batched_nnet3':
        # Supplemental structured GPU-decoder fixtures, not actual asr-test
        # nnet3-latgen-faster-batch runtime coverage (its search is CPU).
        result = []
        for model, frames, dim in [('aishell',50,43),('librispeech',50,40),('mgb2',150,40)]:
            for op in ['build_batch_with_context','build_batch_with_context_context_flush','save_context_from_batch']:
                base = next(s for s in all_specs if s.op == op)
                params = dict(base.params)
                params.update(input_dim=dim, ivector_dim=100, max_frames=frames+params['total_context'])
                if op == 'build_batch_with_context':
                    params['slot_cfgs'] = tuple(dict(c, n_new_frames=frames) for c in params['slot_cfgs'])
                result.append(replace(base, params=params, case_id=f'asr_{model}_{op}',
                    description=f'supplemental GPU decoder {model} chunk={frames} feature_dim={dim}'))
        return tuple(result)
    if module == 'cuda_decoder':
        # The generated decoder helper is part of the checked-in Triton
        # Python package.  Keep both fill-hashmap fixtures in the scoped
        # matrix; an import/runtime problem is a real correctness failure,
        # not a reason to silently remove a case from measurement.
        return all_specs
    return all_specs


def workload(spec):
    return asdict(spec)


def omitted_case_ids(module: str, operator) -> tuple[str, ...]:
    """Compatibility hook for the runner's case-list output.

    No decoder cases are intentionally omitted.  The hook remains so older
    callers can continue to inspect the manifest without special-casing the
    revised scope.
    """
    return ()
