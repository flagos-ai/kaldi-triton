"""Optional native FP32 fast paths; unsupported cases keep the Triton ABI path."""
from pathlib import Path
import os,re
ROOT=Path(__file__).resolve().parent
NAMES={'scale_f32':'TryScale','floor_f32':'TryFloor','add_mat_f32':'TryAddMat','add_vec_to_rows_f32':'TryBroadcast','copy_rows_from_vec_f32':'TryCopyRowsFromVec'}
def mlu_native_available(home):
    home=Path(home)
    if os.getenv('KALDI_DISABLE_NATIVE_INFERENCE'):return False
    header=home/'include/cnnl.h'
    return (header.is_file() and (home/'lib64/libcnnl.so').exists()
            and all(s in header.read_text(errors='replace') for s in
                    ['cnnlSetActivationDescAttr','cnnlSyncBatchNormElemt']))
def npu_native_available(home):
    home=Path(home)
    return (not os.getenv('KALDI_DISABLE_NATIVE_INFERENCE') and
            all((home/'include/aclnnop'/h).exists() for h in
                ['aclnn_addcmul.h','aclnn_nan_to_num.h','aclnn_expand.h']) and
            any((home/d/'libopapi.so').exists() for d in ['lib64','aarch64-linux/lib64']))
def npu_preamble():
    p=(ROOT/'ascend/npu_native_element.h').as_posix()
    return '\n#ifdef KALDI_NPU_NATIVE_INFERENCE\n#include "'+p+'"\n#endif\n'
def npu_dispatch(spec):
    name=spec.abi_name
    if name=='scale_bias_f32':fn='kaldi_npu_scale_bias_native::Try'
    elif name in NAMES:fn='kaldi_npu_native_element::'+NAMES[name]
    else:return ''
    args=', '.join(n for _,n in spec.params)
    return '\n#ifdef KALDI_NPU_NATIVE_INFERENCE\n  if ('+fn+'('+args+')) return;\n#endif\n'
def attach_mlu(source):
    # Only match ABI definitions, never declarations or generated kernel names.
    pattern=r'(extern "C" void triton_(\w+)\(([^)]*)\)\s*\{)'
    def inject(m):
        name=m[2]
        if name=='scale_bias_f32':fn='kaldi_mlu_native_scale_bias::TryScaleBias'
        elif name in NAMES:fn='kaldi_mlu_native_element::'+NAMES[name]
        else:return m[1]
        args=', '.join(re.search(r'(\w+)\s*$',p.strip())[1] for p in m[3].split(','))
        return m[1]+'\n#ifdef KALDI_MLU_NATIVE_INFERENCE\n  if ('+fn+'('+args+')) return;\n#endif\n'
    source=re.sub(pattern,inject,source)
    includes='\n#ifdef KALDI_MLU_NATIVE_INFERENCE\n'
    for f in ['mlu_native_element.h','mlu_native_scale_bias.h']:
        includes+='#include "'+(ROOT/'cambricon'/f).as_posix()+'"\n'
    return includes+'#endif\n'+source

def attach_musa(source):
    pattern=r'(extern "C" void triton_matmul_nt_t_f32\(([^)]*)\)\s*\{)'
    def inject(m):
        args=', '.join(re.search(r'(\w+)\s*$',p.strip())[1] for p in m[2].split(','))
        return m[1]+'\n#ifdef KALDI_MUSA_NATIVE_GEMM\n  if (kaldi_musa_native_gemm::Try('+args+')) return;\n#endif\n'
    source,count=re.subn(pattern,inject,source)
    if count!=1:raise ValueError('Expected exactly one MUSA GEMM ABI definition')
    header=(ROOT/'mtt/musa_native_gemm.h').as_posix()
    return ('\n#if defined(__has_include)\n#if __has_include(<mublas.h>)\n'
            '#define KALDI_MUSA_NATIVE_GEMM 1\n#include "'+header+'"\n#endif\n#endif\n'+source)
