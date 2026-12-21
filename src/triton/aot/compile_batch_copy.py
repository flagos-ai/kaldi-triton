"""Build the native device batch-copy AOT module on the selected platform."""
from pathlib import Path
import argparse,importlib.util,json,os,subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser()
parser.add_argument('--platform',required=True,choices=['nvidia','ascend','hygon','mtt','cambricon','t-head'])
parser.add_argument('--sm',default=None)
parser.add_argument('--arch',default=None)
args=parser.parse_args()
P={'nvidia':'A800','ascend':'NPU','hygon':'DCU','mtt':'MUSA','cambricon':'MLU','t-head':'PPU'}[args.platform]
sys.path.insert(0,str(ROOT))
OUT=ROOT/'generated/cudamatrix/batch_copy';OUT.mkdir(parents=True,exist_ok=True)
def module(path,name):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m
if P in ('A800','NPU'):
 import torch
 from kernels.cudamatrix.batch_copy import batch_copy_mats_kernel_f32 as kernel
 if P=='NPU':
  import torch_npu
  from kernels.cudamatrix.batch_copy_npu import batch_copy_mats_kernel_f32 as kernel
  sys.path.insert(0,str(ROOT/'aot/ascend'))
  import compile_npu_rt as g
  from npu_rt_module_specs import build_batch_copy_specs
  variants,abis=build_batch_copy_specs()
  g.build_module('batch_copy',variants,abis,g.ffts_supported())
 else:
  p=ROOT/'aot/nvidia/compile_mat_copy_ext.py';s=importlib.util.spec_from_file_location('aotcopy',p);g=importlib.util.module_from_spec(s);s.loader.exec_module(g)
  a=torch.randn(3,32,device='cuda');b=torch.zeros_like(a)
  d=torch.tensor([[a.data_ptr()+i*128,b.data_ptr()+i*128,1,32,32,32] for i in range(3)],dtype=torch.int64,device='cuda')
  kernel[(3,1)](d,BLOCK=256);torch.cuda.synchronize()
  ptx,name,threads,nparams,shared=g.extract_ptx(kernel);assert nparams==1
  out=ROOT/'generated/cudamatrix';out.mkdir(parents=True,exist_ok=True)
  (out/'batch_copy.ptx').write_text(ptx)
  cc=out/'triton_batch_copy.cc';so=out/'triton_batch_copy.so'
  cc.write_text('''#include <cuda.h>
 #include <cstdint>
 #include <cstdio>
 #include <cstdlib>
 #include <mutex>
 static void check(CUresult e){if(e!=CUDA_SUCCESS){const char* s=nullptr;cuGetErrorString(e,&s);fprintf(stderr,"batch-copy CUDA error: %s\\n",s);abort();}}
 static std::once_flag once;static CUmodule mod;static CUfunction fn;
 extern "C" void triton_batch_copy_device_f32_init(){}
 extern "C" void triton_batch_copy_device_f32(const int64_t* desc,int count,int tiles,void* stream){
  if(count<=0||tiles<=0)return;
  std::call_once(once,[]{check(cuModuleLoadData(&mod,PTX));check(cuModuleGetFunction(&fn,mod,KNAME));});
  void* args[]={&desc};check(cuLaunchKernel(fn,count,tiles,1,NTHREADS,1,1,SHARED,(CUstream)stream,args,nullptr));
 }
 '''.replace('PTX',json.dumps(ptx)).replace('KNAME',json.dumps(name)).replace('NTHREADS',str(threads)).replace('SHARED',str(shared)))
  subprocess.run(['g++','-shared','-fPIC','-O2','-std=c++17','-I/usr/local/cuda/include',str(cc),'-o',str(so),'-L/usr/local/cuda/lib64/stubs','-lcuda','-pthread','-Wl,-soname,triton_batch_copy.so'],check=True)

 record={'platform':P,'status':'ready'}
elif P in ('DCU','MUSA'):
 from kernels.cudamatrix.batch_copy import batch_copy_mats_kernel_f32 as kernel
 tag='hygon' if P=='DCU' else 'mtt';g=module(ROOT/'aot'/tag/'compile_mat_copy_ext.py','batchcopy_codegen')
 kw=dict(c_name='triton_batch_copy_device_f32',jit_fn=kernel,signature={'Descriptors':'*i64','BLOCK':'constexpr','DESCRIPTOR_WORDS':'constexpr'},constants={'BLOCK':256,'DESCRIPTOR_WORDS':8},ptr_indices=(0,),params=(('const int64_t*','desc'),('int','count'),('int','tiles')),args=('desc',),grid=('count','tiles','1'),decl='void triton_batch_copy_device_f32(const int64_t*,int,int,CUstream);')
 if P=='DCU':kw['warmup']=None
 spec=g.KernelSpec(**kw);arch=(args.arch or 'gfx936') if P=='DCU' else int(args.arch or args.sm or 31)
 compiled,binary,name,threads,shared=g.compile_kernel(spec,arch)
 g.OUTPUT_DIR=OUT
 if P=='DCU':
  header=g._write_bytes_header(spec,binary,name,arch,threads,shared);g._write_combined_header((spec,));cc=g._write_combined_launcher([header],(spec,),{spec.c_name:shared})
  os.environ.setdefault('DTKROOT',os.environ.get('ROCM_PATH','/opt/dtk-26.04.rc4'));build=g.build_shared_object(cc,OUT.parent/'triton_batch_copy.so');assert build['returncode']==0,build
 else:
  header=g._write_bytes_header(spec,binary,name,arch,threads);g._write_combined_header((spec,));cc=g._write_combined_launcher((spec,),[header],{spec.c_name:shared})
  sdk=Path(os.environ.get('MUSA_HOME','/opt/musa-sdk/musa_toolkits_4.3.6'))
  cmd=['g++','-shared','-fPIC','-O2','-std=c++17','-I'+str(sdk/'include'),str(cc),'-L'+str(sdk/'lib'),'-lmusa','-pthread','-o',str(OUT.parent/'triton_batch_copy.so')]
  cc.write_text('#include <cstdint>\n'+cc.read_text());subprocess.run(cmd,check=True);build={'argv':cmd,'returncode':0}
 for stage,data in compiled.asm.items():
  f=OUT/('batch_copy.'+stage);f.write_bytes(data) if isinstance(data,bytes) else f.write_text(str(data))
 record={'platform':P,'kernel':name,'threads':threads,'shared':shared,'arch':arch,'build':build}
elif P=='MLU':
 g=module(ROOT/'aot/cambricon/compile_elementwise.py','batchcopy_codegen');env=g._build_env();stage=OUT
 spec=g.KernelSpec('batch_copy_mats_kernel_f32','batch_copy_mats_kernel_f32_dev',ROOT/'kernels/cudamatrix/batch_copy.py','*i64,256,8')
 rec=g._compile_kernel(spec=spec,stage_dir=stage,arch=(args.arch or ('mtp_'+args.sm if args.sm else 'mtp_592')),num_warps=4,num_stages=0,python_executable=Path(sys.executable),env=env)
 assert rec['status']=='ready',rec
 source='''#include <cnrt.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include "batch_copy_mats_kernel_f32.h"
extern "C" void triton_batch_copy_device_f32_init(){}
extern "C" void triton_batch_copy_device_f32(const int64_t*desc,int count,int tiles,void*stream){
 if(count<=0||tiles<=0)return;
 cnrtDim3_t dim={(unsigned)count,(unsigned)tiles,1};
 auto status=batch_copy_mats_kernel_f32((cnrtQueue_t)stream,&dim,const_cast<int64_t*>(desc));
 if(static_cast<int>(status)!=0){fprintf(stderr,"batch-copy CNRT launch failed %d\\n",int(status));abort();}
}
'''
 launcher=g._compile_launcher_object(source_text=source,stage_dir=stage,object_name='batch_copy_launcher',env=env);assert launcher['status']=='ready',launcher
 result=g._link_shared_object(output_so=OUT.parent/'triton_batch_copy.so',object_paths=[stage/'batch_copy_mats_kernel_f32.o',stage/'batch_copy_launcher.o'],env=env);assert result['status']=='ready',result
 record={'platform':P,'kernel':rec,'launcher':launcher,'build':result}
elif P=='PPU':
 sdk=Path(os.environ.get('T_HEAD_CUDA_PATH','/usr/local/PPU_SDK/CUDA_SDK'))
 os.environ.setdefault('PPU_SDK',str(sdk.parent))
 os.environ.setdefault('CUDA_PATH',str(sdk))
 os.environ.setdefault('CUDA_HOME',str(sdk))
 os.environ['PATH']=str(sdk/'bin')+':'+os.environ.get('PATH','')
 os.environ['LD_LIBRARY_PATH']=':'.join([str(sdk/'lib64'),str(sdk/'lib'),os.environ.get('LD_LIBRARY_PATH','')])
 import triton
 from triton.compiler import ASTSource
 from triton.backends.compiler import GPUTarget
 from kernels.cudamatrix.batch_copy import batch_copy_mats_kernel_f32 as kernel
 compiled=triton.compile(ASTSource(fn=kernel,signature={'Descriptors':'*i64'},constants={'BLOCK':256,'DESCRIPTOR_WORDS':8}),target=GPUTarget('cuda',80,32),options={'num_warps':4,'num_stages':1})
 binary=compiled.asm['cubin'];name=compiled.metadata.name;threads=compiled.metadata.num_warps*32;shared=compiled.metadata.shared
 (OUT/'batch_copy.cubin').write_bytes(binary)
 cc=OUT/'batch_copy_launcher.cc';so=OUT.parent/'triton_batch_copy.so'
 cc.write_text('''#include <cuda.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
static const unsigned char binary[]={BINARY};
static std::once_flag once;static CUmodule mod;static CUfunction fn;
static void check(CUresult e){if(e!=CUDA_SUCCESS){const char*s=nullptr;cuGetErrorString(e,&s);fprintf(stderr,"PPU batch-copy error %d: %s\\n",int(e),s?s:"unknown");abort();}}
extern "C" void triton_batch_copy_device_f32_init(){}
extern "C" void triton_batch_copy_device_f32(const int64_t*desc,int count,int tiles,void*stream){
 if(count<=0||tiles<=0)return;
 std::call_once(once,[]{check(cuModuleLoadData(&mod,binary));check(cuModuleGetFunction(&fn,mod,KNAME));});
 void*args[]={&desc};check(cuLaunchKernel(fn,count,tiles,1,NTHREADS,1,1,SHARED,(CUstream)stream,args,nullptr));
}
'''.replace('BINARY',','.join(map(str,binary))).replace('KNAME',json.dumps(name)).replace('NTHREADS',str(threads)).replace('SHARED',str(shared)))
 cmd=['g++','-shared','-fPIC','-O2','-std=c++17','-I'+str(sdk/'include'),str(cc),'-L'+str(sdk/'lib64'),'-lcuda','-pthread','-o',str(so)];subprocess.run(cmd,check=True)
 record={'platform':P,'kernel':name,'threads':threads,'shared':shared,'build':cmd}
else:raise ValueError(P)
(OUT/'manifest.json').write_text(json.dumps(record,indent=2))
print('BATCH_COPY_AOT_PASS',args.platform,flush=True)
