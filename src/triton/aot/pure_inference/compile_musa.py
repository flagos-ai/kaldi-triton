from pathlib import Path
import argparse
parser=argparse.ArgumentParser(description='Compile FP32 pure Triton MUSA GEMM')
parser.add_argument('--output-dir',type=Path,required=True)
args=parser.parse_args()
R=args.output_dir.resolve();T=Path(__file__).resolve().parents[2];O=R;O.mkdir(parents=True,exist_ok=True)
import sys,os,json,traceback,subprocess
sys.path[:0]=[str(R),str(T),str(T/'aot/mtt')]
os.environ['TRITON_CACHE_DIR']=str(R/'aot-cache/MUSA')
import torch,torch_musa,triton
torch.musa.set_device(0);torch.set_num_threads(1)
import compile_ivector as g
from kernels.cudafeat.gemm_pure import transpose_weight,gemm_specialized
g.OUTPUT_DIR=O
shapes=[(40,40),(200,100),(64,18),(64,192),(128,192),(128,384),(256,384),(256,2304),(256,2560),(1536,256),(160,1536),(1536,160),(256,1536),(8024,256),(220,220),(1536,220),(6024,256),(160,3072),(1536,320),(850,2550),(140,140),(1536,140)]
records=[];headers=[];launchers=[]
try:
 for N,K in shapes:
  for transpose in [True,False]:
   name=f'triton_pure_'+('transpose' if transpose else 'gemm')+f'_n{N}_k{K}'
   if transpose:
    fn=transpose_weight;constants={'N':N,'K':K,'BLOCK':1024};params=(('const float*','B'),('float*','Y'),('int','ldb'));args=('B','Y','ldb');grid=(str(triton.cdiv(N*K,1024)),'1','1');types=['*fp32','*fp32','i32'];sig=dict(zip(fn.arg_names[:3],types));ptr=(0,1)
   else:
    fn=gemm_specialized;bm,bn=(64,32) if K==220 else ((32,64) if N==1536 and K==160 else (32,32))
    constants={'N':N,'K':K,'BM':bm,'BN':bn,'BK':32,'GROUP':8,'NN':True,'EVEN_M':False}
    params=(('const float*','A'),('const float*','B'),('float*','C'),('int','M'),('int','lda'),('int','ldb'),('int','ldc'),('float','alpha'),('float','beta'))
    args=tuple(n for t,n in params);sig=dict(zip(fn.arg_names[:9],['*fp32']*3+['i32']*4+['fp32']*2));ptr=(0,1,2);grid=(f'((M+{bm-1})/{bm})*{triton.cdiv(N,bn)}','1','1')
   sig.update({k:'constexpr' for k in constants})
   spec=g.KernelSpec(name,fn,sig,constants,ptr,params,args,grid,'')
   compiled,blob,kname,threads,shared=g.compile_kernel(spec,31)
   header=g._write_bytes_header(spec,blob,kname,31,threads);headers.append(header)
   launchers.append(g._make_launcher(spec,shared));records.append({'name':name,'kernel':kname,'bytes':len(blob),'constants':constants,'shared':shared})
   print('COMPILED',name,flush=True)
 cc=['#include <musa.h>','#include <mutex>','#include <map>','#include <tuple>','#include <stdexcept>','#include <dlfcn.h>','#include <string>','#include <cstdlib>','typedef void* CUstream;','#define TRITON_MU_CHECK(x) do { if ((x)!=MUSA_SUCCESS) throw std::runtime_error("MUSA driver failure"); } while(0)']
 cc += ['#include "'+str(p)+'"' for p in headers];cc+=launchers
 cc.append(r'''
namespace {
struct Scratch { MUdeviceptr ptr=0; size_t capacity=0; };
thread_local std::map<std::pair<int,void*>,Scratch> scratch;
void* original_gemm(const char* name) { if(const char* root=std::getenv("KALDI_PURE_BASELINE_DIR")) { std::string p=std::string(root)+"/../cudafeat/triton_ivector.so"; void* h=dlopen(p.c_str(),RTLD_NOW|RTLD_LOCAL); return h ? dlsym(h,name) : nullptr; } return dlsym(RTLD_NEXT,name); }
}
extern "C" void triton_matmul_nt_t_f32_init() { using F=void(*)(); static F f=(F)original_gemm("triton_matmul_nt_t_f32_init"); if(!f) throw std::runtime_error("missing original Triton GEMM init"); f(); }
extern "C" void triton_matmul_nt_t_f32(const float* A,const float* B,float* C,int M,int N,int K,int lda,int ldb,int ldc,float alpha,float beta,void* stream) {
 if(M<=0 || N<=0 || K<=0) return;
 if(lda>=K && ldb>=K && ldc>=N) {
  int dev=0; TRITON_MU_CHECK(muCtxGetDevice(&dev));
  auto &s=scratch[std::make_pair(dev,stream)]; size_t bytes=(size_t)N*K*sizeof(float);
  if(s.capacity<bytes) { if(s.ptr) { TRITON_MU_CHECK(muStreamSynchronize((MUstream)stream)); TRITON_MU_CHECK(muMemFree(s.ptr)); } TRITON_MU_CHECK(muMemAlloc(&s.ptr,bytes)); s.capacity=bytes; }
  float* temp=(float*)s.ptr;
''')
 for N,K in shapes:
  cc.append(f'if(N=={N} && K=={K}) {{ triton_pure_transpose_n{N}_k{K}(B,temp,ldb,stream); triton_pure_gemm_n{N}_k{K}(A,temp,C,M,lda,N,ldc,alpha,beta,stream); return; }}')
 cc.append(r'''
 }
 using F=void(*)(const float*,const float*,float*,int,int,int,int,int,int,float,float,void*);
 static F old=(F)original_gemm("triton_matmul_nt_t_f32"); if(!old) throw std::runtime_error("missing original Triton GEMM");
 old(A,B,C,M,N,K,lda,ldb,ldc,alpha,beta,stream);
}
''')
 source=O/'pure_gemm.cc';source.write_text('\n'.join(cc))
 cmd=['g++','-O2','-std=c++17','-shared','-fPIC','-I/usr/local/musa/include',str(source),'-L/usr/local/musa/lib','-lmusa','-ldl','-Wl,-rpath,/usr/local/musa/lib','-o',str(O/'triton_pure_gemm.so')]
 p=subprocess.run(cmd,capture_output=True,text=True);assert p.returncode==0,p.stderr
 deps=subprocess.check_output(['ldd',str(O/'triton_pure_gemm.so')],text=True);assert 'mublas' not in deps.lower()
 (R/'musa-build.json').write_text(json.dumps({'status':'PASS','kernels':records,'dependencies':deps},indent=2))
except BaseException:
 (R/'musa-build.json').write_text(json.dumps({'status':'FAIL','error':traceback.format_exc(),'kernels':records},indent=2));raise
