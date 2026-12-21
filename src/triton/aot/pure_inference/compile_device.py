"""AOT-build selected pure-Triton inference kernels, keep original ABI fallback."""
from pathlib import Path
import argparse
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output-dir',type=Path,required=True)
parser.add_argument('--platform',choices=['MLU','NPU'],required=True)
args=parser.parse_args()
R=args.output_dir.resolve();P=args.platform;T=Path(__file__).resolve().parents[2];O=R;O.mkdir(parents=True,exist_ok=True)
import sys,os,json,traceback,subprocess
sys.path[:0]=[str(R),str(T),str(T/'aot/ascend' if P=='NPU' else T/'aot/cambricon')]
os.environ['TRITON_CACHE_DIR']=str(R/'aot-cache'/P);os.environ['TRITON_ALL_BLOCKS_PARALLEL']='0'
os.environ['KALDI_DISABLE_NATIVE_INFERENCE']='1'
import torch,triton
if P=='NPU':import torch_npu;api=torch.npu;dev='npu'
else:import torch_mlu;api=torch.mlu;dev='mlu'
api.set_device(0);torch.set_num_threads(1)
from kernels.cudamatrix.inference_vector import dense_tile_bn,dense_broadcast,dense_element,dense_element_exact_floor
columns=[40,64,128,160,200,256,850,1536,6024,8024]
cores=40 if P=='NPU' else 128
cases=[]
for c in columns:
 bn=min(triton.next_power_of_2(c),256);bm=min(64,4096//bn)
 cases.append({'name':f'bn{c}','fn':dense_tile_bn,'constants':{5:c,6:bm,7:bn},'signature':{0:'*fp32',1:'*fp32',2:'*fp32',3:'*fp32',4:'i32'},'kind':'bn','cols':c})
 for copy in [True,False]:
  cases.append({'name':('copy' if copy else 'bias')+str(c),'fn':dense_broadcast,'constants':{6:c,7:bm,8:bn,9:copy},'signature':{0:'*fp32',1:'*fp32',2:'*fp32',3:'i32',4:'fp32',5:'fp32'},'kind':'broadcast','cols':c})
for op in range(3):
 cases.append({'name':f'element{op}','fn':(dense_element_exact_floor if P=='MLU' and op==1 else dense_element),'constants':{7:1,8:4096,9:op},'signature':{0:'*fp32',1:'*fp32',2:'*fp32',3:'i32',4:'fp32',5:'fp32',6:'fp32'},'kind':'element'})

def parameter(case):
 if case['kind']=='bn':return [('float*','x'),('float*','s'),('float*','b'),('float*','y'),('int','rows')]
 if case['kind']=='broadcast':return [('float*','x'),('float*','v'),('float*','y'),('int','rows'),('float','alpha'),('float','beta')]
 return [('float*','x'),('float*','v'),('float*','y'),('int','n'),('float','scalar'),('float','alpha'),('float','beta')]

def bridge():
 s=['#include <dlfcn.h>','#include <stdexcept>','#include <cstdlib>','#include <string>',r'''namespace { template<class T> T fallback(const char* n) { void* p=nullptr; if(const char* root=std::getenv("KALDI_PURE_BASELINE_DIR")) { std::string name(n); const char* module=name.find("scale_bias")!=std::string::npos ? "fused_ops" : name.find("copy_rows_from_vec")!=std::string::npos ? "copy_ops" : name.find("add_vec_to_rows")!=std::string::npos ? "vec_rowcol" : "elementwise"; std::string path=std::string(root)+"/triton_"+module+".so"; void* h=dlopen(path.c_str(),RTLD_NOW|RTLD_LOCAL); if(h) p=dlsym(h,n); } else p=dlsym(RTLD_NEXT,n); if(!p) throw std::runtime_error(n); return reinterpret_cast<T>(p); } }''']
 for name in ['scale','floor','add_mat','scale_bias','copy_rows_from_vec','add_vec_to_rows']:
  s.append('extern "C" void triton_'+name+'_f32_init() { using F=void(*)(); static F old=fallback<F>("triton_'+name+'_f32_init"); old(); }')
 def wrap(name,decl,condition,select,args,oldargs):
  s.append('extern "C" void triton_'+name+'_f32('+decl+') { if(rows<=0 || cols<=0) return; if('+condition+') { '+select+' } using F=void(*)('+','.join(t for t,n in decls[name])+'); static F old=fallback<F>("triton_'+name+'_f32"); old('+oldargs+'); }')
 decls={
  'scale':[('float*','x'),('int','rows'),('int','cols'),('int','stride'),('float','value'),('void*','stream')],
  'floor':[('float*','y'),('const float*','x'),('int','rows'),('int','cols'),('int','ys'),('int','xs'),('float','value'),('void*','stream')],
  'add_mat':[('float*','y'),('const float*','x'),('int','rows'),('int','cols'),('int','ys'),('int','xs'),('float','alpha'),('int','trans'),('void*','stream')],
  'scale_bias':[('const float*','x'),('const float*','s'),('const float*','b'),('float*','y'),('int','rows'),('int','cols'),('int','xs'),('int','ys'),('int','vs'),('void*','stream')],
  'copy_rows_from_vec':[('float*','y'),('const float*','v'),('int','rows'),('int','cols'),('int','stride'),('void*','stream')],
  'add_vec_to_rows':[('float*','y'),('const float*','v'),('float','alpha'),('float','beta'),('int','rows'),('int','cols'),('int','stride'),('void*','stream')],
 }
 for name,params in decls.items():
  decl=','.join(t+' '+n for t,n in params);oldargs=','.join(n for t,n in params)
  if name in ['scale','floor','add_mat']:
   condition=('stride==cols' if name=='scale' else 'xs==cols && ys==cols')+(' && trans==0' if name=='add_mat' else '')+' && (long long)rows*cols<2147483647LL'
   op={'scale':0,'floor':1,'add_mat':2}[name]
   args={'scale':'x,x,x,rows*cols,value,1.f,1.f,stream','floor':'const_cast<float*>(x),y,y,rows*cols,value,1.f,1.f,stream','add_mat':'const_cast<float*>(x),y,y,rows*cols,0.f,alpha,1.f,stream'}[name]
   sel=f'triton_pure_element{op}({args}); return;'
  else:
   condition='xs==cols && ys==cols && vs==1' if name=='scale_bias' else 'stride==cols'
   if name=='scale_bias':kind='bn';args='const_cast<float*>(x),const_cast<float*>(s),const_cast<float*>(b),y,rows,stream'
   else:kind='copy' if name=='copy_rows_from_vec' else 'bias';args='y,const_cast<float*>(v),y,rows,'+('1.f,0.f' if kind=='copy' else 'alpha,beta')+',stream'
   sel='switch(cols) {'+''.join(f'case {c}: triton_pure_{kind}{c}({args}); return;' for c in columns)+'}'
  wrap(name,decl,condition,sel,'',oldargs)
 return '\n'.join(s).replace('extern "C" void', 'extern "C" __attribute__((visibility("default"))) void')

try:
 if P=='NPU':
  import compile_npu_rt as g
  g.OUTPUT_DIR=O;g.npu_dispatch=lambda spec:'';g.npu_preamble=lambda:'';g.npu_native_available=lambda *a:False
  variants=[];abis=[]
  for case in cases:
   params=parameter(case);fn=case['fn'];const={fn.arg_names[k]:v for k,v in case['constants'].items()}
   def warm(jit,constants,case=case):
    c=case.get('cols',64);x=torch.randn(129,c,device=dev);v=torch.randn(c,device=dev);y=torch.empty_like(x);s=torch.randn(c,device=dev)
    if case['kind']=='bn':args=[x,s,v,y,129]
    elif case['kind']=='broadcast':args=[x,v,y,129,.7,.3]
    else:args=[x,v,y,129*c,.7,.7,.3]
    kw=constants
    jit[(cores,)](*args,**kw,num_warps=4,num_stages=1,multibuffer=False,enable_fp_fusion=False)
   v=g.VariantSpec(fn,fn.__name__,case['name'],const,case['signature'],warm);g.extract_variant(v);variants.append(v)
   fields=[(g._ptr_field(t) if t.startswith('*') else g._scalar_field(t),'arg'+str(i)) for i,t in case['signature'].items()]
   abis.append(g.AbiSpec('pure_'+case['name'],params+[('void*','stream')],'pure_inference',f'const int gridX={cores},gridY=1,gridZ=1;', [('arg'+str(i),n) for i,(t,n) in enumerate(params)],fields,variant_index=len(variants)-1))
   print('COMPILED',case['name'],flush=True)
  cc=O/'pure_inference.cc';cc.write_text((g.generate_module_cc('pure_inference',variants,abis,g.ffts_supported())+'\n'+bridge()).replace('"../../aot/ascend/', '"'+str(T/'aot/ascend')+'/'))
  g.compile_module_so(cc,O/'triton_pure_inference.so');g.check_no_python(O/'triton_pure_inference.so')
 else:
  import compile_elementwise as cg
  cg.mlu_native_available=lambda *a:False
  from compile_elementwise import KernelSpec,_build_env,_compile_kernel,_compile_launcher_object,_link_shared_object
  env=_build_env();stage=O/'obj';stage.mkdir(exist_ok=True);objects=[];cc=['#include <cnrt.h>']
  for case in cases:
   sig=case['signature'];const=case['constants'];names=case['fn'].arg_names
   signature=','.join(str(int(const[i])) if i in const else sig[i] for i in range(len(names)))
   unique=case['fn'].__name__+'_'+case['name']
   src=O/(unique+'.py');src.write_text((T/'kernels/cudamatrix/inference_vector.py').read_text().replace('def '+case['fn'].__name__+'(', 'def '+unique+'('))
   spec=KernelSpec(unique,'pure_'+case['name']+'_dev',src,signature)
   case_dir=stage/case['name'];case_dir.mkdir(exist_ok=True)
   rec=_compile_kernel(spec=spec,stage_dir=case_dir,arch='mtp_592',num_warps=1,num_stages=0,python_executable=Path(sys.executable),env=env)
   assert rec['status']=='ready',rec
   # Each variant has its own directory because the JIT entry names repeat.
   h=case_dir/(unique+'.h');obj=case_dir/(unique+'.o');objects.append(obj)
   # Headers expose the C symbol selected via KernelSpec.kernel_name.
   cc.append('#include "'+str(h)+'"');params=parameter(case)
   cc.append('extern "C" void triton_pure_'+case['name']+'('+','.join(t+' '+n for t,n in params)+',void* stream) { cnrtDim3_t d={'+str(cores)+',1,1}; '+unique+'(reinterpret_cast<cnrtQueue_t>(stream),&d,'+','.join(n for t,n in params)+'); }')
   print('COMPILED',case['name'],flush=True)
  cc.append(bridge());text='\n'.join(cc)
  result=_compile_launcher_object(source_text=text,stage_dir=stage,object_name='pure_inference_launcher',env=env)
  assert result['status']=='ready',result
  objects.append(Path(result['object']['path']));linked=_link_shared_object(output_so=O/'triton_pure_inference.so',object_paths=objects,env=env)
  assert linked['status']=='ready',linked
 deps=subprocess.check_output(['ldd',str(O/'triton_pure_inference.so')],text=True)
 assert not any(x in deps.lower() for x in ['libcnnl','libopapi','libmublas'])
 (R/'device-build.json').write_text(json.dumps({'status':'PASS','cases':len(cases),'dependencies':deps},indent=2))
except BaseException:
 (R/'device-build.json').write_text(json.dumps({'status':'FAIL','error':traceback.format_exc()},indent=2));raise
