from pathlib import Path
import sys,os,json,ctypes,traceback,argparse
parser=argparse.ArgumentParser(description='CPU-FP64 and boundary checks for pure Triton inference AOT')
parser.add_argument('--platform',choices=['MLU','NPU','MUSA'],required=True)
parser.add_argument('--library',type=Path,required=True)
parser.add_argument('--reference-generated-dir',type=Path,required=True)
parser.add_argument('--output',type=Path,required=True)
cli_config=parser.parse_args();P=cli_config.platform;R=cli_config.output.resolve().parent;R.mkdir(parents=True,exist_ok=True)
os.environ['KALDI_DISABLE_NATIVE_INFERENCE']='1'
os.environ['KALDI_PURE_BASELINE_DIR']=str(cli_config.reference_generated_dir.resolve()/'cudamatrix')
import torch,numpy as np
if P=='MUSA':import torch_musa;api=torch.musa;dev='musa'
elif P=='MLU':import torch_mlu;api=torch.mlu;dev='mlu'
else:import torch_npu;api=torch.npu;dev='npu'
api.set_device(0);torch.set_num_threads(1)
G=cli_config.reference_generated_dir.resolve();keep=[]
lib=ctypes.CDLL(str(cli_config.library.resolve()),mode=ctypes.RTLD_GLOBAL)
mods=['cudafeat/triton_ivector.so'] if P=='MUSA' else ['cudamatrix/triton_elementwise.so','cudamatrix/triton_vec_rowcol.so','cudamatrix/triton_copy_ops.so','cudamatrix/triton_fused_ops.so']
for m in mods:keep.append(ctypes.CDLL(str(G/m),mode=ctypes.RTLD_GLOBAL))
stream=ctypes.c_void_p(getattr(api.current_stream(),dev+'_stream'));rng=np.random.RandomState(146);records=[]
status={'status':'RUNNING','platform':P,'records':records}
def save():cli_config.output.write_text(json.dumps(status,indent=2))
try:
 if P=='MUSA':
  fn=lib.triton_matmul_nt_t_f32;fn.argtypes=[ctypes.c_void_p]*3+[ctypes.c_int]*6+[ctypes.c_float]*2+[ctypes.c_void_p];fn.restype=None
  for M,N,K in [(1,1,1),(33,65,17),(129,160,1536),(257,1536,160),(65,64,18),(129,200,100),(129,850,2550),(128,6024,256),(137,1536,220)]:
   for pad in [0,16]:
    for alpha,beta in [(1.,0.),(1.,1.),(.7,.3)]:
     a=rng.uniform(-.2,.2,(M,K+pad)).astype('f');b=rng.uniform(-.2,.2,(N,K+pad)).astype('f');c=rng.uniform(-.2,.2,(M,N+pad)).astype('f');ref=alpha*(a[:,:K].astype('d')@b[:,:K].astype('d').T)+beta*c[:,:N].astype('d')
     x=torch.from_numpy(a).to(dev);y=torch.from_numpy(b).to(dev);z=torch.from_numpy(c).to(dev);fn(x.data_ptr(),y.data_ptr(),z.data_ptr(),M,N,K,K+pad,K+pad,N+pad,alpha,beta,stream);api.synchronize();out=z.cpu().numpy()
     assert np.allclose(out[:,:N],ref,atol=3e-5,rtol=1e-4),(M,N,K,alpha,beta,float(np.max(abs(out[:,:N]-ref))))
     assert np.array_equal(out[:,N:],c[:,N:]);records.append({'shape':[M,N,K],'pad':pad,'alpha':alpha,'beta':beta,'max_abs':float(np.max(abs(out[:,:N]-ref)))});save()
 else:
  types={'scale':[ctypes.c_void_p]+[ctypes.c_int]*3+[ctypes.c_float,ctypes.c_void_p],'floor':[ctypes.c_void_p]*2+[ctypes.c_int]*4+[ctypes.c_float,ctypes.c_void_p],'add_mat':[ctypes.c_void_p]*2+[ctypes.c_int]*4+[ctypes.c_float,ctypes.c_int,ctypes.c_void_p],'add_vec_to_rows':[ctypes.c_void_p]*2+[ctypes.c_float]*2+[ctypes.c_int]*3+[ctypes.c_void_p],'copy_rows_from_vec':[ctypes.c_void_p]*2+[ctypes.c_int]*3+[ctypes.c_void_p],'scale_bias':[ctypes.c_void_p]*4+[ctypes.c_int]*5+[ctypes.c_void_p]}
  for op,typ in types.items():
   fn=getattr(lib,'triton_'+op+'_f32');fn.argtypes=typ;fn.restype=None
   for rows,cols in [(1,1),(129,40),(129,64),(65,128),(129,200),(129,256),(129,850),(129,1536),(33,257),(65,8024)]:
    for pad in [0,16]:
     stride=cols+pad;cpu=rng.uniform(-1,1,(rows,stride)).astype('f');src=rng.uniform(-1,1,(rows,stride)).astype('f');v=rng.uniform(-1,1,cols).astype('f');s=rng.uniform(-1,1,cols).astype('f')
     y=torch.from_numpy(cpu).to(dev);x=torch.from_numpy(src).to(dev);vec=torch.from_numpy(v).to(dev);scale=torch.from_numpy(s).to(dev)
     if op=='scale':args=[y.data_ptr(),rows,cols,stride,.7,stream];ref=cpu[:,:cols].astype('d')*np.float32(.7)
     elif op=='floor':args=[y.data_ptr(),x.data_ptr(),rows,cols,stride,stride,0.,stream];ref=np.maximum(src[:,:cols],0.)
     elif op=='add_mat':args=[y.data_ptr(),x.data_ptr(),rows,cols,stride,stride,.7,0,stream];ref=cpu[:,:cols].astype('d')+np.float32(.7)*src[:,:cols].astype('d')
     elif op=='add_vec_to_rows':args=[y.data_ptr(),vec.data_ptr(),.7,1.,rows,cols,stride,stream];ref=cpu[:,:cols].astype('d')+np.float32(.7)*v.astype('d')[None,:]
     elif op=='copy_rows_from_vec':args=[y.data_ptr(),vec.data_ptr(),rows,cols,stride,stream];ref=np.broadcast_to(v,(rows,cols))
     else:args=[x.data_ptr(),scale.data_ptr(),vec.data_ptr(),y.data_ptr(),rows,cols,stride,stride,1,stream];ref=src[:,:cols].astype('d')*s.astype('d')[None,:]+v.astype('d')[None,:]
     fn(*args);api.synchronize();out=y.cpu().numpy();assert np.allclose(out[:,:cols],ref,rtol=1e-5,atol=2e-6),(op,rows,cols,pad,float(np.max(abs(out[:,:cols]-ref))))
     assert np.array_equal(out[:,cols:],cpu[:,cols:]);records.append({'op':op,'rows':rows,'cols':cols,'pad':pad,'max_abs':float(np.max(abs(out[:,:cols]-ref)))});save()
  # Exact Floor edge behavior and broadcast bit patterns on a fast-path shape.
  cpu=np.resize(np.array([np.nan,np.inf,-np.inf,-0.,0.,-1.,1.,2.],dtype='f'),(129,64)).copy();x=torch.from_numpy(cpu).to(dev);y=torch.empty_like(x)
  lib.triton_floor_f32(y.data_ptr(),x.data_ptr(),129,64,64,64,0.,stream);api.synchronize();out=y.cpu().numpy();ref=np.where(cpu>0.,cpu,np.float32(0.));assert np.array_equal(out.view('u4'),ref.view('u4'))
  v=cpu[0].copy();vec=torch.from_numpy(v).to(dev);lib.triton_copy_rows_from_vec_f32(y.data_ptr(),vec.data_ptr(),129,64,64,stream);api.synchronize();assert np.array_equal(y.cpu().numpy().view('u4'),np.broadcast_to(v,(129,64)).copy().view('u4'))
  records.append({'special_values':'Floor and broadcast','bitwise_pass':True})
 status['status']='PASS'
except BaseException:status.update(status='FAIL',error=traceback.format_exc());print(status['error'],flush=True)
save();print(status['status'],len(records),flush=True)
if status['status']!='PASS':raise SystemExit(1)
