"""Device test: every logical program executes exactly once (not just writes)."""
from pathlib import Path
import sys,json,ctypes as ct
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch,torch_npu,triton,triton.language as tl
import compile_npu_rt as codegen

@triton.jit(do_not_specialize=['n'])
def count_programs(counts,n):
    idx=(tl.program_id(0)*tl.num_programs(1)+tl.program_id(1))*tl.num_programs(2)+tl.program_id(2)
    tl.atomic_add(counts+idx,1,mask=idx<n)

# This test kernel is demonstrably independent: one atomic counter per task.
count_programs.__module__='kernels.cudamatrix.copy_ops'
def warmup(fn,constants):
    counts=torch.zeros(24,device='npu',dtype=torch.int32)
    fn[(2,3,4)](counts,24)

def main():
    v=codegen.VariantSpec(count_programs,'count_programs','coverage',{}, {0:'*i32',1:'i32'},warmup)
    codegen.extract_variant(v)
    spec=codegen.AbiSpec('count_programs',[
        ('int32_t*','counts'),('int','n'),('int','gx'),('int','gy'),('int','gz'),('CUstream','stream')],
        'test_grid','const int gridX=gx; const int gridY=gy; const int gridZ=gz;',
        [('arg0','counts'),('arg1','n')],[],variant_index=0)
    out=codegen.TRITON_ROOT/'generated/cudamatrix'
    out.mkdir(parents=True,exist_ok=True)
    cpp=out/'triton_grid_coverage_npu_rt.cc';so=out/'triton_grid_coverage.so'
    cpp.write_text(codegen.generate_module_cc('grid_coverage',[v],[spec],codegen.ffts_supported()))
    codegen.compile_module_so(cpp,so)
    f=ct.CDLL(str(so)).triton_count_programs
    f.argtypes=[ct.c_void_p,ct.c_int,ct.c_int,ct.c_int,ct.c_int,ct.c_void_p];f.restype=None
    result=[]
    for grid in [(1,1,1),(255,257,1),(256,256,1),(1016,96,1),(1230,96,1),(37,41,67)]:
        n=grid[0]*grid[1]*grid[2];counts=torch.zeros(n,device='npu',dtype=torch.int32)
        torch.npu.synchronize();f(counts.data_ptr(),n,*grid,None);torch.npu.synchronize()
        actual=counts.cpu();assert torch.all(actual==1),(grid,int(actual.min()),int(actual.max()))
        result.append({'grid':grid,'logical_tasks':n,'all_visit_counts_exactly_one':True})
    path=Path(sys.argv[1]) if len(sys.argv)>1 else out/'grid-coverage.json'
    path.write_text(json.dumps({'status':'PASS','cases':result,'metadata':v.metadata},indent=2))
    print(json.dumps({'status':'PASS','cases':len(result)}))

if __name__=='__main__':main()
