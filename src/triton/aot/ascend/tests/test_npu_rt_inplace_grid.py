"""Regression: mapping must not repeat or miss inplace math tiles."""
from pathlib import Path
import ctypes as ct
import numpy as np
import torch,torch_npu

def main():
    generated=Path(__file__).resolve().parents[3]/'generated/cudamatrix'
    lib=ct.CDLL(str(generated/'triton_vec_rowcol.so'))
    f=lib.triton_mul_cols_vec_f32
    f.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_int,ct.c_int,ct.c_void_p]
    f.restype=None
    for rows,cols in [(4080,4112),(8191,8191)]:
        stride=cols+7
        a=((np.arange(rows*stride,dtype=np.int32)%257-128).astype(np.float32)/64).reshape(rows,stride)
        v=(np.arange(cols,dtype=np.float32)%15+1)/32
        x=torch.from_numpy(a).npu();vec=torch.from_numpy(v).npu()
        torch.npu.synchronize()
        f(x.data_ptr(),vec.data_ptr(),rows,cols,stride,None)
        torch.npu.synchronize();actual=x.cpu().numpy()
        assert np.array_equal(actual[:,:cols],a[:,:cols]*v),(rows,cols,'inplace result')
        assert np.array_equal(actual[:,cols:],a[:,cols:]),(rows,cols,'padding')
        print(f'PASS inplace mul_cols rows={rows} cols={cols} grid={((rows+15)//16)*((cols+15)//16)}')
    print('Results: 2 passed, 0 failed')

if __name__=='__main__':main()
