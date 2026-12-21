"""Host regression tests: no NPU or torch required."""
from pathlib import Path
import os,sys,subprocess,tempfile,unittest
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from npu_rt_launch_policy import compilation_mapping_policy, supports_block_mapping

class LaunchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory()
        cls.binary=Path(cls.tmp.name)/'test'
        code=r'''
#include "npu_rt_launch.h"
#include <cassert>
int main(int argc,char**argv) {
 if(argc>1) {
   int m=std::atoi(argv[1]);
   if(m==1) kaldi_npu_rt::make_launch_plan(65536,1,1,false,40,"unmapped");
   if(m==2) kaldi_npu_rt::make_launch_plan(1,1,1,true,0,"zero cores");
   if(m==3) kaldi_npu_rt::make_launch_plan(-1,1,1,true,40,"negative");
   if(m==4) kaldi_npu_rt::make_launch_plan(2147483647,2147483647,1,true,40,"overflow");
   if(m==5) kaldi_npu_rt::checked_workspace_bytes(SIZE_MAX,2,"workspace");
   return 0;
 }
 for(int blocks : {1,65535,65536,97536,118080,262144}) {
   auto p=kaldi_npu_rt::make_launch_plan(blocks,1,1,true,40,"mapped");
   assert(p.logical_blocks==static_cast<unsigned>(blocks));
   assert(p.physical_blocks==static_cast<unsigned>(std::min(blocks,40)));
   assert(kaldi_npu_rt::checked_workspace_bytes(16,p.logical_blocks,"workspace")==16ULL*blocks);
 }
 assert(kaldi_npu_rt::make_launch_plan(65535,1,1,false,40,"raw").physical_blocks==65535);
 assert(kaldi_npu_rt::make_launch_plan(0,1,1,true,40,"empty").physical_blocks==0);
 auto p=kaldi_npu_rt::make_launch_plan(256,256,2,true,20,"3D");
 assert(p.logical_blocks==131072 && p.physical_blocks==20);
}
'''
        src=Path(cls.tmp.name)/'test.cc';src.write_text(code)
        subprocess.run(['g++','-std=c++17','-I'+str(ROOT),str(src),'-o',str(cls.binary)],check=True)
    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()
    def test_boundaries_and_workspace(self):
        subprocess.run([str(self.binary)],check=True)
    def test_errors_are_nonzero(self):
        for case in range(1,6):
            p=subprocess.run([str(self.binary),str(case)],capture_output=True,text=True)
            self.assertNotEqual(p.returncode,0)
            self.assertIn('[npu_rt] FATAL',p.stderr)
    def test_scoped_compile_policy(self):
        before={k:os.environ.get(k) for k in ['TRITON_ALL_BLOCKS_PARALLEL','TRITON_CACHE_DIR']}
        known=SimpleNamespace(__module__='kernels.cudamatrix.copy_ops',__name__='copy_cols_kernel_f32')
        with compilation_mapping_policy(known) as enabled:
            self.assertTrue(enabled)
            self.assertEqual(os.environ['TRITON_ALL_BLOCKS_PARALLEL'],'0')
            self.assertTrue(os.environ['TRITON_CACHE_DIR'].endswith('kaldi-npu-rt-explicit-loop-v3'))
        self.assertEqual(before,{k:os.environ.get(k) for k in before})
        unknown=SimpleNamespace(__module__='kernels.cudadecoder.cuda_decoder',__name__='unknown')
        with compilation_mapping_policy(unknown) as enabled:self.assertFalse(enabled)
        self.assertEqual(before,{k:os.environ.get(k) for k in before})

    def test_r2_mapping_scope_and_custom_abi_exclusions(self):
        for module in [
            'cudamatrix.add_diag_vec_mat', 'cudamatrix.grad_ops',
            'cudamatrix.training_ops', 'cudamatrix.trace_and_diag',
            'cudamatrix.indexed_ops', 'cudamatrix.reduction_ext',
            'cudamatrix.activation_diff', 'cudafeat.batched_cmvn',
            'cudafeat.batched_spectral', 'cudafeat.batched_ivector',
            'cudadecoder.batched_nnet3',
        ]:
            fn=SimpleNamespace(__module__='kernels.'+module,__name__='test_kernel')
            self.assertTrue(supports_block_mapping(fn),module)
        self.assertTrue(supports_block_mapping(SimpleNamespace(
            __module__='npu_rt_safe_kernels',__name__='batched_power_spectrum_kernel_f32')))
        for module,name in [
            ('kernels.cudadecoder.cuda_decoder','expand_arcs_kernel'),
            ('kernels.cudamatrix.copy_ops','copy_col_from_mat_df_kernel'),
            ('kernels.cudamatrix.lstm','diff_lstm_nonlinearity_kernel_f32_stats_f32'),
            ('npu_rt_safe_kernels','unreviewed_kernel'),
        ]:
            self.assertFalse(supports_block_mapping(SimpleNamespace(__module__=module,__name__=name)))

if __name__=='__main__':unittest.main()
