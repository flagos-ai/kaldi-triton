#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <acl/acl.h>
#include <aclnn/acl_meta.h>
#include <aclnnop/aclnn_addcmul.h>
#include <runtime/runtime/rt.h>

namespace kaldi_npu_scale_bias_native {
static inline void Check(int64_t code, const char* what) {
  if (code != 0) {
    std::fprintf(stderr,"BN_CANN_ERROR %s code=%lld %s\n",what,
                 static_cast<long long>(code),aclGetRecentErrMsg());
    std::abort();
  }
}
static inline aclTensor* Tensor(const float* data,int rows,int cols,int stride) {
  const int64_t view[]={rows,cols}, strides[]={stride,1}, storage[]={rows,stride};
  auto t=aclCreateTensor(view,2,ACL_FLOAT,strides,0,ACL_FORMAT_ND,storage,2,const_cast<float*>(data));
  if (!t) {std::fprintf(stderr,"BN_CANN_ERROR create matrix\n");std::abort();}
  return t;
}
static inline aclTensor* Vector(const float* data,int cols,int stride) {
  const int64_t view[]={1,cols}, strides[]={static_cast<int64_t>(cols)*stride,stride},
                storage[]={1,static_cast<int64_t>(cols)*stride};
  auto t=aclCreateTensor(view,2,ACL_FLOAT,strides,0,ACL_FORMAT_ND,storage,2,const_cast<float*>(data));
  if (!t) {std::fprintf(stderr,"BN_CANN_ERROR create vector\n");std::abort();}
  return t;
}
static inline bool Try(const float* x,const float* scale,const float* bias,float* y,
                       int rows,int cols,int xs,int ys,int vs,void* stream) {
  if(std::getenv("KALDI_DISABLE_NATIVE_INFERENCE")) return false;
  if (rows<=0||cols<=0) return true;
  if (static_cast<int64_t>(rows)*cols<8192 || xs<cols || ys<cols || vs<1) return false;
  int device=0;
  if (aclrtGetDevice(&device)!=ACL_SUCCESS) Check(aclrtSetDevice(0),"set device");
  rtStream_t s=reinterpret_cast<rtStream_t>(stream);
  if (!s) Check(rtCtxGetCurrentDefaultStream(&s),"get default stream");
  // Preserve the existing npu_rt ABI's call-boundary synchronization.
  Check(rtStreamSynchronize(s),"input stream sync");
  auto tx=Tensor(x,rows,cols,xs), ts=Vector(scale,cols,vs), tb=Vector(bias,cols,vs), ty=Tensor(y,rows,cols,ys);
  float one=1.0f;auto scalar=aclCreateScalar(&one,ACL_FLOAT);
  if (!scalar) std::abort();
  uint64_t bytes=0;aclOpExecutor* executor=nullptr;
  Check(aclnnAddcmulGetWorkspaceSize(tb,tx,ts,scalar,ty,&bytes,&executor),"Addcmul workspace");
  void* workspace=nullptr;
  if(bytes) Check(aclrtMalloc(&workspace,bytes,ACL_MEM_MALLOC_HUGE_FIRST),"workspace malloc");
  Check(aclnnAddcmul(workspace,bytes,executor,reinterpret_cast<aclrtStream>(s)),"Addcmul execute");
  Check(rtStreamSynchronize(s),"output stream sync");
  Check(aclDestroyTensor(tx),"destroy input");Check(aclDestroyTensor(ts),"destroy scale");
  Check(aclDestroyTensor(tb),"destroy bias");Check(aclDestroyTensor(ty),"destroy output");
  Check(aclDestroyScalar(scalar),"destroy scalar");
  if(workspace) Check(aclrtFree(workspace),"workspace free");
  return true;
}
}
