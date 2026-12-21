#pragma once
#include "npu_native_scale_bias.h"
#include <aclnnop/aclnn_add.h>
#include <aclnnop/aclnn_mul.h>
#include <aclnnop/aclnn_clamp.h>
#include <aclnnop/aclnn_nan_to_num.h>
#include <aclnnop/aclnn_expand.h>
#include <cmath>
#include <limits>
namespace kaldi_npu_native_element __attribute__((visibility("hidden"))) {
using namespace kaldi_npu_scale_bias_native;
struct Call {
 rtStream_t s;uint64_t bytes=0;aclOpExecutor* ex=nullptr;void* work=nullptr;
 explicit Call(void* stream){int dev;if(aclrtGetDevice(&dev)!=ACL_SUCCESS)Check(aclrtSetDevice(0),"device");s=reinterpret_cast<rtStream_t>(stream);if(!s)Check(rtCtxGetCurrentDefaultStream(&s),"default stream");Check(rtStreamSynchronize(s),"input sync");}
 template<class F>void Run(F fn){if(bytes)Check(aclrtMalloc(&work,bytes,ACL_MEM_MALLOC_HUGE_FIRST),"alloc");Check(fn(work,bytes,ex,reinterpret_cast<aclrtStream>(s)),"execute");Check(rtStreamSynchronize(s),"output sync");if(work){Check(aclrtFree(work),"free");work=nullptr;}}
};
bool Large(int r,int c){return r>0&&c>0&&static_cast<int64_t>(r)*c>=8192;}
inline bool TryScale(float*x,int r,int c,int stride,float value,void*s) {
 if(std::getenv("KALDI_DISABLE_NATIVE_INFERENCE"))return false;
 if(r<=0||c<=0)return true;
 if(!Large(r,c)){return false;}
 Call ctx(s);auto tx=Tensor(x,r,c,stride);auto a=aclCreateScalar(&value,ACL_FLOAT);Check(aclnnInplaceMulsGetWorkspaceSize(tx,a,&ctx.bytes,&ctx.ex),"scale workspace");ctx.Run(aclnnInplaceMuls);Check(aclDestroyTensor(tx),"desc");Check(aclDestroyScalar(a),"scalar");

 return true;
}
inline bool TryFloor(float*y,const float*x,int r,int c,int ys,int xs,float floor,void*s) {
 if(std::getenv("KALDI_DISABLE_NATIVE_INFERENCE"))return false;
 if(r<=0||c<=0)return true;
 if(!Large(r,c)||!std::isfinite(floor)){return false;}
 Call ctx(s);auto tx=Tensor(x,r,c,xs),ty=Tensor(y,r,c,ys);auto a=aclCreateScalar(&floor,ACL_FLOAT);Check(aclnnClampMinGetWorkspaceSize(tx,a,ty,&ctx.bytes,&ctx.ex),"floor workspace");ctx.Run(aclnnClampMin);
 // Kaldi/Triton Floor uses max-number semantics: NaN input yields the finite
 // floor, not NaN. ClampMin alone differs, so correct NaNs on-device while
 // preserving positive/negative infinity. Never inspect matrix data on CPU.
 ctx.bytes=0;ctx.ex=nullptr;const float inf=std::numeric_limits<float>::infinity();Check(aclnnInplaceNanToNumGetWorkspaceSize(ty,floor,inf,-inf,&ctx.bytes,&ctx.ex),"floor NaN workspace");ctx.Run(aclnnInplaceNanToNum);
 Check(aclDestroyTensor(tx),"desc");Check(aclDestroyTensor(ty),"desc");Check(aclDestroyScalar(a),"scalar");

 return true;
}
inline bool TryAddMat(float*y,const float*x,int r,int c,int ys,int xs,float alpha,int trans,void*s) {
 if(std::getenv("KALDI_DISABLE_NATIVE_INFERENCE"))return false;
 if(r<=0||c<=0)return true;
 if(!Large(r,c)||trans){return false;}
 Call ctx(s);auto tx=Tensor(x,r,c,xs),ty=Tensor(y,r,c,ys);auto a=aclCreateScalar(&alpha,ACL_FLOAT);Check(aclnnInplaceAddGetWorkspaceSize(ty,tx,a,&ctx.bytes,&ctx.ex),"add workspace");ctx.Run(aclnnInplaceAdd);Check(aclDestroyTensor(tx),"desc");Check(aclDestroyTensor(ty),"desc");Check(aclDestroyScalar(a),"scalar");

 return true;
}
inline bool TryBroadcast(float*x,const float*v,float alpha,float beta,int r,int c,int stride,void*s) {
 if(std::getenv("KALDI_DISABLE_NATIVE_INFERENCE"))return false;
 if(r<=0||c<=0)return true;
 if(!Large(r,c)||beta!=1.f){return false;}
 Call ctx(s);auto tx=Tensor(x,r,c,stride),tv=Vector(v,c,1);auto a=aclCreateScalar(&alpha,ACL_FLOAT);Check(aclnnInplaceAddGetWorkspaceSize(tx,tv,a,&ctx.bytes,&ctx.ex),"broadcast workspace");ctx.Run(aclnnInplaceAdd);Check(aclDestroyTensor(tx),"desc");Check(aclDestroyTensor(tv),"desc");Check(aclDestroyScalar(a),"scalar");

 return true;
}
inline bool TryCopyRowsFromVec(float*x,const float*v,int r,int c,int stride,void*s) {
 if(std::getenv("KALDI_DISABLE_NATIVE_INFERENCE"))return false;
 if(r<=0||c<=0)return true;
 if(!Large(r,c)){return false;}
 Call ctx(s);auto tx=Tensor(x,r,c,stride),tv=Vector(v,c,1);const int64_t dims[]={r,c};auto size=aclCreateIntArray(dims,2);if(!size)std::abort();Check(aclnnExpandGetWorkspaceSize(tv,size,tx,&ctx.bytes,&ctx.ex),"copy row broadcast workspace");ctx.Run(aclnnExpand);Check(aclDestroyTensor(tx),"desc");Check(aclDestroyTensor(tv),"desc");Check(aclDestroyIntArray(size),"shape");

 return true;
}
}
