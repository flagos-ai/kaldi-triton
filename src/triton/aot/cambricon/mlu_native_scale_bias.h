#pragma once
#include <cnnl.h>
#include <cnrt.h>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <utility>
#include <vector>
namespace kaldi_mlu_native_scale_bias __attribute__((visibility("hidden"))) {
void Check(int code,const char* op) {if(code){std::fprintf(stderr,"BN_CNNL_ERROR %s %d\n",op,code);std::abort();}}
struct Constants {float* mean;float* invstd;};
// Constants are immutable and retained until process exit; never free memory
// while a queued operation may still use it. The cache is per host thread/device.
thread_local std::map<std::pair<int,int>,Constants> constants;
cnnlTensorDescriptor_t Desc(cnnlTensorLayout_t layout,int n,const int*d,const int*s){cnnlTensorDescriptor_t t;Check(cnnlCreateTensorDescriptor(&t),"create desc");Check(cnnlSetTensorDescriptorEx(t,layout,CNNL_DTYPE_FLOAT,n,d,s),"set desc");return t;}
inline bool TryScaleBias(const float*x,const float*s,const float*b,float*y,int rows,int cols,int xs,int ys,int vs,void*stream) {
 if(std::getenv("KALDI_DISABLE_NATIVE_INFERENCE"))return false;
 if(rows<=0||cols<=0)return true;
 if(static_cast<long long>(rows)*cols<8192||xs!=cols||ys!=cols||vs!=1){return false;}
 int dev=0;Check(cnrtGetDevice(&dev),"get device");auto key=std::make_pair(dev,cols);auto it=constants.find(key);
 if(it==constants.end()){
  Constants v;Check(cnrtMalloc(reinterpret_cast<void**>(&v.mean),cols*sizeof(float)),"mean alloc");Check(cnrtMalloc(reinterpret_cast<void**>(&v.invstd),cols*sizeof(float)),"invstd alloc");
  std::vector<float> zero(cols,0.f),one(cols,1.f);
  Check(cnrtMemcpy(v.mean,zero.data(),cols*sizeof(float),cnrtMemcpyHostToDev),"mean upload");Check(cnrtMemcpy(v.invstd,one.data(),cols*sizeof(float),cnrtMemcpyHostToDev),"invstd upload");it=constants.emplace(key,v).first;
 }
 cnnlHandle_t h;Check(cnnlCreate(&h),"create handle");Check(cnnlSetQueue(h,reinterpret_cast<cnrtQueue_t>(stream)),"set queue");
 int dims[]={rows,cols},stridesx[]={xs,1},stridesy[]={ys,1},vd[]={cols},vst[]={1};
 auto tx=Desc(CNNL_LAYOUT_NC,2,dims,stridesx),ty=Desc(CNNL_LAYOUT_NC,2,dims,stridesy),tv=Desc(CNNL_LAYOUT_ARRAY,1,vd,vst);
 Check(cnnlSyncBatchNormElemt(h,tx,x,tv,it->second.mean,tv,it->second.invstd,tv,s,tv,b,ty,y),"BN elemt");
 Check(cnnlDestroyTensorDescriptor(tx),"destroy x");Check(cnnlDestroyTensorDescriptor(ty),"destroy y");Check(cnnlDestroyTensorDescriptor(tv),"destroy v");Check(cnnlDestroy(h),"destroy handle");

 return true;
}
}
