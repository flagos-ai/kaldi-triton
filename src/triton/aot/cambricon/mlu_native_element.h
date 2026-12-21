#pragma once
#include <cnnl.h>
#include <cnrt.h>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <tuple>
#include <cstdint>
namespace kaldi_mlu_native_element __attribute__((visibility("hidden"))) {
void Check(int v,const char*s){if(v){std::fprintf(stderr,"ELEMENT_CNNL_ERROR %s %d\n",s,v);std::abort();}}
bool Large(int r,int c){return r>0&&c>0&&static_cast<int64_t>(r)*c>=8192;}
cnnlTensorDescriptor_t Desc(int r,int c,int stride){cnnlTensorDescriptor_t t;int d[]={r,c},s[]={stride,1};Check(cnnlCreateTensorDescriptor(&t),"create desc");Check(cnnlSetTensorDescriptorEx(t,CNNL_LAYOUT_ARRAY,CNNL_DTYPE_FLOAT,2,d,s),"desc");return t;}
struct State{cnnlHandle_t handle=nullptr;void*workspace=nullptr;size_t bytes=0;};
// One persistent workspace per host thread, physical device and queue. Queued
// work on different streams never shares mutable scratch storage.
thread_local std::map<std::pair<int,void*>,State> states;
State& Get(void*stream){int dev;Check(cnrtGetDevice(&dev),"device");auto&v=states[{dev,stream}];if(!v.handle){Check(cnnlCreate(&v.handle),"handle");Check(cnnlSetQueue(v.handle,reinterpret_cast<cnrtQueue_t>(stream)),"queue");}return v;}
void Op(float*y,const float*x,int r,int c,int ys,int xs,float ay,float ax,void*stream){
 auto&st=Get(stream);auto ty=Desc(r,c,ys),tx=Desc(xs==0?1:r,c,xs==0?c:xs);cnnlOpTensorDescriptor_t op;Check(cnnlCreateOpTensorDescriptor(&op),"op desc");Check(cnnlSetOpTensorDescriptor(op,CNNL_OP_TENSOR_ADD,CNNL_DTYPE_FLOAT,CNNL_PROPAGATE_NAN),"op config");size_t bytes=0;Check(cnnlGetOpTensorWorkspaceSize(st.handle,ty,tx,ty,&bytes),"workspace size");
 if(bytes>st.bytes){Check(cnrtQueueSync(reinterpret_cast<cnrtQueue_t>(stream)),"grow workspace sync");if(st.workspace)Check(cnrtFree(st.workspace),"workspace free");Check(cnrtMalloc(&st.workspace,bytes),"workspace alloc");st.bytes=bytes;}
 float zero=0.f;Check(cnnlOpTensor(st.handle,op,&ay,ty,y,&ax,tx,x,st.workspace,bytes,&zero,ty,y),"add");Check(cnnlDestroyOpTensorDescriptor(op),"destroy op");Check(cnnlDestroyTensorDescriptor(ty),"destroy y");Check(cnnlDestroyTensorDescriptor(tx),"destroy x");
}
inline bool TryScale(float*x,int r,int c,int stride,float value,void*s) {
 if(std::getenv("KALDI_DISABLE_NATIVE_INFERENCE"))return false;
 if(r<=0||c<=0)return true;if(!Large(r,c)||stride!=c){return false;}
 auto&st=Get(s);auto t=Desc(r,c,stride);float zero=0.f;Check(cnnlTransform_v2(st.handle,CNNL_POINTER_MODE_HOST,&value,t,x,&zero,t,x),"scale");Check(cnnlDestroyTensorDescriptor(t),"destroy scale");

 return true;
}
inline bool TryFloor(float*y,const float*x,int r,int c,int ys,int xs,float floor,void*s) {
 if(std::getenv("KALDI_DISABLE_NATIVE_INFERENCE"))return false;
 if(r<=0||c<=0)return true;if(!Large(r,c)||xs!=c||ys!=c||floor!=0.f){return false;}
 auto&st=Get(s);auto tx=Desc(r,c,xs),ty=Desc(r,c,ys);cnnlActivationDescriptor_t act;Check(cnnlCreateActivationDescriptor(&act),"act desc");cnnlActivationMode_t mode=CNNL_ACTIVATION_RELU;cnnlNanPropagation_t nan=CNNL_NOT_PROPAGATE_NAN;Check(cnnlSetActivationDescAttr(act,CNNL_ACTIVATION_MODE,&mode,sizeof(mode)),"act mode");Check(cnnlSetActivationDescAttr(act,CNNL_ACTIVATION_NAN_PROP,&nan,sizeof(nan)),"act nan");float one=1.f,zero=0.f;Check(cnnlActivationForward(st.handle,act,&one,tx,x,&zero,ty,y),"relu");Check(cnnlDestroyActivationDescriptor(act),"destroy act");Check(cnnlDestroyTensorDescriptor(tx),"destroy x");Check(cnnlDestroyTensorDescriptor(ty),"destroy y");

 return true;
}
inline bool TryAddMat(float*y,const float*x,int r,int c,int ys,int xs,float alpha,int trans,void*s) {
 if(std::getenv("KALDI_DISABLE_NATIVE_INFERENCE"))return false;if(r<=0||c<=0)return true;if(!Large(r,c)||xs!=c||ys!=c||trans){return false;}Op(y,x,r,c,ys,xs,1.f,alpha,s);
 return true;
}
inline bool TryBroadcast(float*x,const float*v,float alpha,float beta,int r,int c,int stride,void*s) {
 if(std::getenv("KALDI_DISABLE_NATIVE_INFERENCE"))return false;if(r<=0||c<=0)return true;if(!Large(r,c)||stride!=c){return false;}Op(x,v,r,c,stride,0,beta,alpha,s);
 return true;
}
inline bool TryCopyRowsFromVec(float*x,const float*v,int r,int c,int stride,void*s) {
 if(std::getenv("KALDI_DISABLE_NATIVE_INFERENCE"))return false;if(r<=0||c<=0)return true;if(!Large(r,c)||stride!=c){return false;}auto&st=Get(s);auto ty=Desc(r,c,stride),tv=Desc(1,c,c);Check(cnnlExpand(st.handle,tv,v,ty,x),"copy row broadcast");Check(cnnlDestroyTensorDescriptor(ty),"desc");Check(cnnlDestroyTensorDescriptor(tv),"desc");
 return true;
}
}
