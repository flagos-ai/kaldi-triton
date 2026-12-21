#pragma once
#include <mublas.h>
#include <musa.h>
#include <musa_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <map>
#define KALDI_MUSA_STRING_INNER(x) #x
#define KALDI_MUSA_STRING(x) KALDI_MUSA_STRING_INNER(x)
namespace kaldi_musa_native_gemm __attribute__((visibility("hidden"))) {
struct Api {
  void* library=nullptr;
  decltype(&mublasCreate) create=nullptr;
  decltype(&mublasSetMathMode) math=nullptr;
  decltype(&mublasSetStream) stream=nullptr;
  decltype(&mublasSgemm) gemm=nullptr;
  Api() {
    library=dlopen("libmublas.so",RTLD_NOW|RTLD_LOCAL);
    if(!library)return;
    create=reinterpret_cast<decltype(create)>(dlsym(library,KALDI_MUSA_STRING(mublasCreate)));
    math=reinterpret_cast<decltype(math)>(dlsym(library,KALDI_MUSA_STRING(mublasSetMathMode)));
    stream=reinterpret_cast<decltype(stream)>(dlsym(library,KALDI_MUSA_STRING(mublasSetStream)));
    gemm=reinterpret_cast<decltype(gemm)>(dlsym(library,KALDI_MUSA_STRING(mublasSgemm)));
  }
  bool Available()const{return create&&math&&stream&&gemm;}
};
inline void Check(int code,const char*what){if(code){std::fprintf(stderr,"GEMM_MUBLAS_ERROR %s %d\n",what,code);std::abort();}}
inline bool Try(const float*A,const float*B,float*C,int M,int N,int K,int lda,int ldb,int ldc,float alpha,float beta,void*stream){
  if(std::getenv("KALDI_DISABLE_NATIVE_INFERENCE"))return false;
  if(M<=0||N<=0)return true;
  if(K<=0||lda<K||ldb<K||ldc<N)return false;
  static Api api;if(!api.Available())return false;
  // Private FP32 handles: never inherit a caller's TP32/tensor-op math mode.
  static thread_local std::map<int,mublasHandle_t> handles;
  MUdevice device;Check(muCtxGetDevice(&device),"device");auto it=handles.find(device);
  if(it==handles.end()){mublasHandle_t h;Check(api.create(&h),"create");Check(api.math(h,MUBLAS_PEDANTIC_MATH),"FP32 pedantic");it=handles.emplace(device,h).first;std::fprintf(stderr,"KALDI_NATIVE_GEMM backend=mublas math=pedantic device=%d\n",device);}
  Check(api.stream(it->second,reinterpret_cast<musaStream_t>(stream)),"stream");
  Check(api.gemm(it->second,MUBLAS_OP_T,MUBLAS_OP_N,N,M,K,&alpha,B,ldb,A,lda,&beta,C,ldc),"Sgemm");
  return true;
}
}
#undef KALDI_MUSA_STRING
#undef KALDI_MUSA_STRING_INNER
