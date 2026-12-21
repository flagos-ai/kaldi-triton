// Batched FP32 input packing. Platform-specific descriptor lifetimes are
// preserved from the verified native implementations.
#if (defined(HAVE_ACCEL_RUNTIME_HIP) && HAVE_ACCEL_RUNTIME_HIP == 1) || (defined(HAVE_ACCEL_HIP) && HAVE_ACCEL_HIP == 1) || defined(__HIP_PLATFORM_AMD__) || (defined(HAVE_ACCEL_RUNTIME_CNRT) && HAVE_ACCEL_RUNTIME_CNRT == 1) || (defined(HAVE_ACCEL_RUNTIME_MUSA) && HAVE_ACCEL_RUNTIME_MUSA == 1) || (defined(HAVE_ACCEL_RUNTIME_HGGC) && HAVE_ACCEL_RUNTIME_HGGC == 1)
#include "accel/accel-common.h"
#include "accel/accel-memory.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <vector>
extern "C" void triton_batch_copy_device_f32(const int64_t*,int,int,void*);
extern "C" void triton_copy_from_mat_f32(float*,const float*,int,int,int,int,void*);
namespace {
constexpr int kWords=8, kMaxMatrices=128;
void check(const char* call,int code) {if(code){fprintf(stderr,"batch-copy: %s failed %d\n",call,code);std::abort();}}
// Immutable tables may be read by asynchronous kernels on different streams.
// Never overwrite a table while a device can still read it. Process-lifetime
// ownership avoids freeing descriptors after runtime teardown. Bounded at 32MiB.
struct Cache {std::map<std::vector<int64_t>,int64_t*> tables;};
}
extern "C" void kaldi_batch_copy_mats_stream_f32(int count,const int32_t* rows,const int32_t* cols,const float* const* inputs,const int32_t* ldi,float* const* outputs,const int32_t* ldo,void* stream) {
 if(count<=0)return;
 static thread_local Cache* cache=new Cache();
 for(int start=0;start<count;start+=kMaxMatrices) {
  int n=std::min(kMaxMatrices,count-start),tiles=1;
  std::vector<int64_t> descriptor(n*kWords,0);
  for(int b=0;b<n;++b){int i=start+b;auto* d=descriptor.data()+b*kWords;
   d[0]=reinterpret_cast<int64_t>(inputs[i]);d[1]=reinterpret_cast<int64_t>(outputs[i]);
   d[2]=rows[i];d[3]=cols[i];d[4]=ldi[i];d[5]=ldo[i];
   if(rows[i]<0||cols[i]<0||(rows[i]>1&&(ldi[i]<cols[i]||ldo[i]<cols[i])))check("invalid shape or stride",-1);
   int64_t t=(int64_t(rows[i])*cols[i]+255)/256;
   if(t>2147483647)check("grid overflow",-1);tiles=std::max(tiles,int(t));
  }
  auto found=cache->tables.find(descriptor);
  if(found==cache->tables.end()){
   if(cache->tables.size()>=4096){
    static thread_local bool warned=false;
    if(!warned){fprintf(stderr,"BATCH_COPY_METADATA_CACHE_FULL fallback=original_per_matrix capacity=4096\n");warned=true;}
    for(int i=start;i<start+n;++i)triton_copy_from_mat_f32(outputs[i],inputs[i],rows[i],cols[i],ldo[i],ldi[i],stream);
    continue;
   }
   int64_t* device=nullptr;
   check("AccelMalloc",kaldi::accel::AccelMalloc(reinterpret_cast<void**>(&device),descriptor.size()*sizeof(int64_t)));
   check("AccelMemcpy",kaldi::accel::AccelMemcpy(device,descriptor.data(),descriptor.size()*sizeof(int64_t),kaldi::accel::kAccelMemcpyHostToDevice));
   found=cache->tables.emplace(std::move(descriptor),device).first;
  }
  triton_batch_copy_device_f32(found->second,n,tiles,stream);
 }
}
extern "C" void kaldi_batch_copy_mats_f32(int count,const int32_t* rows,const int32_t* cols,const float* const* inputs,const int32_t* ldi,float* const* outputs,const int32_t* ldo){
 kaldi_batch_copy_mats_stream_f32(count,rows,cols,inputs,ldi,outputs,ldo,nullptr);
}

#else
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <mutex>
#include <map>
#include <vector>
#if defined(HAVE_ACCEL_RUNTIME_ACL)
#include <acl/acl.h>
#else
#include <cuda_runtime_api.h>
#endif
extern "C" void triton_batch_copy_device_f32(const int64_t*,int,int,void*);
extern "C" void triton_copy_from_mat_f32(float*,const float*,int,int,int,int,void*);
namespace {
#if defined(HAVE_ACCEL_RUNTIME_ACL)
constexpr int kDescriptorWords=8; // 64-byte descriptor alignment for Ascend.
#else
constexpr int kDescriptorWords=6;
#endif
void fail(const char* call,int code){fprintf(stderr,"batch-copy: %s failed %d\n",call,code);std::abort();}
void check(const char* call,int code){if(code)fail(call,code);}
struct Slot {
  int64_t* device=nullptr;
#if !defined(HAVE_ACCEL_RUNTIME_ACL)
  int64_t* host=nullptr;
  cudaEvent_t done=nullptr;
  bool used=false;
#endif
};
struct Buffer {
#if defined(HAVE_ACCEL_RUNTIME_ACL)
 // Keep each table immutable across runtime/stream boundaries.
 // 4096 tables cap process-lifetime metadata storage at 32 MiB; fall back to
 // the original copy ABI after that cap instead of reusing a stale table.
 std::map<std::vector<int64_t>,Slot> immutable;
#else
 std::array<Slot,8> slots;
 unsigned current=0;
 Buffer(){for(auto& s:slots){check("cudaMalloc",cudaMalloc(reinterpret_cast<void**>(&s.device),128*6*sizeof(int64_t)));check("cudaMallocHost",cudaMallocHost(reinterpret_cast<void**>(&s.host),128*6*sizeof(int64_t)));check("cudaEventCreate",cudaEventCreateWithFlags(&s.done,cudaEventDisableTiming));}}
#endif
 // Process lifetime cache.  Releasing after runtime teardown is unsafe.
};
}
extern "C" void kaldi_batch_copy_mats_stream_f32(int count,const int32_t* rows,const int32_t* cols,const float* const* inputs,const int32_t* ldi,float* const* outputs,const int32_t* ldo,void* stream){
 if(count<=0)return;
 static thread_local Buffer* buffer=new Buffer();
 for(int start=0;start<count;start+=128){
  int n=std::min(128,count-start),tiles=1;
  std::array<int64_t,128*kDescriptorWords> desc{};
  for(int b=0;b<n;++b){int i=start+b;int64_t* d=desc.data()+b*kDescriptorWords;
   d[0]=reinterpret_cast<int64_t>(inputs[i]);d[1]=reinterpret_cast<int64_t>(outputs[i]);d[2]=rows[i];d[3]=cols[i];d[4]=ldi[i];d[5]=ldo[i];
   if(rows[i]<0||cols[i]<0)fail("negative shape",-1);
#if defined(HAVE_ACCEL_RUNTIME_ACL)
   const int64_t t=((int64_t(rows[i])+15)/16)*((int64_t(cols[i])+15)/16);
#else
   const int64_t t=(int64_t(rows[i])*cols[i]+255)/256;
#endif
   if(t>2147483647)fail("grid overflow",-1);tiles=std::max(tiles,int(t));
  }
#if defined(HAVE_ACCEL_RUNTIME_ACL)
  std::vector<int64_t> key(desc.data(),desc.data()+n*kDescriptorWords);
  auto found=buffer->immutable.find(key);
  if(found==buffer->immutable.end()){
   if(buffer->immutable.size()>=4096){
    static thread_local bool warned=false;
    if(!warned){fprintf(stderr,"BATCH_COPY_METADATA_CACHE_FULL fallback=original_per_matrix capacity=4096\n");warned=true;}
    for(int i=start;i<start+n;++i)triton_copy_from_mat_f32(outputs[i],inputs[i],rows[i],cols[i],ldo[i],ldi[i],stream);
    continue;
   }
   Slot fresh;check("aclrtMalloc",aclrtMalloc(reinterpret_cast<void**>(&fresh.device),128*kDescriptorWords*sizeof(int64_t),ACL_MEM_MALLOC_NORMAL_ONLY));
   check("aclrtMemcpy",aclrtMemcpy(fresh.device,128*kDescriptorWords*sizeof(int64_t),desc.data(),n*kDescriptorWords*sizeof(int64_t),ACL_MEMCPY_HOST_TO_DEVICE));
   found=buffer->immutable.emplace(std::move(key),fresh).first;
  }
  Slot& s=found->second;
  triton_batch_copy_device_f32(s.device,n,tiles,stream);
#else
  Slot& s=buffer->slots[buffer->current++%buffer->slots.size()];
  if(s.used)check("cudaEventSynchronize",cudaEventSynchronize(s.done));
  std::copy_n(desc.data(),n*6,s.host);
  check("cudaMemcpyAsync",cudaMemcpyAsync(s.device,s.host,n*6*sizeof(int64_t),cudaMemcpyHostToDevice,(cudaStream_t)stream));
  triton_batch_copy_device_f32(s.device,n,tiles,stream);
  check("cudaEventRecord",cudaEventRecord(s.done,(cudaStream_t)stream));s.used=true;
#endif
 }
}
extern "C" void kaldi_batch_copy_mats_f32(int count,const int32_t* rows,const int32_t* cols,const float* const* inputs,const int32_t* ldi,float* const* outputs,const int32_t* ldo){
 kaldi_batch_copy_mats_stream_f32(count,rows,cols,inputs,ldi,outputs,ldo,nullptr);
}

#endif
