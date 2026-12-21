// Explicit host/device storage used by the non-CUDA accelerator backend.
//
// CuMatrix and CuVector historically expose a host pointer when CUDA is not
// compiled in.  The Triton path used that pointer as a staging source on every
// operation.  This small owner keeps one device allocation for the lifetime of
// the owning object and records which copy is authoritative.  Sub-matrices and
// sub-vectors share the owner through std::shared_ptr, so a view never owns or
// frees the allocation itself.

#ifndef KALDI_ACCEL_ACCEL_RESIDENT_H_
#define KALDI_ACCEL_ACCEL_RESIDENT_H_

#include <cstddef>
#include <memory>
#include <map>
#include <cstdint>
#include <cstring>
#include <utility>
#include "accel/accel-host-memory.h"
#include <mutex>
#include <vector>
#include <cstdlib>

#include "accel/accel-common.h"
#include "accel/accel-memory.h"
#include "accel/accel-stream.h"
#include "accel/accel-device.h"
#include "accel/accel-allocator.h"

namespace kaldi {
namespace accel {

// Device allocations route through the cached region allocator once the
// device layer has enabled it (accel::SetAccelAllocatorEnabled, called by
// CuDevice after a device is selected), so accelerated decode holds the
// same proportionally sized device-memory region on non-CUDA platforms as
// CUDA-compat builds.  Before that (standalone accel tests, CPU fallback)
// the raw runtime malloc is used and freed symmetrically.  The caller
// tracks which path produced the pointer via *cached.
inline void* ResidentDeviceMalloc(size_t bytes, bool *cached) {
#if KALDI_ACCEL_ALLOCATOR_AVAILABLE == 1
  if (AccelAllocatorEnabled()) {
    *cached = true;
    return g_accel_allocator.MallocLocking(bytes);
  }
#endif
  *cached = false;
  void *ptr = NULL;
  AccelCheck(AccelMalloc(&ptr, bytes), "AccelMalloc resident storage");
  return ptr;
}

inline void ResidentDeviceFree(void *ptr, bool cached) {
  if (ptr == NULL) return;
#if KALDI_ACCEL_ALLOCATOR_AVAILABLE == 1
  if (cached) {
    g_accel_allocator.FreeLocking(ptr);
    return;
  }
#endif
  AccelCheck(AccelFree(ptr), "AccelFree resident storage");
}

struct AccelResidentStorage {
  void *device;
  void *host;
  size_t bytes;
  bool host_valid;
  bool device_valid;
  // True when 'device' was obtained from the cached region allocator (and
  // must therefore be freed through it); false when it came from the raw
  // runtime malloc.
  bool device_cached;
  size_t registry_slot = static_cast<size_t>(-1);  // under ResidentRegistryMutex

  static void SelectDeviceFromEnv() {
    const char *value = std::getenv("KALDI_ACCEL_DEVICE");
    if (value != NULL && value[0] != '\0') {
      int device = std::atoi(value);
      if (device >= 0)
        AccelCheck(AccelSetDevice(device), "AccelSetDevice resident");
    }
  }

  AccelResidentStorage()
      : device(NULL), host(NULL), bytes(0), host_valid(false),
        device_valid(false), device_cached(false) {}

  ~AccelResidentStorage() {
    if (device != NULL) {
      // Only synchronize when the device copy is authoritative: kernels
      // enqueued on the per-thread stream may still be writing this buffer,
      // and the freed region could be handed to another thread.  When the
      // device copy is not authoritative, the last transition went through
      // a stream-synchronizing host access (or the device was never used),
      // so no in-flight work can touch this buffer and the sync (one per
      // matrix Resize/Destroy, i.e. per component per chunk in nnet3) is
      // pure API overhead.
      if (device_valid) {
        SelectDeviceFromEnv();
        AccelCheck(AccelStreamSynchronize(AccelPerThreadDefaultStream()),
                   "AccelStreamSynchronize resident destruction");
      }
      ResidentDeviceFree(device, device_cached);
      device = NULL;
      device_cached = false;
    }
  }

  void Configure(void *host_ptr, size_t byte_count, bool host_is_valid) {
    if (host != host_ptr || bytes != byte_count) {
      if (device != NULL) {
        if (device_valid) {
          SelectDeviceFromEnv();
          AccelCheck(AccelStreamSynchronize(AccelPerThreadDefaultStream()),
                     "AccelStreamSynchronize resident resize");
        }
        ResidentDeviceFree(device, device_cached);
        device = NULL;
        device_cached = false;
      }
      host = host_ptr;
      bytes = byte_count;
      device_valid = false;
    }
    host_valid = host_is_valid;
  }

  // Boundary-ordering gate.  True when the device copy is authoritative,
  // meaning kernels enqueued on the per-thread stream may still be reading
  // or writing this buffer (the last producer enqueued a kernel and called
  // MarkDeviceDirty).  Boundary fast paths that issue plain (non-stream)
  // AccelMemcpy/AccelMemset calls on the device buffer must first complete
  // that work with AccelSyncResidentBoundary() (accel-stream.h).  When the
  // device copy is not authoritative, the last transition to that state went
  // through EnsureHost(), which already synchronized the stream, so no
  // in-flight work can touch this buffer and the sync can be skipped.
  // Evaluate BEFORE calling EnsureDevice(), which makes the device copy
  // authoritative again.
  bool BoundaryWorkMayBeInFlight() const {
    return device != NULL && device_valid;
  }

  void EnsureDeviceAllocation() {
    if (bytes == 0) return;
    // Like EnsureDevice() but never uploads: used by boundary functions that
    // are about to overwrite the whole resident device buffer from a host
    // source (or clear it), where a conditional H2D upload of stale host data
    // would be wasted bandwidth.
    SelectDeviceFromEnv();
    if (device == NULL)
      device = ResidentDeviceMalloc(bytes, &device_cached);
  }

  void EnsureDevice() {
    if (bytes == 0) return;
    // CNRT queues are thread-local and inherit the caller's current device.
    // Decoder worker threads may otherwise switch cards between allocation
    // and launch, yielding a delayed illegal-address error.  Resident
    // storage is intentionally pinned to the device selected by Kaldi.
    SelectDeviceFromEnv();
    if (device == NULL)
      device = ResidentDeviceMalloc(bytes, &device_cached);
    if (!device_valid && host_valid) {
      AccelCheck(AccelMemcpy(device, host, bytes, kAccelMemcpyHostToDevice),
                 "AccelMemcpy resident H2D");
      device_valid = true;
    }
  }

  void EnsureHost() {
    if (bytes == 0 || host == NULL || host_valid || !device_valid) return;
    // Triton launches on the per-thread CNRT queue.  A plain cnrtMemcpy is
    // not sufficient to establish ordering with work still queued there;
    // synchronize before reading back device results.
    SelectDeviceFromEnv();
    AccelCheck(AccelStreamSynchronize(AccelPerThreadDefaultStream()),
               "AccelStreamSynchronize resident D2H");
    AccelCheck(AccelMemcpy(host, device, bytes, kAccelMemcpyDeviceToHost),
               "AccelMemcpy resident D2H");
    host_valid = true;
  }

  void MarkDeviceDirty() {
    device_valid = true;
    host_valid = false;
  }

  void MarkHostDirty() {
    host_valid = true;
    device_valid = false;
  }
};

typedef std::shared_ptr<AccelResidentStorage> AccelResidentPtr;

// Fixed gather plans are reused across inference batches. Never key by the
// host address: CuSubArray may alias a mutable/recycled index buffer.
class ResidentIndexCache {
 public:
  ~ResidentIndexCache() {
    if (entries_.empty()) return;
    int current = -1;
    AccelCheck(AccelGetDevice(&current), "get gather cache device");
    if (current != device_) AccelCheck(AccelSetDevice(device_), "select gather device");
    for (auto &kv : entries_)
      ResidentDeviceFree(kv.second.ptr, kv.second.cached);
    if (current != device_) AccelCheck(AccelSetDevice(current), "restore device");
  }

 private:
  friend class ResidentBatch;
  std::mutex mutex_;
  int device_ = -1;
  size_t bytes_ = 0;
  struct Entry { void *ptr = nullptr; bool cached = false; };
  std::map<std::vector<int32_t>, Entry> entries_;
};

// Defer ownership release, not execution. Only the single-device inference
// thread that entered this scope may retire work into its current batch.
class ResidentBatch {
 public:
  static ResidentBatch *&Current();  // shared by libkaldi-* and the client
  explicit ResidentBatch(bool enable, ResidentIndexCache *cache = nullptr) {
    if (enable && !Current()) {
      AccelResidentStorage::SelectDeviceFromEnv();
      AccelCheck(AccelGetDevice(&device_), "get inference device");
      if (cache) {
        lease_ = std::unique_lock<std::mutex>(cache->mutex_, std::try_to_lock);
        if (lease_.owns_lock() && (cache->device_ < 0 || cache->device_ == device_)) {
          cache->device_ = device_;
          indices_ = cache;
        }
      }
      Current() = this;
    }
  }
  ResidentBatch(const ResidentBatch&) = delete;
  ResidentBatch& operator=(const ResidentBatch&) = delete;

  // Cache exclusively leased until the batch fence. A simultaneous worker
  // can still run using its normal private temporaries, without waiting.
  const int32_t *GatherIndices(const int32_t *src, size_t count) {
    constexpr size_t limit = size_t(16) << 20;
    if (!indices_ || !src || !count || count > limit / sizeof(*src))
      return nullptr;
    int device = -1;
    if (AccelGetDevice(&device) != kAccelSuccess || device != device_)
      return nullptr;
    auto &table = indices_->entries_;
    std::vector<int32_t> key(src, src + count);
    auto it = table.find(key);
    if (it != table.end())
      return static_cast<const int32_t*>(it->second.ptr);
    const size_t bytes = count * sizeof(*src);
    if (table.size() >= 512 || bytes > limit - indices_->bytes_ ||
        !AccelHostPinnedSupported()) return nullptr;
    auto inserted = table.emplace(std::move(key), ResidentIndexCache::Entry{});
    auto &entry = inserted.first->second;
    void *staging = nullptr;
    if (AccelHostAllocPinned(&staging, bytes) != kAccelSuccess || !staging) {
      table.erase(inserted.first);
      return nullptr;
    }
    uploads_.push_back(staging);
    std::memcpy(staging, src, bytes);
    entry.ptr = ResidentDeviceMalloc(bytes, &entry.cached);
    AccelStatus status = AccelMemcpyAsync(entry.ptr, staging, bytes,
        kAccelMemcpyHostToDevice, AccelPerThreadDefaultStream());
    if (status != kAccelSuccess) {
      ResidentDeviceFree(entry.ptr, entry.cached);
      table.erase(inserted.first);
      AccelCheck(status, "gather index upload");
      return nullptr;
    }
    indices_->bytes_ += bytes;
    return static_cast<const int32_t*>(entry.ptr);
  }

  bool Retire(const AccelResidentPtr &s) {
    if (!Accept(s->bytes)) return false;
    // InvalidateResident detaches the host pointer immediately. Only the
    // device allocation must outlive pending reads from the compute queue.
    residents_.push_back(s);
    return true;
  }
  bool Retire(void *ptr, size_t bytes, bool cached) {
    if (!Accept(bytes)) return false;
    temps_.push_back({ptr, cached});
    return true;
  }
  void Complete() {
    if (Current() != this) return;
    int device = -1;
    AccelCheck(AccelGetDevice(&device), "check inference device");
    if (device != device_) {
      AccelCheck(AccelSetDevice(device_), "restore batch device");
    }
    AccelCheck(AccelStreamSynchronize(AccelPerThreadDefaultStream()),
               "complete batch before host access and recycling");
    Current() = nullptr;
    for (void *ptr : uploads_)
      AccelCheck(AccelHostFreePinned(ptr), "release index staging");
    if (lease_.owns_lock()) lease_.unlock();
    residents_.clear();
    for (const auto &t : temps_) ResidentDeviceFree(t.ptr, t.cached);
    if (device != device_)
      AccelCheck(AccelSetDevice(device), "restore caller device");
  }
  ~ResidentBatch() { Complete(); }  // includes exceptional exits

 private:
  bool Accept(size_t bytes) {
    // Bound retention for unusually large computations. Fall back to the
    // original owner fence if there is no room or the device changed.
    // Include room for the final projection released between CopyRows and
    // Scale. This is an upper bound on deferred buffers, not a reservation.
    constexpr size_t limit = size_t(2304) << 20;
    int device = -1;
    if (bytes > limit - bytes_ ||
        AccelGetDevice(&device) != kAccelSuccess || device != device_)
      return false;
    bytes_ += bytes;
    return true;
  }
  int device_ = -1;
  size_t bytes_ = 0;
  std::unique_lock<std::mutex> lease_;
  ResidentIndexCache *indices_ = nullptr;
  std::vector<void*> uploads_;
  struct Temp { void *ptr; bool cached; };
  std::vector<Temp> temps_;
  std::vector<AccelResidentPtr> residents_;
};

inline std::vector<std::weak_ptr<AccelResidentStorage> > &ResidentRegistry() {
  static std::vector<std::weak_ptr<AccelResidentStorage> > registry;
  return registry;
}
inline std::mutex &ResidentRegistryMutex() {
  static std::mutex mutex;
  return mutex;
}
inline void RegisterResident(const AccelResidentPtr &storage) {
  std::lock_guard<std::mutex> lock(ResidentRegistryMutex());
  auto &reg = ResidentRegistry();
  if (storage->registry_slot < reg.size() &&
      reg[storage->registry_slot].lock() == storage) return;
  storage->registry_slot = reg.size();
  reg.push_back(storage);
}

// Caller holds the registry mutex. Keep registrations dense without shifting
// every subsequent entry when a temporary matrix is retired.
inline void RemoveResidentSlot(size_t i) {
  auto &reg = ResidentRegistry();
  if (i + 1 != reg.size()) {
    reg[i] = std::move(reg.back());
    if (auto moved = reg[i].lock()) moved->registry_slot = i;
  }
  reg.pop_back();
}
inline AccelResidentPtr FindResident(const void *ptr) {
  std::lock_guard<std::mutex> lock(ResidentRegistryMutex());
  const char *p = static_cast<const char *>(ptr);
  auto &reg = ResidentRegistry();
  for (size_t i = 0; i < reg.size();) {
    AccelResidentPtr s = reg[i].lock();
    if (!s) { RemoveResidentSlot(i); continue; }
    const char *base = static_cast<const char *>(s->host);
    if (base && p >= base && p < base + s->bytes) return s;
    ++i;
  }
  return AccelResidentPtr();
}

// Detach a storage from the registry when its owning matrix releases the
// host buffer (Resize/Swap/Destroy).  The host memory is about to be freed or
// handed to a plain Matrix, so later lookups must not resolve views of the
// old buffer to this storage: the allocator reuses addresses, and a stale
// entry would silently bind a new matrix's views to the old device buffer.
// Views that still hold the shared_ptr keep a coherent (but detached) copy;
// the device allocation is freed when the last holder goes away.
inline void InvalidateResident(const AccelResidentPtr &storage) {
  if (!storage) return;
  std::lock_guard<std::mutex> lock(ResidentRegistryMutex());
  // The batch holds a reference until the stream has completed. Outside
  // batch inference keep the original synchronous lifetime guarantee.
  if (storage->device_valid &&
      !(ResidentBatch::Current() && ResidentBatch::Current()->Retire(storage))) {
    storage->SelectDeviceFromEnv();
    AccelCheck(AccelStreamSynchronize(AccelPerThreadDefaultStream()),
               "AccelStreamSynchronize resident invalidate");
  }
  storage->host = NULL;
  storage->host_valid = false;
  storage->device_valid = false;
  auto &reg = ResidentRegistry();
  const size_t i = storage->registry_slot;
  if (i < reg.size() && reg[i].lock() == storage) RemoveResidentSlot(i);
  storage->registry_slot = static_cast<size_t>(-1);
}

}  // namespace accel
}  // namespace kaldi

#endif  // KALDI_ACCEL_ACCEL_RESIDENT_H_
