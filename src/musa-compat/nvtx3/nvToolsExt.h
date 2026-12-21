#ifndef KALDI_MUSA_COMPAT_NVTOOLS_EXT_H_
#define KALDI_MUSA_COMPAT_NVTOOLS_EXT_H_

// MUSA toolkit has no NVTX equivalent; provide no-op stubs so that
// cudafeat/cudadecoder sources compile on MTT without code changes.

#define NVTX_VERSION 3
#define NVTX_EVENT_ATTRIB_STRUCT_SIZE (sizeof(nvtxEventAttributes_t))
#define NVTX_COLOR_ARGB 1
#define NVTX_MESSAGE_TYPE_ASCII 0

typedef unsigned int nvtxColor_t;
typedef unsigned int nvtxId_t;

typedef struct nvtxEventAttributes_t {
  unsigned int version;
  unsigned int size;
  unsigned int colorType;
  nvtxColor_t color;
  unsigned int messageType;
  const char* message;
} nvtxEventAttributes_t;

#ifdef __cplusplus
extern "C" {
#endif

static inline int nvtxRangePushEx(const nvtxEventAttributes_t* attrib) { (void)attrib; return 0; }
static inline int nvtxRangePushA(const char* name) { (void)name; return 0; }
// CUDA's nvtxRangePush(message) macro dispatches to nvtxRangePushA for ASCII.
static inline int nvtxRangePush(const char* name) { (void)name; return 0; }
static inline int nvtxRangePop(void) { return 0; }
static inline nvtxId_t nvtxRangeStartA(const char* name) { (void)name; return 0; }
static inline void nvtxRangeEnd(nvtxId_t id) { (void)id; }
static inline void nvtxNameOsThread(unsigned long long id, const char* name) { (void)id; (void)name; }
static inline void nvtxNameCudaStreamA(void* stream, const char* name) { (void)stream; (void)name; }

#ifdef __cplusplus
}
#endif

#endif  // KALDI_MUSA_COMPAT_NVTOOLS_EXT_H_
