#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
void triton_batch_copy_device_f32(const int64_t* descriptors, int count,
                                  int tiles, void* stream);
#ifdef __cplusplus
}
#endif
