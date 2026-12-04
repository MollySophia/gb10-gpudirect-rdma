// SPDX-License-Identifier: MIT OR GPL-2.0-only
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

int gb10_get_dmabuf_handle(uint64_t gpu_va, size_t length, int *fd);
int gb10_verbs_track(uint64_t gpu_va, size_t length, uint32_t client, uint32_t memory);
int gb10_verbs_register(uint64_t gpu_va, size_t length, int dma_fd);
void gb10_verbs_unregister(uint64_t gpu_va);

#ifdef __cplusplus
}
#endif
