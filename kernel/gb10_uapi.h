// SPDX-License-Identifier: MIT OR GPL-2.0-only
#ifndef GB10_UAPI_H
#define GB10_UAPI_H

#include <linux/types.h>

struct gb10_map_request {
    __u64 gpu_va;
    __u64 length;
    __u32 domain;
    __u32 bus;
    __u32 dev;
    __u32 fn;
    __s32 dma_fd;
    __u32 client;
    __u32 memory;
    __u32 rm_status;
    __u32 stage;
};

#define GB10_IOC_MAP _IOWR('G', 1, struct gb10_map_request)

#endif
