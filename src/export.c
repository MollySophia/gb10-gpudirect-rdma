// SPDX-License-Identifier: MIT OR GPL-2.0-only
#include <cuda.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <sys/ioctl.h>
#include <unistd.h>

#include "../kernel/gb10_uapi.h"

void gpudirect_get_alloc(uint32_t *client, uint32_t *memory);

int gb10_map_device(CUdeviceptr pointer, size_t size)
{
    struct gb10_map_request request = {
        .gpu_va = pointer,
        .length = size,
        .bus = 1,
        .dma_fd = -1,
    };
    int fd = open("/dev/gb10_p2p", O_RDWR);

    if (fd < 0) {
        perror("open /dev/gb10_p2p");
        return -1;
    }
    gpudirect_get_alloc(&request.client, &request.memory);
    if (ioctl(fd, GB10_IOC_MAP, &request)) {
        perror("GB10_IOC_MAP");
        fprintf(stderr, "stage=%u RM status=%#x client=%#x memory=%#x\n",
                request.stage, request.rm_status, request.client, request.memory);
        close(fd);
        return -1;
    }
    close(fd);
    return request.dma_fd;
}
