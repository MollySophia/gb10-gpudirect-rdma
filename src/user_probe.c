// SPDX-License-Identifier: MIT OR GPL-2.0-only
#include <cuda.h>
#include <infiniband/verbs.h>
#include <errno.h>
#include <fcntl.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include "gb10_uapi.h"
#include "standard_reg.h"

void gpudirect_capture_alloc(int enabled);
void gpudirect_get_alloc(uint32_t *client, uint32_t *memory);
int rdma_selftest(struct ibv_context *context, struct ibv_pd *pd,
                  struct ibv_mr *gpu_mr, CUdeviceptr gpu_ptr, size_t size);
CUresult gb10_discard_l2(CUdeviceptr pointer, size_t size);
int gpudirect_snoop_enabled(void);

static int run_device(const char *name, CUdeviceptr pointer, size_t size, int dma_fd)
{
    struct ibv_device **devices = ibv_get_device_list(NULL);
    struct ibv_context *context = NULL;
    struct ibv_pd *pd = NULL;
    struct ibv_mr *mr = NULL;
    int rc = -1;
    (void)dma_fd;

    if (!devices)
        return -1;
    for (int i = 0; devices[i]; i++) {
        if (!strcmp(ibv_get_device_name(devices[i]), name)) {
            context = ibv_open_device(devices[i]);
            break;
        }
    }
    if (!context) {
        fprintf(stderr, "device not found: %s\n", name);
        goto out;
    }
    pd = ibv_alloc_pd(context);
    if (!pd)
        goto out;
    errno = 0;
    mr = ibv_reg_mr(pd, (void *)pointer, size,
                    IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ |
                    IBV_ACCESS_REMOTE_WRITE);
    printf("device=%s ibv_reg_mr=%s errno=%d\n", name,
           mr ? "success" : "failed", errno);
    if (mr)
        rc = rdma_selftest(context, pd, mr, pointer, size);

out:
    if (mr)
        ibv_dereg_mr(mr);
    if (pd)
        ibv_dealloc_pd(pd);
    if (context)
        ibv_close_device(context);
    ibv_free_device_list(devices);
    return rc;
}

static int verify_cpu(unsigned char *cpu, CUdeviceptr pointer, size_t size)
{
    unsigned char *verify = malloc(size);
    size_t i;
    int rc = 0;

    if (!verify)
        return -1;
    for (i = 0; i < size; i++) {
        unsigned char expected = (unsigned char)((i * 29 + 7) ^ (i >> 11));
        if (cpu[i] != expected) {
            fprintf(stderr, "CPU read mismatch at %#zx: expected=%#x actual=%#x\n",
                    i, expected, cpu[i]);
            rc = -1;
            break;
        }
    }
    if (i == size)
        printf("CPU direct read: %zu bytes verified\n", size);

    for (i = 0; i < size; i++)
        cpu[i] = (unsigned char)((i * 73 + 41) ^ (i >> 9));
    __sync_synchronize();
    rc = gb10_discard_l2(pointer, size);
    if (rc == CUDA_SUCCESS)
        rc = cuMemcpyDtoH(verify, pointer, size);
    if (rc == CUDA_SUCCESS) {
        for (i = 0; i < size; i++) {
            unsigned char expected = (unsigned char)((i * 73 + 41) ^ (i >> 9));
            if (verify[i] != expected) {
                fprintf(stderr, "CPU write mismatch at %#zx: expected=%#x actual=%#x\n",
                        i, expected, verify[i]);
                rc = -1;
                break;
            }
        }
        if (i == size)
            printf("CPU direct write (%s) + CUDA readback: %zu bytes verified\n",
                   gpudirect_snoop_enabled() ? "snoop, no discard" : "L2 discard", size);
    }
    free(verify);
    return rc;
}

int main(int argc, char **argv)
{
    const uint64_t size = 2 * 1024 * 1024;
    const bool dual = argc > 1 && !strcmp(argv[1], "dual-pf");
    CUdevice dev;
    CUcontext ctx = NULL;
    CUdeviceptr ptr = 0;
    struct gb10_map_request req = {
        .length = size,
        .bus = 1,
        .dma_fd = -1,
    };

    CUresult rc = cuInit(0);
    printf("cuInit: %d\n", rc);
    if (rc != CUDA_SUCCESS)
        return 1;
    rc = cuDeviceGet(&dev, 0);
    printf("cuDeviceGet: %d\n", rc);
    rc = cuCtxCreate(&ctx, NULL, 0, dev);
    printf("cuCtxCreate: %d\n", rc);
    if (rc != CUDA_SUCCESS)
        return 1;

    gpudirect_capture_alloc(1);
    rc = cuMemAlloc(&ptr, size);
    gpudirect_capture_alloc(0);
    gpudirect_get_alloc(&req.client, &req.memory);
    printf("cuMemAlloc: rc=%d ptr=%#llx client=%#x memory=%#x\n", rc,
           (unsigned long long)ptr, req.client, req.memory);
    if (rc != CUDA_SUCCESS)
        return 1;
    rc = cuMemsetD32(ptr, 0x5a, size / 4);
    printf("cuMemsetD32: %d\n", rc);
    req.gpu_va = ptr;

    rc = gb10_verbs_track(ptr, size, req.client, req.memory);
    if (!rc)
        rc = cuMemGetHandleForAddressRange(&req.dma_fd, ptr, size,
                                           CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, 0);
    printf("cuMemGetHandleForAddressRange: rc=%d dma_fd=%d\n", rc, req.dma_fd);

    if (!rc && req.dma_fd >= 0) {
        unsigned char *cpu = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED,
                                  req.dma_fd, 0);
        if (cpu == MAP_FAILED) {
            perror("mmap dma-buf");
            cpu = NULL;
        } else {
            printf("CPU mmap before L2 synchronization: first=%#x (GPU memset was %#x)\n",
                   cpu[0], 0x5a);
        }

        rc = run_device("rocep1s0f0", ptr, size, req.dma_fd);
        if (dual && !rc)
            rc = run_device("roceP2p1s0f0", ptr, size, req.dma_fd);
        if (cpu && !rc)
            rc = verify_cpu(cpu, ptr, size);
        if (cpu)
            munmap(cpu, size);
        gb10_verbs_unregister(ptr);
        close(req.dma_fd);
    }
    cuMemFree(ptr);
    cuCtxDestroy(ctx);
    return rc ? 1 : 0;
}
