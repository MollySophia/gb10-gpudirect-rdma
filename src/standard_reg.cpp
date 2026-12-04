// SPDX-License-Identifier: MIT OR GPL-2.0-only
#include "standard_reg.h"

#include <cuda.h>
#include <infiniband/verbs.h>
#include <dlfcn.h>
#include <cerrno>
#include <mutex>
#include <vector>
#include <unistd.h>

#undef ibv_reg_mr

extern "C" int gb10_map_device_with_handles(CUdeviceptr pointer, size_t size,
                                             uint32_t client, uint32_t memory);

namespace {

struct RegisteredBuffer {
    uint64_t base;
    size_t length;
    uint32_t client;
    uint32_t memory;
    int fd;
    bool owns_fd;
};

std::mutex registry_mutex;
std::vector<RegisteredBuffer> registry;

RegisteredBuffer *find_locked(uint64_t va, size_t length)
{
    for (auto &entry : registry) {
        if (va < entry.base)
            continue;
        uint64_t offset = va - entry.base;
        if (offset <= entry.length && length <= entry.length - offset)
            return &entry;
    }
    return nullptr;
}

int export_locked(RegisteredBuffer &entry)
{
    if (entry.fd < 0) {
        entry.fd = gb10_map_device_with_handles(entry.base, entry.length,
                                                entry.client, entry.memory);
        entry.owns_fd = entry.fd >= 0;
    }
    return entry.fd;
}

}

int gb10_verbs_track(uint64_t gpu_va, size_t length, uint32_t client, uint32_t memory)
{
    std::lock_guard<std::mutex> lock(registry_mutex);
    for (const auto &entry : registry) {
        if (entry.base == gpu_va)
            return -EEXIST;
    }
    registry.push_back({gpu_va, length, client, memory, -1, false});
    return 0;
}

int gb10_verbs_register(uint64_t gpu_va, size_t length, int dma_fd)
{
    std::lock_guard<std::mutex> lock(registry_mutex);
    for (auto &entry : registry) {
        if (entry.base == gpu_va) {
            if (entry.fd >= 0)
                return -EEXIST;
            entry.fd = dma_fd;
            entry.owns_fd = false;
            return 0;
        }
    }
    registry.push_back({gpu_va, length, 0, 0, dma_fd, false});
    return 0;
}

void gb10_verbs_unregister(uint64_t gpu_va)
{
    std::lock_guard<std::mutex> lock(registry_mutex);
    for (auto it = registry.begin(); it != registry.end(); ++it) {
        if (it->base == gpu_va) {
            if (it->owns_fd)
                close(it->fd);
            registry.erase(it);
            return;
        }
    }
}

extern "C" int gb10_get_dmabuf_handle(uint64_t gpu_va, size_t length, int *handle)
{
    if (!handle || !length)
        return CUDA_ERROR_INVALID_VALUE;

    std::lock_guard<std::mutex> lock(registry_mutex);
    RegisteredBuffer *entry = find_locked(gpu_va, length);
    if (!entry)
        return CUDA_ERROR_INVALID_VALUE;
    if (export_locked(*entry) < 0)
        return CUDA_ERROR_NOT_SUPPORTED;
    int fd = dup(entry->fd);
    if (fd < 0)
        return CUDA_ERROR_INVALID_VALUE;
    *handle = fd;
    return CUDA_SUCCESS;
}

extern "C" CUresult cuMemGetHandleForAddressRange(void *handle, CUdeviceptr dptr,
                                                   size_t size, CUmemRangeHandleType handleType,
                                                   unsigned long long flags)
{
    (void)flags;
    if (handleType != CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD)
        return CUDA_ERROR_NOT_SUPPORTED;
    return static_cast<CUresult>(gb10_get_dmabuf_handle(dptr, size,
                                                         static_cast<int *>(handle)));
}

extern "C" ibv_mr *ibv_reg_mr(ibv_pd *pd, void *address, size_t length, int access)
{
    using RegMr = ibv_mr *(*)(ibv_pd *, void *, size_t, int);
    static RegMr real_reg_mr = [] {
        return reinterpret_cast<RegMr>(dlsym(RTLD_NEXT, "ibv_reg_mr"));
    }();
    uint64_t va = reinterpret_cast<uintptr_t>(address);

    {
        std::lock_guard<std::mutex> lock(registry_mutex);
        RegisteredBuffer *entry = find_locked(va, length);
        if (entry) {
            int fd = export_locked(*entry);
            if (fd < 0) {
                errno = EIO;
                return nullptr;
            }
            return ibv_reg_dmabuf_mr(pd, va - entry->base, length, va, fd, access);
        }
    }
    return real_reg_mr(pd, address, length, access);
}
