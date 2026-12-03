// SPDX-License-Identifier: MIT OR GPL-2.0-only
#include "push_rdma.h"

#include <cuda.h>
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <unistd.h>

extern "C" void gpudirect_capture_alloc(int enabled);
extern "C" int gb10_map_device(CUdeviceptr pointer, size_t size);

namespace {

__device__ uint32_t expected_word(size_t index, uint32_t sequence)
{
    return static_cast<uint32_t>(index * 2654435761ULL) ^ (sequence * 0x9e3779b9U);
}

__global__ void gpu_consumer(const uint32_t *data, uint32_t *errors,
                             uint32_t *control, int transfers, size_t words,
                             long long timeout_cycles)
{
    int lane = threadIdx.x;
    for (int sequence = 1; sequence <= transfers; sequence++) {
        if (lane == 0) {
            long long start = clock64();
            while (reinterpret_cast<volatile uint32_t *>(control)[0] <
                   static_cast<uint32_t>(sequence)) {
                __nanosleep(1000);
                if (clock64() - start > timeout_cycles) {
                    atomicExch(errors, ~0U);
                    break;
                }
            }
        }
        __syncthreads();
        if (*errors)
            return;
        __threadfence_system();

        for (size_t offset = static_cast<size_t>(lane) * 128;
             offset < words * sizeof(uint32_t); offset += 256 * 128) {
            uint64_t address = reinterpret_cast<uintptr_t>(data) + offset;
            asm volatile("discard.global.L2 [%0], 128;" :: "l"(address) : "memory");
        }
        __syncthreads();

        for (size_t i = lane; i < words; i += 256) {
            if (data[i] != expected_word(i, sequence))
                atomicAdd(errors, 1U);
        }
        __syncthreads();
        if (*errors)
            return;
        if (lane == 0) {
            __threadfence_system();
            reinterpret_cast<volatile uint32_t *>(control)[1] = sequence;
            __threadfence_system();
        }
        __syncthreads();
    }
}

void check(cudaError_t status, const char *operation)
{
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

void check(CUresult status, const char *operation)
{
    if (status != CUDA_SUCCESS)
        throw std::runtime_error(std::string(operation) + ": CUDA driver error");
}

}

int main(int argc, char **argv) try {
    if (argc < 2) {
        fprintf(stderr, "usage: %s HOST [--bytes N] [--transfers N]\n", argv[0]);
        return 2;
    }
    std::string host = argv[1];
    int port = 18516;
    int transfers = 20;
    size_t bytes = 2 * 1024 * 1024;
    std::string device = "rocep1s0f0";
    int gid = 5;
    for (int i = 2; i < argc; i++) {
        std::string option = argv[i];
        auto value = [&]() -> std::string {
            if (++i >= argc)
                throw std::runtime_error("missing option value");
            return argv[i];
        };
        if (option == "--port") port = std::stoi(value());
        else if (option == "--transfers") transfers = std::stoi(value());
        else if (option == "--bytes") bytes = std::stoull(value());
        else if (option == "--device") device = value();
        else if (option == "--gid") gid = std::stoi(value());
        else throw std::runtime_error("unknown option: " + option);
    }
    if (bytes % 4096 || transfers <= 0)
        throw std::runtime_error("bytes must be page aligned and transfers positive");

    check(cudaSetDevice(0), "cudaSetDevice");
    check(cudaFree(nullptr), "initialize CUDA");
    CUdeviceptr data = 0;
    gpudirect_capture_alloc(1);
    check(cuMemAlloc(&data, bytes), "cuMemAlloc payload");
    gpudirect_capture_alloc(0);
    int dma_fd = gb10_map_device(data, bytes);
    if (dma_fd < 0)
        throw std::runtime_error("payload dma-buf export failed");

    uint32_t *control = nullptr;
    uint32_t *device_control = nullptr;
    uint32_t *errors = nullptr;
    check(cudaHostAlloc(&control, 4096, cudaHostAllocMapped), "allocate host-pinned control");
    control[0] = control[1] = 0;
    check(cudaHostGetDevicePointer(&device_control, control, 0), "map control to GPU");
    check(cudaMalloc(&errors, sizeof(uint32_t)), "allocate error count");
    check(cudaMemset(errors, 0, sizeof(uint32_t)), "clear error count");

    gb10::PushMemory local;
    gb10::PushMemory remote;
    local.data_address = data;
    local.flag_address = reinterpret_cast<uintptr_t>(control);
    local.data_bytes = bytes;
    int rc = 1;

    {
        gb10::Connection connection;
        if (!gb10::open_push(connection, device, gid, host, port, false,
                             local, remote, dma_fd, control))
            throw std::runtime_error("push client setup failed");

        int clock_khz = 0;
        check(cuDeviceGetAttribute(&clock_khz, CU_DEVICE_ATTRIBUTE_CLOCK_RATE, 0),
              "query GPU clock");
        long long timeout_cycles = static_cast<long long>(clock_khz) * 10000;
        auto start = std::chrono::steady_clock::now();
        gpu_consumer<<<1, 256>>>(reinterpret_cast<const uint32_t *>(data), errors,
                                 device_control, transfers, bytes / sizeof(uint32_t),
                                 timeout_cycles);
        check(cudaGetLastError(), "launch persistent consumer");
        check(cudaDeviceSynchronize(), "persistent consumer completion");
        double milliseconds = std::chrono::duration<float, std::milli>(
            std::chrono::steady_clock::now() - start).count();
        uint32_t mismatches = 0;
        check(cudaMemcpy(&mismatches, errors, sizeof(mismatches), cudaMemcpyDeviceToHost),
              "read error count");
        printf("cpu_free,transfers,%d,bytes,%zu,total_ms,%.6f,payload_GB_s,%.3f,"
               "mismatches,%u,local_cpu_wqe,0,local_cpu_cq_poll,0\n",
               transfers, bytes, milliseconds, bytes * static_cast<double>(transfers) /
               (milliseconds * 1e6), mismatches);
        rc = mismatches ? 3 : 0;
    }

    close(dma_fd);
    check(cuMemFree(data), "free payload");
    check(cudaFree(errors), "free error count");
    check(cudaFreeHost(control), "free control page");
    return rc;
} catch (const std::exception &error) {
    fprintf(stderr, "%s\n", error.what());
    return 1;
}
