// SPDX-License-Identifier: MIT OR GPL-2.0-only
#include "rdma.h"

#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <unistd.h>

extern "C" void gpudirect_capture_alloc(int enabled);
extern "C" int gb10_map_device(CUdeviceptr pointer, size_t size);
extern "C" CUresult gb10_discard_l2(CUdeviceptr pointer, size_t size);

namespace {

constexpr uint16_t weight_patterns[] = {
    0x3c00, 0xbc00, 0x3800, 0xb800, 0x3400, 0x0000, 0x4000, 0xc000,
};

void check(cudaError_t status, const char *operation)
{
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

void check(CUresult status, const char *operation)
{
    if (status != CUDA_SUCCESS) {
        const char *message = nullptr;
        cuGetErrorString(status, &message);
        throw std::runtime_error(std::string(operation) + ": " + (message ? message : "CUDA driver error"));
    }
}

__global__ void gemv_fp16(const uint4 *weights, const uint4 *input, float *output,
                          int rows, int columns)
{
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x & 31;
    float sum = 0;

    if (row >= rows)
        return;
    const uint4 *row_weights = weights + static_cast<size_t>(row) * columns / 8;
    for (int i = lane; i < columns / 8; i += 32) {
        uint4 w = row_weights[i];
        uint4 x = input[i];
        const half2 *wh = reinterpret_cast<const half2 *>(&w);
        const half2 *xh = reinterpret_cast<const half2 *>(&x);
        for (int j = 0; j < 4; j++) {
            float2 a = __half22float2(wh[j]);
            float2 b = __half22float2(xh[j]);
            sum = fmaf(a.x, b.x, sum);
            sum = fmaf(a.y, b.y, sum);
        }
    }
    for (int delta = 16; delta; delta /= 2)
        sum += __shfl_down_sync(0xffffffff, sum, delta);
    if (!lane)
        output[row] = sum;
}

void launch_gemv(const void *weights, const void *input, float *output, int rows, int columns)
{
    gemv_fp16<<<(rows + 7) / 8, 256>>>(static_cast<const uint4 *>(weights),
                                       static_cast<const uint4 *>(input), output,
                                       rows, columns);
}

void fill_weights(void *pointer, size_t bytes)
{
    uint16_t *values = static_cast<uint16_t *>(pointer);
    size_t count = bytes / sizeof(*values);
    for (size_t i = 0; i < count; i++)
        values[i] = weight_patterns[(i * 5 + (i >> 8)) & 7];
}

struct Allocation {
    std::string name;
    void *gpu = nullptr;
    void *cpu = nullptr;
    size_t bytes = 0;
    int dma_fd = -1;
    CUdeviceptr vmm_address = 0;
    CUmemGenericAllocationHandle vmm_handle = 0;
    void *staging = nullptr;

    Allocation(const std::string &mode, size_t size, bool pipeline) : name(mode), bytes(size)
    {
        bool direct = mode == "device-direct";
        bool device = direct || mode == "device" || mode == "device-staging";
        if (device) {
            if (direct) {
                CUdevice device_id;
                CUmemAllocationProp properties{};
                size_t granularity = 0;
                check(cuCtxGetDevice(&device_id), "cuCtxGetDevice");
                properties.type = CU_MEM_ALLOCATION_TYPE_PINNED;
                properties.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                properties.location.id = device_id;
                check(cuMemGetAllocationGranularity(&granularity, &properties,
                                                    CU_MEM_ALLOC_GRANULARITY_MINIMUM),
                      "device VMM granularity");
                bytes = (bytes + granularity - 1) / granularity * granularity;
                gpudirect_capture_alloc(1);
                check(cuMemCreate(&vmm_handle, bytes, &properties, 0),
                      "cuMemCreate direct device buffer");
                gpudirect_capture_alloc(0);
                check(cuMemAddressReserve(&vmm_address, bytes, 0, 0, 0),
                      "reserve direct VMM VA");
                check(cuMemMap(vmm_address, bytes, 0, vmm_handle, 0), "map direct VMM");
                CUmemAccessDesc access{};
                access.location = properties.location;
                access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                check(cuMemSetAccess(vmm_address, bytes, &access, 1), "direct VMM access");
                gpu = reinterpret_cast<void *>(vmm_address);
                dma_fd = gb10_map_device(vmm_address, bytes);
                if (dma_fd < 0)
                    throw std::runtime_error("device dma-buf export failed");
            } else {
                check(cudaMalloc(&gpu, bytes), "cudaMalloc");
            }
            if (pipeline && !direct)
                check(cudaHostAlloc(&staging, bytes, cudaHostAllocDefault), "allocate staging");
        } else if (mode == "mapped") {
            check(cudaHostAlloc(&cpu, bytes, cudaHostAllocMapped), "cudaHostAllocMapped");
            check(cudaHostGetDevicePointer(&gpu, cpu, 0), "cudaHostGetDevicePointer");
        } else if (mode == "managed" || mode == "managed-staging") {
            check(cudaMallocManaged(&gpu, bytes), "cudaMallocManaged");
            cpu = gpu;
            if (pipeline)
                check(cudaHostAlloc(&staging, bytes, cudaHostAllocDefault), "allocate managed staging");
        } else if (mode == "host-numa") {
            CUdevice device_id;
            int numa = -1;
            CUmemAllocationProp properties{};
            size_t granularity = 0;
            check(cuCtxGetDevice(&device_id), "cuCtxGetDevice");
            check(cuDeviceGetAttribute(&numa, CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, device_id),
                  "query host NUMA node");
            properties.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            properties.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
            properties.location.id = std::max(numa, 0);
            check(cuMemGetAllocationGranularity(&granularity, &properties,
                                                CU_MEM_ALLOC_GRANULARITY_MINIMUM),
                  "host NUMA granularity");
            if (bytes % granularity)
                throw std::runtime_error("allocation size is not host NUMA granularity aligned");
            check(cuMemCreate(&vmm_handle, bytes, &properties, 0), "cuMemCreate HOST_NUMA");
            check(cuMemAddressReserve(&vmm_address, bytes, 0, 0, 0), "reserve HOST_NUMA VA");
            check(cuMemMap(vmm_address, bytes, 0, vmm_handle, 0), "map HOST_NUMA");
            CUmemAccessDesc access[2]{};
            access[0].location = properties.location;
            access[1].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            access[1].location.id = device_id;
            access[0].flags = access[1].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
            check(cuMemSetAccess(vmm_address, bytes, access, 2), "HOST_NUMA access");
            gpu = cpu = reinterpret_cast<void *>(vmm_address);
        } else {
            throw std::runtime_error("unknown allocation mode: " + mode);
        }
    }

    ~Allocation()
    {
        if (staging)
            cudaFreeHost(staging);
        if (dma_fd >= 0) {
            close(dma_fd);
            if (gpu && !vmm_address) {
                cuMemFree(reinterpret_cast<CUdeviceptr>(gpu));
                gpu = nullptr;
            }
        }
        if (vmm_address) {
            cuMemUnmap(vmm_address, bytes);
            cuMemRelease(vmm_handle);
            cuMemAddressFree(vmm_address, bytes);
        } else if (name == "mapped") {
            if (cpu)
                cudaFreeHost(cpu);
        } else if (gpu) {
            cudaFree(gpu);
        }
    }

    void initialize_weights()
    {
        if (cpu && dma_fd < 0) {
            fill_weights(cpu, bytes);
            if (name == "managed" || name == "managed-staging") {
                CUmemLocation location{};
                location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                location.id = 0;
                check(cuMemPrefetchAsync(reinterpret_cast<CUdeviceptr>(gpu), bytes,
                                         location, 0, nullptr), "prefetch managed weights");
            }
            check(cudaDeviceSynchronize(), "initialize host-backed weights");
        } else {
            std::vector<uint16_t> host(bytes / sizeof(uint16_t));
            fill_weights(host.data(), bytes);
            check(cudaMemcpy(gpu, host.data(), bytes, cudaMemcpyHostToDevice),
                  "initialize device weights");
        }
    }
};

std::vector<float> cpu_reference(int rows, int columns, const std::vector<half> &input)
{
    std::vector<uint16_t> weights(static_cast<size_t>(rows) * columns);
    std::vector<float> output(rows);
    fill_weights(weights.data(), weights.size() * sizeof(uint16_t));
    for (int row = 0; row < rows; row++) {
        float sum = 0;
        for (int column = 0; column < columns; column++) {
            half weight;
            uint16_t bits = weights[static_cast<size_t>(row) * columns + column];
            memcpy(&weight, &bits, sizeof(weight));
            sum += __half2float(weight) * __half2float(input[column]);
        }
        output[row] = sum;
    }
    return output;
}

void verify_output(float *device_output, const std::vector<float> &expected)
{
    std::vector<float> observed(expected.size());
    check(cudaMemcpy(observed.data(), device_output, observed.size() * sizeof(float),
                     cudaMemcpyDeviceToHost), "read GEMV output");
    for (size_t i = 0; i < expected.size(); i++) {
        float tolerance = 0.002f * (1.0f + std::fabs(expected[i]));
        if (std::fabs(observed[i] - expected[i]) > tolerance) {
            fprintf(stderr, "GEMV mismatch at %zu: expected=%f actual=%f\n",
                    i, expected[i], observed[i]);
            throw std::runtime_error("GEMV output verification failed");
        }
    }
}

void *create_input(int columns, std::vector<half> &host)
{
    void *device = nullptr;
    host.resize(columns);
    for (int i = 0; i < columns; i++)
        host[i] = __float2half(((i % 31) - 15) * 0.03125f);
    check(cudaMalloc(&device, columns * sizeof(half)), "allocate GEMV input");
    check(cudaMemcpy(device, host.data(), columns * sizeof(half), cudaMemcpyHostToDevice),
          "copy GEMV input");
    return device;
}

float *create_output(int rows)
{
    float *output = nullptr;
    check(cudaMalloc(&output, rows * sizeof(float)), "allocate GEMV output");
    return output;
}

float time_gemv(Allocation &allocation, void *input, float *output, int rows, int columns,
                int iterations)
{
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start), "create start event");
    check(cudaEventCreate(&stop), "create stop event");
    for (int i = 0; i < 10; i++)
        launch_gemv(allocation.gpu, input, output, rows, columns);
    check(cudaDeviceSynchronize(), "warm GEMV");
    check(cudaEventRecord(start), "record GEMV start");
    for (int i = 0; i < iterations; i++)
        launch_gemv(allocation.gpu, input, output, rows, columns);
    check(cudaEventRecord(stop), "record GEMV stop");
    check(cudaEventSynchronize(stop), "synchronize GEMV");
    float milliseconds = 0;
    check(cudaEventElapsedTime(&milliseconds, start, stop), "GEMV elapsed");
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return milliseconds / iterations;
}

int run_gemv_benchmark(int rows, int columns, int iterations)
{
    void *input;
    float *output;
    std::vector<half> host_input;
    size_t bytes = static_cast<size_t>(rows) * columns * sizeof(half);
    std::vector<float> reference;

    check(cudaSetDevice(0), "cudaSetDevice");
    check(cudaFree(nullptr), "initialize CUDA");
    input = create_input(columns, host_input);
    output = create_output(rows);
    reference = cpu_reference(rows, columns, host_input);
    printf("mode,rows,columns,weight_bytes,gemv_ms,gemv_GB_s\n");
    for (const std::string &mode : {"device", "managed", "mapped", "host-numa", "device-direct"}) {
        Allocation allocation(mode, bytes, false);
        allocation.initialize_weights();
        float milliseconds = time_gemv(allocation, input, output, rows, columns, iterations);
        verify_output(output, reference);
        printf("%s,%d,%d,%zu,%.6f,%.3f\n", mode.c_str(), rows, columns, bytes,
               milliseconds, bytes / (milliseconds * 1e6));
    }
    cudaFree(output);
    cudaFree(input);
    return 0;
}

void check(cublasStatus_t status, const char *operation)
{
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(operation) + ": " + cublasGetStatusString(status));
}

cublasHandle_t cublas_handle()
{
    static cublasHandle_t handle = [] {
        cublasHandle_t created = nullptr;
        check(cublasCreate(&created), "cublasCreate");
        check(cublasSetMathMode(created, CUBLAS_TENSOR_OP_MATH), "enable Tensor Op math");
        return created;
    }();
    return handle;
}

void launch_gemm(const void *weights, const void *input, float *output,
                 int rows, int columns, int vectors)
{
    float alpha = 1;
    float beta = 0;
    check(cublasGemmEx(cublas_handle(), CUBLAS_OP_N, CUBLAS_OP_N,
                       vectors, rows, columns, &alpha,
                       input, CUDA_R_16F, vectors,
                       weights, CUDA_R_16F, columns, &beta,
                       output, CUDA_R_32F, vectors,
                       CUBLAS_COMPUTE_32F_FAST_16F, CUBLAS_GEMM_DEFAULT),
          "cublasGemmEx FP16/FP32");
}

float time_gemm(Allocation &allocation, const void *input, float *output,
                int rows, int columns, int vectors, int iterations)
{
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start), "create GEMM start event");
    check(cudaEventCreate(&stop), "create GEMM stop event");
    for (int i = 0; i < 5; i++)
        launch_gemm(allocation.gpu, input, output, rows, columns, vectors);
    check(cudaDeviceSynchronize(), "warm GEMM");
    check(cudaEventRecord(start), "record GEMM start");
    for (int i = 0; i < iterations; i++)
        launch_gemm(allocation.gpu, input, output, rows, columns, vectors);
    check(cudaEventRecord(stop), "record GEMM stop");
    check(cudaEventSynchronize(stop), "synchronize GEMM");
    float milliseconds = 0;
    check(cudaEventElapsedTime(&milliseconds, start, stop), "GEMM elapsed");
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return milliseconds / iterations;
}

int run_gemm_benchmark(int rows, int columns, int vectors, int iterations)
{
    size_t bytes = static_cast<size_t>(rows) * columns * sizeof(half);
    size_t input_count = static_cast<size_t>(columns) * vectors;
    std::vector<half> host_input(input_count);
    std::vector<float> reference(static_cast<size_t>(rows) * vectors);
    void *input = nullptr;
    float *output = nullptr;

    check(cudaSetDevice(0), "cudaSetDevice");
    check(cudaFree(nullptr), "initialize CUDA");
    for (size_t i = 0; i < input_count; i++) {
        int column = i % vectors;
        host_input[i] = __float2half(((int((i * 7 + column * 11) % 31)) - 15) * 0.03125f);
    }
    check(cudaMalloc(&input, input_count * sizeof(half)), "allocate GEMM inputs");
    check(cudaMemcpy(input, host_input.data(), input_count * sizeof(half), cudaMemcpyHostToDevice),
          "copy GEMM inputs");
    check(cudaMalloc(&output, reference.size() * sizeof(float)), "allocate GEMM outputs");
    printf("mode,rows,columns,vectors,weight_bytes,gemm_ms,gemm_TFLOP_s\n");

    for (const std::string &mode : {"device", "managed", "mapped", "host-numa", "device-direct"}) {
        Allocation allocation(mode, bytes, false);
        allocation.initialize_weights();
        float milliseconds = time_gemm(allocation, input, output, rows, columns, vectors, iterations);
        std::vector<float> observed(reference.size());
        check(cudaMemcpy(observed.data(), output, observed.size() * sizeof(float),
                         cudaMemcpyDeviceToHost), "read GEMM output");
        for (const auto &sample : {std::pair<int, int>{0, 0}, {rows - 1, vectors - 1},
                                   {rows / 2, vectors / 2}, {rows / 3, vectors / 3}}) {
            float expected = 0;
            for (int k = 0; k < columns; k++) {
                size_t index = static_cast<size_t>(sample.first) * columns + k;
                half weight;
                uint16_t bits = weight_patterns[(index * 5 + (index >> 8)) & 7];
                memcpy(&weight, &bits, sizeof(weight));
                expected += __half2float(weight) *
                            __half2float(host_input[static_cast<size_t>(k) * vectors + sample.second]);
            }
            float actual = observed[static_cast<size_t>(sample.first) * vectors + sample.second];
            if (std::fabs(actual - expected) > 0.01f * (1.0f + std::fabs(expected)))
                throw std::runtime_error("GEMM CPU sample mismatch in " + mode);
        }
        if (mode == "device")
            reference = observed;
        else if (observed != reference)
            throw std::runtime_error("GEMM full-output mismatch in " + mode);
        double operations = 2.0 * rows * columns * vectors;
        printf("%s,%d,%d,%d,%zu,%.6f,%.3f\n", mode.c_str(), rows, columns, vectors,
               bytes, milliseconds, operations / (milliseconds * 1e9));
    }
    cudaFree(output);
    cudaFree(input);
    return 0;
}

void register_paths(gb10::Connection &connection, Allocation &allocation)
{
    for (size_t i = 0; i < connection.paths.size(); i++) {
        void *cpu = allocation.staging ? allocation.staging : allocation.cpu;
        if (!gb10::register_destination(connection, i, cpu,
                                        reinterpret_cast<CUdeviceptr>(allocation.gpu),
                                        allocation.bytes, allocation.dma_fd))
            throw std::runtime_error("register RDMA destination");
    }
}

void unregister_paths(gb10::Connection &connection)
{
    for (gb10::Path &path : connection.paths) {
        if (path.mr && ibv_dereg_mr(path.mr))
            throw std::runtime_error("deregister RDMA destination");
        path.mr = nullptr;
    }
}

void run_pipeline_mode(gb10::Connection &connection, const std::string &mode,
                       int rows, int columns, int iterations)
{
    size_t bytes = static_cast<size_t>(rows) * columns * sizeof(half);
    Allocation allocation(mode, bytes, true);
    std::vector<half> host_input;
    void *input = create_input(columns, host_input);
    float *output = create_output(rows);
    std::vector<float> reference = cpu_reference(rows, columns, host_input);
    std::vector<float> rdma_ms, publish_ms, gemv_ms, total_ms;

    register_paths(connection, allocation);
    for (int iteration = 0; iteration < iterations + 3; iteration++) {
        auto start = std::chrono::steady_clock::now();
        if (!gb10::read_remote(connection, 0, 0, bytes))
            throw std::runtime_error("RDMA pipeline read failed");
        auto received = std::chrono::steady_clock::now();
        if (allocation.dma_fd >= 0) {
            check(gb10_discard_l2(reinterpret_cast<CUdeviceptr>(allocation.gpu), bytes),
                  "discard RDMA-written L2 lines");
        } else if (allocation.staging) {
            check(cudaMemcpyAsync(allocation.gpu, allocation.staging, bytes,
                                  cudaMemcpyHostToDevice), "upload staging weights");
            check(cudaStreamSynchronize(nullptr), "synchronize staging upload");
        }
        auto published = std::chrono::steady_clock::now();
        launch_gemv(allocation.gpu, input, output, rows, columns);
        check(cudaDeviceSynchronize(), "pipeline GEMV");
        auto finish = std::chrono::steady_clock::now();
        if (iteration == 0)
            verify_output(output, reference);
        if (iteration >= 3) {
            rdma_ms.push_back(std::chrono::duration<float, std::milli>(received - start).count());
            publish_ms.push_back(std::chrono::duration<float, std::milli>(published - received).count());
            gemv_ms.push_back(std::chrono::duration<float, std::milli>(finish - published).count());
            total_ms.push_back(std::chrono::duration<float, std::milli>(finish - start).count());
        }
    }
    unregister_paths(connection);
    cudaFree(output);
    cudaFree(input);
    auto median = [](std::vector<float> values) {
        std::sort(values.begin(), values.end());
        return values[values.size() / 2];
    };
    float total = median(total_ms);
    printf("pipeline,%s,paths,%zu,iterations,%d,rdma_ms,%.6f,publish_ms,%.6f,"
           "gemv_ms,%.6f,total_ms,%.6f,total_GB_s,%.3f\n",
           mode.c_str(), connection.paths.size(), iterations, median(rdma_ms),
           median(publish_ms), median(gemv_ms), total, bytes / (total * 1e6));
}

int run_pipeline(const std::string &host, int control_port, int paths, int rows,
                 int columns, int iterations, const std::string &only_mode)
{
    gb10::Connection connection;
    std::vector<std::string> devices{"rocep1s0f0", "roceP2p1s0f0"};
    std::vector<int> gids(paths, 5);
    std::vector<std::string> modes{"device-staging", "managed-staging", "mapped",
                                   "host-numa", "device-direct"};

    devices.resize(paths);
    check(cudaSetDevice(0), "cudaSetDevice");
    check(cudaFree(nullptr), "initialize CUDA");
    if (!gb10::open_client(connection, devices, gids, host, control_port))
        throw std::runtime_error("connect RDMA server");
    size_t bytes = static_cast<size_t>(rows) * columns * sizeof(half);
    if (connection.remote_size != bytes)
        throw std::runtime_error("server and client matrix sizes differ");
    printf("pipeline_mode,paths,iterations,rdma_ms,publish_ms,gemv_ms,total_ms,total_GB_s\n");
    for (const std::string &mode : modes) {
        if (only_mode.empty() || only_mode == mode)
            run_pipeline_mode(connection, mode, rows, columns, iterations);
    }
    return 0;
}

void verify_expert_output(const float *device_output, const std::vector<half> &host_input,
                          int rows, int columns, int vectors,
                          std::vector<float> &reference)
{
    std::vector<float> observed(static_cast<size_t>(rows) * vectors);
    check(cudaMemcpy(observed.data(), device_output, observed.size() * sizeof(float),
                     cudaMemcpyDeviceToHost), "read expert output");
    for (const auto &sample : {std::pair<int, int>{0, 0}, {rows - 1, vectors - 1},
                               {rows / 2, vectors / 2}, {rows / 3, vectors / 3}}) {
        float expected = 0;
        for (int k = 0; k < columns; k++) {
            size_t index = static_cast<size_t>(sample.first) * columns + k;
            half weight;
            uint16_t bits = weight_patterns[(index * 5 + (index >> 8)) & 7];
            memcpy(&weight, &bits, sizeof(weight));
            expected += __half2float(weight) *
                        __half2float(host_input[static_cast<size_t>(k) * vectors + sample.second]);
        }
        float actual = observed[static_cast<size_t>(sample.first) * vectors + sample.second];
        if (std::fabs(actual - expected) > 0.01f * (1.0f + std::fabs(expected)))
            throw std::runtime_error("expert CPU sample mismatch");
    }
    if (reference.empty())
        reference = observed;
    else if (observed != reference)
        throw std::runtime_error("expert full-output mismatch");
}

void run_expert_mode(gb10::Connection &connection, const std::string &mode,
                     int rows, int columns, int vectors, int iterations, int reuse,
                     std::vector<float> &reference)
{
    size_t bytes = static_cast<size_t>(rows) * columns * sizeof(half);
    size_t input_count = static_cast<size_t>(columns) * vectors;
    Allocation expert(mode, bytes, true);
    std::vector<half> host_input(input_count);
    void *input = nullptr;
    float *output = nullptr;
    std::vector<float> rdma_ms, publish_ms, gemm_ms, total_ms;

    for (size_t i = 0; i < input_count; i++) {
        int column = i % vectors;
        host_input[i] = __float2half(((int((i * 7 + column * 11) % 31)) - 15) * 0.03125f);
    }
    check(cudaMalloc(&input, input_count * sizeof(half)), "allocate expert input");
    check(cudaMemcpy(input, host_input.data(), input_count * sizeof(half),
                     cudaMemcpyHostToDevice), "copy expert input");
    check(cudaMalloc(&output, static_cast<size_t>(rows) * vectors * sizeof(float)),
          "allocate expert output");
    register_paths(connection, expert);

    cudaEvent_t gemm_start, gemm_stop;
    check(cudaEventCreate(&gemm_start), "expert GEMM start event");
    check(cudaEventCreate(&gemm_stop), "expert GEMM stop event");
    for (int iteration = 0; iteration < iterations + 3; iteration++) {
        auto start = std::chrono::steady_clock::now();
        if (!gb10::read_remote(connection, 0, 0, bytes))
            throw std::runtime_error("expert RDMA READ failed");
        auto received = std::chrono::steady_clock::now();
        if (expert.dma_fd >= 0) {
            check(gb10_discard_l2(reinterpret_cast<CUdeviceptr>(expert.gpu), bytes),
                  "discard expert L2 lines");
        } else if (expert.staging) {
            check(cudaMemcpyAsync(expert.gpu, expert.staging, bytes, cudaMemcpyHostToDevice),
                  "upload expert staging");
            check(cudaStreamSynchronize(nullptr), "synchronize expert upload");
        }
        auto published = std::chrono::steady_clock::now();
        check(cudaEventRecord(gemm_start), "record expert GEMM start");
        for (int repeated = 0; repeated < reuse; repeated++)
            launch_gemm(expert.gpu, input, output, rows, columns, vectors);
        check(cudaEventRecord(gemm_stop), "record expert GEMM stop");
        check(cudaDeviceSynchronize(), "expert GEMM");
        auto finish = std::chrono::steady_clock::now();
        if (iteration == 0)
            verify_expert_output(output, host_input, rows, columns, vectors, reference);
        if (iteration >= 3) {
            float gpu_ms = 0;
            check(cudaEventElapsedTime(&gpu_ms, gemm_start, gemm_stop), "expert GEMM elapsed");
            rdma_ms.push_back(std::chrono::duration<float, std::milli>(received - start).count());
            publish_ms.push_back(std::chrono::duration<float, std::milli>(published - received).count());
            gemm_ms.push_back(gpu_ms);
            total_ms.push_back(std::chrono::duration<float, std::milli>(finish - start).count());
        }
    }
    cudaEventDestroy(gemm_start);
    cudaEventDestroy(gemm_stop);
    unregister_paths(connection);
    cudaFree(output);
    cudaFree(input);
    auto median = [](std::vector<float> values) {
        std::sort(values.begin(), values.end());
        return values[values.size() / 2];
    };
    float total = median(total_ms);
    double operations = 2.0 * rows * columns * vectors * reuse;
    printf("expert,%s,paths,%zu,rows,%d,columns,%d,N,%d,reuse,%d,weight_bytes,%zu,"
           "rdma_ms,%.6f,publish_ms,%.6f,compute_ms,%.6f,per_gemm_ms,%.6f,"
           "gemm_TFLOP_s,%.3f,total_ms,%.6f,total_GB_s,%.3f\n",
           mode.c_str(), connection.paths.size(), rows, columns, vectors, reuse, bytes,
           median(rdma_ms), median(publish_ms), median(gemm_ms),
           median(gemm_ms) / reuse, operations / (median(gemm_ms) * 1e9),
           total, bytes / (total * 1e6));
}

int run_expert(const std::string &host, int control_port, int paths, int rows,
               int columns, int vectors, int iterations, int reuse,
               const std::string &only_mode)
{
    gb10::Connection connection;
    std::vector<std::string> devices{"rocep1s0f0", "roceP2p1s0f0"};
    std::vector<int> gids(paths, 5);
    std::vector<std::string> modes{"device-staging", "mapped", "host-numa", "device-direct"};
    std::vector<float> reference;
    size_t bytes = static_cast<size_t>(rows) * columns * sizeof(half);

    devices.resize(paths);
    check(cudaSetDevice(0), "cudaSetDevice");
    check(cudaFree(nullptr), "initialize CUDA");
    if (!gb10::open_client(connection, devices, gids, host, control_port))
        throw std::runtime_error("connect expert RDMA server");
    if (connection.remote_size != bytes)
        throw std::runtime_error("server and client expert sizes differ");
    printf("expert_mode,paths,rows,columns,N,reuse,weight_bytes,rdma_ms,publish_ms,"
           "compute_ms,per_gemm_ms,gemm_TFLOP_s,total_ms,total_GB_s\n");
    for (const std::string &mode : modes) {
        if (only_mode.empty() || only_mode == mode)
            run_expert_mode(connection, mode, rows, columns, vectors, iterations, reuse, reference);
    }
    return 0;
}

__global__ void reduce_partial(const float *local, const float *remote, float *output,
                               size_t count)
{
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (; i < count; i += stride)
        output[i] = local[i] + remote[i];
}

float remote_partial_value(size_t index)
{
    return (static_cast<int>(index % 13) - 6) * 0.03125f;
}

void verify_tp_output(const float *device_output, const std::vector<half> &host_input,
                      int rows, int columns, int vectors, std::vector<float> &reference,
                      bool set_reference)
{
    std::vector<float> observed(static_cast<size_t>(rows) * vectors);
    check(cudaMemcpy(observed.data(), device_output, observed.size() * sizeof(float),
                     cudaMemcpyDeviceToHost), "read TP output");
    for (const auto &sample : {std::pair<int, int>{0, 0}, {rows - 1, vectors - 1},
                               {rows / 2, vectors / 2}, {rows / 3, vectors / 3}}) {
        float expected = 0;
        for (int k = 0; k < columns; k++) {
            size_t index = static_cast<size_t>(sample.first) * columns + k;
            half weight;
            uint16_t bits = weight_patterns[(index * 5 + (index >> 8)) & 7];
            memcpy(&weight, &bits, sizeof(weight));
            expected += __half2float(weight) *
                        __half2float(host_input[static_cast<size_t>(k) * vectors + sample.second]);
        }
        size_t output_index = static_cast<size_t>(sample.first) * vectors + sample.second;
        expected += remote_partial_value(output_index);
        float actual = observed[output_index];
        if (std::fabs(actual - expected) > 0.01f * (1.0f + std::fabs(expected)))
            throw std::runtime_error("TP CPU sample mismatch");
    }
    if (set_reference)
        reference = observed;
    else if (observed != reference)
        throw std::runtime_error("TP full-output mismatch");
}

void run_tp_mode(gb10::Connection &connection, const std::string &mode,
                 int rows, int columns, int vectors, int iterations,
                 std::vector<float> &reference)
{
    size_t weight_bytes = static_cast<size_t>(rows) * columns * sizeof(half);
    size_t activation_bytes = static_cast<size_t>(rows) * vectors * sizeof(float);
    size_t receive_bytes = (activation_bytes + 65535) & ~size_t(65535);
    if (mode == "host-numa")
        receive_bytes = (activation_bytes + 2097151) & ~size_t(2097151);
    Allocation weights("device", weight_bytes, false);
    Allocation receive(mode, receive_bytes, true);
    std::vector<half> host_input(static_cast<size_t>(columns) * vectors);
    void *input = nullptr;
    float *local = nullptr;
    float *output = nullptr;
    std::vector<float> gemm_ms, rdma_ms, publish_ms, reduce_ms, total_ms;

    weights.initialize_weights();
    for (size_t i = 0; i < host_input.size(); i++) {
        int column = i % vectors;
        host_input[i] = __float2half(((int((i * 7 + column * 11) % 31)) - 15) * 0.03125f);
    }
    check(cudaMalloc(&input, host_input.size() * sizeof(half)), "allocate TP input");
    check(cudaMemcpy(input, host_input.data(), host_input.size() * sizeof(half),
                     cudaMemcpyHostToDevice), "copy TP input");
    check(cudaMalloc(&local, activation_bytes), "allocate local TP partial");
    check(cudaMalloc(&output, activation_bytes), "allocate TP output");
    register_paths(connection, receive);

    cudaEvent_t gemm_start, gemm_stop;
    check(cudaEventCreate(&gemm_start), "TP start event");
    check(cudaEventCreate(&gemm_stop), "TP stop event");
    for (int iteration = 0; iteration < iterations + 3; iteration++) {
        auto start = std::chrono::steady_clock::now();
        check(cudaEventRecord(gemm_start), "record TP GEMM start");
        launch_gemm(weights.gpu, input, local, rows, columns, vectors);
        check(cudaEventRecord(gemm_stop), "record TP GEMM stop");
        auto rdma_start = std::chrono::steady_clock::now();
        if (!gb10::read_remote(connection, 0, 0, activation_bytes))
            throw std::runtime_error("TP RDMA READ failed");
        auto received = std::chrono::steady_clock::now();
        if (receive.dma_fd >= 0) {
            check(gb10_discard_l2(reinterpret_cast<CUdeviceptr>(receive.gpu), activation_bytes),
                  "discard TP receive L2 lines");
        } else if (receive.staging) {
            check(cudaMemcpyAsync(receive.gpu, receive.staging, activation_bytes,
                                  cudaMemcpyHostToDevice), "upload TP partial");
            check(cudaStreamSynchronize(nullptr), "synchronize TP upload");
        }
        auto published = std::chrono::steady_clock::now();
        reduce_partial<<<256, 256>>>(local, static_cast<const float *>(receive.gpu), output,
                                     activation_bytes / sizeof(float));
        check(cudaDeviceSynchronize(), "TP reduce");
        auto finish = std::chrono::steady_clock::now();
        if (iteration == 0)
            verify_tp_output(output, host_input, rows, columns, vectors, reference,
                             reference.empty());
        if (iteration >= 3) {
            float gpu_ms = 0;
            check(cudaEventElapsedTime(&gpu_ms, gemm_start, gemm_stop), "TP GEMM elapsed");
            gemm_ms.push_back(gpu_ms);
            rdma_ms.push_back(std::chrono::duration<float, std::milli>(received - rdma_start).count());
            publish_ms.push_back(std::chrono::duration<float, std::milli>(published - received).count());
            reduce_ms.push_back(std::chrono::duration<float, std::milli>(finish - published).count());
            total_ms.push_back(std::chrono::duration<float, std::milli>(finish - start).count());
        }
    }
    cudaEventDestroy(gemm_start);
    cudaEventDestroy(gemm_stop);
    unregister_paths(connection);
    cudaFree(output);
    cudaFree(local);
    cudaFree(input);
    auto median = [](std::vector<float> values) {
        std::sort(values.begin(), values.end());
        return values[values.size() / 2];
    };
    float total = median(total_ms);
    printf("tp,%s,paths,%zu,rows,%d,columns,%d,N,%d,activation_bytes,%zu,"
           "gemm_ms,%.6f,rdma_ms,%.6f,publish_ms,%.6f,reduce_ms,%.6f,"
           "total_ms,%.6f,activation_GB_s,%.3f\n",
           mode.c_str(), connection.paths.size(), rows, columns, vectors,
           activation_bytes, median(gemm_ms), median(rdma_ms), median(publish_ms),
           median(reduce_ms), total, activation_bytes / (total * 1e6));
}

int run_tp(const std::string &host, int control_port, int paths, int rows,
           int columns, int vectors, int iterations, const std::string &only_mode)
{
    gb10::Connection connection;
    std::vector<std::string> devices{"rocep1s0f0", "roceP2p1s0f0"};
    std::vector<int> gids(paths, 5);
    std::vector<std::string> modes{"device-staging", "mapped", "host-numa", "device-direct"};
    std::vector<float> reference;
    size_t activation_bytes = static_cast<size_t>(rows) * vectors * sizeof(float);

    devices.resize(paths);
    check(cudaSetDevice(0), "cudaSetDevice");
    check(cudaFree(nullptr), "initialize CUDA");
    if (!gb10::open_client(connection, devices, gids, host, control_port))
        throw std::runtime_error("connect TP RDMA server");
    if (connection.remote_size != activation_bytes)
        throw std::runtime_error("server and client TP activation sizes differ");
    printf("tp_mode,paths,rows,columns,N,activation_bytes,gemm_ms,rdma_ms,"
           "publish_ms,reduce_ms,total_ms,activation_GB_s\n");
    for (const std::string &mode : modes) {
        if (only_mode.empty() || only_mode == mode)
            run_tp_mode(connection, mode, rows, columns, vectors, iterations, reference);
    }
    return 0;
}

__global__ void softmax_to_fp16(float *scores, half *probabilities, int sequence,
                                float scale)
{
    __shared__ float reduction[256];
    int lane = threadIdx.x;
    size_t row = blockIdx.x;
    float *input = scores + row * sequence;
    float local_max = -INFINITY;
    float local_sum = 0;

    for (int i = lane; i < sequence; i += 256)
        local_max = fmaxf(local_max, input[i] * scale);
    reduction[lane] = local_max;
    __syncthreads();
    for (int delta = 128; delta; delta /= 2) {
        if (lane < delta)
            reduction[lane] = fmaxf(reduction[lane], reduction[lane + delta]);
        __syncthreads();
    }
    float maximum = reduction[0];
    for (int i = lane; i < sequence; i += 256)
        local_sum += expf(input[i] * scale - maximum);
    reduction[lane] = local_sum;
    __syncthreads();
    for (int delta = 128; delta; delta /= 2) {
        if (lane < delta)
            reduction[lane] += reduction[lane + delta];
        __syncthreads();
    }
    float inverse_sum = 1.0f / reduction[0];
    for (int i = lane; i < sequence; i += 256)
        probabilities[row * sequence + i] =
            __float2half(expf(input[i] * scale - maximum) * inverse_sum);
}

void launch_attention(const void *kv, const half *queries, float *scores,
                      half *probabilities, float *output, int sequence, int heads,
                      int dimension, int vectors)
{
    const half *keys_transposed = static_cast<const half *>(kv);
    const half *values = keys_transposed + static_cast<size_t>(sequence) * heads * dimension;
    size_t kv_head_stride = static_cast<size_t>(sequence) * dimension;
    size_t query_head_stride = static_cast<size_t>(vectors) * dimension;
    size_t score_head_stride = static_cast<size_t>(vectors) * sequence;

    for (int head = 0; head < heads; head++)
        launch_gemm(queries + head * query_head_stride, keys_transposed + head * kv_head_stride,
                    scores + head * score_head_stride, vectors, dimension, sequence);
    softmax_to_fp16<<<heads * vectors, 256>>>(scores, probabilities, sequence,
                                               1.0f / std::sqrt(static_cast<float>(dimension)));
    check(cudaGetLastError(), "attention softmax launch");
    for (int head = 0; head < heads; head++)
        launch_gemm(probabilities + head * score_head_stride, values + head * kv_head_stride,
                    output + head * query_head_stride, vectors, sequence, dimension);
}

float time_attention(const void *kv, const half *queries, float *scores,
                     half *probabilities, float *output, int sequence, int heads,
                     int dimension, int vectors, int iterations)
{
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start), "attention start event");
    check(cudaEventCreate(&stop), "attention stop event");
    for (int i = 0; i < 5; i++)
        launch_attention(kv, queries, scores, probabilities, output,
                         sequence, heads, dimension, vectors);
    check(cudaDeviceSynchronize(), "warm attention");
    check(cudaEventRecord(start), "record attention start");
    for (int i = 0; i < iterations; i++)
        launch_attention(kv, queries, scores, probabilities, output,
                         sequence, heads, dimension, vectors);
    check(cudaEventRecord(stop), "record attention stop");
    check(cudaEventSynchronize(stop), "synchronize attention");
    float milliseconds = 0;
    check(cudaEventElapsedTime(&milliseconds, start, stop), "attention elapsed");
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return milliseconds / iterations;
}

void verify_attention(const float *device_output, const std::vector<half> &queries,
                      int sequence, int heads, int dimension, int vectors,
                      std::vector<float> &reference)
{
    std::vector<float> observed(static_cast<size_t>(heads) * vectors * dimension);
    check(cudaMemcpy(observed.data(), device_output, observed.size() * sizeof(float),
                     cudaMemcpyDeviceToHost), "read attention output");
    for (const auto &sample : {std::pair<int, int>{0, 0}, {heads - 1, vectors - 1},
                               {heads / 2, vectors / 2}}) {
        int head = sample.first;
        int query = sample.second;
        std::vector<float> probabilities(sequence);
        float maximum = -INFINITY;
        float scale = 1.0f / std::sqrt(static_cast<float>(dimension));
        for (int s = 0; s < sequence; s++) {
            float score = 0;
            for (int k = 0; k < dimension; k++) {
                size_t key_index = static_cast<size_t>(head) * sequence * dimension +
                                   static_cast<size_t>(k) * sequence + s;
                half key;
                uint16_t bits = weight_patterns[(key_index * 5 + (key_index >> 8)) & 7];
                memcpy(&key, &bits, sizeof(key));
                score += __half2float(key) *
                    __half2float(queries[(static_cast<size_t>(head) * vectors + query) * dimension + k]);
            }
            probabilities[s] = score * scale;
            maximum = fmaxf(maximum, probabilities[s]);
        }
        float sum = 0;
        for (float &probability : probabilities) {
            probability = expf(probability - maximum);
            sum += probability;
        }
        for (float &probability : probabilities) {
            probability = __half2float(__float2half(probability / sum));
        }
        for (int column : {0, dimension - 1, dimension / 2}) {
            float expected = 0;
            for (int s = 0; s < sequence; s++) {
                size_t value_index = static_cast<size_t>(heads) * sequence * dimension +
                    static_cast<size_t>(head) * sequence * dimension + s * dimension + column;
                half value;
                uint16_t bits = weight_patterns[(value_index * 5 + (value_index >> 8)) & 7];
                memcpy(&value, &bits, sizeof(value));
                expected += probabilities[s] * __half2float(value);
            }
            size_t index = (static_cast<size_t>(head) * vectors + query) * dimension + column;
            float actual = observed[index];
            if (std::fabs(actual - expected) > 0.02f * (1.0f + std::fabs(expected))) {
                fprintf(stderr, "attention mismatch h=%d q=%d d=%d expected=%f actual=%f\n",
                        head, query, column, expected, actual);
                throw std::runtime_error("attention CPU reference mismatch");
            }
        }
    }
    if (reference.empty())
        reference = observed;
    else if (observed != reference)
        throw std::runtime_error("attention full-output mismatch");
}

void run_kv_mode(gb10::Connection &connection, const std::string &mode,
                 int sequence, int heads, int dimension, int vectors, int iterations,
                 std::vector<float> &reference)
{
    size_t matrix_bytes = static_cast<size_t>(sequence) * heads * dimension * sizeof(half);
    size_t bytes = matrix_bytes * 2;
    size_t allocated_bytes = (bytes + 65535) & ~size_t(65535);
    if (mode == "host-numa")
        allocated_bytes = (bytes + 2097151) & ~size_t(2097151);
    bool resident = mode == "device";
    Allocation kv(mode, allocated_bytes, !resident);
    size_t query_count = static_cast<size_t>(heads) * vectors * dimension;
    size_t score_count = static_cast<size_t>(heads) * vectors * sequence;
    std::vector<half> host_queries(query_count);
    half *queries = nullptr;
    float *scores = nullptr;
    half *probabilities = nullptr;
    float *output = nullptr;

    if (resident)
        kv.initialize_weights();
    for (size_t i = 0; i < query_count; i++)
        host_queries[i] = __float2half(((int((i * 11 + i / dimension) % 17)) - 8) * 0.03125f);
    check(cudaMalloc(&queries, query_count * sizeof(half)), "allocate attention queries");
    check(cudaMemcpy(queries, host_queries.data(), query_count * sizeof(half),
                     cudaMemcpyHostToDevice), "copy attention queries");
    check(cudaMalloc(&scores, score_count * sizeof(float)), "allocate attention scores");
    check(cudaMalloc(&probabilities, score_count * sizeof(half)), "allocate probabilities");
    check(cudaMalloc(&output, query_count * sizeof(float)), "allocate attention output");

    float load_ms = 0;
    float publish_ms = 0;
    if (!resident) {
        std::vector<float> loads;
        std::vector<float> publishes;
        register_paths(connection, kv);
        for (int load = 0; load < 3; load++) {
            auto start = std::chrono::steady_clock::now();
            if (!gb10::read_remote(connection, 0, 0, bytes))
                throw std::runtime_error("KV RDMA READ failed");
            auto received = std::chrono::steady_clock::now();
            if (kv.dma_fd >= 0) {
                check(gb10_discard_l2(reinterpret_cast<CUdeviceptr>(kv.gpu), bytes),
                      "discard KV L2 lines");
            } else if (kv.staging) {
                check(cudaMemcpyAsync(kv.gpu, kv.staging, bytes, cudaMemcpyHostToDevice),
                      "upload KV staging");
                check(cudaStreamSynchronize(nullptr), "synchronize KV upload");
            }
            auto published = std::chrono::steady_clock::now();
            loads.push_back(std::chrono::duration<float, std::milli>(received - start).count());
            publishes.push_back(std::chrono::duration<float, std::milli>(published - received).count());
        }
        std::sort(loads.begin(), loads.end());
        std::sort(publishes.begin(), publishes.end());
        load_ms = loads[1];
        publish_ms = publishes[1];
    }
    float milliseconds = time_attention(kv.gpu, queries, scores, probabilities, output,
                                        sequence, heads, dimension, vectors, iterations);
    verify_attention(output, host_queries, sequence, heads, dimension, vectors, reference);
    if (!resident)
        unregister_paths(connection);
    double operations = 4.0 * sequence * heads * dimension * vectors;
    printf("kv,%s,paths,%zu,sequence,%d,heads,%d,dimension,%d,N,%d,kv_bytes,%zu,"
           "rdma_ms,%.6f,publish_ms,%.6f,attention_ms,%.6f,attention_TFLOP_s,%.3f\n",
           mode.c_str(), resident ? 0 : connection.paths.size(), sequence, heads,
           dimension, vectors, bytes, load_ms, publish_ms, milliseconds,
           operations / (milliseconds * 1e9));
    cudaFree(output);
    cudaFree(probabilities);
    cudaFree(scores);
    cudaFree(queries);
}

int run_kv(const std::string &host, int control_port, int paths, int sequence,
           int heads, int dimension, int vectors, int iterations,
           const std::string &only_mode)
{
    gb10::Connection connection;
    std::vector<std::string> devices{"rocep1s0f0", "roceP2p1s0f0"};
    std::vector<int> gids(paths, 5);
    std::vector<std::string> modes{"device-direct", "device", "device-staging",
                                   "mapped", "host-numa"};
    std::vector<float> reference;
    size_t bytes = static_cast<size_t>(sequence) * heads * dimension * sizeof(half) * 2;

    devices.resize(paths);
    check(cudaSetDevice(0), "cudaSetDevice");
    check(cudaFree(nullptr), "initialize CUDA");
    if (!gb10::open_client(connection, devices, gids, host, control_port))
        throw std::runtime_error("connect KV RDMA server");
    if (connection.remote_size != bytes)
        throw std::runtime_error("server and client KV sizes differ");
    printf("kv_mode,paths,sequence,heads,dimension,N,kv_bytes,rdma_ms,publish_ms,"
           "attention_ms,attention_TFLOP_s\n");
    for (const std::string &mode : modes) {
        if (only_mode.empty() || only_mode == mode)
            run_kv_mode(connection, mode, sequence, heads, dimension, vectors,
                        iterations, reference);
    }
    return 0;
}

}

int main(int argc, char **argv) try {
    std::string operation = argc > 1 ? argv[1] : "gemv";
    int rows = operation == "gemv" ? 16384 : (operation == "gemm" || operation == "expert") ? 1024 : 4096;
    int columns = (operation == "gemm" || operation == "tp" || operation == "expert") ? 4096 : rows;
    int iterations = 30;
    int reuse = 1;
    int port = 18515;
    int paths = 2;
    int vectors = 16;
    int heads = 8;
    int dimension = 64;
    std::string mode;
    std::string host;
    int first_option = 2;

    if (operation == "pipeline" || operation == "tp" || operation == "kv" || operation == "expert") {
        if (argc < 3) {
            fprintf(stderr, "usage: %s pipeline HOST | tp HOST | kv HOST | expert HOST [--mode MODE]\n", argv[0]);
            return 2;
        }
        host = argv[2];
        first_option = 3;
    } else if (operation != "gemv" && operation != "gemm") {
        fprintf(stderr, "usage: %s gemv | gemm | pipeline HOST | tp HOST | kv HOST | expert HOST\n", argv[0]);
        return 2;
    }
    for (int i = first_option; i < argc; i++) {
        std::string option = argv[i];
        auto value = [&]() -> std::string {
            if (++i >= argc)
                throw std::runtime_error("missing option value");
            return argv[i];
        };
        if (option == "--rows") rows = std::stoi(value());
        else if (option == "--columns") columns = std::stoi(value());
        else if (option == "--iterations") iterations = std::stoi(value());
        else if (option == "--port") port = std::stoi(value());
        else if (option == "--paths") paths = std::stoi(value());
        else if (option == "--vectors") vectors = std::stoi(value());
        else if (option == "--heads") heads = std::stoi(value());
        else if (option == "--head-dim") dimension = std::stoi(value());
        else if (option == "--reuse") reuse = std::stoi(value());
        else if (option == "--mode") mode = value();
        else throw std::runtime_error("unknown option: " + option);
    }
    if (rows <= 0 || rows % 8 || columns <= 0 || columns % 256 || iterations <= 0 ||
        reuse <= 0 || (paths != 1 && paths != 2))
        throw std::runtime_error("invalid matrix, iteration, reuse, or path count");
    if ((operation == "gemm" || operation == "expert") &&
        (rows % 16 || vectors <= 0 || vectors % 16))
        throw std::runtime_error("GEMM rows and vectors must be divisible by 16");
    if (operation == "kv" && (vectors <= 0 || heads <= 0 || dimension <= 0 || dimension % 16))
        throw std::runtime_error("invalid attention query, head or dimension count");
    if (operation == "gemv")
        return run_gemv_benchmark(rows, columns, iterations);
    if (operation == "gemm")
        return run_gemm_benchmark(rows, columns, vectors, iterations);
    if (operation == "tp")
        return run_tp(host, port, paths, rows, columns, vectors, iterations, mode);
    if (operation == "kv")
        return run_kv(host, port, paths, rows, heads, dimension, vectors, iterations, mode);
    if (operation == "expert")
        return run_expert(host, port, paths, rows, columns, vectors, iterations, reuse, mode);
    return run_pipeline(host, port, paths, rows, columns, iterations, mode);
} catch (const std::exception &error) {
    fprintf(stderr, "%s\n", error.what());
    return 1;
}
