// SPDX-License-Identifier: MIT OR GPL-2.0-only
#include <cuda.h>
#include <stddef.h>

int gpudirect_snoop_enabled(void);

CUresult gb10_discard_l2(CUdeviceptr pointer, size_t size)
{
    static CUmodule module;
    static CUfunction function;
    unsigned long long base = pointer;
    unsigned long long bytes = size;
    void *arguments[] = {&base, &bytes};
    CUresult rc;

    if (gpudirect_snoop_enabled())
        return CUDA_SUCCESS;

    if (!function) {
        rc = cuModuleLoad(&module, "discard_l2.ptx");
        if (rc != CUDA_SUCCESS)
            return rc;
        rc = cuModuleGetFunction(&function, module, "discard_l2");
        if (rc != CUDA_SUCCESS)
            return rc;
    }
    rc = cuLaunchKernel(function, 64, 1, 1, 256, 1, 1, 0, NULL, arguments, NULL);
    if (rc != CUDA_SUCCESS)
        return rc;
    return cuCtxSynchronize();
}
