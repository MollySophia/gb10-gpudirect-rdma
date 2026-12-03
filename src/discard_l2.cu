// SPDX-License-Identifier: MIT OR GPL-2.0-only
extern "C" __global__ void discard_l2(unsigned long long base,
                                       unsigned long long size)
{
    unsigned long long index = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long stride = gridDim.x * blockDim.x;
    for (; index * 128 < size; index += stride) {
        unsigned long long address = base + index * 128;
        asm volatile("discard.global.L2 [%0], 128;" :: "l"(address) : "memory");
    }
}
