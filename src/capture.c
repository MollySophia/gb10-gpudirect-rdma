// SPDX-License-Identifier: MIT OR GPL-2.0-only
#include <dlfcn.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/ioctl.h>

typedef struct {
    uint32_t root;
    uint32_t parent;
    uint32_t object;
    uint32_t klass;
    uint64_t parameters;
    uint32_t status;
} nvos21_params;

static _Thread_local uint32_t captured_client;
static _Thread_local uint32_t captured_memory;
static _Thread_local int capture_enabled;
static int (*real_ioctl)(int, unsigned long, ...);

void gpudirect_capture_alloc(int enabled)
{
    capture_enabled = enabled;
}

void gpudirect_get_alloc(uint32_t *client, uint32_t *memory)
{
    *client = captured_client;
    *memory = captured_memory;
}

int gpudirect_snoop_enabled(void)
{
    return getenv("FORCE_SNOOP") || getenv("FORCE_UNCACHED");
}

int ioctl(int fd, unsigned long request, ...)
{
    va_list args;
    void *parameter;
    int rc;

    if (!real_ioctl)
        real_ioctl = dlsym(RTLD_NEXT, "ioctl");
    va_start(args, request);
    parameter = va_arg(args, void *);
    va_end(args);
    if (parameter && capture_enabled && gpudirect_snoop_enabled() &&
        ((request >> 8) & 0xff) == 'F' && (request & 0xff) == 0x2b) {
        nvos21_params *p = parameter;
        if (p->klass == 0x3e && p->parameters) {
            uint32_t *attr = (uint32_t *)(uintptr_t)(p->parameters + 24);
            uint32_t *attr2 = (uint32_t *)(uintptr_t)(p->parameters + 28);
            int uncached = getenv("FORCE_UNCACHED") != NULL;
            *attr = (*attr & ~(3U << 8)) | (2U << 8);
            if (uncached)
                *attr2 = (*attr2 & ~(3U << 2)) | (2U << 2);
            fprintf(stderr, "Snooped allocation: attr=%#x attr2=%#x uncached=%d\n",
                    *attr, *attr2, uncached);
        }
    }
    rc = real_ioctl(fd, request, parameter);
    if (parameter && ((request >> 8) & 0xff) == 'F' && (request & 0xff) == 0x2b) {
        nvos21_params *p = parameter;
        if (!p->status && p->klass == 0x80 && p->root)
            captured_client = p->root;
        if (!p->status && capture_enabled) {
            fprintf(stderr, "RM allocation class=%#x object=%#x\n", p->klass, p->object);
            if (p->klass == 0x3e) {
                captured_client = p->root;
                captured_memory = p->object;
            }
        }
    }
    return rc;
}
