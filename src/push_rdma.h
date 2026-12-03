// SPDX-License-Identifier: MIT OR GPL-2.0-only
#ifndef GB10_PUSH_RDMA_H
#define GB10_PUSH_RDMA_H

#include "rdma.h"
#include <stdint.h>
#include <string>

namespace gb10 {

struct PushMemory {
    uint64_t data_address = 0;
    uint64_t flag_address = 0;
    uint64_t data_bytes = 0;
    uint32_t data_rkey = 0;
    uint32_t flag_rkey = 0;
};

bool open_push(Connection &connection, const std::string &device, int gid_index,
               const std::string &host, int port, bool server,
               PushMemory &local, PushMemory &remote, int dma_fd, void *control);
bool write_push(Path &path, uint64_t local_address, uint32_t lkey,
                uint64_t remote_address, uint32_t rkey, uint32_t bytes);
bool read_push(Path &path, uint64_t local_address, uint32_t lkey,
               uint64_t remote_address, uint32_t rkey, uint32_t bytes);

}

#endif
