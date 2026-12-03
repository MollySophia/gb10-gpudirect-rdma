// SPDX-License-Identifier: MIT OR GPL-2.0-only
#ifndef GB10_RDMA_H
#define GB10_RDMA_H

#include <infiniband/verbs.h>
#include <stddef.h>
#include <stdint.h>
#include <string>
#include <vector>

namespace gb10 {

struct Path {
    ibv_context *context = nullptr;
    ibv_pd *pd = nullptr;
    ibv_cq *cq = nullptr;
    ibv_qp *qp = nullptr;
    ibv_mr *mr = nullptr;
    uint64_t local_iova = 0;
    uint32_t qpn = 0;
    int gid_index = 0;
    std::string device;
};

struct Connection {
    int socket = -1;
    uint64_t remote_address = 0;
    uint64_t remote_size = 0;
    uint32_t remote_key = 0;
    ibv_mr *source_mr = nullptr;
    std::vector<Path> paths;
    std::vector<ibv_pd *> owned_pds;
    std::vector<ibv_context *> owned_contexts;
    ~Connection();
};

bool open_server(Connection &connection, const std::string &device,
                 const std::vector<int> &gid_indices, int control_port,
                 void *source, size_t size);
bool open_client(Connection &connection, const std::vector<std::string> &devices,
                 const std::vector<int> &gid_indices, const std::string &host,
                 int control_port);
bool register_destination(Connection &connection, size_t path, void *cpu_pointer,
                          uint64_t gpu_pointer, size_t size, int dma_fd);
bool read_remote(Connection &connection, size_t destination_offset,
                 uint64_t remote_offset, size_t size);

}

#endif
