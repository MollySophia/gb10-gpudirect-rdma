// SPDX-License-Identifier: MIT OR GPL-2.0-only
#include "rdma.h"

#include <algorithm>
#include <arpa/inet.h>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <netdb.h>
#include <sys/socket.h>
#include <unistd.h>

namespace gb10 {
namespace {

struct WireHeader {
    uint64_t address;
    uint64_t size;
    uint32_t key;
    uint32_t paths;
};

struct WirePath {
    uint32_t qpn;
    uint32_t gid_index;
    uint8_t gid[16];
};

bool write_full(int fd, const void *data, size_t size)
{
    const char *p = static_cast<const char *>(data);
    while (size) {
        ssize_t n = write(fd, p, size);
        if (n < 0 && errno == EINTR)
            continue;
        if (n <= 0)
            return false;
        p += n;
        size -= n;
    }
    return true;
}

bool read_full(int fd, void *data, size_t size)
{
    char *p = static_cast<char *>(data);
    while (size) {
        ssize_t n = read(fd, p, size);
        if (n < 0 && errno == EINTR)
            continue;
        if (n <= 0)
            return false;
        p += n;
        size -= n;
    }
    return true;
}

ibv_device *find_device(const std::string &name)
{
    int count = 0;
    ibv_device **list = ibv_get_device_list(&count);
    ibv_device *result = nullptr;

    for (int i = 0; i < count; i++) {
        if (name == ibv_get_device_name(list[i])) {
            result = list[i];
            break;
        }
    }
    ibv_free_device_list(list);
    return result;
}

bool create_qp(Connection &connection, Path &path, ibv_context *context,
               ibv_pd *pd, int gid_index)
{
    ibv_qp_init_attr attributes{};

    path.context = context;
    path.pd = pd;
    path.gid_index = gid_index;
    path.cq = ibv_create_cq(context, 16, nullptr, nullptr, 0);
    if (!path.cq)
        return false;
    attributes.send_cq = path.cq;
    attributes.recv_cq = path.cq;
    attributes.qp_type = IBV_QPT_RC;
    attributes.cap.max_send_wr = 16;
    attributes.cap.max_recv_wr = 16;
    attributes.cap.max_send_sge = 1;
    attributes.cap.max_recv_sge = 1;
    path.qp = ibv_create_qp(pd, &attributes);
    if (!path.qp)
        return false;
    path.qpn = path.qp->qp_num;
    connection.paths.push_back(path);
    return true;
}

bool exchange_path(int fd, const Path &path)
{
    WirePath wire{};

    wire.qpn = path.qpn;
    wire.gid_index = path.gid_index;
    if (ibv_query_gid(path.context, 1, path.gid_index,
                      reinterpret_cast<ibv_gid *>(wire.gid)))
        return false;
    return write_full(fd, &wire, sizeof(wire));
}

bool read_path(int fd, WirePath &wire)
{
    return read_full(fd, &wire, sizeof(wire));
}

bool send_local_paths(Connection &connection)
{
    for (const Path &path : connection.paths) {
        if (!exchange_path(connection.socket, path))
            return false;
    }
    return true;
}

bool receive_remote_paths(Connection &connection, std::vector<WirePath> &remote)
{
    for (size_t i = 0; i < connection.paths.size(); i++) {
        if (!read_path(connection.socket, remote[i]))
            return false;
    }
    return true;
}

bool transition_qp(Path &path, const WirePath &remote)
{
    ibv_qp_attr attributes{};
    ibv_gid local_gid{};

    attributes.qp_state = IBV_QPS_INIT;
    attributes.pkey_index = 0;
    attributes.port_num = 1;
    attributes.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ |
                                 IBV_ACCESS_REMOTE_WRITE;
    if (ibv_modify_qp(path.qp, &attributes, IBV_QP_STATE | IBV_QP_PKEY_INDEX |
                      IBV_QP_PORT | IBV_QP_ACCESS_FLAGS))
        return false;

    memset(&attributes, 0, sizeof(attributes));
    attributes.qp_state = IBV_QPS_RTR;
    attributes.path_mtu = IBV_MTU_1024;
    attributes.dest_qp_num = remote.qpn;
    attributes.rq_psn = 0;
    attributes.max_dest_rd_atomic = 1;
    attributes.min_rnr_timer = 12;
    attributes.ah_attr.is_global = 1;
    attributes.ah_attr.port_num = 1;
    memcpy(&attributes.ah_attr.grh.dgid, remote.gid, sizeof(remote.gid));
    attributes.ah_attr.grh.sgid_index = path.gid_index;
    attributes.ah_attr.grh.hop_limit = 1;
    if (ibv_query_gid(path.context, 1, path.gid_index, &local_gid))
        return false;
    attributes.ah_attr.grh.sgid_index = path.gid_index;
    if (ibv_modify_qp(path.qp, &attributes, IBV_QP_STATE | IBV_QP_AV |
                      IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                      IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER))
        return false;

    memset(&attributes, 0, sizeof(attributes));
    attributes.qp_state = IBV_QPS_RTS;
    attributes.timeout = 14;
    attributes.retry_cnt = 7;
    attributes.rnr_retry = 7;
    attributes.sq_psn = 0;
    attributes.max_rd_atomic = 1;
    return ibv_modify_qp(path.qp, &attributes, IBV_QP_STATE | IBV_QP_TIMEOUT |
                         IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN |
                         IBV_QP_MAX_QP_RD_ATOMIC) == 0;
}

bool transition_paths(Connection &connection, const std::vector<WirePath> &remote)
{
    for (size_t i = 0; i < connection.paths.size(); i++) {
        if (!transition_qp(connection.paths[i], remote[i])) {
            fprintf(stderr, "QP transition failed on path %zu\n", i);
            return false;
        }
    }
    return true;
}

int tcp_socket()
{
    return socket(AF_INET, SOCK_STREAM, 0);
}

}

Connection::~Connection()
{
    for (Path &path : paths) {
        if (path.mr)
            ibv_dereg_mr(path.mr);
        if (path.qp)
            ibv_destroy_qp(path.qp);
        if (path.cq)
            ibv_destroy_cq(path.cq);
    }
    if (source_mr)
        ibv_dereg_mr(source_mr);
    for (ibv_pd *pd : owned_pds)
        ibv_dealloc_pd(pd);
    for (ibv_context *context : owned_contexts)
        ibv_close_device(context);
    if (socket >= 0)
        close(socket);
}

bool open_server(Connection &connection, const std::string &device,
                 const std::vector<int> &gid_indices, int control_port,
                 void *source, size_t size)
{
    ibv_device *ib_device = find_device(device);
    ibv_context *context = ib_device ? ibv_open_device(ib_device) : nullptr;
    ibv_pd *pd = context ? ibv_alloc_pd(context) : nullptr;
    sockaddr_in address{};
    int listener = -1;
    int one = 1;

    if (!pd)
        return false;
    connection.owned_contexts.push_back(context);
    connection.owned_pds.push_back(pd);
    connection.source_mr = ibv_reg_mr(pd, source, size,
                                      IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ);
    if (!connection.source_mr)
        return false;
    connection.remote_address = reinterpret_cast<uintptr_t>(source);
    connection.remote_size = size;
    connection.remote_key = connection.source_mr->rkey;

    listener = tcp_socket();
    if (listener < 0)
        return false;
    setsockopt(listener, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_ANY);
    address.sin_port = htons(control_port);
    if (bind(listener, reinterpret_cast<sockaddr *>(&address), sizeof(address)) ||
        listen(listener, 1)) {
        close(listener);
        return false;
    }
    connection.socket = accept(listener, nullptr, nullptr);
    close(listener);
    if (connection.socket < 0)
        return false;

    for (int gid : gid_indices) {
        Path path;
        path.device = device;
        if (!create_qp(connection, path, context, pd, gid))
            return false;
    }
    WireHeader header{connection.remote_address, size, connection.remote_key,
                      static_cast<uint32_t>(connection.paths.size())};
    std::vector<WirePath> remote(connection.paths.size());
    if (!write_full(connection.socket, &header, sizeof(header)) ||
        !send_local_paths(connection) || !receive_remote_paths(connection, remote) ||
        !transition_paths(connection, remote))
        return false;
    char acknowledged;
    if (!read_full(connection.socket, &acknowledged, 1))
        return false;
    fprintf(stderr, "RDMA server ready: paths=%zu bytes=%zu\n",
            connection.paths.size(), size);
    return true;
}

bool open_client(Connection &connection, const std::vector<std::string> &devices,
                 const std::vector<int> &gid_indices, const std::string &host,
                 int control_port)
{
    addrinfo hints{};
    addrinfo *addresses = nullptr;
    char service[16];

    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    snprintf(service, sizeof(service), "%d", control_port);
    if (getaddrinfo(host.c_str(), service, &hints, &addresses))
        return false;
    for (addrinfo *a = addresses; a; a = a->ai_next) {
        connection.socket = socket(a->ai_family, a->ai_socktype, a->ai_protocol);
        if (connection.socket >= 0 &&
            connect(connection.socket, a->ai_addr, a->ai_addrlen) == 0)
            break;
        if (connection.socket >= 0) {
            close(connection.socket);
            connection.socket = -1;
        }
    }
    freeaddrinfo(addresses);
    if (connection.socket < 0)
        return false;

    for (size_t i = 0; i < devices.size(); i++) {
        ibv_device *device = find_device(devices[i]);
        ibv_context *context = device ? ibv_open_device(device) : nullptr;
        ibv_pd *pd = context ? ibv_alloc_pd(context) : nullptr;
        Path path;
        if (!pd)
            return false;
        connection.owned_contexts.push_back(context);
        connection.owned_pds.push_back(pd);
        path.device = devices[i];
        if (!create_qp(connection, path, context, pd, gid_indices[i]))
            return false;
    }

    WireHeader header{};
    std::vector<WirePath> remote(connection.paths.size());
    if (!read_full(connection.socket, &header, sizeof(header)) ||
        header.paths != connection.paths.size())
        return false;
    connection.remote_address = header.address;
    connection.remote_size = header.size;
    connection.remote_key = header.key;
    if (!send_local_paths(connection) || !receive_remote_paths(connection, remote) ||
        !transition_paths(connection, remote))
        return false;
    char acknowledged = 1;
    if (!write_full(connection.socket, &acknowledged, 1))
        return false;
    fprintf(stderr, "RDMA client ready: paths=%zu bytes=%llu\n",
            connection.paths.size(), static_cast<unsigned long long>(header.size));
    return true;
}

bool register_destination(Connection &connection, size_t index, void *cpu_pointer,
                          uint64_t gpu_pointer, size_t size, int dma_fd)
{
    if (index >= connection.paths.size())
        return false;
    Path &path = connection.paths[index];
    if (path.mr)
        return false;
    if (dma_fd >= 0) {
        path.mr = ibv_reg_dmabuf_mr(path.pd, 0, size, gpu_pointer, dma_fd,
                                    IBV_ACCESS_LOCAL_WRITE);
        path.local_iova = gpu_pointer;
    } else {
        path.mr = ibv_reg_mr(path.pd, cpu_pointer, size, IBV_ACCESS_LOCAL_WRITE);
        path.local_iova = reinterpret_cast<uintptr_t>(cpu_pointer);
    }
    if (!path.mr) {
        fprintf(stderr, "destination registration failed on %s\n", path.device.c_str());
        return false;
    }
    return true;
}

bool read_remote(Connection &connection, size_t destination_offset,
                 uint64_t remote_offset, size_t size)
{
    if (!size || destination_offset > connection.remote_size ||
        size > connection.remote_size - destination_offset ||
        remote_offset > connection.remote_size ||
        size > connection.remote_size - remote_offset)
        return false;

    for (size_t i = 0; i < connection.paths.size(); i++) {
        Path &path = connection.paths[i];
        size_t part_offset = size * i / connection.paths.size();
        size_t part_size = size * (i + 1) / connection.paths.size() - part_offset;
        ibv_sge sge{path.local_iova + destination_offset + part_offset,
                    static_cast<uint32_t>(part_size), path.mr->lkey};
        ibv_send_wr work{}, *bad = nullptr;
        work.wr_id = i;
        work.sg_list = &sge;
        work.num_sge = 1;
        work.opcode = IBV_WR_RDMA_READ;
        work.send_flags = IBV_SEND_SIGNALED;
        work.wr.rdma.remote_addr = connection.remote_address + remote_offset + part_offset;
        work.wr.rdma.rkey = connection.remote_key;
        if (ibv_post_send(path.qp, &work, &bad)) {
            fprintf(stderr, "RDMA post failed on path %zu\n", i);
            return false;
        }
    }

    for (Path &path : connection.paths) {
        auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        for (;;) {
            ibv_wc completion{};
            int n = ibv_poll_cq(path.cq, 1, &completion);
            if (n == 1) {
                if (completion.status != IBV_WC_SUCCESS) {
                    fprintf(stderr, "RDMA READ on %s: %s\n", path.device.c_str(),
                            ibv_wc_status_str(completion.status));
                    return false;
                }
                break;
            }
            if (n < 0 || std::chrono::steady_clock::now() >= deadline) {
                fprintf(stderr, "RDMA READ completion timeout on %s\n", path.device.c_str());
                return false;
            }
        }
    }
    return true;
}

}
