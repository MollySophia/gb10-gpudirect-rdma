// SPDX-License-Identifier: MIT OR GPL-2.0-only
#include "push_rdma.h"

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

struct WirePush {
    PushMemory memory;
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

bool connect_tcp(int &fd, const std::string &host, int port, bool server)
{
    if (!server) {
        addrinfo hints{};
        addrinfo *addresses = nullptr;
        char service[16];
        hints.ai_family = AF_INET;
        hints.ai_socktype = SOCK_STREAM;
        snprintf(service, sizeof(service), "%d", port);
        if (getaddrinfo(host.c_str(), service, &hints, &addresses))
            return false;
        for (addrinfo *a = addresses; a; a = a->ai_next) {
            fd = socket(a->ai_family, a->ai_socktype, a->ai_protocol);
            if (fd >= 0 && connect(fd, a->ai_addr, a->ai_addrlen) == 0)
                break;
            if (fd >= 0)
                close(fd);
            fd = -1;
        }
        freeaddrinfo(addresses);
        return fd >= 0;
    }

    int listener = socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in address{};
    int one = 1;
    if (listener < 0)
        return false;
    setsockopt(listener, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_ANY);
    address.sin_port = htons(port);
    if (bind(listener, reinterpret_cast<sockaddr *>(&address), sizeof(address)) ||
        listen(listener, 1)) {
        close(listener);
        return false;
    }
    fd = accept(listener, nullptr, nullptr);
    close(listener);
    return fd >= 0;
}

bool setup_qp(Connection &connection, const std::string &device, int gid_index)
{
    int count = 0;
    ibv_device **list = ibv_get_device_list(&count);
    ibv_device *found = nullptr;
    for (int i = 0; i < count; i++) {
        if (device == ibv_get_device_name(list[i])) {
            found = list[i];
            break;
        }
    }
    ibv_context *context = found ? ibv_open_device(found) : nullptr;
    ibv_pd *pd = context ? ibv_alloc_pd(context) : nullptr;
    ibv_free_device_list(list);
    if (!pd)
        return false;
    connection.owned_contexts.push_back(context);
    connection.owned_pds.push_back(pd);

    Path path;
    path.device = device;
    path.gid_index = gid_index;
    path.context = context;
    path.pd = pd;
    path.cq = ibv_create_cq(context, 16, nullptr, nullptr, 0);
    if (!path.cq)
        return false;
    ibv_qp_init_attr attributes{};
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

bool transition_qp(Path &path, const WirePush &remote)
{
    ibv_qp_attr attributes{};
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

bool operation(Path &path, ibv_wr_opcode opcode, uint64_t local_address,
               uint32_t lkey, uint64_t remote_address, uint32_t rkey,
               uint32_t bytes)
{
    ibv_sge sge{local_address, bytes, lkey};
    ibv_send_wr work{}, *bad = nullptr;
    work.sg_list = &sge;
    work.num_sge = 1;
    work.opcode = opcode;
    work.send_flags = IBV_SEND_SIGNALED;
    work.wr.rdma.remote_addr = remote_address;
    work.wr.rdma.rkey = rkey;
    if (ibv_post_send(path.qp, &work, &bad))
        return false;
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    for (;;) {
        ibv_wc completion{};
        int n = ibv_poll_cq(path.cq, 1, &completion);
        if (n == 1) {
            if (completion.status != IBV_WC_SUCCESS) {
                fprintf(stderr, "push operation: %s\n", ibv_wc_status_str(completion.status));
                return false;
            }
            return true;
        }
        if (n < 0 || std::chrono::steady_clock::now() >= deadline)
            return false;
    }
}

}

bool open_push(Connection &connection, const std::string &device, int gid_index,
               const std::string &host, int port, bool server,
               PushMemory &local, PushMemory &remote, int dma_fd, void *control)
{
    if (!setup_qp(connection, device, gid_index) || !connect_tcp(connection.socket, host, port, server))
        return false;
    Path &path = connection.paths[0];
    if (dma_fd >= 0) {
        path.mr = ibv_reg_dmabuf_mr(path.pd, 0, local.data_bytes, local.data_address,
                                    dma_fd, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
        connection.source_mr = ibv_reg_mr(path.pd, control, 4096,
                                          IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ |
                                          IBV_ACCESS_REMOTE_WRITE);
        if (!path.mr || !connection.source_mr)
            return false;
        local.data_rkey = path.mr->rkey;
        local.flag_rkey = connection.source_mr->rkey;
    } else {
        path.mr = ibv_reg_mr(path.pd, reinterpret_cast<void *>(local.data_address),
                             local.data_bytes, IBV_ACCESS_LOCAL_WRITE);
        if (!path.mr)
            return false;
        local.data_rkey = path.mr->rkey;
    }
    path.local_iova = local.data_address;

    WirePush outgoing{};
    outgoing.memory = local;
    outgoing.qpn = path.qpn;
    outgoing.gid_index = path.gid_index;
    if (ibv_query_gid(path.context, 1, path.gid_index,
                      reinterpret_cast<ibv_gid *>(outgoing.gid)) ||
        !write_full(connection.socket, &outgoing, sizeof(outgoing)))
        return false;
    WirePush incoming{};
    if (!read_full(connection.socket, &incoming, sizeof(incoming)) ||
        !transition_qp(path, incoming))
        return false;
    remote = incoming.memory;
    fprintf(stderr, "push connection ready: device=%s bytes=%llu\n",
            device.c_str(), static_cast<unsigned long long>(local.data_bytes));
    return true;
}

bool write_push(Path &path, uint64_t local_address, uint32_t lkey,
                uint64_t remote_address, uint32_t rkey, uint32_t bytes)
{
    return operation(path, IBV_WR_RDMA_WRITE, local_address, lkey,
                     remote_address, rkey, bytes);
}

bool read_push(Path &path, uint64_t local_address, uint32_t lkey,
               uint64_t remote_address, uint32_t rkey, uint32_t bytes)
{
    return operation(path, IBV_WR_RDMA_READ, local_address, lkey,
                     remote_address, rkey, bytes);
}

}
