// SPDX-License-Identifier: MIT OR GPL-2.0-only
#include <cuda.h>
#include <infiniband/verbs.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

CUresult gb10_discard_l2(CUdeviceptr pointer, size_t size);
int gpudirect_snoop_enabled(void);

static int modify_qp(struct ibv_qp *qp, uint32_t remote_qp,
                     const union ibv_gid *gid, int gid_index)
{
    struct ibv_qp_attr attr = {
        .qp_state = IBV_QPS_INIT,
        .pkey_index = 0,
        .port_num = 1,
        .qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ |
                           IBV_ACCESS_REMOTE_WRITE,
    };
    int rc = ibv_modify_qp(qp, &attr, IBV_QP_STATE | IBV_QP_PKEY_INDEX |
                           IBV_QP_PORT | IBV_QP_ACCESS_FLAGS);
    if (rc)
        return rc;

    memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_RTR;
    attr.path_mtu = IBV_MTU_1024;
    attr.dest_qp_num = remote_qp;
    attr.rq_psn = 0;
    attr.max_dest_rd_atomic = 1;
    attr.min_rnr_timer = 12;
    attr.ah_attr.is_global = 1;
    attr.ah_attr.port_num = 1;
    attr.ah_attr.grh.dgid = *gid;
    attr.ah_attr.grh.sgid_index = gid_index;
    attr.ah_attr.grh.hop_limit = 1;
    rc = ibv_modify_qp(qp, &attr, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU |
                       IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                       IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER);
    if (rc)
        return rc;

    memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_RTS;
    attr.timeout = 14;
    attr.retry_cnt = 7;
    attr.rnr_retry = 7;
    attr.sq_psn = 0;
    attr.max_rd_atomic = 1;
    return ibv_modify_qp(qp, &attr, IBV_QP_STATE | IBV_QP_TIMEOUT |
                         IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN |
                         IBV_QP_MAX_QP_RD_ATOMIC);
}

static int post_rdma(struct ibv_qp *qp, struct ibv_cq *cq, enum ibv_wr_opcode opcode,
                     void *local, uint32_t lkey, uint64_t remote, uint32_t rkey,
                     uint32_t length)
{
    struct ibv_sge sge = {
        .addr = (uintptr_t)local,
        .length = length,
        .lkey = lkey,
    };
    struct ibv_send_wr wr = {
        .wr_id = opcode,
        .sg_list = &sge,
        .num_sge = 1,
        .opcode = opcode,
        .send_flags = IBV_SEND_SIGNALED,
        .wr.rdma.remote_addr = remote,
        .wr.rdma.rkey = rkey,
    };
    struct ibv_send_wr *bad;
    struct ibv_wc wc;
    struct timespec start, now;
    int rc = ibv_post_send(qp, &wr, &bad);
    if (rc) {
        fprintf(stderr, "ibv_post_send(%u): %d\n", opcode, rc);
        return rc;
    }

    clock_gettime(CLOCK_MONOTONIC, &start);
    do {
        rc = ibv_poll_cq(cq, 1, &wc);
        if (rc < 0)
            return rc;
        if (rc == 1) {
            if (wc.status != IBV_WC_SUCCESS) {
                fprintf(stderr, "RDMA completion: %s (%d) opcode=%u\n",
                        ibv_wc_status_str(wc.status), wc.status, opcode);
                return -1;
            }
            return 0;
        }
        clock_gettime(CLOCK_MONOTONIC, &now);
    } while (now.tv_sec - start.tv_sec < 10);
    fprintf(stderr, "RDMA completion timeout: opcode=%u\n", opcode);
    return -1;
}

int rdma_selftest(struct ibv_context *context, struct ibv_pd *pd,
                  struct ibv_mr *gpu_mr, CUdeviceptr gpu_ptr, size_t size)
{
    const int gid_index = 5;
    struct ibv_qp_init_attr qp_init;
    struct ibv_port_attr port;
    struct ibv_qp *qps[2] = {NULL, NULL};
    struct ibv_cq *cq = NULL;
    struct ibv_mr *host_mr = NULL;
    union ibv_gid gid;
    unsigned char *host = NULL;
    unsigned char *verify = NULL;
    int rc = -1;
    size_t i;

    if (ibv_query_port(context, 1, &port) || ibv_query_gid(context, 1, gid_index, &gid)) {
        fprintf(stderr, "query port/GID failed\n");
        return -1;
    }
    if (posix_memalign((void **)&host, 4096, size) ||
        posix_memalign((void **)&verify, 4096, size))
        goto out;
    for (i = 0; i < size; i++) {
        host[i] = (unsigned char)((i * 131 + 17) ^ (i >> 8));
        verify[i] = (unsigned char)(host[i] ^ 0xff);
    }
    if (cuMemcpyHtoD(gpu_ptr, verify, size) != CUDA_SUCCESS)
        goto out;
    if (cuCtxSynchronize() != CUDA_SUCCESS)
        goto out;

    host_mr = ibv_reg_mr(pd, host, size, IBV_ACCESS_LOCAL_WRITE);
    if (!host_mr) {
        perror("ibv_reg_mr(host)");
        goto out;
    }
    cq = ibv_create_cq(context, 16, NULL, NULL, 0);
    if (!cq)
        goto out;
    memset(&qp_init, 0, sizeof(qp_init));
    qp_init.send_cq = cq;
    qp_init.recv_cq = cq;
    qp_init.qp_type = IBV_QPT_RC;
    qp_init.cap.max_send_wr = 16;
    qp_init.cap.max_recv_wr = 16;
    qp_init.cap.max_send_sge = 1;
    qp_init.cap.max_recv_sge = 1;
    for (i = 0; i < 2; i++) {
        qps[i] = ibv_create_qp(pd, &qp_init);
        if (!qps[i])
            goto out;
    }
    for (i = 0; i < 2; i++) {
        if (modify_qp(qps[i], qps[1 - i]->qp_num, &gid, gid_index)) {
            fprintf(stderr, "modify_qp(%zu) failed\n", i);
            goto out;
        }
    }

    memset(host, 0, size);
    if (post_rdma(qps[1], cq, IBV_WR_RDMA_READ, host, host_mr->lkey,
                  gpu_ptr, gpu_mr->rkey, size))
        goto out;
    for (i = 0; i < size; i++) {
        unsigned char expected = (unsigned char)(((i * 131 + 17) ^ (i >> 8)) ^ 0xff);
        if (host[i] != expected) {
            fprintf(stderr, "Initial READ mismatch at %#zx: expected=%#x actual=%#x\n",
                    i, expected, host[i]);
            break;
        }
    }
    if (i == size)
        printf("Initial RDMA READ: GPU pattern verified\n");

    for (i = 0; i < size; i++)
        host[i] = (unsigned char)((i * 131 + 17) ^ (i >> 8));
    if (post_rdma(qps[0], cq, IBV_WR_RDMA_WRITE, host, host_mr->lkey,
                  gpu_ptr, gpu_mr->rkey, size))
        goto out;
    {
        CUresult flush_rc = cuFlushGPUDirectRDMAWrites(
            CU_FLUSH_GPU_DIRECT_RDMA_WRITES_TARGET_CURRENT_CTX,
            CU_FLUSH_GPU_DIRECT_RDMA_WRITES_TO_OWNER);
        printf("cuFlushGPUDirectRDMAWrites: %d\n", flush_rc);
        flush_rc = gb10_discard_l2(gpu_ptr, size);
        if (gpudirect_snoop_enabled())
            printf("discard.global.L2: skipped (snoop)\n");
        else
            printf("discard.global.L2: %d\n", flush_rc);
        if (flush_rc != CUDA_SUCCESS)
            goto out;
    }
    if (cuCtxSynchronize() != CUDA_SUCCESS)
        goto out;
    memset(verify, 0, size);
    if (cuMemcpyDtoH(verify, gpu_ptr, size) != CUDA_SUCCESS)
        goto out;
    if (memcmp(host, verify, size)) {
        for (i = 0; i < size; i++) {
            if (host[i] != verify[i]) {
                fprintf(stderr, "WRITE mismatch at %#zx: expected=%#x actual=%#x\n",
                        i, host[i], verify[i]);
                break;
            }
        }
        goto out;
    }
    printf("RDMA WRITE + CUDA readback: %zu bytes verified\n", size);

    for (i = 0; i < size; i++)
        host[i] = (unsigned char)((i * 29 + 7) ^ (i >> 11));
    if (cuMemcpyHtoD(gpu_ptr, host, size) != CUDA_SUCCESS ||
        cuCtxSynchronize() != CUDA_SUCCESS)
        goto out;
    memset(host, 0, size);
    if (post_rdma(qps[1], cq, IBV_WR_RDMA_READ, host, host_mr->lkey,
                  gpu_ptr, gpu_mr->rkey, size))
        goto out;
    for (i = 0; i < size; i++) {
        unsigned char expected = (unsigned char)((i * 29 + 7) ^ (i >> 11));
        if (host[i] != expected) {
            fprintf(stderr, "READ mismatch at %#zx: expected=%#x actual=%#x\n",
                    i, expected, host[i]);
            goto out;
        }
    }
    printf("RDMA READ + host verification: %zu bytes verified\n", size);
    rc = 0;

out:
    for (i = 0; i < 2; i++) {
        if (qps[i])
            ibv_destroy_qp(qps[i]);
    }
    if (cq)
        ibv_destroy_cq(cq);
    if (host_mr)
        ibv_dereg_mr(host_mr);
    free(verify);
    free(host);
    return rc;
}
