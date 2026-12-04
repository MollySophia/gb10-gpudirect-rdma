// SPDX-License-Identifier: MIT OR GPL-2.0-only
#include <nccl.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <sys/wait.h>
#include <unistd.h>

int main(int argc, char **argv)
{
    size_t count = 256 * 1024;
    if (getenv("NCCL_BYTES"))
        count = strtoull(getenv("NCCL_BYTES"), nullptr, 0) / sizeof(float);
    ncclUniqueId id;
    char id_path[128];
    if (getenv("NCCL_ID_PATH"))
        snprintf(id_path, sizeof(id_path), "%s", getenv("NCCL_ID_PATH"));
    else
        snprintf(id_path, sizeof(id_path), "/tmp/gb10-nccl-id-%d.bin", getpid());
    int rank = 0;
    pid_t child = -1;
    if (argc >= 3) {
        rank = atoi(argv[1]);
        snprintf(id_path, sizeof(id_path), "%s", argv[2]);
        FILE *file = fopen(id_path, "rb");
        if (!file || fread(&id, sizeof(id), 1, file) != 1)
            return 1;
        if (file)
            fclose(file);
    } else {
        if (ncclGetUniqueId(&id) != ncclSuccess)
            return 1;
        FILE *file = fopen(id_path, "wb");
        if (!file || fwrite(&id, sizeof(id), 1, file) != 1)
            return 1;
        if (file)
            fclose(file);
        if (getenv("NCCL_STANDALONE_RANK0")) {
            sleep(5);
        } else {
            child = fork();
            if (child == 0) {
                execl(argv[0], argv[0], "1", id_path, static_cast<char *>(nullptr));
                _exit(1);
            }
            if (child < 0)
                return 1;
        }
    }
    cudaError_t cuda_rc = cudaSetDevice(0);
    ncclComm_t comm = nullptr;
    ncclResult_t rc = ncclCommInitRank(&comm, 2, id, rank);
    void *send = nullptr;
    void *recv = nullptr;
    if (rc == ncclSuccess)
        rc = ncclMemAlloc(&send, count * sizeof(float));
    if (rc == ncclSuccess)
        rc = ncclMemAlloc(&recv, count * sizeof(float));
    float *host = static_cast<float *>(malloc(count * sizeof(float)));
    int send_rank = getenv("NCCL_REVERSE") ? 1 : 0;
    int recv_rank = 1 - send_rank;
    int iterations = getenv("NCCL_ITERS") ? atoi(getenv("NCCL_ITERS")) : 1;
    bool allreduce = getenv("NCCL_ALLREDUCE") != nullptr;
    auto submit = [&] {
        if (allreduce)
            rc = ncclAllReduce(send, recv, count, ncclFloat, ncclSum, comm, 0);
        else if (rank == send_rank)
            rc = ncclSend(send, count, ncclFloat, recv_rank, comm, 0);
        else
            rc = ncclRecv(recv, count, ncclFloat, send_rank, comm, 0);
    };
    int mismatches = 0;
    if (getenv("NCCL_BENCH")) {
        cuda_rc = cudaMemset(send, 0x3f, count * sizeof(float));
        cudaEvent_t start = nullptr;
        cudaEvent_t stop = nullptr;
        if (cuda_rc == cudaSuccess)
            cuda_rc = cudaEventCreate(&start);
        if (cuda_rc == cudaSuccess)
            cuda_rc = cudaEventCreate(&stop);
        for (int iter = 0; iter < 10 && rc == ncclSuccess && cuda_rc == cudaSuccess; iter++) {
            submit();
        }
        if (rc == ncclSuccess)
            cuda_rc = cudaDeviceSynchronize();
        if (rc == ncclSuccess && cuda_rc == cudaSuccess)
            cuda_rc = cudaEventRecord(start, 0);
        for (int iter = 0; iter < iterations && rc == ncclSuccess && cuda_rc == cudaSuccess; iter++) {
            submit();
        }
        if (rc == ncclSuccess && cuda_rc == cudaSuccess)
            cuda_rc = cudaEventRecord(stop, 0);
        if (rc == ncclSuccess && cuda_rc == cudaSuccess)
            cuda_rc = cudaEventSynchronize(stop);
        float elapsed_ms = 0;
        if (cuda_rc == cudaSuccess)
            cuda_rc = cudaEventElapsedTime(&elapsed_ms, start, stop);
        double gbps = elapsed_ms > 0 ? count * sizeof(float) * static_cast<double>(iterations) /
                      elapsed_ms / 1.0e6 : 0;
        printf("nccl_bench,rank,%d,rc,%d,cuda_rc,%d,bytes,%zu,iters,%d,ms,%.6f,GBps,%.6f\n",
               rank, rc, cuda_rc, count * sizeof(float), iterations, elapsed_ms, gbps);
        if (start)
            cudaEventDestroy(start);
        if (stop)
            cudaEventDestroy(stop);
    } else {
        for (int iter = 0; iter < iterations && rc == ncclSuccess && cuda_rc == cudaSuccess; iter++) {
            for (size_t i = 0; i < count; i++)
                host[i] = static_cast<float>(i % 257) * 0.25f + iter;
            cuda_rc = cudaMemcpy(send, host, count * sizeof(float), cudaMemcpyHostToDevice);
            if (cuda_rc == cudaSuccess)
                submit();
            if (rc == ncclSuccess)
                cuda_rc = cudaDeviceSynchronize();
            if (getenv("NCCL_TEST_DELAY_US"))
                usleep(atoi(getenv("NCCL_TEST_DELAY_US")));
            if ((allreduce || rank == recv_rank) && rc == ncclSuccess && cuda_rc == cudaSuccess) {
                cuda_rc = cudaMemcpy(host, recv, count * sizeof(float), cudaMemcpyDeviceToHost);
                float factor = allreduce ? 2.0f : 1.0f;
                for (size_t i = 0; i < count && cuda_rc == cudaSuccess; i++) {
                    float expected = factor * (static_cast<float>(i % 257) * 0.25f + iter);
                    if (host[i] != expected) {
                        if (mismatches < 3)
                            fprintf(stderr, "rank=%d iter=%d index=%zu actual=%f expected=%f\n",
                                    rank, iter, i, host[i], expected);
                        mismatches++;
                    }
                }
            }
        }
        printf("nccl_loop,rank,%d,rc,%d,cuda_rc,%d,mismatches,%d\n",
               rank, rc, cuda_rc, mismatches);
    }
    fflush(stdout);
    if (send)
        ncclMemFree(send);
    if (recv)
        ncclMemFree(recv);
    if (comm)
        ncclCommDestroy(comm);
    free(host);
    if (child == 0)
        _exit(rc == ncclSuccess && cuda_rc == cudaSuccess && !mismatches ? 0 : 1);
    int status = 0;
    if (child > 0) {
        waitpid(child, &status, 0);
        unlink(id_path);
    }
    return rc == ncclSuccess && cuda_rc == cudaSuccess && !mismatches &&
           (child <= 0 || (WIFEXITED(status) && WEXITSTATUS(status) == 0)) ? 0 : 1;
}
