// SPDX-License-Identifier: MIT OR GPL-2.0-only
#include "push_rdma.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

uint32_t payload_word(size_t index, uint32_t sequence)
{
    return static_cast<uint32_t>(index * 2654435761ULL) ^ (sequence * 0x9e3779b9U);
}

}

int main(int argc, char **argv) try {
    int port = 18516;
    int transfers = 20;
    size_t bytes = 2 * 1024 * 1024;
    std::string device = "rocep65s0f0";
    int gid = 3;

    for (int i = 1; i < argc; i++) {
        std::string option = argv[i];
        auto value = [&]() -> std::string {
            if (++i >= argc)
                throw std::runtime_error("missing option value");
            return argv[i];
        };
        if (option == "--port") port = std::stoi(value());
        else if (option == "--transfers") transfers = std::stoi(value());
        else if (option == "--bytes") bytes = std::stoull(value());
        else if (option == "--device") device = value();
        else if (option == "--gid") gid = std::stoi(value());
        else throw std::runtime_error("unknown option: " + option);
    }
    if (bytes % 4096 || transfers <= 0)
        throw std::runtime_error("bytes must be page aligned and transfers positive");

    uint32_t *source = nullptr;
    if (posix_memalign(reinterpret_cast<void **>(&source), 4096, bytes))
        throw std::bad_alloc();
    gb10::PushMemory local;
    gb10::PushMemory remote;
    local.data_address = reinterpret_cast<uintptr_t>(source);
    local.data_bytes = bytes;
    gb10::Connection connection;
    if (!gb10::open_push(connection, device, gid, "", port, true, local, remote, -1, nullptr))
        throw std::runtime_error("push server setup failed");

    gb10::Path &path = connection.paths[0];
    auto start = std::chrono::steady_clock::now();
    for (int sequence = 1; sequence <= transfers; sequence++) {
        for (size_t i = 0; i < bytes / sizeof(uint32_t); i++)
            source[i] = payload_word(i, sequence);
        if (!gb10::write_push(path, local.data_address, path.mr->lkey,
                              remote.data_address, remote.data_rkey, bytes))
            throw std::runtime_error("payload RDMA WRITE failed");
        source[0] = sequence;
        if (!gb10::write_push(path, local.data_address, path.mr->lkey,
                              remote.flag_address, remote.flag_rkey, sizeof(uint32_t)))
            throw std::runtime_error("signal RDMA WRITE failed");

        auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        for (;;) {
            source[0] = 0;
            if (!gb10::read_push(path, local.data_address, path.mr->lkey,
                                 remote.flag_address + sizeof(uint32_t),
                                 remote.flag_rkey, sizeof(uint32_t)))
                throw std::runtime_error("ack RDMA READ failed");
            if (source[0] == static_cast<uint32_t>(sequence))
                break;
            if (std::chrono::steady_clock::now() >= deadline)
                throw std::runtime_error("GPU ack timeout");
        }
    }
    double milliseconds = std::chrono::duration<float, std::milli>(
        std::chrono::steady_clock::now() - start).count();
    printf("push_server,transfers,%d,bytes,%zu,total_ms,%.6f,payload_GB_s,%.3f\n",
           transfers, bytes, milliseconds, bytes * static_cast<double>(transfers) /
           (milliseconds * 1e6));
    free(source);
    return 0;
} catch (const std::exception &error) {
    fprintf(stderr, "%s\n", error.what());
    return 1;
}
