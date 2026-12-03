// SPDX-License-Identifier: MIT OR GPL-2.0-only
#include "rdma.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
#include <unistd.h>

namespace {

constexpr uint16_t weight_patterns[] = {
    0x3c00, 0xbc00, 0x3800, 0xb800, 0x3400, 0x0000, 0x4000, 0xc000,
};

}

int main(int argc, char **argv) try {
    int port = 18515;
    int paths = 2;
    int rows = 4096;
    int columns = 4096;
    int vectors = 16;
    bool tp = false;
    size_t explicit_bytes = 0;
    std::string device = "rocep65s0f0";
    std::vector<int> gids{3, 5};

    for (int i = 1; i < argc; i++) {
        std::string option = argv[i];
        auto value = [&]() -> std::string {
            if (++i >= argc)
                throw std::runtime_error("missing option value");
            return argv[i];
        };
        if (option == "--port") port = std::stoi(value());
        else if (option == "--paths") paths = std::stoi(value());
        else if (option == "--rows") rows = std::stoi(value());
        else if (option == "--columns") columns = std::stoi(value());
        else if (option == "--vectors") vectors = std::stoi(value());
        else if (option == "--device") device = value();
        else if (option == "--gid") gids[0] = std::stoi(value());
        else if (option == "--gid2") gids[1] = std::stoi(value());
        else if (option == "--tp") tp = true;
        else if (option == "--bytes") explicit_bytes = std::stoull(value());
        else throw std::runtime_error("unknown option: " + option);
    }
    if ((paths != 1 && paths != 2) || rows <= 0 || columns <= 0 || vectors <= 0)
        throw std::runtime_error("invalid matrix or path count");
    gids.resize(paths);

    size_t bytes = explicit_bytes ? explicit_bytes
                      : tp ? static_cast<size_t>(rows) * vectors * sizeof(float)
                           : static_cast<size_t>(rows) * columns * sizeof(uint16_t);
    void *source = nullptr;
    if (posix_memalign(&source, 4096, bytes))
        throw std::bad_alloc();
    if (tp) {
        float *partials = static_cast<float *>(source);
        for (size_t i = 0; i < bytes / sizeof(float); i++)
            partials[i] = (static_cast<int>(i % 13) - 6) * 0.03125f;
    } else {
        uint16_t *weights = static_cast<uint16_t *>(source);
        for (size_t i = 0; i < bytes / sizeof(*weights); i++)
            weights[i] = weight_patterns[(i * 5 + (i >> 8)) & 7];
    }

    gb10::Connection connection;
    fprintf(stderr, "Waiting for RDMA client on TCP port %d, %s rows=%d N=%d\n",
            port, tp ? "TP partials" : "matrix", rows, tp ? vectors : columns);
    bool ready = gb10::open_server(connection, device, gids, port, source, bytes);
    if (ready) {
        char control;
        while (read(connection.socket, &control, 1) > 0)
            ;
    } else {
        fprintf(stderr, "RDMA server setup failed\n");
    }
    free(source);
    return ready ? 0 : 1;
} catch (const std::exception &error) {
    fprintf(stderr, "%s\n", error.what());
    return 1;
}
