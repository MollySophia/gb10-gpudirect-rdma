# SPDX-License-Identifier: MIT OR GPL-2.0-only
CUDA_HOME ?= /usr/local/cuda
NVCC ?= $(CUDA_HOME)/bin/nvcc
CXX ?= g++
CC ?= gcc
BUILD := build
CPPFLAGS := -I$(CUDA_HOME)/include -Isrc -Ikernel
CXXFLAGS := -O2 -Wall -Wextra -std=c++17

.PHONY: all module clean
all: $(BUILD)/selftest $(BUILD)/benchmark $(BUILD)/server $(BUILD)/cpu_free $(BUILD)/push_server \
	$(BUILD)/libgb10_interpose.so

module:
	$(MAKE) -C kernel

$(BUILD):
	mkdir -p $@

$(BUILD)/discard_l2.ptx: src/discard_l2.cu | $(BUILD)
	$(NVCC) -ptx -arch=compute_80 $< -o $@
	sed -i 's/^\.version .*/.version 7.4/' $@

$(BUILD)/selftest: src/user_probe.c src/rdma_selftest.c src/discard_l2.c src/capture.c \
		$(BUILD)/standard_reg.o $(BUILD)/export.o $(BUILD)/discard_l2.ptx | $(BUILD)
	$(CC) -D_GNU_SOURCE -O2 -Wall -Wextra $(CPPFLAGS) \
		src/user_probe.c src/rdma_selftest.c src/discard_l2.c src/capture.c \
		$(BUILD)/standard_reg.o $(BUILD)/export.o \
		-o $@ -L/usr/lib/aarch64-linux-gnu -lcuda -libverbs -ldl -lstdc++

$(BUILD)/standard_reg.o: src/standard_reg.cpp src/standard_reg.h | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -fPIC -c $< -o $@

$(BUILD)/rdma.o: src/rdma.cpp src/rdma.h | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

$(BUILD)/server.o: src/server.cpp src/rdma.h | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

$(BUILD)/server: $(BUILD)/server.o $(BUILD)/rdma.o
	$(CXX) $^ -o $@ -libverbs

$(BUILD)/capture.o: src/capture.c | $(BUILD)
	$(CC) $(CPPFLAGS) -O2 -Wall -Wextra -fPIC -c $< -o $@

$(BUILD)/libgb10_interpose.so: $(BUILD)/capture.o
	$(CC) -shared $^ -o $@ -ldl

$(BUILD)/export.o: src/export.c kernel/gb10_uapi.h | $(BUILD)
	$(CC) $(CPPFLAGS) -O2 -Wall -Wextra -fPIC -c $< -o $@

$(BUILD)/discard_l2.o: src/discard_l2.c | $(BUILD)
	$(CC) $(CPPFLAGS) -O2 -Wall -Wextra -fPIC -c $< -o $@

$(BUILD)/benchmark.o: src/benchmark.cu src/rdma.h | $(BUILD)
	$(NVCC) $(CPPFLAGS) -std=c++17 -O3 -arch=sm_121a -c $< -o $@

$(BUILD)/benchmark: $(BUILD)/benchmark.o $(BUILD)/rdma.o $(BUILD)/capture.o \
		$(BUILD)/export.o $(BUILD)/discard_l2.o $(BUILD)/discard_l2.ptx
	$(NVCC) $(BUILD)/benchmark.o $(BUILD)/rdma.o $(BUILD)/capture.o \
		$(BUILD)/export.o $(BUILD)/discard_l2.o -o $@ -lcuda -lcublas -libverbs -ldl

$(BUILD)/push_rdma.o: src/push_rdma.cpp src/push_rdma.h src/rdma.h | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

$(BUILD)/push_server.o: src/push_server.cpp src/push_rdma.h | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

$(BUILD)/push_server: $(BUILD)/push_server.o $(BUILD)/push_rdma.o $(BUILD)/rdma.o
	$(CXX) $^ -o $@ -libverbs

$(BUILD)/cpu_free.o: src/cpu_free.cu src/push_rdma.h | $(BUILD)
	$(NVCC) $(CPPFLAGS) -std=c++17 -O3 -arch=sm_121a -c $< -o $@

$(BUILD)/cpu_free: $(BUILD)/cpu_free.o $(BUILD)/push_rdma.o $(BUILD)/rdma.o $(BUILD)/capture.o $(BUILD)/export.o
	$(NVCC) $^ -o $@ -lcuda -libverbs -ldl

clean:
	rm -rf build
	$(MAKE) -C kernel clean
