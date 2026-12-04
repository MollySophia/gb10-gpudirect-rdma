# GB10 GPUDirect RDMA experiments: NIC / CPU accessible `cudaMalloc` buffer with limitations

[简体中文](README_zh.md)

## TL;DR

This is not a complete GPUDirect RDMA implementation: the direct path requires an explicit `discard.global.L2` after RDMA writes before the GPU consumes the data, rather than providing transparent coherence. See the [coherence report](docs/coherency-snoop-report.md#gb10-hardware-and-coherence-analysis) for our analysis of the GB10 hardware and mapping behavior.

Two direct-allocation paths were characterized:

| Path | 512 MiB pure read | GPU L2 reuse | Coherence requirements | Status |
|---|---:|---|---|---|
| Cached, non-snooped direct | ~258 GB/s | Preserved | Explicit L2 discard after NIC writes | Implemented in this repository |
| Uncached + snoop | ~257 GB/s | Sacrificed | Bidirectional CPU/NIC access without discard in the tested protocols | Experimental; opt-in implementation included |

The strongest use case for the default cached path is **an externally populated, GPU-resident cache whose hot contents are read repeatedly**. RDMA fills or replaces cache slots, while the GPU continues to use the ordinary device-memory path and benefits from L2 reuse.

A concrete example is an expert cache in Spark's memory:

```text
Remote expert store → RDMA fills a cold cache slot → many hot expert reads
```

The NIC fills new data in one step, with no CPU staging, while inference retains device-cache performance. The same principle applies to shared-prefix KV blocks and hot adapters. It does not imply a benefit for read-once data: mapped host memory is often as good as, or better than, device-direct for TP activations.

Uncached+snoop is more appropriate for streaming or read-once data and bidirectional activation transfers. Cached+snoop is also possible, but its measured pure-read bandwidth was only ~164 GB/s; it is not the recommended default. Details and raw measurements are in the [coherence report](docs/coherency-snoop-report.md).

This is a small research project for DGX Spark / GB10. It contains an unloadable kernel probe, CPU dma-buf mappings, dual-PCIe-function RDMA tests, and standalone FP16 GEMV, cuBLAS GEMM, TP-shaped, and shared-prefix KV-cache benchmarks.

The project investigates three questions:

1. Why can't a default `cudaMalloc` allocation on GB10 be accessed directly by the CPU or an RDMA NIC?
2. Can a NIC access a device allocation directly, without switching to host-pinned memory, while preserving GPU L2 reuse?
3. What are the end-to-end benefits and synchronization costs when RDMA and computation are combined?

> **This is not an NVIDIA-supported feature.** The code is a version-pinned research prototype and requires root. Read [Limitations](#limitations) before running it.

## Background: shared physical memory is not shared access semantics

The GB10 CPU, GPU, and CX-7 can share physical DRAM, but the CUDA allocation API determines page tables, residency, and coherence semantics. A default `cudaMalloc` allocation is optimized for the GPU:

- the GPU accesses it normally through a CUDA VA;
- the CPU cannot simply dereference that VA;
- ordinary `ibv_reg_mr` cannot register it with the NIC;
- standard device dma-buf export and the `nvidia-peermem` path do not work.

Each common alternative has trade-offs:

- `cudaMallocManaged` supports CPU/GPU access, but residency, migration, and first touch affect performance. It does not imply RDMA support.
- `cudaHostAllocMapped` can be registered with the NIC and read by the GPU through a shared mapping, but its GPU access path differs from device memory.
- `cuMemCreate(HOST_NUMA)` lets the CPU, GPU, and NIC use the same memory, but GPU access can still be slower than a device allocation.
- `cudaMalloc` plus host staging preserves device-side GEMV performance at the cost of an additional GPU↔host copy.

GPU cacheability and external coherence are separate properties: **cached** means the GPU may retain data in L2, while **coherent** means CPU/NIC accesses maintain or snoop those GPU cache lines. An allocation can therefore be cached but noncoherent.

The following 512 MiB GEMV results provide a concrete comparison. They measure GPU-side effective throughput, not RDMA throughput.

| Allocation / mapping | GPU cache / external coherence | Direct CPU access | Direct NIC registration | 512 MiB GEMV |
|---|---|---|---|---:|
| Ordinary `cudaMalloc` | Cached / default non-snooped | No | No | 248.9 GB/s |
| `cudaMallocManaged` + prefetch | Cached / coherent | Yes | Not assumed; not used here | 165.5 GB/s |
| `cudaHostAllocMapped` | Host-backed; see the measured L2 behavior below | Yes | Yes | 228.2 GB/s |
| `cuMemCreate(HOST_NUMA)` | Host-backed; cacheability not directly established here | Yes | Yes | 258.0 GB/s |
| Custom device dma-buf, default | Cached / noncoherent | Experimental support | Experimental support | 249.1 GB/s |
| Custom device dma-buf, cached+snoop | Cached / coherent | Experimental support | Experimental support | 163.6 GB/s |
| Custom device dma-buf, uncached+snoop | Uncached / coherent | Experimental support | Experimental support | 248.9 GB/s |

The three custom rows require this project's allocation interposer and kernel module; they are not stock CUDA capabilities. The host-backed rows are not assigned a cached/uncached PTE label merely from their throughput: mapped host had a much lower measured L2 hit rate in the hot-expert test, while HOST_NUMA cache counters were not collected.

High sequential-read bandwidth does not imply effective hot-data reuse. In a separate sequential scan, device, mapped-host, and HOST_NUMA allocations reached **241.6**, **234.9**, and **233.8 GB/s**, respectively. But with the same production NVFP4 projection kernel and 250 routes repeatedly reading one hot expert, elapsed times were **0.601 ms** for device memory, **4.861 ms** for mapped host, and **4.370 ms** for HOST_NUMA.

Nsight sampling of that same kernel recorded **67.97% L2 sector hits** for device memory versus **16.22%** for mapped host. HOST_NUMA counters were not collected, so this document does not assign it a specific hit rate. The important point is that allocation choice changes both the memory path and cache behavior, not merely CPU/NIC accessibility.

This project takes another approach: **keep the original device allocation, locate its physical memdesc inside RM, and explicitly export a dma-buf.**

## Method

### From a CUDA VA to physical ranges

Userspace captures the current CUDA client and memory handle during allocation. The kernel module then calls the matching NVIDIA RM dma-buf functions:

```text
hClient + hMemory
      │
      ▼
rm_dma_buf_get_client_and_device
      │
      ▼
rm_dma_buf_dup_mem_handle
      │
      ▼
rm_dma_buf_map_mem_handle
      │
      ▼
CPU-visible physical ranges
```

These RM functions are not exported as ordinary kernel symbols. The probe uses a kprobe to locate `kallsyms_lookup_name`, then resolves symbols in the currently loaded `nvidia.ko`. The installed driver files are neither replaced nor modified.

### Sharing one buffer between the CPU and NIC

Once the physical ranges are available:

- the CPU gets an independent CPU VA through dma-buf `mmap`;
- each NIC function gets an independent DMA address table;
- CUDA continues to use the original device VA.

When one dma-buf is registered with two PCIe functions, **they cannot share a single DMA address table**. A DMA address is specific to the device and its IOMMU context.

The exporter distinguishes devices using `attachment->dev`:

```text
One device allocation / one set of physical pages
                         │
                      dma-buf
                         │
               ┌─────────┴─────────┐
               ▼                   ▼
         0000:01:00.0          0002:01:00.0
         rocep1s0f0            roceP2p1s0f0
      Independent sg_table    Independent sg_table
```

For a device's first attachment, the module calls `dma_map_phys` for every physical range. It calls `dma_unmap_phys` separately during release. The same CUDA VA and dma-buf FD can therefore be registered with two PDs using `ibv_reg_dmabuf_mr`, without copying the payload.

### RDMA completion does not imply GPU visibility

In our tests, an RDMA WRITE completed successfully and the CPU saw the new data, while CUDA still read stale GPU L2 contents. The current `cuFlushGPUDirectRDMAWrites` path did not solve this problem.

This visibility gap may help explain why NVIDIA does not expose standard GPUDirect RDMA on GB10. Making DMA pages accessible is not enough; a supported platform also needs defined GPU visibility and ordering semantics. **This is an inference from our experiments, not an NVIDIA-confirmed root cause.**

After RDMA completion, this project launches a small GPU kernel containing:

```ptx
discard.global.L2 [address], 128;
```

This discards stale L2 lines before the consumer reads the newly written memory. Important consequences:

- `discard` **is not a flush** and does not write back dirty data;
- it must run after the RDMA CQ completes;
- discarding a line with unwritten GPU modifications loses those modifications;
- it is suitable for a NIC writing read-only weights or inputs that the GPU then consumes;
- GPU→NIC visibility requires separate validation and cannot reuse this sequence blindly.

## Measurements

Environment: DGX Spark, GB10 SM 12.1, Linux `7.0.0-1025-nvidia`, NVIDIA driver `580.178.04`, and CX-7. These results describe only this machine and configuration.

### Pure GEMV

The matrix is 512 MiB. Timing covers 50 GEMV calls and excludes initialization. Effective throughput is weight bytes divided by kernel time; it is not an independent measurement of DRAM-controller bandwidth.

| Allocation | GEMV time | Effective throughput |
|---|---:|---:|
| `cudaMalloc` | **2.1573 ms** | 248.9 GB/s |
| `cudaMallocManaged` + prefetch | 3.2440 ms | 165.5 GB/s |
| `cudaHostAllocMapped` | 2.3524 ms | 228.2 GB/s |
| `cuMemCreate(HOST_NUMA)` | **2.0810 ms** | 258.0 GB/s |
| `cudaMalloc` + custom dma-buf | **2.1557 ms** | 249.1 GB/s |

The custom mapping changes neither the CUDA VA nor the GEMV code. Device-direct and ordinary device allocations perform almost identically, as expected when an additional mapping does not change the GPU access path.

### Real GEMM: cuBLAS Tensor Cores

The GEMM benchmark uses `cublasGemmEx` with FP16 inputs, FP32 accumulation/output, and `CUBLAS_TENSOR_OP_MATH`. Nsight Systems confirmed this kernel:

```text
nvjet_sm121_hss_mma_16x32x64_16_16x16x64_tmaAB_bz_NNNN
```

This cuBLAS version accepted mapped-host, HOST_NUMA, managed, and device pointers. Every mode is checked against CPU samples, and complete outputs are compared bitwise across allocations.

The following are selected results from 50 timed calls. Values are **TFLOP/s**; higher is better. Corresponding millisecond timings are retained in the raw logs.

| Weight size | N | Device | Device-direct | HOST_NUMA |
|---:|---:|---:|---:|---:|
| 8 MiB | 16 | **10.84 TFLOP/s** | **10.80 TFLOP/s** | 1.29 TFLOP/s |
| 8 MiB | 32 | **20.71 TFLOP/s** | **20.78 TFLOP/s** | 2.48 TFLOP/s |
| 8 MiB | 64 | **30.99 TFLOP/s** | **30.95 TFLOP/s** | 2.57 TFLOP/s |
| 8 MiB | 128 | **51.50 TFLOP/s** | **50.65 TFLOP/s** | 4.95 TFLOP/s |
| 16 MiB | 128 | **53.67 TFLOP/s** | **53.80 TFLOP/s** | 7.67 TFLOP/s |
| 32 MiB | 128 | 28.25 TFLOP/s | 28.23 TFLOP/s | **36.72 TFLOP/s** |
| 64 MiB | 128 | 26.20 TFLOP/s | 26.48 TFLOP/s | **35.28 TFLOP/s** |

At 8 MiB and N=128, device-direct reaches **50.65 TFLOP/s**, compared with **51.50 TFLOP/s** for ordinary device memory and **4.95 TFLOP/s** for HOST_NUMA. Real Tensor Core GEMM therefore exhibits the same hot-weight L2 reuse, and device-direct preserves ordinary device-allocation performance.

The trend differs for larger weights: at 32/64 MiB and N=128, HOST_NUMA and mapped host are faster. Memory placement must be evaluated against working-set size and kernel shape; hot-cache results cannot be generalized to every GEMM.

See `results/cublas-sweep.log` for the complete sweep and `results/cublas-kernels.txt` for profiler output.

### Expert-cache-shaped pipeline: RDMA fill followed by hot reuse

This experiment models a hot slot in an expert cache. A remote read-only expert store fills an 8 MiB cache slot using dual-PF RDMA. The GPU then performs N=64 cuBLAS GEMM calls on that slot, and the reuse count controls how many times the same hot slot is consumed before the next refill.

```text
Remote expert store
        │
        ▼
RDMA fills one 8 MiB cache slot
        │
        ▼
Required host upload or device L2 discard
        │
        ▼
The same hot slot is reused by 1 / 8 / 32 GEMM batches
```

Unlike a one-shot activation transfer, this workload separates the cache-fill cost from the value of retaining a device-memory access path. As reuse increases, repeated GPU accesses become more important than the initial RDMA transfer.

Each configuration performs three warmups and 30 timed rounds. Every allocation path is checked against CPU samples, and complete outputs are compared bitwise across all modes.

The following values show total elapsed time for one cache fill plus all associated GEMM batches. Lower is better.

| Reuse count | Device-direct | Host staging | Mapped host | HOST_NUMA |
|---:|---:|---:|---:|---:|
| 1 | **0.625 ms** | 0.746 ms | 0.651 ms | 0.645 ms |
| 8 | **0.832 ms** | 0.952 ms | 1.269 ms | 1.230 ms |
| 32 | **1.244 ms** | 1.359 ms | 3.063 ms | 2.933 ms |

Device-direct provides approximately:

- **1.03×** the HOST_NUMA throughput at reuse=1;
- **1.48×** at reuse=8;
- **2.36×** at reuse=32.

At reuse=32, the per-GEMM times are **0.0181 ms** for device-direct, **0.0752 ms** for mapped host, and **0.0712 ms** for HOST_NUMA. The cache-fill cost is amortized, while the device-memory path preserves hot-weight reuse.

Host staging also computes from device memory, so its GEMM performance approaches device-direct at high reuse. Its remaining disadvantage is the additional host-to-device upload. Mapped and HOST_NUMA avoid that upload, but their repeated GPU reads are slower in this hot-cache workload.

This is an **expert-cache-shaped microbenchmark**, not a full-model serving benchmark. The remote host supplies deterministic read-only expert data and does not execute a remote expert GPU kernel. Raw results are in `results/expert-n64-r1.log`, `results/expert-n64-r8.log`, and `results/expert-n64-r32.log`.

Reproduce the reuse=32 case with:

```bash
# Remote host: an 8 MiB expert allocation
sudo ./server --rows 1024 --columns 4096 --paths 2

# Spark: N=64 and 32 reuses per cache fill
sudo ./benchmark expert 192.168.30.32 --rows 1024 --columns 4096 \
  --vectors 64 --reuse 32 --iterations 30
```

### One RDMA → GEMV pipeline

The remote server holds a 32 MiB FP16 weight MR. In each round, the client reads the entire matrix with RDMA READ and runs the same GEMV. The two paths use `rocep1s0f0` and `roceP2p1s0f0`, with each function reading half of the matrix.

Each mode performs three warmups and 30 timed rounds. Values are stage medians. Total time includes RDMA, publication/copy, and GEMV. Total throughput uses the full 32 MiB divided by total time; it is not pure link bandwidth.

| Mode | RDMA | Publish/copy | GEMV | Total | Throughput |
|---|---:|---:|---:|---:|---:|
| Device + host staging | 1.7916 ms | 0.5703 ms | 0.1065 ms | 2.4683 ms | 13.59 GB/s |
| Managed + host staging | 1.7913 ms | 0.2886 ms | 0.2258 ms | 2.3062 ms | 14.55 GB/s |
| Mapped-host direct RDMA | 1.7913 ms | 0 | 0.1497 ms | 1.9411 ms | 17.29 GB/s |
| HOST_NUMA direct RDMA | 1.7913 ms | 0 | 0.1376 ms | 1.9289 ms | 17.40 GB/s |
| **Device dma-buf direct RDMA** | **1.6620 ms** | **0.0160 ms discard** | **0.1376 ms** | **1.8157 ms** | **18.48 GB/s** |

A separate device-direct comparison shows:

| Device-direct | Total time | Throughput |
|---|---:|---:|
| Single PF, 50 timed rounds | 3.4726 ms | 9.66 GB/s |
| Dual PF, 30 timed rounds | 1.8157 ms | **18.48 GB/s** |

Dual-PF throughput is approximately **1.91×** the single-PF result. Device-direct is not dramatically faster than mapped memory because mapped/HOST_NUMA are already valid zero-copy paths. Its additional benefit is preserving device-allocation semantics, avoiding host staging, and retaining GPU L2 reuse when weights are accessed repeatedly.

Raw output is in `results/gemv-512mib.log`, `results/pipeline.log`, `results/pipeline-single-pf.log`, and `results/selftest.log`. The pipeline still uses a 32 MiB matrix, so its GEMV stage also benefits from L2 hits. Reported total throughput is application payload throughput, not DRAM bandwidth.

## TP-shaped benchmark: local GEMM + activation RDMA + reduce

Conventional multi-node TP keeps weight shards resident on GPUs and exchanges activation partials over the network, rather than fetching weights for every layer. The project includes a row-parallel-style microbenchmark:

```text
Local cuBLAS GEMM: partial = X × W_local
              │
              │ Start RDMA after submitting the GEMM
              ▼
RDMA READ of the remote FP32 partial
              │
              ▼
Required host copy or device L2 discard
              │
              ▼
GPU reduce: local + remote
```

The local weights always use device memory, so weight placement does not confound the TP activation test. GEMM and RDMA can overlap. Stage timings overlap and are not additive; total time runs from the host-side start of each round until GPU reduction completes.

### Measured time per layer

The local shape is `M=4096, K=4096`, with two PFs and an `M × N × FP32` activation. Values are milliseconds per round; lower is better.

| N | Activation per round | Device-direct | Host staging | Mapped host | HOST_NUMA |
|---:|---:|---:|---:|---:|---:|
| 1 | 16 KiB | 0.2045 | 0.1871 | **0.1758** | 0.1867 |
| 16 | 256 KiB | 0.1485 | 0.1565 | **0.1448** | 0.1478 |
| 128 | 2 MiB | 0.2215 | 0.2492 | **0.2018** | 0.2102 |
| 512 | 8 MiB | 0.7706 | 0.8897 | **0.7438** | 0.7515 |

At N=128 and N=512, direct reduces elapsed time by approximately 11% and 13% compared with staging. The value of eliminating staging grows with activation size. Mapped host is nevertheless fastest for these read-once activations, demonstrating that device-direct is not the default optimum for every TP communication shape.

At N=1, RDMA itself takes only about 7.6 µs. GEMM, synchronization, and reduction dominate, so dual PFs cannot turn small-message latency into a bandwidth advantage. This is consistent with the difference between decode and prefill.

### Why device-direct does not win this TP workload

The small or negative advantage is consistent with the workload rather than a failure of the DMA path:

1. **All receive paths use the same NIC and QP mechanism.** Device-direct does not inherently reduce wire latency. At N=512, for example, RDMA takes approximately 0.665 ms while the complete round takes only 0.744–0.890 ms, so the network dominates every variant.
2. **The activation is read once.** There is no repeated hot-weight or KV-cache reuse for device memory to exploit. This removes the main benefit demonstrated by the expert-cache and KV benchmarks.
3. **Mapped host and HOST_NUMA are already zero-copy.** Device-direct only has an obvious copy-elimination advantage over host staging. Mapped memory does not need the additional device publication step.
4. **Device-direct pays for discard and synchronization.** The prototype performs L2 discard and host-visible synchronization before reduction, without fusing discard into the consumer or overlapping multiple receive buffers. Its publish interval can also include waiting for the local GEMM, so it must not be interpreted as pure discard cost.
5. **Small decode messages are latency-bound.** At N=1, the activation is only 16 KiB and RDMA takes about 7.6 µs; cuBLAS, reduction, launches, and synchronization dominate. Using two PFs cannot turn this into a bandwidth problem.

The small remaining differences can also be affected by cuBLAS algorithm selection and GPU clocks. We have not attributed them to hardware using profiler counters. The safe conclusion is therefore empirical: **mapped host is the best of these paths for the tested read-once TP activations, while device-direct remains useful for hot, repeatedly consumed data.**

Every mode passes CPU sample checks and bitwise full-output comparisons. Raw results are in `results/tp-n1.log`, `results/tp-n16.log`, `results/tp-n128.log`, and `results/tp-n512.log`.

**Scope: this is a TP-shaped communication microbenchmark, not a complete distributed TP engine.** The remote EPYC generates and holds deterministic FP32 partials but does not execute a remote GPU GEMM. The Spark performs real cuBLAS GEMM and reduction. The results evaluate local compute, activation transport, and receive paths, not full-model multi-node TPS.

## Shared-prefix KV cache: a clear advantage

Unlike a read-once activation, the same K/V data is read repeatedly by multiple queries or decode steps. The project includes a shared-prefix attention microbenchmark:

```text
Remote read-only K/V → local KV arena → L2 discard (direct)
                                      ↓
                    QK, softmax, and PV for N distinct queries
```

QK and PV use per-head cuBLAS FP16/FP32 GEMM. K is stored per head in transposed `[head_dim, sequence]` layout, while V uses `[sequence, head_dim]`. Softmax is the required intermediate operation. This implementation measures a real attention data path, but it is not a fused FlashAttention kernel and does not predict the absolute performance of every production attention implementation.

Each KV arena is exported once. Non-resident paths perform three RDMA loads and report medians; attention is warmed and then timed 30 times. Resident mode uses the same device allocation without RDMA. Every mode passes CPU reference samples and bitwise full-output comparisons.

### Attention time

Values are milliseconds per attention call; lower is better. Each layer uses eight KV heads and head_dim=64. Sequence length varies to sweep the total K/V size.

| K+V size | Query N | Device-direct | Device resident | Mapped host | HOST_NUMA |
|---:|---:|---:|---:|---:|---:|
| 8 MiB | 1 | **0.1018** | 0.1022 | 0.2697 | 0.2582 |
| 8 MiB | 16 | **0.1034** | 0.1030 | 0.1535 | 0.1574 |
| 8 MiB | 32 | **0.0986** | 0.0977 | 0.1188 | 0.1139 |
| 8 MiB | 128 | 0.2593 | 0.2452 | **0.2279** | 0.2314 |
| 16 MiB | 16 | 0.1468 | **0.1362** | 0.2118 | 0.2074 |
| 32 MiB | 16 | **0.3847** | 0.4099 | 0.4417 | 0.4264 |
| 64 MiB | 16 | 0.6722 | **0.6487** | 0.6975 | 0.6736 |

The most important results are:

- **8 MiB, single-query decode:** direct matches resident performance and is approximately **2.65× faster than mapped** and **2.54× faster than HOST_NUMA**.
- **8 MiB, N=16:** direct is approximately **1.48× faster than mapped**.
- **8 MiB, N=128:** mapped is faster instead. Larger batches change arithmetic intensity and internal reuse.
- **64 MiB:** all paths converge; an L2 hot-KV advantage can no longer be claimed.

The load path also differs. At 8 MiB and N=16, median RDMA/discard time for direct is approximately 0.437+0.008 ms, compared with approximately 0.453+0.149 ms for staging. Direct eliminates the host upload, while mapped does not require discard.

The precise KV conclusion is therefore: **hot KV with a small query/decode workload is a useful device-direct case; large batches or cold KV much larger than L2 do not guarantee a benefit.**

Raw logs are in `results/kv-*mib-n*.log`.

### KV test commands

The server argument specifies the exact K+V byte count. This is an 8 MiB, N=1 example:

```bash
# Remote host
sudo ./server --bytes 8388608 --paths 2

# Spark
sudo ./benchmark kv 192.168.30.32 --rows 4096 --heads 8 --head-dim 64 \
  --vectors 1 --paths 2 --iterations 30
```

In KV mode, `--rows` means sequence length. Use 8192/16384/32768 to produce 16/32/64 MiB of K/V, and change `--vectors` to control the number of shared queries. Use `--mode device-direct` or `--mode device` to test only the receive path or resident ceiling.

As in the TP benchmark, the remote host is a deterministic read-only KV data source on the CPU and does not perform prefill on a second GPU. This test covers remote KV reception and local shared attention. It is not a complete prefill/decode-disaggregated system and does not validate writing dirty GPU KV back to a remote host.

## Build and local tests

Dependencies: CUDA toolkit, libibverbs, GB10 kernel headers, and matching NVIDIA driver source. The default driver-source path is `/usr/src/nvidia-580.178.04`.

```bash
git clone https://github.com/MollySophia/gb10-gpudirect-rdma.git
cd gb10-gpudirect-rdma
make -j8
make module
sudo insmod kernel/gb10_p2p.ko
```

Do not run `insmod` if the module is already loaded. A kernel or driver upgrade requires a fresh code review, not just a rebuild.

Run the dual-PF local loopback test:

```bash
cd build
sudo ./selftest dual-pf
```

This test creates RC QPs on both CX-7 functions and verifies:

- dma-buf MR registration;
- RDMA READ;
- RDMA WRITE;
- CUDA readback after L2 discard;
- direct CPU reads and writes through dma-buf.

Run pure GEMV:

```bash
cd build
sudo ./benchmark gemv --iterations 50
```

Run an 8 MiB, N=16 cuBLAS GEMM. Change `--rows` and `--vectors` to sweep the shape:

```bash
sudo ./benchmark gemm --rows 1024 --columns 4096 --vectors 16 --iterations 20
```

### Optional coherent allocation modes

The captured direct allocations support two opt-in modes:

- `FORCE_SNOOP=1`: cached+snoop;
- `FORCE_UNCACHED=1`: uncached+snoop; this also enables snoop.

In either mode, `gb10_discard_l2()` becomes a no-op in the included direct benchmarks and selftests. The switches apply only to captured allocations made by this project's programs, not to unrelated CUDA allocations.

Run the dual-PF test with uncached+snoop:

```bash
cd build
sudo env FORCE_UNCACHED=1 ./selftest dual-pf
```

The same environment variable can be passed to `benchmark` for the pipeline, expert, TP, or KV direct mode. These are experimental allocation controls; the default non-snooped path is unchanged.

### Standard verbs and NCCL adapter

`src/standard_reg.cpp` now maintains a registry of multiple CUDA allocations. A tracked allocation is exported on first use; `cuMemGetHandleForAddressRange` returns a duplicated dma-buf FD, and standard `ibv_reg_mr` calls for tracked addresses are translated to `ibv_reg_dmabuf_mr`. Unregistered addresses continue through the original verbs function. The selftest uses these standard entry points and passes on both CX-7 functions in default and uncached+snoop modes.

`build/libgb10_interpose.so` provides the RM allocation interposer. It should be loaded with `LD_PRELOAD`, rather than relying on a hidden copy inside another shared library. Capture state is thread-local, and each allocation records its own RM client so NCCL proxy threads do not inherit an unrelated client handle.

An experimental NCCL patch is included as `nccl/0001-gb10-dmabuf-adapter.patch`, based on NCCL 2.32.7 commit `351f33fd087e0c4d0cfb99f1c61dc13da7996c28`. With `GB10_NCCL=1`, it:

- enables the dma-buf/GDR capability checks that GB10 does not advertise;
- replaces NCCL's `cuMemGetHandleForAddressRange` callback with the adapter;
- tracks both public `ncclMemAlloc` buffers and internal NCCL VMM or legacy CUDA allocations;
- leaves the peer host's behavior unchanged when `GB10_NCCL` is unset.

Build the patched NCCL and test program:

```bash
GB10=$PWD
NCCL=/path/to/nccl
make -C "$GB10" -j8

git -C "$NCCL" checkout 351f33fd087e0c4d0cfb99f1c61dc13da7996c28
git -C "$NCCL" apply "$GB10/nccl/0001-gb10-dmabuf-adapter.patch"
make -C "$NCCL" -j8 src.build GB10_DIR="$GB10" \
  NVCC_GENCODE='-gencode=arch=compute_121,code=sm_121'

nvcc -O2 -std=c++17 "$GB10/src/nccl_loop.cu" \
  -I"$NCCL/build/include" -L"$NCCL/build/lib" \
  -L"$GB10/build" -Xlinker=-rpath-link -Xlinker="$GB10/build" \
  -lnccl -o "$GB10/build/nccl_loop"
```

For a two-host test, start rank 0 on Spark with `NCCL_STANDALONE_RANK0=1`, copy its `NCCL_ID_PATH` file to the peer, and start rank 1 within the five-second bootstrap delay. The Spark environment is:

```bash
GB10_NCCL=1 FORCE_UNCACHED=1 NCCL_ITERS=32 \
NCCL_STANDALONE_RANK0=1 NCCL_ID_PATH=/tmp/gb10-nccl-id.bin \
NCCL_SOCKET_IFNAME=enP7s7 \
LD_PRELOAD="$GB10/build/libgb10_interpose.so" \
LD_LIBRARY_PATH="$NCCL/build/lib:$GB10/build" \
"$GB10/build/nccl_loop"
```

The peer uses the same NCCL build without `GB10_NCCL`, `FORCE_UNCACHED`, or `LD_PRELOAD`. The adapter library must still be in its loader path because the patched NCCL links against it:

```bash
NCCL_ITERS=32 NCCL_SOCKET_IFNAME=br0 \
LD_LIBRARY_PATH="$NCCL/build/lib:$GB10/build" \
./nccl_loop 1 /tmp/gb10-nccl-id.bin
```

Set `NCCL_REVERSE=1` on both ranks to reverse the transfer. For throughput measurements, `NCCL_BENCH=1` enables 10 warmups followed by a CUDA-event-timed loop; `NCCL_BYTES` selects the message size. This mode does not perform the per-round host validation used by the integrity test. `NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET,REG` should show `NET/IB/.../GDRDMA` on Spark. The tested x86 RTX 4060 Ti peer used host staging, not a custom GPU mapping; its hard 8 MiB memlock limit had to be raised for the NCCL internal host buffers.

The 32-round, 1 MiB-per-round VMM test produced:

| GB10 allocation | Direction | Receiver mismatches | Result |
|---|---|---:|---|
| Default cached, no explicit L2 discard | Spark → x86 | 8,125,443 | Fail: stale data |
| Default cached, no explicit L2 discard | x86 → Spark | 8,126,464 | Fail: stale data |
| Uncached+snoop | Spark → x86 | 0 | Pass |
| Uncached+snoop | x86 → Spark | 0 | Pass |

A one-round cached test can pass, so it is not a valid coherence check. The current NCCL adaptation does not insert `discard.global.L2`; use `FORCE_UNCACHED=1` for the validated no-discard NCCL path. Raw output is in `results/nccl-final-vmm-*.log` and `results/nccl-final-vmm-*-debug-*.log`.

Performance was also compared against an unmodified build of the same NCCL commit on both hosts. The direct configuration used patched NCCL on Spark and unmodified NCCL on x86. Higher throughput is better:

| Message | Direction | Stock NCCL | Uncached+snoop direct |
|---|---|---:|---:|
| 1 MiB, repeat 2 / 3 | Spark → x86 | 7.30 / 7.41 GB/s | 7.28 / 7.03 GB/s |
| 16 MiB | Spark → x86 | 9.39 GB/s | 9.32 GB/s |
| 128 MiB | Spark → x86 | 9.59 GB/s | 9.61 GB/s |
| 1 MiB, repeat 2 / 3 | x86 → Spark | 8.72 / 9.32 GB/s | 9.17 / 8.85 GB/s |
| 16 MiB | x86 → Spark | 10.73 GB/s | 10.60 GB/s |
| 128 MiB | x86 → Spark | 10.88 GB/s | 10.80 GB/s |

There is no consistent NCCL throughput advantage in this streaming test. Large messages are essentially tied, and small-message differences are direction- and run-dependent. The very first stock Spark→x86 1 MiB run reached only 0.879 GB/s, but immediate repetitions reached 7.30 and 7.41 GB/s; it is treated as a cold-start outlier, not as evidence of an 8× improvement. Raw results are retained in `results/nccl-perf-*.log`.

TP-style AllReduce has a more serious limitation. Unmodified NCCL passes the integrity test, but the direct SIMPLE/RING path produces incorrect sums, and forcing LL128 timed out. Forcing `NCCL_PROTO=LL` passed 32 rounds with zero mismatches on both ranks. Thus no representative AllReduce performance advantage is claimed; SIMPLE and LL128 correctness must be fixed first. The test is enabled with `NCCL_ALLREDUCE=1`. Raw logs are in `results/nccl-allreduce-*.log` and `results/nccl-perf-*-allreduce-*.log`.

This remains experimental integration, not legacy `nvidia-peermem` support or an officially supported GPUDirect configuration. The registry covers the known selftest and patched NCCL allocation paths, not arbitrary CUDA suballocators.

## Two-host tests

The remote host needs only `g++` and libibverbs, not CUDA. The management address, RoCE devices, and GIDs below are examples and must be adapted to the actual environment.

Build the remote server:

```bash
g++ -std=c++17 -O2 src/server.cpp src/rdma.cpp -libverbs -o server
```

Start the remote server. MR registration requires sufficient `memlock` permission; use sudo or adjust system limits if necessary:

```bash
sudo ./server --device rocep65s0f0 --paths 2 --gid 3 --gid2 5
```

The Spark client exchanges QP information over the management network at `192.168.30.32`; payload data never uses TCP:

```bash
cd build
sudo ./benchmark pipeline 192.168.30.32 --paths 2 --iterations 30
```

Run one mode only:

```bash
sudo ./benchmark pipeline 192.168.30.32 --mode device-direct --paths 2
```

Single-PF control:

```bash
# Server
sudo ./server --device rocep65s0f0 --paths 1 --gid 3

# Spark
sudo ./benchmark pipeline 192.168.30.32 --paths 1 --mode device-direct
```

Available modes:

- `device-staging`: RDMA into host staging, then copy to `cudaMalloc`;
- `managed-staging`: RDMA into host staging, then copy to managed memory;
- `mapped`: RDMA directly into mapped-host memory;
- `host-numa`: RDMA directly into HOST_NUMA memory;
- `device-direct`: RDMA directly into a device allocation's dma-buf, followed by L2 discard and GEMV.

The TP-shaped test requires the server to generate FP32 partials. This example uses N=128; both sides can instead use 1, 16, or 512:

```bash
# Remote host
sudo ./server --tp --rows 4096 --vectors 128 --paths 2

# Spark
sudo ./benchmark tp 192.168.30.32 --rows 4096 --columns 4096 \
  --vectors 128 --paths 2 --iterations 50
```

Use `--mode device-direct` to run one receive path. Device-direct benchmark buffers use independent `cuMemCreate(DEVICE)` VMM allocations, preventing small-buffer reuse by the CUDA suballocator. The TP and expert sweeps deliberately run direct last to exercise this case. Regression logs are in `results/tp-n1-vmm.log` and `results/expert-n64-r8-vmm.log`.

## Local-CPU-free push experiment

The repository also contains a push-mode experiment in which the **local Spark CPU leaves the steady-state transfer loop entirely**:

```text
Remote CPU submits an RDMA WRITE of the device payload
              │
              ▼
Remote NIC completes the payload WRITE, then writes a sequence number
into the Spark's host-pinned control page
              │
              ▼
A persistent GPU kernel polls the sequence, performs L2 discard,
verifies every payload word, and writes a host-pinned acknowledgement
              │
              ▼
The remote side reads the acknowledgement before starting the next round
```

After setup, the local CPU does not submit WQEs, poll RDMA CQs, copy payload data, or launch per-transfer kernels. It only launches the persistent consumer once and waits for its final completion.

The sequence number and acknowledgement are necessary to prevent stale flags and overwriting a live payload. System-scope fences are used around the GPU observation and acknowledgement. The current prototype serializes payload/signal/ack and performs full payload verification, so its throughput is not an optimized transport result.

Twenty 2 MiB transfers completed with **zero mismatches**. The instrumented result reports `local_cpu_wqe=0` and `local_cpu_cq_poll=0`. Raw output is in `results/cpu-free.log` and `results/push-server.log`.

Build the remote sender, which needs no CUDA:

```bash
g++ -std=c++17 -O2 src/push_server.cpp src/push_rdma.cpp src/rdma.cpp \
  -libverbs -o push_server
sudo ./push_server --device rocep65s0f0 --gid 3 --transfers 20 --bytes 2097152
```

Run the Spark receiver after building the project:

```bash
cd build
sudo ./cpu_free 192.168.30.32 --transfers 20 --bytes 2097152
```

This demonstrates a local-CPU-free steady-state receive path. It does not claim zero CPU involvement on both hosts: the remote CPU still submits work, and setup, error recovery, and final synchronization remain host responsibilities.

## Limitations

1. **Version-pinned internals.** RM interfaces, kallsyms resolution, lock order, and memory-handle capture are tied to the current driver. Driver or kernel upgrades require renewed validation.
2. **Root and loadable modules are required.** Production use also needs module signing, security-policy integration, and failure recovery.
3. **This is not a transparent CUDA allocator.** The registry supports multiple known allocations and the patched NCCL paths, but it is not a general memory manager and does not track arbitrary allocations made by a CUDA suballocator.
4. **Mapping scale is limited.** Multiple allocations can remain exported simultaneously, but each dma-buf currently caches at most two PCI attachments.
5. **The caller owns coherence.** CPU mmap, NIC DMA, and GPU L2 are not transparently coherent in all cases. In particular, discard must never be treated as dirty-data writeback.
6. **Synchronization is not deeply integrated.** The weight pipeline is sequential RDMA→publish→GEMV; TP allows local GEMM/RDMA overlap. Neither implements double buffering, multiple in-flight buffers, or CUDA graph optimization.
7. **The network control plane is intentionally simple.** TCP exchange uses IPv4, native byte order, and no authentication, and is intended for a trusted test network. RoCE device names, GIDs, IP addresses, and MTUs must match manually.
8. **Performance scope is limited.** Tests cover FP16 GEMV, cuBLAS GEMM, expert-cache-shaped reuse, TP-shaped activation, and non-fused shared-prefix attention, using selected shapes on one machine. They do not generalize to complete models, FlashAttention, or long-running stability.
9. **Official support is unchanged.** This project does not make public `nvidia-peermem`, standard device dma-buf export, or GDS supported paths.

## File guide

```text
kernel/gb10_p2p.c       RM memdesc, CPU mmap, and dual-PF DMA mappings
kernel/gb10_uapi.h      Userspace/kernel ioctl ABI
src/capture.c           RM handle capture during allocation
src/export.c            Device-allocation-to-dma-buf export
src/standard_reg.cpp    Multi-allocation CUDA/verbs dma-buf adapter
src/nccl_loop.cu        Bidirectional, multi-round NCCL integrity test
nccl/                   Version-pinned NCCL integration patch
src/discard_l2.cu       GPU L2 discard kernel
src/rdma.cpp            RC QPs, TCP control plane, and dual-path RDMA READ
src/server.cpp          Remote read-only matrix, expert, TP partial, and KV data source
src/benchmark.cu        GEMV, cuBLAS GEMM, expert reuse, RDMA pipeline, TP reduce, and shared-KV attention
src/push_rdma.cpp       Push-mode RC WRITE and host-pinned signaling
src/push_server.cpp     Remote push sender
src/cpu_free.cu         Persistent GPU consumer with discard and verification
src/user_probe.c        Local CPU/RDMA self-test
results/                Raw measurements from this machine
```

## License

This project is dual-licensed under **MIT OR GPL-2.0-only**. You may choose either license for your use case. The complete texts are in `LICENSES/MIT.txt` and `LICENSES/GPL-2.0-only.txt`. Source files carry the corresponding SPDX identifier.
