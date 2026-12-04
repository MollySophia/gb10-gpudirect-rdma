# GB10 cache-coherence investigation: `cudaMalloc`, managed memory, and RDMA

## Scope

This report records a version-pinned experiment on one DGX Spark with GB10 SM 12.1, Linux `7.0.0-1025-nvidia`, NVIDIA driver `580.178.04`, and ConnectX-7. It is not an NVIDIA-supported feature statement or a general coherence guarantee.

The investigation asked whether an ordinary device allocation could retain GPU caching while allowing coherent CPU and NIC access, and whether `cudaMallocManaged` already uses an equivalent coherent mapping.

## Conclusions

1. A default `cudaMalloc` allocation on this machine is backed by SYSMEM and is GPU-cacheable, but its default mapping does not provide the tested external-I/O snooping behavior.
2. Setting RM's `NVOS32_ATTR_GPU_CACHE_SNOOPABLE_ON` allocation attribute before allocation changes the memdesc from `DEFER_TO_MAP` to `ENABLE`. RM's full-coherency mapping logic then selects `SYS_COH` rather than `SYS_NONCOH`.
3. With this setting, the tested CPU and NIC protocols became bidirectionally coherent without L2 discard, write-through stores, or per-round CUDA synchronization.
4. Managed memory already uses a cached coherent SYS mapping on this machine. A runtime kprobe observed its 2 MiB UVM block PTE being made with `UVM_APERTURE_SYS` and `UVM_MMU_PTE_FLAGS_CACHED`; `make_pte_hopper` encodes that aperture as `SYSTEM_COHERENT_MEMORY`.
5. Managed and explicitly snooped device-direct GEMV results are nearly identical around 163–165 GB/s. This supports the mapping-level finding, but bandwidth alone is not treated as proof.
6. Coherent operation is not performance-neutral. It substantially reduced the tested streaming GEMV bandwidth, while the selected hot-weight Tensor Core GEMM was unaffected within run-to-run variation.
7. A direct `SYS_COH`+uncached allocation recovered approximately 257 GB/s of pure-read bandwidth and passed both the persistent CPU coherence test and the two-host bidirectional NIC protocol without L2 discard. This is a validated GPUDirect-style research path, not an officially supported GPUDirect RDMA implementation.

## GB10 hardware and coherence analysis

### Shared DRAM does not imply a shared coherence path

The CPU and GPU in the GB10 Superchip share physical DRAM and have a coherent CPU/GPU link. The CX-7 reaches the same physical pages through its PCIe DMA/IOMMU path. Physical reachability alone therefore proves neither that a CUDA VA is CPU-accessible nor that PCIe DMA participates in GPU-L2 coherence.

The experiments separate three layers:

```text
Platform capability: bPlatformFullyCoherent
             │
Allocation policy: GPU_CACHE_SNOOPABLE_ON / OFF / DEFER_TO_MAP
             │
Final GPU mapping: SYS_COH / SYS_NONCOH
```

`bPlatformFullyCoherent=1` means that RM recognizes a full-coherency mechanism on this platform. It does not force every allocation to use it and does not establish official support for every PCIe device or access pattern. The allocation policy and final mapping still matter.

On a non-fully-coherent platform, `SYS_COH` primarily describes the GPU snooping the CPU cache. On a fully coherent platform, RM repurposes the COH/NONCOH choice to control whether the CPU or another I/O device snoops the GPU cache. This is why ordinary I/O coherency and `non_io_coherent=0` are insufficient to describe the GPU-L2 behavior.

The default device-direct path combines GPU caching with a non-snooped mapping. It can deliver high bandwidth, but a completed RDMA write can leave stale GPU-L2 lines, and dirty GPU lines are not automatically visible to external readers. The managed mapping measured here instead combines coherent SYS aperture encoding with GPU caching. Enabling `GPU_CACHE_SNOOPABLE_ON` makes the tested ordinary allocation enter the same coherent mapping class, although it does not reproduce UVM's allocator, fault, residency, or migration management.

### Relationship to Thor

NVIDIA's [CUDA for Tegra application note](https://docs.nvidia.com/cuda/cuda-for-tegra-appnote/index.html) describes Sysmem Full Coherency as two-way coherency: the CPU can read current data in the GPU cache in addition to the GPU reading current data in the CPU cache. It also explicitly warns about hardware limitations and coherence overhead.

Thor and this Spark should not be treated as identical implementations merely because both expose full-coherency functionality. The matching UVM source distinguishes GB10B from GB20B/GB20C. GB10B has "sticky" coherent L2 lines that resist normal eviction until invalidate/snoop, limiting L2 availability and allowing cross-context interference; the source says this is fixed in GB20B/GB20C. See `kernel-open/nvidia-uvm/uvm_gpu.h` and `kernel-open/nvidia-uvm/uvm_blackwell.c` in the matching driver source.

A direct runtime read of `uvm_parent_gpu_t.rm_info` on this Spark reported `gpuArch=0x1b0`, `gpuImplementation=0x0b`, `is_integrated_gpu=1`, and `sticky_l2_coherent_cache_lines=0`. These values are `NV2080_CTRL_MC_ARCH_INFO_ARCHITECTURE_GB200` and `NV2080_CTRL_MC_ARCH_INFO_IMPLEMENTATION_GB20B`. Thus the product named NVIDIA GB10 in this DGX Spark is the driver-internal **GB20B**, not GB10B. This is a direct identifier reading, not an inference from managed-memory behavior. See `results/gpu-implementation.log`.

On GB10B, UVM sets `sticky_l2_coherent_cache_lines`, causing `gpu_should_cache_sysmem()` to reject coherent system-memory caching. This agrees with the Tegra document's statement that its concurrent managed path can still select GPU-uncached, I/O-coherent mappings. Our Spark managed block was instead observed as cached and coherent, so the Spark result must not be generalized into a claim about Thor managed memory.

The document's performance statement concerns Host Registered and Pageable Host memory outperforming Pinned or Unified memory in suitable workloads. It is not a claim that `SYS_COH` outperforms noncoherent device memory. Cached registered/pageable memory can benefit from L2 reuse and avoid UVM overhead even if the coherent path has a lower peak than `SYS_NONCOH`. Registered memory also has a NUMA-placement condition for GPU caching.

### Interpreting the performance cost

The RM mapping source itself describes `SYS_COH` as the less-performant mode and `SYS_NONCOH` plus explicit cache management as the more-performant mode. Our measurements agree with that distinction.

No concurrent CPU/NIC traffic was present during the GEMV timing loop, so the reduction cannot simply be assigned to network-generated snoop traffic. Possible contributors include coherent-request handling, cache-state maintenance, and differences in the memory access path. The experiments do not isolate the microarchitectural cause.

These observations establish the behavior of the tested mappings on this machine. They do not prove that any capability is physically absent from the GB10 die, that every SoC engine uses the CX-7 path, or that NVIDIA supports GPUDirect RDMA on this configuration.

## Thor malloc-path measurements

The same FP16 GEMV kernel and cuBLAS FP16/FP32 Tensor Core GEMM were run on a Thor machine with CUDA driver 12080, runtime 12090, compute capability 10.1, 20 GiB of memory, and 24 MiB of L2. Its reported CUDA capabilities included:

```text
pageableMemoryAccess=0
pageableMemoryAccessUsesHostPageTables=0
concurrentManagedAccess=0
managedMemory=1
hostRegisterSupported=1
canMapHostMemory=1
canUseHostPointerForRegisteredMem=0
host_numa=0
```

Thus this system does not expose the pageable-host direct-access path described for newer Tegra configurations. Pageable mode was skipped rather than benchmarked as a valid GPU pointer. `cudaMemPrefetchAsync` to device 0 returned `invalid device ordinal`, so the managed result below is the default no-prefetch path, not a prefetched result. Registered memory was used through `cudaHostRegister(..., cudaHostRegisterMapped)` plus `cudaHostGetDevicePointer`.

Each GEMV point includes 10 warmups and 50 timed calls. Values are effective weight-byte throughput, not independent DRAM-controller measurements. The 32 MiB buffer is only 1.33× the 24 MiB L2 and includes substantial cache reuse; 128 MiB and 512 MiB are approximately 5.3× and 21.3× L2.

| Allocation path | 32 MiB GEMV | 128 MiB GEMV | 512 MiB GEMV, repeat |
|---|---:|---:|---:|
| `cudaMalloc` | 260.96 GB/s | 268.89 GB/s | 270.81 GB/s |
| `cudaMallocManaged`, no prefetch | 283.21 GB/s | 268.18 GB/s | 268.30 GB/s |
| `cudaHostAllocMapped` | 290.27 GB/s | 280.37 GB/s | 273.35 GB/s |
| Host registered + mapped | 297.62 GB/s | 281.32 GB/s | 273.10 GB/s |
| `cuMemCreate(HOST_NUMA)` | 299.03 GB/s | 280.78 GB/s | 273.54 GB/s |
| Pageable host direct | Skipped: unsupported | Skipped: unsupported | Skipped: unsupported |

Registered memory was fastest among the non-device paths in the cache-friendly 32 MiB case and remained slightly faster than managed at 128/512 MiB. It did not maintain a meaningful advantage over mapped pinned memory at 512 MiB. These results are consistent with the documentation's relative Host Registered versus Unified statement, but do not show a large streaming-bandwidth win from full coherency.

The 8 MiB, N=64 GEMM comparison was:

| Allocation path | Tensor Core GEMM |
|---|---:|
| `cudaMalloc` | 23.63 TFLOP/s |
| `cudaMallocManaged`, no prefetch | 22.69 TFLOP/s |
| `cudaHostAllocMapped` | 16.02 TFLOP/s |
| Host registered + mapped | 16.15 TFLOP/s |
| `cuMemCreate(HOST_NUMA)` | 16.22 TFLOP/s |

Here ordinary device memory preserved the hot-cache/compute advantage, while the host-backed paths were slower. This differs from the Spark snoop-direct result, where the selected GEMM was unaffected, and reinforces that Thor managed behavior cannot be equated with the cached coherent mapping observed on Spark.

Raw logs: `results/thor-device-info.log`, `results/thor-gemv-32mib.log`, `results/thor-gemv-128mib.log`, `results/thor-gemv-512mib.log`, `results/thor-gemv-512mib-r2.log`, and `results/thor-gemm-8mib-n64.log`.

### Spark cross-check with the identical standalone benchmark

To rule out a benchmark-program or prefetch explanation, the same standalone source used on Thor was rebuilt natively on Spark and checked for matching outputs within every run. Spark reported `pageableMemoryAccess=1`, `pageableMemoryAccessUsesHostPageTables=1`, `concurrentManagedAccess=1`, and `canUseHostPointerForRegisteredMem=1`; these are materially different capabilities from the tested Thor system.

The 512 MiB GEMV cross-check produced:

| Allocation path | Spark |
|---|---:|
| `cudaMalloc` | 250.25 GB/s |
| `cudaMallocManaged` + prefetch | 164.77 GB/s |
| `cudaMallocManaged`, no prefetch | 164.44 GB/s |
| `cudaHostAllocMapped` | 247.57 GB/s |
| Host registered + mapped | 164.57 GB/s |
| `cuMemCreate(HOST_NUMA)` | 259.14 GB/s |
| Pageable host direct | 164.76 GB/s |

Managed no-prefetch therefore has the same low streaming bandwidth as managed with prefetch. Host Registered and Pageable Host on Spark also land at approximately 164 GB/s rather than reaching the Thor host-path results around 273 GB/s. This rules out managed prefetch as the cause and provides no evidence that the original low managed result was a timing error.

The corresponding 8 MiB, N=64 GEMM results add an important qualification:

| Allocation path | Spark |
|---|---:|
| `cudaMalloc` | 30.86 TFLOP/s |
| Managed + prefetch / no prefetch | 31.12 / 30.89 TFLOP/s |
| Host registered + mapped | 30.90 TFLOP/s |
| Pageable host direct | 31.21 TFLOP/s |
| `cudaHostAllocMapped` | 2.18 TFLOP/s |
| `cuMemCreate(HOST_NUMA)` | 2.31 TFLOP/s |

The Spark coherent paths are therefore not simply slow or uncached in every respect: they have low streaming-read bandwidth but retain excellent hot-weight Tensor Core performance. Mapped and HOST_NUMA show the opposite trade-off in this GEMM shape. This is consistent with a workload-dependent mapping/memory-path distinction, rather than a generic clock or timing problem. The experiment does not identify the exact microarchitectural bottleneck.

Raw logs: `results/spark-device-info.log` and `results/spark-crosscheck-gemv-32mib.log`, `results/spark-crosscheck-gemv-128mib.log`, `results/spark-crosscheck-gemv-512mib.log`, and `results/spark-crosscheck-gemm-8mib-n64.log`.

### Pure-read kernel and coherent-uncached control

The XpuOS/libumsh-artifacts project provided a useful independent reference. Its patched-UVM host-mapping results separate aperture and cacheability: at 512 MiB, COH+cached reads were slower than COH+uncached, while COH+uncached approached NONCOH. Its experiment uses a different driver, external host mappings, and `cudaHostAllocWriteCombined`, so its absolute numbers are not treated as a stock-managed expectation.

The same style of pure `uint4` grid-stride read kernel was implemented locally, with a 128 MiB device-memory L2 flush before every launch, one warmup, and three measured launches. Every mode produced checksum `0x31c031c00000000` for the same payload. Two complete runs gave:

| Allocation path | Run 1 | Run 2 |
|---|---:|---:|
| `cudaMalloc` | 257.45 GB/s | 258.45 GB/s |
| Direct + snoop, cached | 163.51 GB/s | 163.88 GB/s |
| **Direct + snoop, uncached** | **257.15 GB/s** | **257.32 GB/s** |
| Managed + prefetch | 163.22 GB/s | 163.48 GB/s |
| Managed, no prefetch | 163.83 GB/s | 163.52 GB/s |
| Mapped pinned | 250.80 GB/s | 241.54 GB/s |
| Mapped pinned + write-combined | 271.01 GB/s | 269.60 GB/s |
| Host registered + mapped | 165.10 GB/s | 167.24 GB/s |
| HOST_NUMA | 270.19 GB/s | 269.77 GB/s |
| Pageable host direct | 165.59 GB/s | 167.96 GB/s |

The uncached direct variant used `attr=0x1a000200` and `attr2=0x8`: `GPU_CACHE_SNOOPABLE_ON` plus `GPU_CACHEABLE_NO`. It therefore reached approximately the same streaming bandwidth as ordinary device memory while the snoop+cached variant remained near 164 GB/s. This closely matches the direction and approximate read performance of the XpuOS COH+uncached control.

Managed, registered, and pageable coherent paths remained near 164 GB/s with the pure-read kernel. Thus the original GEMV kernel is not the explanation for their lower bandwidth. The local mapped-WC result around 270 GB/s also demonstrates that host allocation flags can matter independently of the read kernel.

The uncached+snoop variant passed the 100-round, 2 MiB persistent-kernel CPU→GPU→CPU test with zero mismatches, no discard, and no per-round CUDA synchronization. It also passed 20 two-host rounds of 2 MiB NIC RDMA WRITE → GPU verification → ordinary GPU stores → full remote RDMA READ verification, again with zero mismatches and no discard. The local Spark CPU submitted no WQEs and polled no CQs during steady-state receives. See `results/coherency-snoop-uncached.log`, `results/nic-bidir-snoop-uncached.log`, and `results/nic-bidir-snoop-uncached-server.log`.

The intended trade-off is explicit: uncached+snoop may suit streaming or read-once data, while cached+snoop remains the relevant option for hot-cache reuse. The uncached variant is not expected to preserve the hot-weight advantage of cached mappings.

Raw logs: `results/spark-pure-read-512mib.log` and `results/spark-pure-read-512mib-r2.log`.

### Expert-cache pipeline

The direct variants were also compared using the existing expert-cache-shaped workload: dual-PF RDMA fills one 8 MiB slot, followed by N=64 cuBLAS Tensor Core GEMM batches with 1, 8, or 32 reuses. Each configuration used 30 timed rounds and passed full-output verification. Default direct used L2 discard; cached+snoop and uncached+snoop skipped it.

Two complete runs produced the following GEMM throughput:

| Reuse | Default direct + discard | Cached+snoop, no discard | Uncached+snoop, no discard |
|---:|---:|---:|---:|
| 1 | 11.88 / 12.18 TFLOP/s | 11.85 / 11.98 TFLOP/s | 6.94 / 6.93 TFLOP/s |
| 8 | 26.20 / 25.39 TFLOP/s | 26.09 / 26.44 TFLOP/s | 7.27 / 7.17 TFLOP/s |
| 32 | 30.33 / 29.96 TFLOP/s | 30.41 / 30.01 TFLOP/s | 7.53 / 7.36 TFLOP/s |

Cached+snoop therefore preserves ordinary device-direct hot-weight performance within normal variation. Uncached+snoop falls to approximately the mapped/HOST_NUMA path, confirming that it sacrifices the expert-cache benefit.

The default discard stage cost approximately 0.0075 ms. RDMA fill time varied between approximately 0.42 and 0.68 ms across both variants and runs; end-to-end totals were dominated by that variation and are not used to claim a systematic transport advantage for either mode. At reuse=32, for example, total time ranged from 1.006 to 1.245 ms for default direct, 0.997 to 1.191 ms for cached+snoop, and 2.843 to 2.932 ms for uncached+snoop.

For a hot expert cache, cached+snoop is therefore the relevant coherent option when transparent CPU/NIC access is required. Uncached+snoop is better suited to streaming/read-once data. Default noncoherent direct plus discard remains the simplest high-performance one-way fill path.

Raw logs are `results/expert-default-r*.log`, `results/expert-snoop-r*.log`, and `results/expert-uncached-r*.log`, including the `-r2` repetitions.

The same single-slot pipeline was also run with N=1 as a small-query control:

| Reuse | Default direct + discard | Cached+snoop, no discard | Uncached+snoop, no discard |
|---:|---:|---:|---:|
| 1 | 0.144 / 0.136 TFLOP/s | 0.196 / 0.195 TFLOP/s | 0.126 / 0.125 TFLOP/s |
| 8 | 0.501 / 0.464 TFLOP/s | 0.521 / 0.469 TFLOP/s | 0.129 / 0.131 TFLOP/s |
| 32 | 0.609 / 0.621 TFLOP/s | 0.551 / 0.633 TFLOP/s | 0.130 / 0.130 TFLOP/s |

N=1 therefore does not, by itself, reveal a systematic cached+snoop penalty. However, this remains one fixed 8 MiB slot with immediate repeated access. It does not model multiple cache slots, a total working set larger than L2, interleaved hot/cold expert accesses, L2 eviction by other layers, or a production quantized projection kernel. Those factors must be included before applying the result to a complete decode workload. The N=1 logs are `results/expert-n1-*.log`.

External references:

- [XpuOS GPU bandwidth experiment](https://github.com/XpuOS/libumsh-artifacts/blob/main/examples/benchmarks/cuda/gpu_bandwidth_ext/README.md)
- [XpuOS result summary](https://raw.githubusercontent.com/XpuOS/libumsh-artifacts/main/examples/benchmarks/cuda/gpu_bandwidth_ext/results/final_summary_20260330.md)
- [XDA DGX Spark/RTX Spark measurements](https://www.xda-developers.com/nvidia-rtx-spark-laptops-same-chip-dgx-spark-faster-memory-features/) reporting 163.4 GB/s managed and 168.3 GB/s ordinary-memory GPU reads on DGX Spark.
- [Placement-controlled Grace-Blackwell microbenchmarks](https://arxiv.org/html/2610.20354v1), whose GB10 validation reports managed bandwidth below its explicit-allocation baseline.

## RM state and the meaning of `NV_MEMORY_UNCACHED`

Read-only introspection of the default `cudaMalloc` memdesc reported:

```text
addr_space=SYSMEM
gpu_cache=CACHED
cpu_cache=UNCACHED
gpu_snoop=DEFER_TO_MAP
cpu_snoop=DEFER_TO_MAP
non_io_coherent=0
full_coherent=1
```

After enabling the allocation-time snoop attribute, `gpu_snoop` changed to `ENABLE`; the other listed fields remained unchanged.

The `cache_type` returned by `rm_dma_buf_dup_mem_handle` is read from `memdescGetCpuCacheAttrib`. Its `NV_MEMORY_UNCACHED` value therefore describes the CPU mapping attribute, not whether the GPU can cache the allocation. GPU cacheability, CPU cacheability, GPU-P2P cacheability, and GPU cache snooping are distinct properties.

An earlier `FORCE_CACHED` experiment must not be interpreted as a hardware cached-mapping test. It changed the RM-returned `cache_type`, but the custom dma-buf mmap implementation used `vma->vm_page_prot` directly and did not apply that field. The corresponding cached-result logs are therefore not evidence about GPU snooping or PTE behavior.

## Default-mapping failures

The following results were obtained without the snoop allocation attribute:

| Test | Result |
|---|---|
| CPU write → GPU read, 100 alternating rounds | No mismatch |
| GPU ordinary store → CPU dma-buf read | Stale data on the first round |
| NIC RDMA WRITE → GPU ordinary load, no discard | All 524,288 words in 2 MiB mismatched |
| NIC RDMA WRITE → GPU `ld.global.cv` | Still mismatched |
| GPU ordinary store plus system fence → remote RDMA READ | Old value returned |
| GPU `st.global.wt` → remote RDMA READ | Old value returned |
| `cuFlushGPUDirectRDMAWrites` | Did not fix visibility |

Relevant raw logs include `results/coherency.log`, `results/cpu-free-no-discard.log`, `results/nic-to-gpu-cv.log`, `results/gpu-to-nic.log`, and `results/gpu-to-nic-wt.log`.

## Coherent-mode passes

### Device allocation with explicit snoop

The allocation attribute was changed from the default `attr=0x1a000000` to `attr=0x1a000200`. This sets the documented RM `GPU_CACHE_SNOOPABLE` field to `ON` before the allocation is mapped; it is not a post-allocation memdesc metadata edit.

Tests passed:

- 100 rounds of 2 MiB CPU→GPU→CPU alternating accesses: zero mismatches, no discard, and no per-round CUDA synchronization.
- 20 two-host rounds of 2 MiB NIC RDMA WRITE → GPU verification → ordinary GPU stores → full remote RDMA READ verification: zero mismatches and no discard.
- The Spark CPU submitted no WQEs and polled no CQs during steady-state receives.
- Local dual-PF 2 MiB RDMA READ, RDMA WRITE, and CPU access self-tests passed on both CX-7 functions.

Raw output:

- `results/coherency-snoop.log`
- `results/nic-bidir-snoop-final.log`
- `results/nic-bidir-snoop-final-server.log`
- `results/selftest-snoop.log`
- `results/rm-memdesc-default.log`
- `results/rm-memdesc-snoop.log`

Some intermediate remote tests reported `REM_ACCESS_ERR` or `REM_OP_ERR`. The cause was a test-protocol lifetime race: the receiver could deregister its MR immediately after the final GPU acknowledgement while the sender was still performing the final readback. A final completion handshake removed the race. Those intermediate errors were not used as hardware evidence.

### Managed memory

A separate managed-memory probe completed the same 100-round CPU/GPU alternating-access test with zero mismatches, no discard, and no per-round CUDA synchronization. See `results/managed-coherency.log`.

A temporary read-only kprobe on `make_pte_hopper` captured the managed block mapping:

```text
aperture=9 prot=UVM_PROT_READ_WRITE flags=0x1
caller=block_gpu_map_to_2m
task=managed_probe
```

The enum has eight peer entries, `UVM_APERTURE_PEER_0` through `UVM_APERTURE_PEER_7`, followed by `UVM_APERTURE_PEER_MAX=8`. Therefore `UVM_APERTURE_SYS=9`. The Hopper HAL encodes this aperture as `NV_MMU_VER3_PTE_APERTURE_SYSTEM_COHERENT_MEMORY`; flag `0x1` is `UVM_MMU_PTE_FLAGS_CACHED`.

Earlier traces from `mem_pte_maker` belonged to `uvm_mem` auxiliary/external mappings, not the managed VA block, and are excluded from this conclusion. The final filtered trace is in `results/managed-uvm-ptes.log`.

Source references in the matching open-gpu-kernel-modules tree:

- `kernel-open/nvidia-uvm/uvm_hal_types.h`: aperture definitions and the statement that UVM internal mappings do not use `SYS_NON_COHERENT`.
- `kernel-open/nvidia-uvm/uvm_hopper_mmu.c`: `make_pte_hopper` encoding.
- `kernel-open/nvidia-uvm/uvm_va_block.c`: managed block PTE construction.
- `src/nvidia/src/kernel/mem_mgr/mem.c`: allocation-time GPU snoop handling.
- `src/nvidia/src/kernel/gpu/mem_mgr/arch/maxwell/virt_mem_allocator_gm107.c`: full-coherency aperture selection.

## Performance comparison

All results are from the same benchmark program. GEMV values are effective weight-byte throughput, not an independent DRAM-controller measurement.

| Workload | Device-direct, default | Device-direct, snoop | Managed |
|---|---:|---:|---:|
| 32 MiB GEMV | 301.46 GB/s | 161.76 GB/s | 162.98 GB/s |
| 512 MiB GEMV | 249.05 GB/s | 163.62 GB/s | 165.50 GB/s |
| 8 MiB, N=64 cuBLAS Tensor Core GEMM | 30.99 TFLOP/s | 31.79 TFLOP/s | 30.95 TFLOP/s |

The managed and snoop-direct GEMV paths converge closely, while default non-snooped direct mappings are much faster for these streaming reads. The selected GEMM retains hot-weight performance with coherent mappings. This makes coherent direct allocations potentially useful for compute-intensive hot caches, but not a drop-in performance replacement for the default high-bandwidth streaming path.

Raw results:

- `results/gemv-32mib-snoop.log`
- `results/gemv-512mib-snoop.log`
- `results/cublas-8mib-n64-snoop.log`
- Corresponding non-snoop baselines in `results/gemv.log`, `results/gemv-512mib.log`, and `results/cublas-sweep.log`

## Standard GPUDirect integration

Legacy `nvidia-peermem` is not a usable integration path on this inbox kernel: the required `ib_register_peer_memory_client` and `ib_unregister_peer_memory_client` interfaces are absent, so the supplied NVIDIA module builds only as a stub.

The modern NCCL path instead uses `cuMemGetHandleForAddressRange` to obtain a dma-buf FD and then calls the IB transport's `regMrDmaBuf`, which reaches `ibv_reg_dmabuf_mr`. The custom GB10 exporter fits this architecture without reviving peermem.

### Allocation registry and standard entry points

`src/standard_reg.cpp` maintains multiple tracked allocations and supports concurrent dma-buf exports. Tracked buffers can be exported on demand through a compatible `cuMemGetHandleForAddressRange`; standard `ibv_reg_mr` registrations for those ranges become `ibv_reg_dmabuf_mr`. Returned FDs are duplicated so NCCL can close its handle without invalidating later MR registrations. Untracked addresses use the original verbs implementation.

The selftest exercises the standard CUDA and verbs calls on both CX-7 functions, including two simultaneously exported allocations, in default and uncached+snoop modes. Ordinary host MR registration is exercised in the same test. Raw logs include:

- `results/selftest-standard-verbs.log` and `results/selftest-standard-verbs-uncached.log`
- `results/multi-export.log` and `results/multi-export-uncached.log`

The RM interposer is available separately as `build/libgb10_interpose.so`. It must be preloaded so libcuda and the adapter share one copy of the capture state. Capture is thread-local and records the memory allocation's own `p->root` client. This fixed an NCCL proxy-thread failure in which an unrelated client caused `rm_dma_buf_dup_mem_handle` to return `NV_ERR_OBJECT_NOT_FOUND (0x57)`.

### NCCL 2.32.7 experiment

`nccl/0001-gb10-dmabuf-adapter.patch` applies to NCCL commit `351f33fd087e0c4d0cfb99f1c61dc13da7996c28`. When `GB10_NCCL=1`, it overrides the unsupported capability reports, redirects the CUDA dma-buf callback, and tracks public and internal NCCL allocations. Both the default VMM path and the legacy CUDA allocator path were exercised during development. The final test uses the default VMM path and `src/nccl_loop.cu`.

The two-host setup consists of the Spark and an x86 RTX 4060 Ti host. The x86 rank uses host staging; only the Spark rank uses the custom dma-buf exporter. Its logs show `NET/IB/.../GDRDMA`, and the module log confirms exported NCCL internal and user buffers. The x86 host's fixed 8 MiB memlock limit was raised for the test process because the internal pinned buffers exceeded it.

Each rank used 32 rounds of 1 MiB FP32 payloads. The value changes every round and every received element is checked. The final default-VMM results were:

| GB10 allocation | Direction | Receiver mismatches | Test result |
|---|---|---:|---|
| Default cached, no discard | Spark → x86 | 8,125,443 | Receiver exits 1 |
| Default cached, no discard | x86 → Spark | 8,126,464 | Receiver exits 1 |
| Uncached+snoop | Spark → x86 | 0 | Both ranks exit 0 |
| Uncached+snoop | x86 → Spark | 0 | Both ranks exit 0 |

The reverse cached count is exactly 31 × 262,144: the first round passed and all elements in the following 31 rounds were stale. The forward count differs slightly because the direct send path can observe a mixture of old and newly visible source data. In both directions, uncached+snoop eliminated all mismatches without an L2 discard.

This also explains an earlier false pass: a one-round cached transfer had zero mismatches. Reusing the same allocations with changing data is necessary for this test. NCCL's `flush=None` and successful completion are not evidence that arbitrary cached GB10 buffers are coherent.

The adapter does not currently insert `discard.global.L2` inside NCCL, so default cached NCCL operation is intentionally reported as a failed test rather than a supported mode. `FORCE_UNCACHED=1` is the validated transparent-coherence option. This sacrifices the hot-L2 expert-cache advantage documented above; it is most suitable for streaming/read-once traffic.

Raw results are `results/nccl-final-vmm-*.log` and `results/nccl-final-vmm-*-debug-*.log`. This remains a patched-NCCL research integration, not official GPUDirect support, legacy peermem compatibility, or coverage of arbitrary CUDA suballocators.

### Throughput relative to unmodified NCCL

The same NCCL commit was built without modifications for the stock baseline. The direct run used patched NCCL on Spark and the unmodified build on x86. After 10 warmups, CUDA events timed 200 operations at 1 MiB, 100 at 16 MiB, and 50 at 128 MiB. The benchmark does not include per-round host validation.

| Message | Direction | Stock NCCL | Uncached+snoop direct |
|---|---|---:|---:|
| 1 MiB, repeat 2 / 3 | Spark → x86 | 7.30 / 7.41 GB/s | 7.28 / 7.03 GB/s |
| 16 MiB | Spark → x86 | 9.39 GB/s | 9.32 GB/s |
| 128 MiB | Spark → x86 | 9.59 GB/s | 9.61 GB/s |
| 1 MiB, repeat 2 / 3 | x86 → Spark | 8.72 / 9.32 GB/s | 9.17 / 8.85 GB/s |
| 16 MiB | x86 → Spark | 10.73 GB/s | 10.60 GB/s |
| 128 MiB | x86 → Spark | 10.88 GB/s | 10.80 GB/s |

The direct path provides no consistent advantage for this streaming workload. At 16/128 MiB the paths are effectively tied. At 1 MiB the direct path ranges from slightly faster to slightly slower depending on direction and repetition. This is consistent with a network-limited transfer where eliminating host copies does not automatically dominate protocol and uncached-access costs.

An initial stock Spark→x86 1 MiB run measured 0.879 GB/s, while direct measured 7.02 GB/s. That apparent 8× difference was not reproducible: subsequent stock runs measured 7.30 and 7.41 GB/s, while direct measured 7.28 and 7.03 GB/s. The initial result is treated as a cold-start outlier and is not used for a performance claim. All results, including that outlier, are retained in `results/nccl-perf-*.log`.

### TP-style AllReduce is not yet correct on the direct path

`src/nccl_loop.cu` also supports `NCCL_ALLREDUCE=1`, with both ranks checking the FP32 sum. A one-round, 1 MiB stock AllReduce completed with zero mismatches. The direct path instead produced incorrect results in the automatically selected SIMPLE/RING configuration: rank 0 retained its local input while rank 1 returned zero for the sampled nonzero elements. Each rank reported 261,123 mismatches; the remaining elements included values such as zero that happened to match.

The failure persisted with cached versus uncached+snoop allocations, VMM versus legacy allocation, user-buffer registration disabled, a 100 ms delay before validation, one channel, and GDR reads disabled. These controls rule out several simple explanations but do not yet identify the root cause.

Protocol isolation produced:

| Configuration | Result |
|---|---|
| Stock, automatic SIMPLE/RING | Zero mismatches |
| Direct, automatic SIMPLE/RING | Incorrect sums |
| Direct, forced `NCCL_PROTO=LL128` | Timed out on both ranks |
| Direct, forced `NCCL_PROTO=LL` | Zero mismatches on both ranks, including a 32-round rerun |

Therefore no representative TP AllReduce performance comparison is claimed. Measuring a configuration with incorrect results would be meaningless, and LL alone does not validate SIMPLE or LL128. The immediate conclusion is that the current adapter is suitable for the documented point-to-point experiments but not yet for production TP collectives.

Relevant logs are `results/nccl-allreduce-*.log` and `results/nccl-perf-*-allreduce-*.log`.

## Limitations

- The allocation interposer, private RM handles, memdesc layout, and kprobe observations are specific to the tested driver and kernel.
- Only the documented sizes, access sequences, CX-7 devices, and protocols were validated. Arbitrary concurrent accesses, other PCIe devices, other memory types, and long-running stability remain untested.
- Managed-memory evidence covers the tested UVM block after GPU prefetch. It does not describe every managed placement, migration, external mapping, or CUDA mode.
- Managed allocation does not by itself make the buffer registrable through the custom dma-buf path or make standard `nvidia-peermem` work.
- Root and loadable-module support were required for the experiments. No system NVIDIA driver or hardware register was modified.
- The experimental allocation controls are available as `FORCE_SNOOP=1` and `FORCE_UNCACHED=1`; the latter also enables snoop. They are disabled by default. See `src/capture.c` and `src/discard_l2.c`.
