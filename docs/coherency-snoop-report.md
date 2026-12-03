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

## Limitations

- The allocation interposer, private RM handles, memdesc layout, and kprobe observations are specific to the tested driver and kernel.
- Only the documented sizes, access sequences, CX-7 devices, and protocols were validated. Arbitrary concurrent accesses, other PCIe devices, other memory types, and long-running stability remain untested.
- Managed-memory evidence covers the tested UVM block after GPU prefetch. It does not describe every managed placement, migration, external mapping, or CUDA mode.
- Managed allocation does not by itself make the buffer registrable through the custom dma-buf path or make standard `nvidia-peermem` work.
- Root and loadable-module support were required for the experiments. No system NVIDIA driver or hardware register was modified.
- The experimental implementation is intentionally not retained in the project; this report and the raw logs preserve the findings.
