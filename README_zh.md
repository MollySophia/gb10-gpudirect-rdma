# GB10 GPUDirect RDMA：让 `cudaMalloc` 同时服务 GPU、CPU 和网卡

[English](README.md)

## TL;DR

这不是完整的 GPUDirect RDMA 实现：direct 路径在 RDMA 写入后、GPU 消费数据前，需要显式执行 `discard.global.L2`，并不提供透明一致性。GB10 硬件和映射行为分析见[一致性调查报告](docs/coherency-snoop-report.md#gb10-hardware-and-coherence-analysis)。

我们测试了两种 direct 分配路径：

| 路径 | 512 MiB 纯读取 | GPU L2 复用 | 一致性要求 | 状态 |
|---|---:|---|---|---|
| Cached、非 snoop direct | 约 258 GB/s | 保留 | NIC 写入后显式执行 L2 discard | 本仓库已实现 |
| Uncached + snoop | 约 257 GB/s | 放弃 | 已测试协议中 CPU/NIC 双向访问无需 discard | 实验性质；包含可选实现 |

默认 cached 路径最适合的场景是：**由外部填充设备常驻缓存，而其中的热数据会被 GPU 反复读取。** RDMA 负责填充或替换缓存槽，GPU 继续使用普通设备内存访问路径，并保留 L2 复用优势。

一个直观例子是在 Spark 的内存中维护 expert cache：

```text
远端 expert 库 → RDMA 填充冷缓存槽 → 热点 expert 被反复读取
```

NIC 一步填入新数据，不需要 CPU staging；推理则继续使用高效的设备缓存路径。同样的原则也适用于共享 prefix KV 和热 adapter。对于只读一次的数据则未必有优势，例如 TP activation 往往使用 mapped host 已经很好，甚至更快。

Uncached+snoop 更适合流式、只读一次的数据以及双向 activation 传输。Cached+snoop 同样可行，但实测纯读取带宽只有约 164 GB/s，不建议作为默认选择。详细数据和原始日志见[一致性调查报告](docs/coherency-snoop-report.md)。

这是一个面向 DGX Spark / GB10 的小型研究项目。它包含一个可卸载的内核探针、CPU/dma-buf 映射、双 PCIe function RDMA 测试，以及独立的 FP16 GEMV benchmark。

项目回答三个问题：

1. 为什么普通 `cudaMalloc` 在 GB10 上不能被 CPU 或 RDMA 网卡直接访问？
2. 能否在不改成 host-pinned memory 的情况下，让网卡直接读写设备分配，并保留 GPU L2 复用？
3. 把 RDMA 和 GEMV 放进同一条流水线后，实际收益是多少，还需要付出什么同步代价？

> 这不是 NVIDIA 官方支持功能。当前代码是版本绑定的研究原型，需要 root；实验前请阅读[局限性](#局限性)。

## 背景：统一物理内存不等于统一访问能力

GB10 的 CPU、GPU 和 CX-7 可以共享物理 DRAM，但 CUDA 分配方式决定了页表、驻留和一致性语义。默认 `cudaMalloc` 面向 GPU 优化：

- GPU 可以通过 CUDA VA 正常访问；
- CPU 不能直接解引用这个 VA；
- 普通 `ibv_reg_mr` 无法把它注册给网卡；
- 标准设备 dma-buf 导出和 `nvidia-peermem` 路径不可用。

常见替代方式各有取舍：

- `cudaMallocManaged` 支持 CPU/GPU 访问，但驻留、迁移和首次触碰会影响性能，也不能据此推断 RDMA 可用；
- `cudaHostAllocMapped` 可以直接注册给 NIC，GPU 通过共享映射读取，但访问路径不同于设备分配；
- `cuMemCreate(HOST_NUMA)` 可以让 CPU、GPU、NIC 使用同一内存，但 GPU 访问性能仍可能低于设备分配；
- `cudaMalloc + host staging` 保留设备 GEMV 性能，却需要额外的 GPU↔host 复制。

GPU 缓存能力与外部一致性是两个独立属性：**cached** 表示 GPU 可以把数据保留在 L2，**coherent** 表示 CPU/NIC 访问会维护或监听这些 GPU cache line。因此一个分配完全可能是 cached 但 noncoherent。

下面的 512 MiB GEMV 是一组具体的 GPU 侧有效吞吐对照，不是 RDMA 带宽。

| 分配 / 映射方式 | GPU 缓存 / 外部一致性 | CPU 直接访问 | NIC 直接注册 | 512 MiB GEMV |
|---|---|---|---|---:|
| 普通 `cudaMalloc` | Cached / 默认不 snoop | 否 | 否 | 248.9 GB/s |
| `cudaMallocManaged` + prefetch | Cached / coherent | 是 | 不据此推断；本测试未使用 | 165.5 GB/s |
| `cudaHostAllocMapped` | Host-backed；见下方的 L2 实测 | 是 | 是 | 228.2 GB/s |
| `cuMemCreate(HOST_NUMA)` | Host-backed；本文未直接确认缓存属性 | 是 | 是 | 258.0 GB/s |
| 自定义 device dma-buf，默认 | Cached / noncoherent | 实验性支持 | 实验性支持 | 249.1 GB/s |
| 自定义 device dma-buf，cached+snoop | Cached / coherent | 实验性支持 | 实验性支持 | 163.6 GB/s |
| 自定义 device dma-buf，uncached+snoop | Uncached / coherent | 实验性支持 | 实验性支持 | 248.9 GB/s |

三种自定义路径都需要本项目的 allocation interposer 和内核模块，不是原生 CUDA 已提供的能力。对于两种 host-backed 路径，本文不仅凭带宽推断 cached/uncached PTE 属性：mapped host 在热 expert 测试中有实测 L2 命中率，而 HOST_NUMA 没有采集对应计数。

顺序读带宽高不代表热点复用好。另一组顺序扫描中，设备、mapped host、HOST_NUMA 分别达到 **241.6、234.9、233.8 GB/s**。但同一个生产 NVFP4 projection kernel 中，250 条 route 反复读取一个热 expert 时，设备、mapped host、HOST_NUMA 分别耗时 **0.601、4.861、4.370 ms**。

Nsight 对同一 kernel 的采样记录到：设备内存的 L2 sector 命中率为 **67.97%**，mapped host 为 **16.22%**。HOST_NUMA 没有采集该项计数，因此本文不为其指定命中率。重点是分配方式会同时改变内存路径和缓存行为，而不只是 CPU/NIC 能否访问。

本项目尝试另一条路：**保留原来的 `cudaMalloc` 分配，在 RM 内部找到它的物理 memdesc，再显式导出 dma-buf。**

## 方法

### 从 CUDA VA 到物理区间

用户态在分配时捕获当前 CUDA client 和 memory handle，内核模块随后调用同版本 NVIDIA RM 的 dma-buf 接口：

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
CPU 可见的物理区间
```

这些 RM 函数没有作为普通内核符号导出。探针通过 kprobe 找到 `kallsyms_lookup_name`，再解析当前加载的 `nvidia.ko` 中的符号。系统驱动文件不会被替换或修改。

### CPU 和网卡如何使用同一 buffer

得到物理区间后：

- CPU 通过 dma-buf `mmap` 得到独立 CPU VA；
- 每个网卡 function 得到独立的 DMA 地址表；
- CUDA 仍使用原始设备 VA。

同一个 dma-buf 在两个 PCIe function 上注册时，**不能共享同一张 DMA 地址表**。DMA 地址是相对于具体设备和 IOMMU 上下文的结果。

本项目的 exporter 按 `attachment->dev` 区分设备：

```text
同一个 cudaMalloc 分配 / 同一组物理页
                 │
              dma-buf
                 │
       ┌─────────┴─────────┐
       ▼                   ▼
0000:01:00.0          0002:01:00.0
rocep1s0f0            roceP2p1s0f0
独立 sg_table          独立 sg_table
```

每个 attachment 第一次出现时，模块逐区间执行 `dma_map_phys`。释放时分别 `dma_unmap_phys`。因此同一 CUDA VA 和 dma-buf FD 可以在两个 PD 中分别执行 `ibv_reg_dmabuf_mr`，不需要复制 payload。

### RDMA 完成不等于 GPU 立即可见

实测中，RDMA WRITE 的 CQ 已成功，CPU 也能看到新数据，但 CUDA 仍可能读到旧的 GPU L2 内容。当前 GPU 的 `cuFlushGPUDirectRDMAWrites` 路径不能解决这个问题。

这种可见性缺口可能是 NVIDIA 不在 GB10 上开放标准 GPUDirect RDMA 的原因之一：仅让 DMA 页面可访问还不够，受支持的平台还需要明确的 GPU 可见性和排序语义。**这是基于实验的推测，不是 NVIDIA 已确认的根因。**

本项目在 RDMA 完成后启动一个很小的 GPU kernel：

```ptx
discard.global.L2 [address], 128;
```

它丢弃目标范围内的旧 L2 行，再由 GEMV 从内存读取新数据。注意：

- `discard` **不是 flush**，不会写回脏数据；
- 它必须在 RDMA CQ 完成之后执行；
- 如果对应缓存行仍有未写回的 GPU 修改，discard 会丢失这些修改；
- 当前场景适合“网卡写入只读权重或输入，随后 GPU 消费”的方向；
- GPU→NIC 方向需要单独验证 GPU 写入对 NIC 的可见性，不能照搬这个顺序。

## 本机实测

测试环境：DGX Spark、GB10 SM 12.1、Linux `7.0.0-1025-nvidia`、NVIDIA 驱动 `580.178.04`、CX-7。以下只是这台机器和这次配置的测量结果。

### 纯 GEMV

512 MiB 矩阵，50 次计时，包含 GEMV kernel，不包含初始填充。表中是按权重字节数除以 kernel 时间得到的**有效吞吐**，不是对 DRAM 控制器物理带宽的独立测量。

| 分配方式 | GEMV 时间 | 有效吞吐 |
|---|---:|---:|
| `cudaMalloc` | **2.1573 ms** | 248.9 GB/s |
| `cudaMallocManaged` + prefetch | 3.2440 ms | 165.5 GB/s |
| `cudaHostAllocMapped` | 2.3524 ms | 228.2 GB/s |
| `cuMemCreate(HOST_NUMA)` | **2.0810 ms** | 258.0 GB/s |
| `cudaMalloc` + 自定义 dma-buf | **2.1557 ms** | 249.1 GB/s |

自定义映射没有改变 CUDA VA 或 GEMV 代码。device-direct 与普通设备分配几乎相同，符合额外映射不改变 GPU 访问路径的预期。

### 真实 GEMM：cuBLAS Tensor Core

GEMM 使用 CUDA toolkit 自带的 `cublasGemmEx`，FP16 输入、FP32 累加和输出，并启用 `CUBLAS_TENSOR_OP_MATH`。Nsight Systems 确认实际 kernel 为：

```text
nvjet_sm121_hss_mma_16x32x64_16_16x16x64_tmaAB_bz_NNNN
```

mapped host、HOST_NUMA、managed 和设备指针均被这版 cuBLAS 接受。每个模式检查 CPU 采样结果，并与其他分配逐位比较完整输出。

下面摘录 50 次计时的结果。数值为 **TFLOP/s**，越高越好；对应的毫秒耗时保留在原始日志中。

| 权重大小 | N | 设备分配 | device-direct | HOST_NUMA |
|---:|---:|---:|---:|---:|
| 8 MiB | 16 | **10.84 TFLOP/s** | **10.80 TFLOP/s** | 1.29 TFLOP/s |
| 8 MiB | 32 | **20.71 TFLOP/s** | **20.78 TFLOP/s** | 2.48 TFLOP/s |
| 8 MiB | 64 | **30.99 TFLOP/s** | **30.95 TFLOP/s** | 2.57 TFLOP/s |
| 8 MiB | 128 | **51.50 TFLOP/s** | **50.65 TFLOP/s** | 4.95 TFLOP/s |
| 16 MiB | 128 | **53.67 TFLOP/s** | **53.80 TFLOP/s** | 7.67 TFLOP/s |
| 32 MiB | 128 | 28.25 TFLOP/s | 28.23 TFLOP/s | **36.72 TFLOP/s** |
| 64 MiB | 128 | 26.20 TFLOP/s | 26.48 TFLOP/s | **35.28 TFLOP/s** |

8 MiB、N=128 时，device-direct 达到 **50.65 TFLOP/s**，普通设备分配为 **51.50 TFLOP/s**，HOST_NUMA 为 **4.95 TFLOP/s**。这说明真实 Tensor Core GEMM 同样能体现 L2 热权重复用，device-direct 也保住了普通设备分配的性能。

大权重下趋势不同：32/64 MiB、N=128 时 HOST_NUMA 和 mapped host 反而更快。因此内存放置的优劣必须结合 working set 和 kernel 形状，不能把热缓存结论推广到所有 GEMM。

完整扫描见 `results/cublas-sweep.log`，profiler 输出见 `results/cublas-kernels.txt`。

### Expert-cache 风格流水线：RDMA 填槽后的热点复用

这个实验模拟 expert cache 中的一个热槽。远端只读 expert 库通过双 PF RDMA 填充一个 8 MiB 缓存槽，GPU 随后对槽内数据执行 N=64 的 cuBLAS GEMM。reuse 次数控制同一热槽在下一次填充前被多少批 GEMM 复用。

```text
远端 expert 库
        │
        ▼
RDMA 填充一个 8 MiB 缓存槽
        │
        ▼
必要的 host 上传或设备 L2 discard
        │
        ▼
同一热槽被 1 / 8 / 32 批 GEMM 复用
```

与只传输一次的 activation 不同，这个工况把缓存填充成本和设备内存访问路径的复用收益分开。复用次数越高，后续 GPU 访问就越比最初的 RDMA 传输更重要。

每组配置预热 3 次、计时 30 次。所有分配路径都检查 CPU 采样结果，并在模式之间逐位比较完整输出。

下表为一次缓存填充加上全部关联 GEMM 的总耗时，越小越好：

| 复用次数 | device-direct | Host staging | mapped host | HOST_NUMA |
|---:|---:|---:|---:|---:|
| 1 | **0.625 ms** | 0.746 ms | 0.651 ms | 0.645 ms |
| 8 | **0.832 ms** | 0.952 ms | 1.269 ms | 1.230 ms |
| 32 | **1.244 ms** | 1.359 ms | 3.063 ms | 2.933 ms |

device-direct 相对 HOST_NUMA 的吞吐约为：

- 复用 1 次：**1.03×**；
- 复用 8 次：**1.48×**；
- 复用 32 次：**2.36×**。

复用 32 次时，单次 GEMM 时间分别为：device-direct **0.0181 ms**、mapped host **0.0752 ms**、HOST_NUMA **0.0712 ms**。填充成本被摊薄，而设备内存路径保留了热权重复用。

Host staging 同样从设备内存计算，因此高复用时 GEMM 性能接近 device-direct，但它仍需额外的 host→device 上传。mapped 和 HOST_NUMA 虽不需要上传，却在该热缓存工况中重复 GPU 读取较慢。

这是 **expert-cache 风格的微基准**，不是完整模型服务测试。远端提供确定性的只读 expert 数据，不执行远端 expert GPU kernel。原始结果见 `results/expert-n64-r1.log`、`results/expert-n64-r8.log` 和 `results/expert-n64-r32.log`。

复现 reuse=32：

```bash
# 远端：8 MiB expert 分配
sudo ./server --rows 1024 --columns 4096 --paths 2

# Spark：每份缓存填充后复用 32 次，N=64
sudo ./benchmark expert 192.168.30.32 --rows 1024 --columns 4096 \
  --vectors 64 --reuse 32 --iterations 30
```

### 同一组 RDMA → GEMV 流水线

远端 server 持有一块 32 MiB FP16 权重 MR。客户端每轮通过 RDMA READ 拉取整个矩阵，再执行同一个 GEMV。双路径分别使用 `rocep1s0f0` 和 `roceP2p1s0f0`，每个 function 读取矩阵的一半。

每个模式预热 3 次、计时 30 次，表中为各阶段的中位数。`total` 包含 RDMA、发布/复制和 GEMV；总吞吐按完整 32 MiB 除以总时间计算，不是纯链路带宽。

| 模式 | RDMA | 发布/复制 | GEMV | 总时间 | 总吞吐 |
|---|---:|---:|---:|---:|---:|
| 设备槽 + host staging | 1.7916 ms | 0.5703 ms | 0.1065 ms | 2.4683 ms | 13.59 GB/s |
| managed + host staging | 1.7913 ms | 0.2886 ms | 0.2258 ms | 2.3062 ms | 14.55 GB/s |
| mapped host 直接 RDMA | 1.7913 ms | 0 | 0.1497 ms | 1.9411 ms | 17.29 GB/s |
| HOST_NUMA 直接 RDMA | 1.7913 ms | 0 | 0.1376 ms | 1.9289 ms | 17.40 GB/s |
| **设备槽 dma-buf 直接 RDMA** | **1.6620 ms** | **0.0160 ms discard** | **0.1376 ms** | **1.8157 ms** | **18.48 GB/s** |

双 PF device-direct 与单 PF 的独立对照：

| device-direct | 总时间 | 总吞吐 |
|---|---:|---:|
| 单 PF，50 次计时 | 3.4726 ms | 9.66 GB/s |
| 双 PF，30 次计时 | 1.8157 ms | **18.48 GB/s** |

在这组测试里，双 PF 吞吐约为单 PF 的 **1.91 倍**。device-direct 比 mapped 高不了数量级，因为 mapped/HOST_NUMA 本身已经是有效的零拷贝路径；真正的额外收益是保留设备分配语义、避免 host staging，以及在权重存在重复使用时继续利用 GPU L2。

原始输出见 `results/gemv-512mib.log`、`results/pipeline.log`、`results/pipeline-single-pf.log` 和 `results/selftest.log`。流水线仍使用 32 MiB 矩阵，因此其 GEMV 阶段也包含 L2 命中；表中的总吞吐是应用 payload 吞吐，不是 DRAM 带宽。

## TP-shaped 微基准：本地 GEMM + activation RDMA + reduce

标准多机 TP 通常让权重分片常驻 GPU，网络传输 activation partial，而不是每层重新拉取权重。为覆盖这一结构，项目增加了 row-parallel 风格的微基准：

```text
本地 cuBLAS GEMM：partial = X × W_local
              │
              │ 提交 GEMM 后启动 RDMA
              ▼
RDMA READ 远端 FP32 partial
              │
              ▼
必要的 host copy 或 device L2 discard
              │
              ▼
GPU reduce：local + remote
```

本地权重始终使用设备分配，避免把权重放置差异混入 TP activation 测试。GEMM 和 RDMA 可以重叠，阶段计时有重叠，不能直接相加；总时间是每轮主机起点到 GPU reduce 完成。

### 实测每层时间

本地形状为 `M=4096, K=4096`，双 PF，activation 为 `M × N × FP32`。数值为毫秒/轮，越小越好：

| N | 每轮 activation | device-direct | host staging | mapped host | HOST_NUMA |
|---:|---:|---:|---:|---:|---:|
| 1 | 16 KiB | 0.2045 | 0.1871 | **0.1758** | 0.1867 |
| 16 | 256 KiB | 0.1485 | 0.1565 | **0.1448** | 0.1478 |
| 128 | 2 MiB | 0.2215 | 0.2492 | **0.2018** | 0.2102 |
| 512 | 8 MiB | 0.7706 | 0.8897 | **0.7438** | 0.7515 |

N=128 时 direct 比 staging 时间低约 11%，N=512 时低约 13%；activation 越大，消除 staging 复制的价值越明显。但 mapped host 在这组只读一次的 activation 上仍然最快，说明 device-direct 不是所有 TP 通信形状下的默认最优解。

N=1 时 RDMA 本身只有约 7.6 µs，大部分时间是 GEMM、同步和 reduce，双 PF 无法把小消息延迟变成带宽优势。这符合 decode 与 prefill 的区别。

### 为什么 device-direct 在这个 TP 工况中不占优

优势很小甚至为负，与这种工作负载的性质一致，并不代表 DMA 路径失败：

1. **所有接收路径使用相同的 NIC 和 QP 机制。** device-direct 不会天然降低网络延迟。例如 N=512 时，RDMA 本身约 0.665 ms，而完整一轮只有 0.744–0.890 ms，网络是所有变体的主要开销。
2. **Activation 只读一次。** 没有热权重或 KV cache 的反复利用，设备内存路径的主要优势无从发挥。这与 expert-cache 和 KV 测试形成鲜明对比。
3. **Mapped host 和 HOST_NUMA 本来就能零拷贝。** device-direct 的复制消除优势主要相对于 host staging 成立；mapped 不需要额外的设备发布步骤。
4. **Direct 需要 discard 和同步。** 当前原型在 reduce 前执行 L2 discard 和主机可见同步，没有把 discard 融合进消费者，也没有重叠多个接收 buffer。publish 区间还可能包含等待本地 GEMM 的时间，因此不能直接解释为纯 discard 开销。
5. **小 decode 消息受延迟限制。** N=1 时 activation 只有 16 KiB，RDMA 约 7.6 µs；cuBLAS、reduce、launch 和同步占主要部分。双 PF 不会把这种延迟问题变成带宽优势。

剩余的小幅差异也可能受到 cuBLAS 算法选择和 GPU 时钟影响，目前没有通过 profiler 计数器做硬件归因。因此稳妥的经验结论是：**对于测试中的只读一次 TP activation，mapped host 最合适；device-direct 的主要价值仍然是热点且被反复消费的数据。**

所有模式都通过 CPU 采样校验和完整输出逐位比较。原始结果见 `results/tp-n1.log`、`results/tp-n16.log`、`results/tp-n128.log`、`results/tp-n512.log`。

**边界：这是 TP-shaped 通信微基准，不是完整分布式 TP 引擎。** 当前远端 EPYC 只生成并持有确定性的 FP32 partial，不执行远端 GPU GEMM；Spark 端执行真实 cuBLAS 和 reduce。结果用于评估本地计算、activation 传输和内存接收路径，不代表完整模型多机 TPS。

## 共享 prefix KV cache：确实出现了明显优势

KV cache 与一次性 activation 不同：同一份 K/V 会被多个 query 或多个 decode 步反复读取。项目增加了一个 shared-prefix attention 微基准：

```text
远端只读 K/V → 本地 KV arena → L2 discard（direct）
                                ↓
                N 个不同 query 的 QK、softmax、PV
```

QK 和 PV 使用逐 head 的 cuBLAS FP16/FP32 GEMM；K 按每 head 的 `[head_dim, sequence]` 转置布局存放，V 为 `[sequence, head_dim]`。softmax 是必要的中间操作。这个实现用于测量真实 attention 的数据路径，但不是 FlashAttention 融合 kernel，不能据此推断所有生产 attention 实现的绝对性能。

每个 KV arena 只导出一次。非 resident 路径做三次 RDMA 加载并取中位数；attention 预热后计时 30 次。resident 使用相同设备分配，但完全不做 RDMA。所有模式均通过 CPU 参考采样和完整输出逐位比较。

### Attention 时间

下表为毫秒/次 attention，越小越好。每层使用 8 个 KV head、head_dim=64，改变 sequence 以扫描 K/V 总量。

| K+V | query N | device-direct | 纯设备 resident | mapped host | HOST_NUMA |
|---:|---:|---:|---:|---:|---:|
| 8 MiB | 1 | **0.1018** | 0.1022 | 0.2697 | 0.2582 |
| 8 MiB | 16 | **0.1034** | 0.1030 | 0.1535 | 0.1574 |
| 8 MiB | 32 | **0.0986** | 0.0977 | 0.1188 | 0.1139 |
| 8 MiB | 128 | 0.2593 | 0.2452 | **0.2279** | 0.2314 |
| 16 MiB | 16 | 0.1468 | **0.1362** | 0.2118 | 0.2074 |
| 32 MiB | 16 | **0.3847** | 0.4099 | 0.4417 | 0.4264 |
| 64 MiB | 16 | 0.6722 | **0.6487** | 0.6975 | 0.6736 |

最重要的结果：

- **8 MiB、单 query decode：**direct 与 resident 基本相同，比 mapped 快约 **2.65 倍**，比 HOST_NUMA 快约 **2.54 倍**。
- **8 MiB、N=16：**direct 比 mapped 快约 **1.48 倍**。
- **8 MiB、N=128：**mapped 反而更快，说明大 batch 的算术强度和内部复用会改变结论。
- **64 MiB：**各路径趋于接近，不能继续宣称 L2 热 KV 优势。

加载阶段也有实际差异。8 MiB、N=16 时，direct 的 RDMA/discard 中位数约为 0.437+0.008 ms；staging 约为 0.453+0.149 ms。direct 同时消除了 host 上传，但 mapped 不需要 discard。

因此 KV 的准确结论是：**热 KV、小 query/decode 是 device-direct 的有效场景；大 batch 或远大于 L2 的冷 KV 不保证有优势。** 这比“KV 一律应该设备化”更有指导意义。

原始日志为 `results/kv-*mib-n*.log`。

### KV 测试命令

下面的 server 参数直接给出 K+V 字节数。8 MiB、N=1 示例：

```bash
# 远端
sudo ./server --bytes 8388608 --paths 2

# Spark
sudo ./benchmark kv 192.168.30.32 --rows 4096 --heads 8 --head-dim 64 \
  --vectors 1 --paths 2 --iterations 30
```

`--rows` 在 KV 模式中表示 sequence。将 rows 改为 8192/16384/32768 可得到 16/32/64 MiB 的 K/V；改变 `--vectors` 控制共享 query 数。`--mode device-direct` 或 `--mode device` 可单独测试接收路径或 resident 上限。

与 TP 微基准相同，当前远端是 CPU 上的确定性只读 KV 数据源，不执行第二个 GPU 的 prefill。本测试覆盖远端 KV 接收和本地共享 attention，不代表完整 PD 分离系统，也没有验证 GPU 脏 KV 写回远端。

## 构建与本机测试

依赖：CUDA toolkit、libibverbs、GB10 当前内核头文件和匹配的 NVIDIA 驱动源码。默认驱动源码路径为 `/usr/src/nvidia-580.178.04`。

```bash
git clone https://github.com/MollySophia/gb10-gpudirect-rdma.git
cd gb10-gpudirect-rdma
make -j8
make module
sudo insmod kernel/gb10_p2p.ko
```

如果模块已经加载，不要重复 `insmod`。升级内核或驱动后需要重新审查代码，不能只重新编译。

运行双 PF 本机环回测试：

```bash
cd build
sudo ./selftest dual-pf
```

该测试在同一 CX-7 的两个 function 上分别创建 RC QP，验证：

- dma-buf MR 注册；
- RDMA READ；
- RDMA WRITE；
- L2 discard 后的 CUDA 读回；
- CPU 直接读写 dma-buf。

运行纯 GEMV：

```bash
cd build
sudo ./benchmark gemv --iterations 50
```

运行 8 MiB、N=16 的 cuBLAS GEMM；改变 `--rows` 和 `--vectors` 即可扫描：

```bash
sudo ./benchmark gemm --rows 1024 --columns 4096 --vectors 16 --iterations 20
```

### 可选的一致性分配模式

捕获的 direct 分配支持两个默认关闭的选项：

- `FORCE_SNOOP=1`：cached+snoop；
- `FORCE_UNCACHED=1`：uncached+snoop，同时自动启用 snoop。

在任一模式下，本项目的 direct benchmark 和 selftest 中的 `gb10_discard_l2()` 都不会真正执行 discard。这些选项只影响本项目程序捕获的分配，不影响无关 CUDA 分配。

使用 uncached+snoop 运行双 PF 测试：

```bash
cd build
sudo env FORCE_UNCACHED=1 ./selftest dual-pf
```

同样可以把该环境变量传给 `benchmark` 的 pipeline、expert、TP 或 KV direct 模式。这些仍是实验性分配控制；默认非 snoop 路径保持不变。

### 标准 verbs 与 NCCL 适配层

`src/standard_reg.cpp` 现在可以登记多个 CUDA 分配。已登记 buffer 在首次使用时自动导出；`cuMemGetHandleForAddressRange` 返回独立的 dma-buf FD，标准 `ibv_reg_mr` 则转换为 `ibv_reg_dmabuf_mr`。未登记地址仍走原始 verbs 函数。selftest 已通过这两个标准入口在两个 CX-7 function 上完成默认和 uncached+snoop 测试。

`build/libgb10_interpose.so` 是独立的 RM 分配 interposer，需要通过 `LD_PRELOAD` 加载。捕获状态按线程隔离，每次分配直接记录自己的 RM client，避免 NCCL proxy 线程使用错误的 client。

仓库包含 `nccl/0001-gb10-dmabuf-adapter.patch`，对应 NCCL 2.32.7 commit `351f33fd087e0c4d0cfb99f1c61dc13da7996c28`。设置 `GB10_NCCL=1` 后，该补丁覆盖 GB10 不上报的 dma-buf/GDR 能力，替换 NCCL 的 CUDA dma-buf 回调，并跟踪公开 `ncclMemAlloc` 以及内部 VMM、legacy CUDA 分配。未设置该变量的远端保持原行为。完整构建和双机命令见 [英文 README](README.md#standard-verbs-and-nccl-adapter)，测试源码为 `src/nccl_loop.cu`。

双机测试使用默认 VMM 分配，每轮传输 1 MiB，共 32 轮，并逐轮改变 payload：

| GB10 分配 | 方向 | 接收端 mismatch | 结论 |
|---|---|---:|---|
| 默认 cached，无显式 L2 discard | Spark → x86 | 8,125,443 | 失败：读到旧数据 |
| 默认 cached，无显式 L2 discard | x86 → Spark | 8,126,464 | 失败：读到旧数据 |
| Uncached+snoop | Spark → x86 | 0 | 通过 |
| Uncached+snoop | x86 → Spark | 0 | 通过 |

单轮 cached 测试可能偶然通过，不能据此判断一致性。目前 NCCL 适配不会自动插入 `discard.global.L2`，因此已验证的免 discard NCCL 配置应使用 `FORCE_UNCACHED=1`。原始结果见 `results/nccl-final-vmm-*.log` 和对应 debug 日志。需要测吞吐时，可设置 `NCCL_BENCH=1` 和 `NCCL_BYTES`；该模式先预热 10 轮，再用 CUDA event 统计收发循环，不执行逐轮 host 校验。

与同版本原生 NCCL 的吞吐对比如下（越高越好）：

| 消息大小 | 方向 | 原生 NCCL | Uncached+snoop 直传 |
|---|---|---:|---:|
| 1 MiB，第 2 / 3 次 | Spark → x86 | 7.30 / 7.41 GB/s | 7.28 / 7.03 GB/s |
| 16 MiB | Spark → x86 | 9.39 GB/s | 9.32 GB/s |
| 128 MiB | Spark → x86 | 9.59 GB/s | 9.61 GB/s |
| 1 MiB，第 2 / 3 次 | x86 → Spark | 8.72 / 9.32 GB/s | 9.17 / 8.85 GB/s |
| 16 MiB | x86 → Spark | 10.73 GB/s | 10.60 GB/s |
| 128 MiB | x86 → Spark | 10.88 GB/s | 10.80 GB/s |

这个 streaming 场景没有一致的吞吐优势：大消息基本持平，小消息差异随方向和运行变化。原生正向首轮曾只有 0.879 GB/s，但随后两次为 7.30 和 7.41 GB/s，因此首轮按冷启动离群值处理，不能用来声称 8× 提升。原始输出见 `results/nccl-perf-*.log`。

TP 常用的 AllReduce 还有更严重的限制：原生 NCCL 校验通过，但直传的 SIMPLE/RING 会算出错误结果，强制 LL128 则超时。只有强制 `NCCL_PROTO=LL` 后，两个 rank 的 32 轮校验才全部为零。因此目前不能声称代表性 AllReduce 有性能优势，必须先修复 SIMPLE 和 LL128 的正确性。测试通过 `NCCL_ALLREDUCE=1` 开启，日志见 `results/nccl-allreduce-*.log` 和 `results/nccl-perf-*-allreduce-*.log`。

本次 x86 RTX 4060 Ti 对端仍使用 host staging，并未使用自定义 GPU 映射；测试时还需提高其固定 8 MiB memlock 限制。该实验不属于 legacy `nvidia-peermem` 或 NVIDIA 官方支持的 GPUDirect 配置，也不覆盖任意 CUDA 子分配器。

## 双机测试

远端只需要 `g++` 和 libibverbs，不需要 CUDA。下面的管理网地址、RoCE 设备和 GID 是本次实验的示例，需要按实际环境修改。

远端编译：

```bash
g++ -std=c++17 -O2 src/server.cpp src/rdma.cpp -libverbs -o server
```

远端启动。注册 MR 需要足够的 `memlock` 权限；若普通用户受限，可使用 sudo 或调整系统限制：

```bash
sudo ./server --device rocep65s0f0 --paths 2 --gid 3 --gid2 5
```

Spark 客户端通过管理网 `192.168.30.32` 交换 QP 信息，payload 不经过 TCP：

```bash
cd build
sudo ./benchmark pipeline 192.168.30.32 --paths 2 --iterations 30
```

只测一种模式：

```bash
sudo ./benchmark pipeline 192.168.30.32 --mode device-direct --paths 2
```

单 PF 对照：

```bash
# 服务端
sudo ./server --device rocep65s0f0 --paths 1 --gid 3

# Spark
sudo ./benchmark pipeline 192.168.30.32 --paths 1 --mode device-direct
```

可用模式：

- `device-staging`：RDMA 到 host staging，再复制到 `cudaMalloc`；
- `managed-staging`：RDMA 到 host staging，再复制到 managed buffer；
- `mapped`：RDMA 直接写入 mapped host buffer；
- `host-numa`：RDMA 直接写入 HOST_NUMA buffer；
- `device-direct`：RDMA 直接写入 `cudaMalloc` 的 dma-buf，L2 discard 后执行 GEMV。

TP-shaped 测试需要让 server 生成 FP32 partial。下面示例使用 N=128；双方可改为 1、16 或 512：

```bash
# 远端
sudo ./server --tp --rows 4096 --vectors 128 --paths 2

# Spark
sudo ./benchmark tp 192.168.30.32 --rows 4096 --columns 4096 \
  --vectors 128 --paths 2 --iterations 50
```

`--mode device-direct` 可单独运行一种接收路径。device-direct 的 benchmark buffer 使用独立的 `cuMemCreate(DEVICE)` VMM 分配，避免小 buffer 被 CUDA 子分配器复用。TP 和 expert 扫描会刻意最后运行 direct 来覆盖该问题。回归日志见 `results/tp-n1-vmm.log` 和 `results/expert-n64-r8-vmm.log`。

## 本地 CPU 退出传输循环的 push 实验

仓库新增了一个 push 模式实验，让 **Spark 本地 CPU 完全退出稳态传输循环**：

```text
远端 CPU 提交设备 payload 的 RDMA WRITE
              │
              ▼
远端 NIC 完成 payload 写入，再向 Spark 的 host-pinned 控制页写入序号
              │
              ▼
GPU 常驻 kernel 轮询序号，执行 L2 discard、逐字校验，
随后写入 host-pinned ack
              │
              ▼
远端读到 ack 后才允许下一轮覆盖 payload
```

建连后，本地 CPU 不提交 WQE、不轮询 RDMA CQ、不复制 payload，也不为每轮传输启动 kernel。它只在开始时启动一次常驻 consumer，并在最后等待结果。

递增序号、system-scope fence 和 ack 用来避免旧 flag 以及覆盖正在消费的数据。当前原型串行执行 payload/signal/ack，并做全量校验，因此吞吐不是优化后的传输结果。

20 次 2 MiB 传输全部完成，**mismatch 为 0**，日志明确记录 `local_cpu_wqe=0` 和 `local_cpu_cq_poll=0`。原始输出见 `results/cpu-free.log` 和 `results/push-server.log`。

远端发送端不需要 CUDA：

```bash
g++ -std=c++17 -O2 src/push_server.cpp src/push_rdma.cpp src/rdma.cpp \
  -libverbs -o push_server
sudo ./push_server --device rocep65s0f0 --gid 3 --transfers 20 --bytes 2097152
```

Spark 接收端：

```bash
cd build
sudo ./cpu_free 192.168.30.32 --transfers 20 --bytes 2097152
```

这证明的是本地 CPU 不参与稳态接收路径，不是两台机器都零 CPU：远端 CPU 仍提交工作，初始化、异常恢复和最终同步仍由主机负责。

## 局限性

1. **版本绑定。** RM 内部接口、kallsyms 解析、锁顺序和内存句柄捕获均绑定当前驱动。驱动或内核升级后必须重新验证。
2. **需要 root 和可加载模块。** 生产环境还要自行处理模块签名、安全策略和故障恢复。
3. **不是透明 CUDA allocator。** registry 支持多个已知分配和补丁覆盖的 NCCL 路径，但不是完整通用内存管理器，仍不能跟踪 CUDA 子分配器中的任意分配。
4. **映射规模有限。** 多个分配可以同时保持导出，但每个 dma-buf 最多缓存两个 PCI attachment。
5. **缓存一致性由调用者负责。** CPU mmap、NIC DMA 和 GPU L2 之间不是无条件透明一致。尤其不能把 discard 当作脏数据写回。
6. **同步尚未深度融合。** 权重流水线是顺序执行的 RDMA→发布→GEMV；TP 允许本地 GEMM 与 RDMA 重叠。两者都没有实现双缓冲、多 buffer 在途或 CUDA graph 优化。
7. **网络控制面很简单。** TCP 交换使用 IPv4、本机字节序、无认证，仅适用于可信实验网络。RoCE 设备名、GID、IP 和 MTU 需要手工匹配。
8. **性能结论有边界。** 当前覆盖 FP16 GEMV、cuBLAS GEMM、expert-cache 复用、TP-shaped activation 和非融合 shared-prefix attention；只测试了部分形状和这台机器，不能直接推广到完整模型、FlashAttention 或长稳运行。
9. **不改变官方支持状态。** 本项目不能使公开 `nvidia-peermem`、标准设备 dma-buf 或 GDS 路径变成受支持能力。

## 文件导览

```text
kernel/gb10_p2p.c       RM memdesc、CPU mmap、双 PF DMA 映射
kernel/gb10_uapi.h      用户态与模块的 ioctl ABI
src/capture.c           分配时的 RM 句柄捕获
src/export.c            cudaMalloc 到 dma-buf 的导出
src/standard_reg.cpp    多分配 CUDA/verbs dma-buf 适配
src/nccl_loop.cu        双向、多轮 NCCL 数据完整性测试
nccl/                   版本绑定的 NCCL 接入补丁
src/discard_l2.cu       GPU L2 discard kernel
src/rdma.cpp            RC QP、TCP 控制面、双路径 RDMA READ
src/server.cpp          远端只读矩阵、expert、TP partial 与 KV 数据源
src/benchmark.cu        GEMV、cuBLAS GEMM、expert 复用、RDMA 流水线、TP reduce 与共享 KV attention
src/push_rdma.cpp       Push 模式 RC WRITE 与 host-pinned 信号
src/push_server.cpp     远端 push 发送端
src/cpu_free.cu         GPU 常驻轮询、discard 与校验
src/user_probe.c        本机 CPU/RDMA 自测
results/                本次实测原始输出
```

## 许可证

本项目采用 **MIT OR GPL-2.0-only** 双许可证。你可以根据自己的使用方式选择 MIT 或 GPL-2.0-only；完整文本见 `LICENSES/MIT.txt` 和 `LICENSES/GPL-2.0-only.txt`。源码文件使用对应的 SPDX 标识。
