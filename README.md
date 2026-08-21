# H200 GEMM Optimization Lab

目标：从 naive CUDA GEMM 出发，通过 Git 保留每个优化版本，使用 Nsight Compute 在 H200 上逐步分析，最终实现 Hopper TMA/WGMMA 高性能 kernel，并生成性能演进图和报告。

- [执行教程](H200_GEMM_TUTORIAL.md)
- [源码阅读与首次概念索引](CODE_READING_GUIDE.md)
- [最终报告](reports/FINAL_REPORT.md)
- [资料调研](reports/RESEARCH.md)
- [性能图](reports/figures/h200-gemm-progress.png)
- [任务与复现清单](task_plan.md)

概念总览参考：[从 GEMM 到 DeepGEMM：GPU 矩阵计算原理与优化](https://blog.csdn.net/daydayup858/article/details/149740943)（CSDN，2025-07）是一篇中文入门综述，从 naive GEMM 的分块（Tiling）与 SIMD 讲起，经 GPU 架构（SM/Warp/SIMT、内存层次、Tensor Core），到 cuBLAS/CUTLASS/DeepGEMM（FP8、MoE 分组 GEMM、Hopper TMA、warp-specialized），与本项目「naive CUDA GEMM → Hopper TMA/WGMMA」的演进路线一致，适合作为概念地图；其中硬件参数与性能数字请以 CUDA/CUTLASS 官方文档和本项目实测为准。

## FP32 六课可视化伴读

只看 CUDA 索引代码不容易建立 tile、线程和内存层次的空间关系。建议按下表将在线图解与 `fp32/v01`–`v06` 源码一起阅读：

强烈推荐对照项目：[wangzyon/NVIDIA_SGEMM_PRACTICE](https://github.com/wangzyon/NVIDIA_SGEMM_PRACTICE)。它用中文逐步实现 Naive、Shared Memory、1D/2D Thread Tile、寄存器缓存、`float4` 向量访存和双缓冲预取，与本项目 FP32 六课的演进路线高度一致。该项目基于 RTX 3090、CUDA 10.2，性能数字和最佳 tile 参数不能直接套用到 H200；重点对照优化思想、数据复用层级和线程分工。

| 本地课程 | 先理解什么 | 推荐可视化资料 |
| --- | --- | --- |
| [`v01_naive`](fp32/v01_naive/) | 一个线程如何对应 `C[m,n]`，以及沿 K 维做点积 | [Simon Boehm — Kernel 1: Naive](https://siboehm.com/articles/22/CUDA-MMM) |
| [`v02_coalesced`](fp32/v02_coalesced/) | 为什么让 `threadIdx.x` 对应连续的 N 列；warp 如何合并访问 | [Simon Boehm — Kernel 2: Global Memory Coalescing](https://siboehm.com/articles/22/CUDA-MMM)、[NVIDIA Coalesced Access](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#coalesced-access-to-global-memory) |
| [`v03_smem_tiled`](fp32/v03_smem_tiled/) | A/B tile 如何沿 K 轴移动、协作搬入 Shared Memory，再累加到一个 C tile | [Interactive Tiled Matmul Animator](https://kharshit.github.io/blog/2024/06/07/matrix-multiplication-cuda)、[Simon Boehm — Kernel 3: Shared Memory Cache-Blocking](https://siboehm.com/articles/22/CUDA-MMM) |
| [`v04_register_1d`](fp32/v04_register_1d/) | 一个线程如何用多个寄存器 accumulator 计算一列中的多个 C 元素 | [Simon Boehm — Kernel 4: 1D Blocktiling](https://siboehm.com/articles/22/CUDA-MMM) |
| [`v05_register_2d`](fp32/v05_register_2d/) | 一个线程如何计算二维 C 子块，以及 A/B 寄存器值如何形成 outer product | [Simon Boehm — Kernel 5: 2D Blocktiling](https://siboehm.com/articles/22/CUDA-MMM)、[NVIDIA CUTLASS GEMM Hierarchy](https://developer.nvidia.com/blog/cutlass-linear-algebra-cuda/) |
| [`v06_double_buffer`](fp32/v06_double_buffer/) | 为什么准备两组 Shared Memory stage，以及如何重叠下一 tile 的复制与当前 tile 的计算 | [NVIDIA CUTLASS Software Pipelining](https://developer.nvidia.com/blog/cutlass-linear-algebra-cuda/)、[CUDA Copy and Compute Pattern](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#asynchronous-data-copies) |

推荐阅读顺序：

1. 先使用 [Thread Block Mapper 与 Tiled Matmul Animator](https://kharshit.github.io/blog/2024/06/07/matrix-multiplication-cuda)，逐步点击 `Next`，理解一个 block 如何选择 C tile、加载 A/B tile 以及两个 `__syncthreads()`。
2. 按 `kernel_1` 到 `kernel_7` 阅读 [NVIDIA_SGEMM_PRACTICE](https://github.com/wangzyon/NVIDIA_SGEMM_PRACTICE)，依次对照本项目 v01–v06；其中寄存器缓存和 `float4` 是理解 v05/v06 数据搬运方式的重要补充。
3. 按顺序阅读 [CUDA Matmul Optimization Worklog](https://siboehm.com/articles/22/CUDA-MMM) 的 Kernel 1–5，并与本项目 v01–v05 逐版对照。
4. 最后阅读 [CUTLASS 的 GEMM 分层与流水线图](https://developer.nvidia.com/blog/cutlass-linear-algebra-cuda/)，建立 `Global Memory → Shared Memory → Registers → FMA` 的完整数据流，再对照 v05/v06。

注意：外部文章的 tile 尺寸、线程布局和变量名可能与本项目不同。先比较“每个 block/warp/thread 负责哪块 C”以及“数据在哪一级内存复用”，不要直接照搬索引表达式。

已完成：FP32 v01–v06、BF16 v01–v08、每版 NCU、cuBLAS/cuBLASLt 基线、12 点 scheduler sweep、canonical CSV、折线图和报告。主 shape 为 8192³；手写 FP32 最佳 34.234 TFLOP/s，手写/CuTe BF16 最佳 661.655 TFLOP/s，CUTLASS Builder 教学终点 796.203 TFLOP/s。正确性状态与计时统计口径在 canonical CSV 中显式记录。
