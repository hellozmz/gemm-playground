# H200 GEMM 学习资料调研

## 推荐阅读顺序

1. [Lei Mao: CUDA Matrix Multiplication](https://leimao.github.io/blog/CUDA-Matrix-Multiplication/)：从 arithmetic intensity 和 tiling 理解“减少每 FLOP 的内存流量”。
2. [Simon Boehm: Fast CUDA SGEMM from Scratch](https://github.com/siboehm/SGEMM_CUDA)：naive、coalescing、shared memory、register tiling 的渐进代码和 cuBLAS 对比；适合 FP32 v01–v06。
3. [Yifan Yang: Register Tiling](https://yang-yifan.github.io/blogs/reg_tile/reg_tile.html)：解释 shared-memory tile 与 register tile 为什么能接近 compute roofline。
4. [PJLAB-CHIP playground task-1](https://github.com/PJLAB-CHIP/playground/tree/main/task-1)：与本项目最接近的任务式工程入口，适合比较目录组织、验收方式和版本演进。
5. [CUDA Hopper Tuning Guide](https://docs.nvidia.com/cuda/hopper-tuning-guide/)：Hopper 架构、TMA、thread-block cluster、warp specialization 的官方背景。
6. [CUTLASS WGMMA tutorial](https://github.com/NVIDIA/cutlass/blob/main/examples/cute/tutorial/hopper/wgmma_sm90.cu)：descriptor、warpgroup fence/arrive/commit/wait 的最小官方实现，是本项目 BF16 v04 的来源。
7. [CUTLASS TMA + WGMMA tutorial](https://github.com/NVIDIA/cutlass/blob/main/examples/cute/tutorial/hopper/wgmma_tma_sm90.cu)：TMA partition、transaction barrier 和 circular pipeline，是 v05/v06 的来源。
8. [CUTLASS example 48: Hopper warp-specialized GEMM](https://github.com/NVIDIA/cutlass/tree/main/examples/48_hopper_warp_specialized_gemm)：CUTLASS 3.x collective builder、persistent scheduler 和 warp specialization，是 v07/v08 的来源。
9. [Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)：roofline、memory chart、replay 和指标语义；应与每版 NCU 脚本一起读。
10. [cuBLAS documentation](https://docs.nvidia.com/cuda/cublas/)：`cublasGemmEx`、cuBLASLt heuristic 和数值模式，用于建立公平库基线。

## 如何使用这些资料

早期教程多在 V100/Ampere/A6000 上，但 coalescing、tiling、register reuse 的推理仍适用于 H200；不要直接复制 tile 参数。Hopper 专属阶段优先信任 CUDA/CUTLASS 官方材料，因为 WGMMA descriptor、TMA barrier 和 cluster 协议对架构与工具链高度敏感。

网络案例的峰值数字不可横向照搬：GPU、频率、dtype、accumulator/output、矩阵布局、shape、warmup、计时区间和 cuBLAS 数学模式任何一项不同，比较就可能失真。本仓库借鉴的是优化顺序和验证方法，最终判断全部来自同一 H200 环境的实测。
