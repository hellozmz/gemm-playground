# 代码阅读路线

建议按“先看线程映射，再看数据复用，最后看异步流水”的顺序阅读。每个 `main.cu` 文件开头都有中文导读，关键技巧附近保留实现注释。

| 顺序 | 文件 | 阅读重点 | 先用 NCU 看什么 |
|---|---|---|---|
| 1 | `fp32/v01_naive/src/main.cu` | 一线程一元素、重复 global load | Global Load Efficiency、DRAM sectors |
| 2 | `fp32/v02_coalesced/src/main.cu` | threadIdx 与连续地址映射 | 合并访存变化 |
| 3 | `fp32/v03_smem_tiled/src/main.cu` | CTA 协作加载、SMEM 复用、同步 | SMEM、barrier、DRAM throughput |
| 4 | `fp32/v04_register_1d/src/main.cu` | 一维 register blocking、ILP | register/thread、active warps |
| 5 | `fp32/v05_register_2d/src/main.cu` | 二维 register tile、float4 对齐快路径 | 指令数、寄存器压力 |
| 6 | `fp32/v06_double_buffer/src/main.cu` | cp.async、双缓冲、commit/wait | long scoreboard、barrier stall |
| 7 | `bf16/v01_naive/src/main.cu` | BF16 数据但 CUDA Core 计算 | Tensor pipe 应为 0 |
| 8 | `bf16/v03_mma_sync/src/main.cu` | warp-level WMMA | HMMA/Tensor pipe 首次出现 |
| 9 | `bf16/v04_wgmma/src/main.cu` | 128-thread warpgroup、WGMMA 生命周期 | HGMMA path、Tensor pipe |
| 10 | `bf16/v05_tma/src/main.cu` | TMA descriptor、transaction barrier | TMA 与 barrier stall |
| 11 | `bf16/v06_pipeline4/src/main.cu` | 更深流水的资源反例 | allocated SMEM、occupancy |
| 12 | `bf16/v07_warp_specialized/src/main.cu` | CUTLASS Builder、producer/consumer | Tensor pipe、persistent scheduler |
| 13 | `bf16/v08_scheduler_tuned/src/main.cu` | raster/swizzle 与 L2 locality | 同 kernel 不同调度的差异 |

## 脚本阅读顺序

1. 版本内 `build.sh`：固定 `sm_90a` 编译目标并建立独立 build 目录。
2. 版本内 `run.sh`：只选择 shape/iterations 并启动 benchmark，不在脚本中偷偷修改性能结果。
3. 版本内 `profile.sh`：固定目标 kernel regex 和结果目录。
4. `scripts/ncu/profile.sh`：统一 NCU section、launch selection、GPU 锁和原始 CSV 导出。
5. `scripts/collect_results.py`：从 raw CSV 重建 canonical 表，保留验证状态和统计口径。
6. `scripts/final_audit.sh`：非对称 shape 检查边界，tile-aligned shape 检查 Hopper 高性能路径。

## 三个容易误读的点

- `1.10 TFLOP/次` 是一次 8192³ GEMM 的计算量；`TFLOP/s` 才是速度。
- `validation=not_checked` 表示该次 8192³ 性能运行没有执行完整 reference，不等于 kernel 已知错误；正确性证据来自独立小 shape 回归。
- BF16 v07/v08 是 CUTLASS Collective Builder kernel。它们展示生产级 kernel 的实例化与调参，不应冒充完全手写实现。
