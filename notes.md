# H200 GEMM 调研与设计记录

## 架构判断

H200 与 H100 同属 Hopper，GEMM 计算路径可复用 H100/SM90a 教程。H200 相比 H100 的突出变化是更大、更快的 HBM3e，因此必须同时测大方阵和较低算术强度/非方阵问题，不能只测一个 `4096 x 4096 x 4096`。

Hopper 高性能 GEMM 的最终构件是：

- WGMMA：warpgroup 级异步 Tensor Core MMA；
- TMA：异步多维 global/shared memory 搬运；
- swizzled shared-memory layout；
- multi-stage producer/consumer pipeline；
- warp specialization；
- thread-block cluster 和 TMA multicast；
- persistent/tile scheduler。

涉及 Hopper 架构特化指令的代码必须针对 `sm_90a` 编译。

## 推荐资料

1. NVIDIA Hopper Tuning Guide  
   <https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html>
2. CUDA Programming for NVIDIA H100s  
   <https://cudacourseh100.github.io/>
3. Outperforming cuBLAS on H100: a Worklog  
   <https://cudaforfun.substack.com/p/outperforming-cublas-on-h100-a-worklog>
4. Colfax WGMMA tutorial  
   <https://research.colfax-intl.com/cutlass-tutorial-wgmma-hopper/>
5. Colfax GEMM pipelining tutorial  
   <https://research.colfax-intl.com/cutlass-tutorial-design-of-a-gemm-kernel/>
6. CUTLASS CuTe Hopper WGMMA/TMA example  
   <https://github.com/NVIDIA/cutlass/blob/main/examples/cute/tutorial/hopper/wgmma_tma_sm90.cu>
7. Nsight Compute Profiling Guide  
   <https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html>
8. PJLAB CHIP playground task-1  
   <https://github.com/PJLAB-CHIP/playground/tree/main/task-1>

## Shape 选择

### Tier 0：开发正确性

- `128x128x128`
- `257x263x269`：刻意使用非整齐尺寸，验证边界处理
- `512x384x256`

这些尺寸不用于峰值结论。

### Tier 1：每次提交的快速性能回归

- `1024x1024x1024`
- `2048x2048x2048`
- `4096x4096x4096`：主展示 shape
- `8192x8192x8192`：大工作集和稳定态

### Tier 2：LLM 代表性 shape

先使用以下可解释的通用集合，之后再根据目标模型替换：

- prefill-like：`M=4096, N=4096, K=11008`
- projection：`M=4096, N=11008, K=4096`
- large projection：`M=8192, N=28672, K=8192`
- small-M inference：`M=128, N=4096, K=4096`
- GEMV 边界：`M=1, N=4096, K=4096`，单独报告，不期待普通 GEMM kernel 最优

### Tier 3：tile 边界/调度压力

- tile 整除、差 1、差半个 tile 的尺寸；
- skinny-M、skinny-N；
- K 小和 K 大；
- grid 不能整除 H200 SM 数量的 shape。

## dtype 选择

### 主赛道

```text
A: BF16
B: BF16
Accumulator: FP32
C: BF16
alpha=1, beta=0
```

这是 Hopper 训练/推理中有代表性的路径，也允许从 `mma.sync` 自然过渡到 WGMMA。

### 教学赛道

```text
A/B/C: FP32
Accumulator: FP32
```

用于 v00-v05，主要学习 CUDA Core GEMM 的访存与 tiling。切换到 BF16 Tensor Core 后重新归一化 baseline，图中用垂直分隔线标识，不能声称 v06 相对 v05 的全部提升来自单个优化动作。

### 后续赛道

FP16 和 FP8 等主流程稳定后再加入。FP8 涉及 scale、fast accumulation 和精度合同，不应混入第一轮。

## 公平 benchmark 原则

- 单独 warm-up，至少 10 次；正式 timing 迭代数使总测量时间足够长。
- 使用 CUDA Event；报告 median，并保留 p10/p90 或 min/max。
- 每次运行同时测自研 kernel、cuBLASLt 和 CUTLASS reference。
- 校验输出后再计时，计时区间不包含初始化和 host-device copy。
- 输出 `2*M*N*K / time`，并明确是否把 alpha/beta epilogue FLOPs 计入。
- 记录 GPU 名称、UUID、driver、CUDA、cuBLAS、NCU、Git SHA、时钟、功耗和温度。
- 不允许只挑选自研 kernel 获胜的尺寸；报告预先登记的完整 shape 集合。
- NCU replay 会改变运行条件，因此图表的 latency/TFLOP/s 来自 timing run，而不是 NCU duration。

## NCU 指标解释框架

第一遍使用 `--set basic` 和 roofline 判断大类；第二遍只采集与假设相关的 section。重点关注：

- SpeedOfLight / Roofline：计算或带宽上限；
- MemoryWorkloadAnalysis：DRAM/L2/L1/shared memory 流量；
- ComputeWorkloadAnalysis：CUDA Core/Tensor Core 利用率；
- SchedulerStats：eligible/issued warps；
- WarpStateStats：long/short scoreboard、wait、not selected；
- Occupancy：理论与实际 occupancy；
- LaunchStats：register、shared memory、block/cluster；
- SourceCounters：源码/SASS 对应和 spilling。

NCU 结论必须写成“证据 → 假设 → 下一版本动作”，而不是简单复制工具建议。

