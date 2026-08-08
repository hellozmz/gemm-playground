# 从 Naive 到 Hopper 高性能 GEMM：H200 可执行实验教程

## 1. 最终产物

完成本教程后，仓库应包含：

- v00-v11 的可独立运行 kernel；
- 每个版本对应的 Git commit 和 H200 NCU 报告；
- correctness、timing、环境元数据和 profiler 摘要；
- 自研 kernel 与 cuBLASLt/CUTLASS 的对照；
- 性能演进折线图；
- 对每次性能变化的因果解释和最终报告。

“最优”定义为：对预先登记的 shape 集合，数值正确，且 BF16 主赛道的几何平均性能尽量逼近 cuBLASLt；固定 `4096^3` 的最佳结果作为单独展示，不能替代完整集合。

## 2. H200 环境准备

建议 Linux、CUDA 12.3 或更新版本，并确认：

```bash
nvidia-smi
nvcc --version
ncu --version
```

编译 Hopper 架构特化代码：

```bash
nvcc -O3 -std=c++17 -arch=sm_90a -lineinfo ...
```

`-lineinfo` 用于 NCU 源码关联。正式性能构建不要使用 `-G`。

运行前保存环境：

```bash
nvidia-smi -q > results/environment/nvidia-smi-q.txt
nvidia-smi --query-gpu=name,uuid,driver_version,pstate,temperature.gpu,power.draw,clocks.sm,clocks.mem --format=csv \
  > results/environment/gpu.csv
nvcc --version > results/environment/nvcc.txt
ncu --version > results/environment/ncu.txt
git rev-parse HEAD > results/environment/git-sha.txt
```

若有权限，固定 application clocks/power；若没有，至少记录实际时钟、温度和功耗，并随机化各版本的测量顺序。

## 3. 固定实验合同

### 3.1 主赛道

```text
BF16 A × BF16 B → FP32 accumulate → BF16 C
row-major A / column-major B / row-major C
alpha=1, beta=0
主展示：M=N=K=4096
```

最初选择 NT/TN 友好的物理布局是为了降低 WGMMA 教学复杂度。通用 layout、`beta != 0` 和融合 epilogue 放到后期。

### 3.2 必跑 shape

每个版本至少运行：

```text
correctness: 128x128x128, 257x263x269
regression: 1024^3, 2048^3, 4096^3, 8192^3
LLM: 4096x4096x11008, 4096x11008x4096, 128x4096x4096
```

### 3.3 正确性

- 小尺寸：CPU double/FP32 reference；
- 正式尺寸：cuBLASLt reference；
- BF16 使用混合绝对/相对容差，并报告 max abs、max rel、RMSE；
- 所有优化版本使用相同随机 seed 和输入分布；
- NaN/Inf、非整齐尺寸和对齐限制必须显式测试。

## 4. 逐版本实现

### v00：Naive FP32

一线程计算一个 `C[m,n]`，K 维串行累加。先保证边界检查和正确性。

NCU 问题：global load 是否合并？每个 C 元素重复加载了多少 A/B？主要 stall 是什么？

### v01：合并访存

调整线程到 `(m,n)` 的映射，让相邻线程访问连续 B/C 元素。只改变映射，不加入 shared memory。

成功证据：global sectors/request 改善，DRAM/L2 请求减少或带宽增加。

### v02：Shared-memory block tiling

每个 CTA 合作加载 A/B tile，每个 tile 在 CTA 内复用。先从 `32x32` 开始，再试 `64x64`。

成功证据：全局流量/FLOP 降低；检查 shared-memory bank conflict 和 barrier 开销。

### v03：1D register tiling

每线程计算多个连续输出，使一个 A 或 B 值被多个 FMA 复用。

成功证据：算术指令相对 load 增加；同时监控 register/thread 和 occupancy。

### v04：2D register tiling + vectorized access

每线程维护一个小的二维 accumulator tile，使用对齐的 `float4`/128-bit load。

成功证据：load/store 指令数减少、ILP 增加、无 misalignment；若 spilling 出现则回退 tile。

### v05：Warp tiling + double buffering

明确 block/warp/thread 三层 tile，使用双缓冲或异步 copy 重叠下一 K tile 的加载。

成功证据：long scoreboard 降低、eligible warps 改善。至此结束 FP32 教学赛道。

### v06：BF16 Tensor Core baseline

建立新的 BF16 baseline，使用 WMMA 或 `mma.sync`。这一版本与 v05 的 dtype/执行单元不同，图中必须分赛道。

成功证据：Tensor Core pipe 被使用；与同 dtype 的 cuBLASLt 比较。

### v07：Hopper WGMMA

将 MMA 改为 warpgroup 级 `wgmma.mma_async`，先做最简单、正确的 shared-memory operand 版本。

必须正确使用 descriptor、warpgroup fence、commit 和 wait。

### v08：TMA + swizzle

用 TMA descriptor 搬运多维 A/B tile，并选用与 WGMMA 兼容的 shared-memory swizzle。

成功证据：地址生成指令减少、shared bank conflict 受控、TMA transaction 正确。

### v09：多级流水线

构建 2/3/4 stage circular buffer，让 TMA producer 和 WGMMA consumer 重叠。调参时共享内存占用必须进入表格。

### v10：Warp specialization + cluster multicast

分离 load warpgroup 和 compute warpgroup；在适用 shape 上用 cluster multicast 复用 A 或 B tile。

成功证据：producer/consumer overlap 增强，L2/DRAM 重复流量下降。cluster 并非所有 shape 都获益，必须保留反例。

### v11：Persistent scheduler + autotune

加入 persistent tile scheduler，搜索 CTA tile、WGMMA N、pipeline stages、cluster shape、raster order 和 swizzle。最后再优化 epilogue。

## 5. 每个版本的固定循环

```text
实现单个优化动作
  → correctness
  → CUDA Event timing
  → basic NCU/roofline
  → 提出瓶颈假设
  → 针对性 NCU sections
  → 写 version note
  → Git commit
  → 下一版本
```

每个版本创建 `reports/versions/vNN.md`：

```markdown
# vNN

## Change
本版本唯一主要优化动作。

## Hypothesis
它为什么会更快，预计哪个指标改变。

## Correctness
误差和边界测试。

## Timing
主 shape 的 median ms / TFLOP/s / cuBLASLt ratio。

## NCU evidence
改变前后的关键指标。

## Interpretation
假设是否成立；性能下降也必须保留。

## Next action
下一版本只解决哪个问题。
```

## 6. NCU 采集策略

快速概览：

```bash
ncu --kernel-name regex:gemm \
    --launch-skip 10 --launch-count 1 \
    --set basic \
    --export results/ncu/v02_4096_basic \
    ./build/gemm_bench --version v02 --m 4096 --n 4096 --k 4096
```

Roofline 和负载分类：

```bash
ncu --kernel-name regex:gemm \
    --launch-skip 10 --launch-count 1 \
    --section SpeedOfLight \
    --section SpeedOfLight_RooflineChart \
    --section MemoryWorkloadAnalysis \
    --section ComputeWorkloadAnalysis \
    --export results/ncu/v02_4096_roofline \
    ./build/gemm_bench --version v02 --m 4096 --n 4096 --k 4096
```

调度和 stall：

```bash
ncu --kernel-name regex:gemm \
    --launch-skip 10 --launch-count 1 \
    --section SchedulerStats \
    --section WarpStateStats \
    --section Occupancy \
    --section LaunchStats \
    --section SourceCounters \
    --export results/ncu/v02_4096_stalls \
    ./build/gemm_bench --version v02 --m 4096 --n 4096 --k 4096
```

避免把所有版本都跑 `--set full`。只对关键转折版本保留完整报告，例如 v00、v02、v05、v07、v09、v11。

## 7. 结果数据格式

`results/timings.csv` 一行对应一次汇总：

```csv
timestamp,git_sha,gpu,version,track,dtype,m,n,k,median_ms,p10_ms,p90_ms,tflops,cublaslt_tflops,ratio_to_cublas,correct,max_abs,max_rel,optimization
2026-08-08T00:00:00Z,PLACEHOLDER,H200,v00,fp32,fp32,4096,4096,4096,,,,,,,false,,,naive
```

不要手工从 NCU GUI 抄大量数据。通过：

```bash
ncu --import report.ncu-rep --csv --page raw > report.csv
```

把选定指标归一化到 `results/ncu_summary.csv`。

## 8. 最终折线图

至少生成两张图：

1. FP32 v00-v05 和 BF16 v06-v11 分面展示 TFLOP/s；
2. BF16 v06-v11 的 `ratio_to_cublas`，主轴为比例，次要标注为优化动作。

图上每个点标注短动作，例如：

```text
v07 WGMMA
v08 +TMA/swizzle
v09 +3-stage pipeline
v10 +warp specialization
v11 +persistent/autotune
```

同图加入 cuBLASLt 水平基准线或 ratio=1.0 线。性能下降的版本不能删除；下降本身是报告的重要结论。

## 9. 报告结构

1. 摘要和最终性能；
2. H200 架构与理论预期；
3. 实验合同、环境和公平性；
4. FP32 教学赛道；
5. BF16 Hopper 主赛道；
6. 每步 NCU 证据；
7. 性能演进折线图；
8. cuBLASLt/CUTLASS 对比；
9. 失败实验和负结果；
10. 结论、局限和下一步。

