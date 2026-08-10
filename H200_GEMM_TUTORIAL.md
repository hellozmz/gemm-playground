# 从 naive 到 Hopper 高性能 GEMM：H200 可执行教程

本教程在 `h200_0471` 的 `zmz_dev_v2` 容器中实测，固定主 shape 为 `M=N=K=8192`。FP32 与 BF16 分成两条独立路线；每个版本有独立目录、源码、README、构建/运行/NCU 脚本、Git commit 和 profiled tag。

第一次阅读源码请严格按版本顺序，并配合 [`CODE_READING_GUIDE.md`](CODE_READING_GUIDE.md)：首次出现的 CUDA/CuTe/CUTLASS 概念在对应 `main.cu` 中详细解释，后续版本只注释新增优化，避免重复内容掩盖版本差异。

## 1. 为什么固定 8192³

一次 `M=N=K=8192` 的稠密 GEMM 包含约 `2MNK=1.10×10^12` 次浮点运算，即 1.10 TFLOP 的**计算量**（不是 TFLOP/s 性能）。矩阵维度同时满足 16/64/128 对齐，CTA 数量足以覆盖本机 H200 SXM 的 132 个已启用 SM，kernel 时间又足够长，能降低 launch overhead 和 event 量化误差。它适合展示峰值路线，但不代表小 M、skinny GEMM 或 LLM 全部 shape；这是本教程明确的范围边界。

数值合同：

- FP32：FP32 input/output，FP32 accumulation，CUDA Core 路线；
- BF16：BF16 input/output，FP32 accumulation，Tensor Core 路线；
- `alpha=1, beta=0`；
- 正确性 reference 按版本实现：FP32 v01–v06 与 BF16 v01–v03 使用 cuBLAS，BF16 v04–v06 使用 CPU，BF16 v07–v08 使用 CUTLASS device reference；
- 8192³ 正式性能与 cuBLAS/cuBLASLt 的同 shape、同 dtype/output 数值合同对比。

`reference` 用于判断结果正确；`baseline` 用于比较速度，两者不是同一个概念。BF16 v04–v08 的完整逐元素 reference 只在不超过 512³ 的教学 shape 上运行，因此其 8192³ 原始性能记录标记为 `validation=not_checked`，不能写成该次大 shape 已逐元素验证。

## 2. 进入实验环境

```bash
ssh h200_0471
docker exec -it zmz_dev_v2 tmux attach -t h200-gemm
```

tmux 窗口：`00-control`、`01-fp32`、`02-bf16`、`03-ncu`、`04-report`。重建会话：

```bash
cd /mnt/nvme1n1/ml_research/zmz/workspace/playground
./scripts/tmux/start.sh
./scripts/tmux/status.sh
```

固定依赖 CUTLASS v4.3.0，下载包 SHA256 为 `ecf6efa69e322477c2252d0e15db8b3e4244c17124b6320feb4a072b76fb1a1d`：

```bash
./scripts/setup_cutlass.sh
./scripts/capture_environment.sh
./scripts/ncu/check_access.sh
```

## 3. 每版固定实验循环

```text
提出一个瓶颈假设 → 实现单个主要动作 → 小 shape correctness
→ 8192³ CUDA event timing（记录 mean/median 的真实口径）→ Git code commit
→ NCU basic/roofline/stalls/full → Git result commit + annotated tag
→ 根据证据设计下一版
```

任意版本的标准命令：

```bash
./bf16/v08_scheduler_tuned/build.sh
M=256 N=256 K=256 ITERS=10 ./bf16/v08_scheduler_tuned/run.sh
M=8192 N=8192 K=8192 ITERS=20 ./bf16/v08_scheduler_tuned/run.sh
./bf16/v08_scheduler_tuned/profile.sh basic
./bf16/v08_scheduler_tuned/profile.sh roofline
./bf16/v08_scheduler_tuned/profile.sh stalls
./bf16/v08_scheduler_tuned/profile.sh full
```

NCU 公共脚本使用 `--launch-skip 10 --launch-count 1`，分别采集：

- `basic`：快速概览；
- `roofline`：SpeedOfLight、Roofline、Memory/Compute Workload；
- `stalls`：Scheduler、Warp State、Occupancy、Launch、Source Counters；
- `full`：关键教学证据和统一指标抽取。

所有 CMake target 都用 `-lineinfo` 保留 CUDA 源码行映射；公共 NCU 脚本同时使用
`--import-source yes`，将远程源码嵌入 `.ncu-rep`。因此报告复制到没有 GPU、也没有
远程绝对路径的 Mac 后，仍可在 Nsight Compute 的 `Source` 页面查看 CUDA Source、
PTX 和 SASS。只增加 `-lineinfo` 不足以保证离线报告包含源码。

完整重采不是临时 shell 循环。仓库提供固定入口：

```bash
# 前台执行：检查 14 个版本的 -lineinfo，依次构建、采集 full、最后验证
./scripts/ncu/capture_all_full.sh all

# 也可以只采一条路线
./scripts/ncu/capture_all_full.sh fp32
./scripts/ncu/capture_all_full.sh bf16

# 在可观察的 tmux 会话中执行
./scripts/tmux/capture_all_full.sh all
tmux attach -t ncu-source-recapture

# 不重新采集，只验证报告、CSV 和命令记录是否齐全
./scripts/ncu/verify_full_reports.sh all
```

默认情况下非 full 的 `.ncu-rep` 体积大而不进 Git；每个优化版本的 `8192³ full.ncu-rep`、完整 NCU command 和 raw CSV 进入 Git，采集参数由公共脚本与 profile mode 固定。重新导出 raw CSV：

```bash
ncu --import report.ncu-rep --csv --page raw > report.csv
```

## 4. FP32：CUDA Core 路线

| 版本 | 主要动作 | 8192³ TFLOP/s | 相对 cuBLASLt |
|---|---|---:|---:|
| v01 | 一线程一个 C 元素 | 0.982 | 1.9% |
| v02 | 修复线程映射，合并 B/C 访问 | 4.967 | 9.7% |
| v03 | A/B shared-memory tiling | 8.116 | 15.8% |
| v04 | 1D register tiling | 14.165 | 27.6% |
| v05 | 2D register tile + `float4` | 28.846 | 56.2% |
| v06 | async copy + double buffer | 34.234 | 66.7% |

学习顺序：先修正 global coalescing，再提高 CTA 内数据复用，随后把复用推进到 register，最后尝试用异步搬运覆盖 K-loop 延迟。不要先追 occupancy 数字：v06 active warps 低于 v03，但吞吐更高，说明 register/ILP 与数据复用的收益超过 occupancy 下降。

## 5. BF16：Hopper Tensor Core 路线

| 版本 | 主要动作 | 8192³ TFLOP/s | 相对 cuBLASLt |
|---|---|---:|---:|
| v01 | naive CUDA Core BF16 | 4.531 | 0.5% |
| v02 | shared-memory tile | 6.509 | 0.7% |
| v03 | warp-level WMMA | 28.349 | 3.2% |
| v04 | warpgroup WGMMA + 3-stage `cp.async` | 450.335 | 50.6% |
| v05 | TMA + WGMMA，3 stage | 661.655 | 74.3% |
| v06 | 4-stage pipeline | 364.657 | 41.0% |
| v07 | 切换到 CUTLASS ping-pong persistent kernel | 774.698 | 87.0% |
| v08 | CUTLASS kernel 上调优 raster=N、CTA swizzle=2 | 796.203 | 89.4% |

关键源码关系：

1. v03 先证明 Tensor Core 指令路径正确；
2. v04 用 128-thread warpgroup 和 `wgmma.mma_async`，显式 fence/commit/wait；
3. v05 用 TMA descriptor 和 transaction barrier 替代逐线程 `cp.async`；
4. v06 把 3 stage 增至 4 stage，却因 shared memory 从约 99 KiB 增至 132 KiB、active warps 从约 12.4% 降到 6.2% 而明显回退；
5. v07 不再是对 v06 手写主循环的单变量修改，而是使用 CUTLASS Collective Builder 实例化 `KernelTmaWarpSpecializedPingpong`；producer/consumer 分工和 persistent scheduler 把 Tensor pipe 提至约 94.5%；
6. v08 扫描 H/M/N × 1/2/4/8，N/2 最佳。完整表在 `results/sweeps/bf16-v08-raster-swizzle.csv`。

注意 v03→v04 不只是单条指令变化，还包含 warpgroup tile、pipeline 和布局变化，因此不能把 15.9× 全部归因于 WGMMA。v04→v05 的对照更接近 `cp.async`→TMA，但 cluster launch 也是伴随变量。v06→v07 还同时切换到 CUTLASS 生产级 mainloop、epilogue 和 scheduler，不能声称 2.12× 提升只来自 warp specialization。

## 6. 如何读 NCU，而不是只看一个百分比

先问四个问题：

1. 指令路径对吗？BF16 v01 Tensor pipe 为 0，v08 Tensor pipe 约 94.68%；
2. 算力还是数据供给受限？同时看 `sm__throughput`、DRAM throughput 和 roofline；
3. pipeline 是否因资源压力失效？比较 shared memory、register/thread、active warps 和 barrier stall；
4. NCU 真的选中了目标 kernel 吗？CUTLASS adapter 在 NCU 2025.2.1 显示为 `device_kernel`。错误过滤器会明确打印 `No kernels were profiled`，不可把空报告当证据。

统一指标表由脚本从 raw CSV 重建：

```bash
python3 scripts/collect_results.py
```

## 7. 库基线与最终效率

```bash
./baselines/cublas/build.sh
./baselines/cublas/run.sh --backend cublaslt --dtype fp32 --m 8192 --n 8192 --k 8192 --iters 20
./baselines/cublas/run.sh --backend cublaslt --dtype bf16 --m 8192 --n 8192 --k 8192 --iters 20
```

实测 cuBLASLt：FP32 51.317 TFLOP/s，BF16 890.179 TFLOP/s。手写 FP32 最佳 v06 达到 66.7%；手写/CuTe BF16 最佳 v05 达到 74.3%；CUTLASS Builder 实例化并调参后的 BF16 v08 达到 89.4%。后两者必须分开陈述，v08 不是完全手写 kernel。所有比值都是相对当前库基线的工程参考，不是硬件理论峰值利用率。

## 8. 重建图表

```bash
./scripts/setup_python.sh
./.venv/bin/python scripts/collect_results.py
./.venv/bin/python scripts/plot_progress.py
```

输出：`reports/figures/h200-gemm-progress.png`。图中保留 v06 负优化，不删除失败点。

## 9. 限制与下一轮实验

- 只固定了 8192³ 峰值 shape，尚未证明 skinny/LLM shape 泛化；
- v04/v05 的高性能路径要求 tile 对齐，边界 predicate 尚未进入主循环；
- 输出固定 BF16、`beta=0`，未评估 FP32 output 或 fused epilogue；
- NCU replay 会扰动程序内部多次计时，报告的性能使用独立 CUDA event run，NCU 只用于单 launch 指标；历史 FP32/v01–v06 与 BF16/v01–v03 记录为逐 launch median，BF16/v04–v08 和库基线记录为批量 launch mean，canonical CSV 用 `timing_statistic` 明示；
- 后续优先级：多 shape autotune、cluster shape/tile shape 搜索、边界路径、epilogue fusion、稳定时钟与多轮统计。

完整结论见 `reports/FINAL_REPORT.md`，网络资料筛选见 `reports/RESEARCH.md`。

最终小 shape 动态回归（14 个教学版本，其中 v07/v08 为 CUTLASS Builder kernel；另含 4 个库组合）：

```bash
./scripts/final_audit.sh
```
