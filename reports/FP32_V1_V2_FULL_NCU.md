# FP32 v01/v02 完整 NCU 报告

## 采集合同

- 设备：H200（GH100，132 SM），容器 `zmz_dev_v2`。
- Nsight Compute：2025.2.1。
- Shape：`M=N=K=8192`，FP32 input/output/accumulation。
- 两版均使用 `--set full --import-source yes`，没有换成低开销 section，也没有缩小 shape；CUDA target 使用 `-lineinfo`。
- `--launch-skip 10 --launch-count 1`：跳过 10 次预热，只分析第 11 次目标 kernel。
- v01 kernel filter：`regex:gemm_fp32_v01`；v02：`regex:gemm_fp32_v02`。
- 重新采集时间（H200 主机本地时间）：2026-08-10 12:48–12:49；每个 kernel 38 passes，最终退出码 0。

## 可视化报告

| 版本 | GUI 报告 | Raw CSV | 完整命令 |
|---|---|---|---|
| v01 naive | [`full.ncu-rep`](../results/ncu/fp32/v01_naive/8192x8192x8192/full.ncu-rep) | [`full.csv`](../results/ncu/fp32/v01_naive/8192x8192x8192/full.csv) | [`full.command.txt`](../results/ncu/fp32/v01_naive/8192x8192x8192/full.command.txt) |
| v02 coalesced | [`full.ncu-rep`](../results/ncu/fp32/v02_coalesced/8192x8192x8192/full.ncu-rep) | [`full.csv`](../results/ncu/fp32/v02_coalesced/8192x8192x8192/full.csv) | [`full.command.txt`](../results/ncu/fp32/v02_coalesced/8192x8192x8192/full.command.txt) |

SHA256：

```text
60e4d01fe48e9c68f10aed8772cf15fb18b24595db6edfd924e50498e77131ee  v01/full.ncu-rep
9952d84f6b3b29d687329e40ee985788e3f7b5841e49f7a2f7975a1d04128626  v02/full.ncu-rep
```

在 macOS 上无需 NVIDIA GPU，安装 Nsight Compute GUI 后直接打开两个 `.ncu-rep`，将 v01 设为 baseline，再查看 v02。报告嵌入了远程 CUDA 源码，并包含 GPU Speed Of Light、Roofline、Compute/Memory Workload Analysis、Scheduler/Warp State、Instruction/Launch Statistics、Occupancy 和 Source Counters。

## 如何解释采集输出

NCU 下程序自己打印的 kernel 时间受到 profiler replay、计数器采集和状态保存影响，不用于更新正式 TFLOP/s；正式性能仍以不挂 profiler 的 CUDA event benchmark 为准。此次 full 采集有 6 个 `ctc__rx/tx_bytes_data_user` 指标在当前 H200/驱动组合上不可访问，NCU 明确跳过这些互连指标，其余 full sections 成功生成。

v01 的 Memory Workload Analysis 直接报告跨线程步长访问：global load 每线程平均只利用每个 32-byte sector 中约 4.2 bytes，global store 约 8.0 bytes；Source Counters 报告约 71% sectors 为 uncoalesced excessive sectors。比较 v02 时应重点观察这些指标、L1/TEX 吞吐、sectors/request、warp long-scoreboard stall，以及 kernel duration 的变化。
