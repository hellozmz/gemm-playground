# H200 GEMM 优化实验报告

## 摘要

在 NVIDIA H200、CUDA 12.9、NCU 2025.2.1 上固定 `8192³`，完成 6 个 FP32 CUDA Core 版本和 8 个 BF16 Hopper 版本。FP32 从 0.982 提升到 34.234 TFLOP/s（34.9×，cuBLASLt 的 66.7%）；BF16 从 4.531 提升到 796.203 TFLOP/s（175.7×，cuBLASLt 的 89.4%）。所有版本均独立构建、运行、profile，并以 code commit、result commit 和 annotated tag 留痕。

![H200 GEMM 性能演进](figures/h200-gemm-progress.png)

## 实验合同

- GPU：NVIDIA H200，单卡 GPU 0；
- 主 shape：`M=N=K=8192`；
- FP32：FP32 input/output/accumulate；
- BF16：BF16 input/output、FP32 accumulate；
- steady-state CUDA event timing；
- correctness：小 shape CPU/CUTLASS reference；
- reference：cuBLAS 与 cuBLASLt 同 shape、同 dtype/output；
- NCU 与性能计时分开，避免 replay 后的内部平均值冒充真实性能。

## 结果

| Track | Naive | Best custom | cuBLASLt | Custom / library | Speedup |
|---|---:|---:|---:|---:|---:|
| FP32 | 0.982 | 34.234 | 51.317 | 66.7% | 34.9× |
| BF16 | 4.531 | 796.203 | 890.179 | 89.4% | 175.7× |

### FP32 结论

coalescing 带来首个 5× 跃升；shared-memory 与 register tiling 逐级增加数据复用；2D register tile/`float4` 把性能从 14.2 推到 28.8 TFLOP/s；async double buffer 最终达到 34.2。NCU 对照中 v03 active warps 约 99.8%、v06 约 37.3%，但后者吞吐高 4.2×，再次说明 occupancy 不是独立优化目标。

### BF16 结论

WMMA v03 只达到 28.3 TFLOP/s；WGMMA v04 进入 warpgroup 异步主循环后达到 450.3；TMA v05 达到 661.7。v06 的四级流水是关键反例：shared memory 从约 99 KiB/CTA 增到 132 KiB/CTA，active warps 从约 12.4% 降到 6.2%，吞吐回退到 364.7。回到三阶段并引入 ping-pong warp specialization 后，v07 达 774.7；v08 的 N/2 scheduler 配置稳定在 796.2。

NCU full 指标显示 v08：

- SM throughput：94.68%；
- Tensor pipe active（elapsed）：94.68%；
- BF16→FP32 HGMMA ops path：94.68%；
- DRAM throughput：36.08%；
- 168 registers/thread；
- 216.064 KiB allocated shared memory/block（包含 mainloop/epilogue collective storage）。

这支持“最终内核主要受 Tensor pipe ceiling 限制，而非 DRAM 饱和”的判断。它是基于 NCU 指标的推断，不等同于理论峰值证明。

## 调度 sweep

12 点 sweep 中 N/2 为 798.418 TFLOP/s，H/2 为 798.232；沿 M 仅 574–621。固定 N/2 后独立复测为 796.203，差异 0.28%。这表明 scheduler 对 L2 locality 的影响可重复，同时也提醒不要从单次最优点推断过高精度。

## 失败与排障记录

1. FP32 v02 初始 B layout 与线程映射不匹配，修复布局后 coalescing 收益才出现；
2. 非对称 shape 揭示 grid M/N 次序错误，因此加入 193×521×137 和 257×263×269；
3. CUTLASS Git submodule 网络克隆失败，改用固定 v4.3.0 tarball + SHA256；
4. WGMMA FP32 accumulator 不能通过通用 `axpby` 隐式窄化到 BF16，改为显式 epilogue conversion；
5. v06 更深 pipeline 反而显著回退；
6. CUTLASS kernel 在 NCU 中显示为 `device_kernel`，错误模板名过滤会得到空报告；
7. 跨 SSH/tmux 内联 shell sweep 的变量被提前展开，改为版本内独立 `sweep.sh`。

## 可复现性审计

- Git identity：`hellozmz <407190054@qq.com>`；
- CUTLASS 版本和 checksum 已固定；
- 每版拥有 build/run/profile/README；
- NCU command 与 raw CSV 已跟踪，二进制 `.ncu-rep` 有意忽略；
- `scripts/collect_results.py` 从原始结果重建 canonical CSV；
- `scripts/plot_progress.py` 从 canonical CSV 重建图；
- tmux 会话保留，便于查看历史窗口；
- 仓库不声称 8192³ 结果自动泛化到其他 shape。

## 下一步

若目标从“教学版峰值 GEMM”升级为生产算子，优先加入：多 shape/多 layout autotune、非整齐边界 predication、FP32 output 与 fused epilogue、cluster/tile 搜索、固定 clocks 后的多轮统计与置信区间，以及 LLM M/N/K shape 的几何平均评分。
