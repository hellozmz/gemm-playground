# H200 GEMM 优化实验计划

## 目标

从可验证的 naive GEMM 开始，逐版本优化到 Hopper SM90a 的 TMA + WGMMA + warp-specialized/persistent 实现；每个版本独立进入 Git，使用统一的 NCU 流程采集数据，最后生成性能演进折线图和实验报告。

## 约束

- 目标 GPU：NVIDIA H200（Hopper，SM90a）。
- 主性能赛道：BF16 输入、FP32 累加、BF16 输出，`C = A @ B`，初期 `alpha=1, beta=0`。
- 教学前导赛道：FP32 CUDA Core，用于理解访存、分块和寄存器复用；不与 BF16 Tensor Core 版本连接成一条“加速比”曲线。
- 正确性基准：CPU reference（小尺寸）和 cuBLAS/cuBLASLt（正式尺寸）。
- 计时和 NCU 分离：CUDA Event 用于稳定性能数据，NCU 用于解释瓶颈。
- 当前开发机无 CUDA/H200，GPU 验证必须在 H200 环境执行。

## 阶段

- [x] 阶段 1：确认目标、工作区和硬件边界
- [x] 阶段 2：确定 dtype、shape、版本路线和数据格式
- [x] 阶段 3：建立可执行教程、NCU 规范和绘图规范
- [ ] 阶段 4：实现工程公共框架、reference 和 v00 naive（CURRENT）
- [ ] 阶段 5：完成 FP32 CUDA Core 教学版本 v01-v05
- [ ] 阶段 6：完成 BF16 Tensor Core/Hopper 版本 v06-v11
- [ ] 阶段 7：在 H200 上逐版本采集时间、NCU 与环境数据
- [ ] 阶段 8：调参、对照 cuBLASLt/CUTLASS，并冻结结果
- [ ] 阶段 9：生成图表和最终报告

## 版本里程碑

| 版本 | 主要变化 | 预期学习目标 |
|---|---|---|
| v00 | naive FP32，一线程一个 C 元素 | 建立正确性和最差基线 |
| v01 | 合并访存、修正线程到矩阵坐标映射 | 观察 global load efficiency |
| v02 | shared-memory block tiling | 提高数据复用和算术强度 |
| v03 | 1D register tiling | 增加单线程输出数量 |
| v04 | 2D register tiling + vectorized access | 提高 ILP、减少访存指令 |
| v05 | warp tiling + double buffering | 隐藏 load latency |
| v06 | BF16 `mma.sync` 基线 | 切换 Tensor Core 主赛道 |
| v07 | WGMMA baseline | 使用 Hopper warpgroup MMA |
| v08 | TMA load + swizzled shared memory | 降低地址生成和 bank conflict |
| v09 | 多级 TMA/WGMMA pipeline | 重叠数据搬运与计算 |
| v10 | warp specialization + cluster multicast | producer/consumer 与跨 CTA 复用 |
| v11 | persistent scheduler + autotune + epilogue | 逼近 cuBLASLt/CUTLASS |

## Git 规则

每个版本只引入一个可解释的主要优化动作，并至少包含：

1. kernel 和注册代码；
2. correctness 测试；
3. 对应结果 CSV 行；
4. NCU 摘要；
5. 版本说明。

提交建议：

```text
[v00] add naive fp32 GEMM baseline
[v01] coalesce global memory accesses
[v02] add shared-memory block tiling
...
[profile-v02] record H200 NCU metrics
```

代码提交和 H200 profiling 提交分开，避免把实现变化与测量环境变化混在一起。每个已测版本增加 annotated tag，例如 `h200-v02-profiled`。

## 待确认/待实测

- H200 形态：SXM/HGX 还是 NVL/PCIe。
- CUDA、driver、cuBLAS 和 NCU 版本。
- 是否具备锁定时钟/功耗的权限。
- 最终目标偏单一 `4096^3` 峰值，还是覆盖 LLM shape 的几何平均性能。

## 错误与阻塞记录

- 2026-08-08：本地为 macOS arm64，无 `nvcc`、`ncu`、`nvidia-smi`；不能伪造 H200 性能数据。

