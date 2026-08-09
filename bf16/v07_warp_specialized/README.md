# BF16 v07 — ping-pong warp specialization

## 目标

从 v05/v06 的手工 CuTe 主循环切换为 CUTLASS 3.x Collective Builder 生成的 Hopper persistent warp-specialized 内核。它是“如何选择和实例化生产级 CUTLASS kernel”的教学版本，不是完全手写 kernel，也不是相对 v06 的单变量实验。显式选择：

- `KernelTmaWarpSpecializedPingpong` mainloop；
- `TmaWarpSpecialized` epilogue；
- BF16×BF16→FP32 accumulation，BF16 output；
- `128×128×64` CTA tile 与 `2×1×1` cluster，和 v05 的宏观 tile 保持一致；
- 自动 stage carve-out，给 TMA epilogue 预留 shared memory；
- persistent tile scheduler，producer warp 负责 TMA，两个 consumer warpgroup 以 ping-pong 方式执行 WGMMA。

源码基于固定 CUTLASS v4.3.0 的 `examples/48_hopper_warp_specialized_gemm`，但 dtype、tile、cluster 和 schedule 均在本文件中显式固定，避免版本升级后 `Auto` 策略悄然改变。

## 运行与正确性

```bash
./build.sh
M=256 N=256 K=256 ITERS=10 ./run.sh
M=8192 N=8192 K=8192 ITERS=20 ./run.sh
./profile.sh basic
./profile.sh roofline
./profile.sh stalls
./profile.sh full
```

`256³` 运行 CUTLASS device reference 并执行逐元素相等检查；8192³ 不重复运行 reference，以免把参考内核混入 steady-state 计时和 NCU kernel selection。因此大 shape 输出为 `validation=not_checked`，而不是虚构 `correct=true`；版本正确性证据来自独立的 256³ 回归。

在 NCU 2025.2.1 中，这个 CUTLASS adapter 的可见 kernel 名是 `device_kernel`。若用 C++ 模板名 `cutlass::Kernel` 过滤，NCU 会列出 available kernels 但报告 `No kernels were profiled`；`profile.sh` 已使用实测名称并配合 `--launch-skip 10 --launch-count 1`。

注意：v07 使用 CUTLASS 标准 A row-major、B/C column-major 表达；v05 使用 CuTe 的等价 NT 物理表达。报告会把框架级 kernel/epilogue/scheduler 变化作为一个组合优化节点，不声称这是单行代码的纯变量实验。

## 下一步

v08 扫描 raster order 与 CTA swizzle，并与 cuBLAS/cuBLASLt 基线比较；只有稳定、可解释的最佳配置才作为最终 BF16 教学终点。
