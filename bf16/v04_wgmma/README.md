# BF16 v04 — Hopper WGMMA baseline

## 目标

从 warp-level WMMA 切换到 Hopper warpgroup `wgmma.mma_async`。本实现基于固定 CUTLASS v4.3.0 官方 `wgmma_sm90.cu`，保留其已验证的 descriptor、fence/arrive/commit/wait 顺序。

主要配置：

- CTA tile：`128×128×64`；
- 128-thread warpgroup；
- BF16×BF16→FP32 WGMMA `m64n64k16`；
- 3-stage shared-memory pipeline；
- `cp.async` global→shared；
- BF16 output；
- epilogue 显式执行 FP32→BF16 转换；CuTe 通用 `axpby` 不允许这里发生隐式窄化，首次编译错误与该修复会保留在日志中。

本版本采用 A `[M,K]`、B `[N,K]` 的 column-major NT 物理布局，以直接匹配 WGMMA MN-major shared layout。布局变化会在报告中单独标注，不能把 v03→v04 的全部差异归因于 WGMMA。

## 正确性

当前高性能路径要求 M/N 为 128 的倍数、K 为 64 的倍数。`256³` 会执行 CPU reference；任意边界/predicate 留到后续版本。

```bash
./build.sh
M=256 N=256 K=256 ./run.sh
M=8192 N=8192 K=8192 ./run.sh
./profile.sh basic
./profile.sh roofline
./profile.sh full
```

## 下一步

v05 将 cp.async 替换为 Hopper TMA descriptor load；v06 再系统调节 pipeline stages，使 TMA producer 与 WGMMA consumer 重叠。
