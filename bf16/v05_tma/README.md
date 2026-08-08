# BF16 v05 — TMA + WGMMA

## 目标

在 v04 WGMMA 基础上，将 global→shared 的 `cp.async` 搬运替换为 Hopper Tensor Memory Accelerator（TMA）。本实现基于固定 CUTLASS v4.3.0 官方 `wgmma_tma_sm90.cu`，保留 descriptor、transaction barrier 与 cluster launch 的标准顺序。

主要配置：

- CTA tile：`128×128×64`；
- 128-thread warpgroup；
- BF16×BF16→FP32 WGMMA `m64n64k16`；
- 3-stage shared-memory pipeline；
- TMA global→shared，单线程发起整块异步传输；
- producer transaction barrier 与 consumer MMA barrier；
- `2×1×1` thread-block cluster launch；
- BF16 output；
- epilogue 显式执行 FP32→BF16 转换，与 v04 保持一致。

本版本继续采用 A `[M,K]`、B `[N,K]` 的 column-major NT 物理布局，以直接匹配 WGMMA MN-major shared layout。因此 v04→v05 的核心对照变量是 `cp.async` 与 TMA；cluster launch 是同时引入的伴随变量，会在报告中单列。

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

构建显式启用 `--expt-relaxed-constexpr`，这是 CUTLASS 在 host 侧构造 TMA descriptor 时需要的 NVCC 语义；缺少它通常只产生大量 warning，但会污染构建日志。

## 下一步

v06 将系统扫描 pipeline stage 数并用 NCU 判断等待时间与占用率的平衡；后续再引入 warp specialization。
