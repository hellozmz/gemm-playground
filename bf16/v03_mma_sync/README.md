# BF16 v03 — WMMA Tensor Core baseline

## 目标

首次把计算从 CUDA Core 标量 FFMA 切换到 Tensor Core。每个 warp 使用 `wmma::m16n16k16`，4 个 warp 的 CTA 计算 `32×32` 输出 tile。

```text
A/B: BF16 fragments
MMA accumulator: FP32 fragment
C: BF16（FP32 accumulator store 后转换）
```

M/N/K 均为 16 的倍数时走 WMMA kernel；其他 shape 走独立标量边界 kernel。这样避免把 predicate/padding 复杂性混入第一个 Tensor Core 示例。

## 复现

```bash
./build.sh
./run.sh --m 193 --n 521 --k 137 --warmup 2 --iters 5
./run.sh --m 8192 --n 8192 --k 8192 --warmup 10 --iters 50 --no-reference
./profile.sh basic
./profile.sh roofline
./profile.sh full
```

## 预期 NCU 变化

- HMMA/Tensor pipe 首次出现；
- TFLOP/s 相对 CUDA Core v02 大幅提升；
- 当前每个 warp 独立从 global memory 取 fragment，没有 CTA 级 tile 复用和异步 pipeline，Tensor Core 仍会等待数据。

## 下一步

v04 切换 Hopper warpgroup `wgmma.mma_async`，为后续 TMA 和 warp specialization 建立计算核心。

