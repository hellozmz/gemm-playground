# FP32 v01 — Naive baseline

## 目标

建立严格 FP32 GEMM 的正确性、计时和 NCU 最低基线。每个线程计算一个 `C[m,n]`，K 维串行累加，不使用 shared memory 或寄存器分块。

本版本故意让 `threadIdx.x` 映射到 M：同一 warp 写入相隔 N 个元素的 C，并以大步长读取 A，用于在 v02 中清晰观察合并访存带来的变化。

## 复现

```bash
./build.sh
./run.sh --m 256 --n 256 --k 256 --warmup 2 --iters 5
./run.sh --m 8192 --n 8192 --k 8192 --warmup 10 --iters 20
./profile.sh basic
./profile.sh roofline
./profile.sh stalls
```

矩阵物理存储为 A `[M,K]` row-major、B-transposed `[N,K]` row-major、C `[M,N]` row-major；数学语义仍为 `C=A×B`。

## 分析假设

- Global load/store transaction 效率差。
- 相邻线程访问 A/C 的地址跨度大。
- 同一个 A/B 元素在不同线程间被重复从全局内存读取。
- 性能远低于 cuBLAS SGEMM。

## 下一步

v02 只交换线程到 M/N 的映射，让 warp 沿 N 维连续访问 B 和 C，不引入 shared memory，从而隔离 coalescing 的收益。

