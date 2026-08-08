# FP32 v03 — Shared-memory tiling

## 目标

保持 v02 的合并访存映射、`16×16` CTA 和“一线程一个输出”不变，只将 K 维切成 16 元素的 tile。CTA 协作把 A/B tile 加载到 shared memory，每个元素在 CTA 内最多复用 16 次。

## 核心结构

```text
for each K tile:
  cooperative global → shared load
  __syncthreads()
  16 FFMA from shared memory
  __syncthreads()
store one C element
```

边界 tile 用零填充，支持任意 M/N/K。

## 复现

```bash
./build.sh
./run.sh --m 256 --n 256 --k 256 --warmup 2 --iters 5
./run.sh --m 257 --n 263 --k 269 --warmup 2 --iters 5
./run.sh --m 8192 --n 8192 --k 8192 --warmup 10 --iters 20 --no-reference
./profile.sh basic
./profile.sh roofline
./profile.sh stalls
```

## 预期 NCU 变化

- DRAM/L2 bytes per FLOP 显著下降。
- 算术强度和 FP32 pipe 利用率提高。
- shared-memory traffic 与 barrier stall 出现，成为下一阶段要优化的新成本。

## 下一步

v04 使用 register blocking，让每个线程计算多个输出，在更大的 CTA tile 中进一步复用 shared-memory 数据，并减少每个结果承担的同步成本。

