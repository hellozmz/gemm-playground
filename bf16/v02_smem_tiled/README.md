# BF16 v02 — Shared-memory tiling on CUDA Cores

## 目标

保持 BF16 输入、FP32 CUDA Core 累加、一线程一个输出，只加入 `16×16` shared-memory K tile。每个 A/B 元素由 CTA 从 global memory 加载一次并最多复用 16 次。

shared memory 保存 BF16，FFMA 前才转换到 FP32，因此 shared-memory 容量和流量也符合 BF16 主线。

## 复现

```bash
./build.sh
./run.sh --m 193 --n 521 --k 137 --warmup 2 --iters 5
./run.sh --m 8192 --n 8192 --k 8192 --warmup 10 --iters 20 --no-reference
./profile.sh basic
./profile.sh roofline
./profile.sh stalls
```

## 下一步

v03 使用 WMMA `m16n16k16` BF16 Tensor Core，把计算执行单元从 CUDA Core 切换到 Tensor Core。

