# FP32 v06 — Async copy and double buffering

## 目标

保持 v05 的 CTA/thread/register tile 不变，为 A/B shared memory 各分配两个 stage。计算当前 K tile 时，使用 `__pipeline_memcpy_async` 把下一 tile 从 global memory 搬入另一 stage。

主循环：

```text
async preload stage 0
wait stage 0
for each K tile:
  async prefetch next tile into alternate stage
  compute current stage
  wait next stage
  swap stage
```

完整且 16-byte 对齐的 tile 使用异步 128-bit copy；边界 tile 使用标量零填充，保证任意 shape 正确。

## 复现

```bash
./build.sh
./run.sh --m 193 --n 521 --k 137 --warmup 2 --iters 5
./run.sh --m 8192 --n 8192 --k 8192 --warmup 10 --iters 20 --no-reference
./profile.sh basic
./profile.sh roofline
./profile.sh full
```

## 预期 NCU 变化

- global-load long scoreboard 降低；
- `LDGSTS`/异步 copy 指令出现；
- shared memory 占用翻倍，可能减少 active CTA；
- 若计算阶段已经足以隐藏 load latency，双缓冲可能收益很小甚至退化，结果仍须保留。

## FP32 主线结论

该版本结束 CUDA Core FP32 教学主线。后续 BF16 主线会重新从 naive 开始，再依次进入 Tensor Core、WGMMA、TMA 和 warp specialization。

