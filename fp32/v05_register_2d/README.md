# FP32 v05 — 2D register tile and vectorized access

## 目标

每线程计算 `4×4` 个输出，`16×16` 线程 CTA 计算 `64×64` 输出 tile。每线程持有 16 个 FP32 accumulator。

完整 tile 上：

- 每线程使用一次 `float4` 加载 A tile；
- 每线程使用一次 `float4` 加载 B tile；
- 每个输出行使用一次 `float4` 写回 C；
- A/B shared tile 分别为 `64×16` 和 `16×64`。

非对齐边界使用逐元素加载/写回，保证教学 kernel 对任意 shape 正确。

## 复现

```bash
./build.sh
./run.sh --m 193 --n 521 --k 137 --warmup 2 --iters 5
./run.sh --m 8192 --n 8192 --k 8192 --warmup 10 --iters 20 --no-reference
./profile.sh basic
./profile.sh roofline
./profile.sh stalls
```

## 预期 NCU 变化

- FFMA 指令密度和 ILP 增加；
- global memory 指令数量减少；
- A/B 两侧的数据复用都提升；
- registers/thread 明显增加，occupancy 可能下降，但低 occupancy 不等于低性能。

## 下一步

v06 在相同计算 tile 上加入双缓冲/异步加载，尝试把下一 K tile 的数据搬运与当前 tile 的 FFMA 重叠。

