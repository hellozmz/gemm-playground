# FP32 v04 — 1D register blocking

## 目标

每线程使用 4 个 FP32 accumulator，计算同一 N 列上的 4 个 C 元素。CTA 仍有 `16×16=256` 个线程，但输出 tile 从 `16×16` 扩展为 `64×16`。

相对 v03 的唯一主要变化是 thread-level M tile `TM=4`：

- A shared tile：`64×16`；
- B shared tile：`16×16`；
- 每个 B 元素最多供 64 个输出行复用；
- 每个线程在一次 B shared load 后执行 4 条独立 FFMA。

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

- FFMA instruction-level parallelism 提高；
- B global/shared load 的复用率提高；
- 每个输出承担的 barrier 成本下降；
- registers/thread 上升，需确认 occupancy 没有成为主要限制。

## 下一步

v05 将线程 tile 扩展为二维 accumulator，并加入 128-bit vectorized global access，使 A、B 两侧都得到更高复用。

