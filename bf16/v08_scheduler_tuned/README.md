# BF16 v08 — persistent scheduler tuning

## 目标

保持 v07 的 CUTLASS Builder BF16 ping-pong warp-specialized kernel 不变，扫描 persistent tile scheduler 的两个运行时参数：

- raster order：heuristic、沿 M、沿 N；
- maximum CTA swizzle：1、2、4、8。

`sweep.sh` 固定在 8192³、每点 20 次，共产生 12 个原始数据点。最终 `run.sh` 和 `profile.sh` 只会在实测后固定最佳组合，避免凭经验挑参数。

本机实测最佳为 `raster=N, swizzle=2`：`1.37711 ms / 798.418 TFLOP/s`；`H/2` 为 798.232 TFLOP/s，差异很小；显式沿 M 只有约 574–621 TFLOP/s。`run.sh` 与 `profile.sh` 已固定 N/2，完整原始表位于 `results/sweeps/bf16-v08-raster-swizzle.csv`。

```bash
./build.sh
./sweep.sh
M=256 N=256 K=256 ITERS=10 ./run.sh
M=8192 N=8192 K=8192 ITERS=20 ./run.sh
./profile.sh basic
./profile.sh roofline
./profile.sh stalls
./profile.sh full
```

## 教学要点

调度参数不改变 FLOP 数和单 CTA 数学逻辑，却会改变 L2 局部性、cluster 映射与 SM 工作分配。正方形 GEMM 也不能假设 M/N raster 完全等价，必须在固定时钟/固定 shape 下实测并保留完整 sweep。

与 v07 相同，完整 CUTLASS device reference 只在不超过 512³ 时运行；8192³ 性能行使用 `validation=not_checked`。`796.203 TFLOP/s` 是 CUTLASS kernel 调参结果，不能标为完全自写算子的性能。
