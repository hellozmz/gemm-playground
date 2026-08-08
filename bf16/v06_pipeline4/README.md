# BF16 v06 — 四级 TMA/WGMMA pipeline

## 目标

严格控制变量地比较 pipeline 深度：保持 v05 的 `128×128×64` CTA tile、WGMMA、TMA、`2×1×1` cluster、布局与 epilogue 不变，仅将 K 方向环形 shared-memory buffer 从 3 stage 增加到 4 stage。

更深流水允许 TMA 更早预取，但每个 CTA 的 A/B shared memory 从约 96 KiB 增至约 128 KiB，可能降低 occupancy。因此这一版不预设一定更快，结果由 steady-state timing 与 NCU 的 barrier stall、shared memory、occupancy 决定。

```bash
./build.sh
M=256 N=256 K=256 ./run.sh
M=8192 N=8192 K=8192 ./run.sh
./profile.sh basic
./profile.sh roofline
./profile.sh stalls
./profile.sh full
```

## 判定与下一步

- 若吞吐提升且 barrier wait 下降：保留 4 stage 进入 warp specialization；
- 若吞吐回退或 occupancy 成为瓶颈：将 3 stage 作为后续基线，并把 v06 保留为真实的失败实验；
- v07 将 producer 与 consumer 分配给不同 warp role，减少控制流与同步干扰。
