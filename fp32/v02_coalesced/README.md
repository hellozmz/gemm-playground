# FP32 v02 — Coalesced global memory access

## 目标

只改变线程到输出矩阵坐标的映射，使同一 warp 沿 N 维访问连续的 B 和 C 元素。计算量、block `16×16`、每线程一个输出以及全局内存重复读取均与 v01 相同。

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

- C store 和 BT load 的 sectors/request 明显改善。
- DRAM/L2 transaction 数量下降，有效带宽提高。
- kernel 仍然因每个输出重复读取 A/BT 而受内存系统限制。

## 下一步

v03 让 CTA 合作把 A/BT tile 放入 shared memory，使每个全局加载元素在 CTA 中复用。
