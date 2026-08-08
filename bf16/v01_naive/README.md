# BF16 v01 — Naive CUDA Core baseline

## 目标

建立 BF16 主线的正确性与最低性能基线：一线程计算一个输出，BF16 A/B 在寄存器中转换为 FP32，K 维使用普通 FP32 FFMA 累加，最后舍入为 BF16 输出。

本版本已经使用沿 N 维的合并访存，避免重复演示 FP32 v01→v02 的坐标映射问题；它不使用 Tensor Core。

## 数值合同

```text
A/B: BF16
accumulator: FP32
C: BF16
alpha=1, beta=0
```

参考结果由 `cublasGemmEx` 使用同样的数据类型和 FP32 compute 生成。

## 复现

```bash
./build.sh
./run.sh --m 193 --n 521 --k 137 --warmup 2 --iters 5
./run.sh --m 8192 --n 8192 --k 8192 --warmup 10 --iters 20 --no-reference
./profile.sh basic
./profile.sh roofline
./profile.sh full
```

## 下一步

v02 使用 BF16 shared-memory tiling，在仍使用 CUDA Core FP32 FFMA 的前提下减少全局内存重复读取；v03 才切换 Tensor Core。

