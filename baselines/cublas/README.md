# cuBLAS / cuBLASLt reference baseline

使用和教程版本相同的固定 `M=N=K=8192` 与 CUDA event device timing。支持：

```bash
./build.sh
./run.sh --backend cublas --dtype fp32 --m 256 --n 256 --k 256 --iters 10
./run.sh --backend cublaslt --dtype fp32 --m 8192 --n 8192 --k 8192 --iters 20
./run.sh --backend cublas --dtype bf16 --m 8192 --n 8192 --k 8192 --iters 20
./run.sh --backend cublaslt --dtype bf16 --m 8192 --n 8192 --k 8192 --iters 20
```

- FP32：FP32 input/output、FP32 accumulate；
- BF16：BF16 input/output、FP32 accumulate；
- column-major `C[M,N] = A[M,K] × B[K,N]`；
- 小于等于 256³ 时运行 CPU reference；
- cuBLASLt heuristic workspace 固定为 64 MiB，选择返回的首个算法。

库基线用于判断自定义 kernel 距离生产级实现还有多远，不纳入“自写优化版本”的代码贡献归因。
