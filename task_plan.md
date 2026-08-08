# H200 GEMM 交付与复现清单

## 已完成

- [x] 远端 `h200_0471`、容器 `zmz_dev_v2`、工作目录和 tmux 会话；
- [x] Git identity `hellozmz <407190054@qq.com>`；
- [x] 固定 CUTLASS v4.3.0 与 SHA256 下载校验；
- [x] 固定 FP32/BF16 数值合同与主 shape 8192³；
- [x] FP32 v01–v06 独立目录、正确性、timing、README、NCU 和 tags；
- [x] BF16 v01–v08 独立目录、正确性、timing、README、NCU 和 tags；
- [x] 保留 v06 四级流水负优化及解释证据；
- [x] cuBLAS/cuBLASLt FP32/BF16 library baseline；
- [x] v08 H/M/N × swizzle 1/2/4/8 的 12 点 sweep；
- [x] 自动汇总 `results/timings.csv` 与 `results/ncu_summary.csv`；
- [x] 自动生成性能折线图；
- [x] 网络资料调研、执行教程和最终报告。

## 一键重建派生产物

```bash
./scripts/setup_python.sh
./.venv/bin/python scripts/collect_results.py
./.venv/bin/python scripts/plot_progress.py
./scripts/final_audit.sh
```

## 完成边界

本轮目标是固定 8192³ 的教学型优化流程，已完成。多 shape 泛化、边界 predicate、融合 epilogue 与生产 autotune 被明确列为下一轮范围，不作为本轮已完成结论。
