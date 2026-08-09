# H200 GEMM Optimization Lab

目标：从 naive CUDA GEMM 出发，通过 Git 保留每个优化版本，使用 Nsight Compute 在 H200 上逐步分析，最终实现 Hopper TMA/WGMMA 高性能 kernel，并生成性能演进图和报告。

- [执行教程](H200_GEMM_TUTORIAL.md)
- [源码阅读与首次概念索引](CODE_READING_GUIDE.md)
- [最终报告](reports/FINAL_REPORT.md)
- [资料调研](reports/RESEARCH.md)
- [性能图](reports/figures/h200-gemm-progress.png)
- [任务与复现清单](task_plan.md)

已完成：FP32 v01–v06、BF16 v01–v08、每版 NCU、cuBLAS/cuBLASLt 基线、12 点 scheduler sweep、canonical CSV、折线图和报告。主 shape 为 8192³；手写 FP32 最佳 34.234 TFLOP/s，手写/CuTe BF16 最佳 661.655 TFLOP/s，CUTLASS Builder 教学终点 796.203 TFLOP/s。正确性状态与计时统计口径在 canonical CSV 中显式记录。
