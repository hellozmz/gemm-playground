# H200 GEMM Optimization Lab

目标：从 naive CUDA GEMM 出发，通过 Git 保留每个优化版本，使用 Nsight Compute 在 H200 上逐步分析，最终实现 Hopper TMA/WGMMA 高性能 kernel，并生成性能演进图和报告。

- [执行教程](H200_GEMM_TUTORIAL.md)
- [最终报告](reports/FINAL_REPORT.md)
- [资料调研](reports/RESEARCH.md)
- [性能图](reports/figures/h200-gemm-progress.png)
- [任务与复现清单](task_plan.md)

已完成：FP32 v01–v06、BF16 v01–v08、每版 NCU、cuBLAS/cuBLASLt 基线、12 点 scheduler sweep、canonical CSV、折线图和报告。主 shape 为 8192³；最佳 FP32 34.234 TFLOP/s，最佳 BF16 796.203 TFLOP/s。
