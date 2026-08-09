# v1.2 一致性审计与修复记录

审计对象：`h200_0471` / `zmz_dev_v2` / NVIDIA H200 141 GB SXM（700 W），仓库主 shape 为 `8192³`。

## 已确认并修复的问题

1. **Reference 描述与代码不一致**：旧文档笼统写成“CPU/CUTLASS reference”。实际 FP32 v01–v06、BF16 v01–v03 使用 cuBLAS，BF16 v04–v06 使用 CPU，BF16 v07–v08 使用 CUTLASS device reference。教程与报告已按版本改写。
2. **大 shape 正确性状态误报**：BF16 v04–v08 在 8192³ 跳过 reference，却输出 `correct=true,max_abs=0`。代码和历史 CSV 现改为 `validation=not_checked,max_abs=nan`；小 shape 动态回归仍必须实际通过才能返回 0。
3. **计时统计标签错误**：BF16 v04–v08 与库基线测量批量 launch 的平均值，却使用 `median_ms` 列名。现改为 `avg_ms`；canonical CSV 统一为 `time_ms + timing_statistic`，保留历史数值而不伪造重测结果。
4. **“自写最佳”归属错误**：v07/v08 直接使用 CUTLASS Collective Builder 生成 Hopper persistent kernel。报告现区分手写/CuTe BF16 最佳 v05（661.655 TFLOP/s，cuBLASLt 的 74.3%）和 CUTLASS Builder 教学终点 v08（796.203 TFLOP/s，89.4%）。
5. **优化归因过度**：v06→v07 同时更换 mainloop、epilogue、pipeline 和 scheduler，不能把 2.12× 全归因于 warp specialization。教程、版本 README 和最终报告已加入伴随变量说明。
6. **8192³ 单位含糊**：改为 `2MNK=1.10×10^12 FLOP` 的单次计算量，明确它不是 `TFLOP/s`。
7. **H200 SM 数口径**：144 SM 是完整 GH100 设计；本机 H200 SXM SKU 启用 132 SM。教程现明确写“本机已启用 SM”。
8. **NCU 命令记录表述过度**：历史 `.command.txt` 保存的是 target command，完整 NCU 采集参数由 `scripts/ncu/profile.sh` 和 mode 固定。文档已采用准确称呼。
9. **测量提交来源被报告重建污染**：旧收集脚本默认写入当前 `HEAD`，重画图时会把历史性能错误归到文档提交。脚本现默认保留实际测量提交 `789330d`，新测量必须用 `--git-sha` 显式指定来源。

## 保留但明确披露的实验限制

- 结果只证明主 shape `8192³` 的峰值路线，不代表 skinny/LLM shape 泛化。
- BF16 v04–v06 的主循环要求 tile 对齐；小 shape 回归选择受支持 shape，边界 predication 仍属于后续工作。
- NCU replay 数据只用于单 launch 架构指标，不能替代独立 CUDA event 性能计时。
- 历史数据同时存在 mean 和 median；本次不把旧数据重新包装成同一种统计量，比较时必须查看 `timing_statistic`。
