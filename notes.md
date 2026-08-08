# 实验设计与决策日志

- H200 与 H100 同属 Hopper/SM90a；高性能路线采用 WGMMA、TMA、pipeline、warp specialization 和 persistent scheduler。
- 主 shape 从早期草案的 4096³ 固定为 8192³，以增加 CTA 数、工作集和 event timing 稳定性。
- FP32 CUDA Core 与 BF16 Tensor Core 分开画图，不把 dtype/执行单元切换伪装成单一优化动作。
- CUTLASS 通过 v4.3.0 tarball + SHA256 固定，因为远端 Git submodule clone 曾因网络中断失败。
- v06 四级 pipeline 是真实负结果；保留代码、NCU 和 tag。
- v08 选择 N/2 是基于完整 12 点 sweep，而非经验参数。
- NCU replay 下程序内部多 launch 平均值会被 replay 扰动；吞吐数字只取独立 event timing，NCU 用于解释。
- 完整资料清单见 `reports/RESEARCH.md`；结果解释见 `reports/FINAL_REPORT.md`。
