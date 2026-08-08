# Reports

- `versions/vNN.md`：每个优化版本的假设、正确性、timing、NCU 证据和下一步。
- `figures/progress.png`：由 `scripts/plot_progress.py` 从 `results/timings.csv` 生成。
- `final_report.md`：H200 实测完成后撰写的最终报告。

生成主 shape 图：

```bash
python3 -m pip install -r requirements.txt
python3 scripts/plot_progress.py --m 4096 --n 4096 --k 4096
```

