#!/usr/bin/env python3
"""从 canonical CSV 生成性能轨迹图；图中保留负优化和 CUTLASS 边界。"""
from __future__ import annotations
import argparse,csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def main():
 p=argparse.ArgumentParser();p.add_argument("--input",type=Path,default=Path("results/timings.csv"));p.add_argument("--output",type=Path,default=Path("reports/figures/h200-gemm-progress.png"));a=p.parse_args()
 with a.input.open(newline="") as f: rows=list(csv.DictReader(f))
 a.output.parent.mkdir(parents=True,exist_ok=True)
 plt.rcParams.update({"font.size":9,"axes.titleweight":"bold","figure.facecolor":"white"})
 fig,axs=plt.subplots(2,2,figsize=(15,9),gridspec_kw={"height_ratios":[2.2,1]},layout="constrained")
 colors={"fp32":"#2563a6","bf16":"#e46c0a"}
 for col,track in enumerate(("fp32","bf16")):
  rs=[r for r in rows if r["track"]==track]; xs=list(range(1,len(rs)+1)); ys=[float(r["tflops"]) for r in rs]; ratios=[100*float(r["ratio_to_cublas"]) for r in rs]
  ax=axs[0,col]; ax.plot(xs,ys,"o-",lw=2.3,color=colors[track]); ax.axhline(float(rs[0]["cublaslt_tflops"]),ls="--",lw=1.3,color="#555",label="cuBLASLt")
  if track == "bf16":
   # v07 起切换为 CUTLASS Builder kernel，用竖线避免把它误读为手写 v06 的单变量优化。
   ax.axvline(6.5, ls=":", lw=1.3, color="#7c3aed")
   ax.text(6.55, 0.03, "v07–v08: CUTLASS Builder", transform=ax.get_xaxis_transform(), fontsize=8, color="#6d28d9")
  offsets={
   ("bf16","v01"):(-18,12),("bf16","v02"):(0,22),("bf16","v03"):(16,10),
   ("bf16","v04"):(0,18),("bf16","v05"):(0,18),("bf16","v06"):(0,-42),
   ("bf16","v07"):(-18,18),("bf16","v08"):(10,20),
  }
  for x,y,r in zip(xs,ys,rs):
   label=f"{r['version']}  {y:.1f}\n{r['optimization']}"; dx,dy=offsets.get((track,r["version"]),(0,12))
   ax.annotate(label,(x,y),xytext=(dx,dy),textcoords="offset points",ha="center",va="bottom",fontsize=7.6,arrowprops=dict(arrowstyle="-",color="#999",lw=.6))
  ax.set_title(f"{track.upper()} optimization trajectory — 8192³");ax.set_ylabel("TFLOP/s");ax.set_xticks(xs,[r["version"] for r in rs]);ax.grid(axis="y",alpha=.25);ax.legend(loc="upper left")
  bx=axs[1,col]; bars=bx.bar(xs,ratios,color=colors[track],alpha=.82);bx.axhline(100,ls="--",lw=1.2,color="#555");bx.set_ylim(0,110);bx.set_ylabel("% of cuBLASLt");bx.set_xticks(xs,[r["version"] for r in rs]);bx.grid(axis="y",alpha=.2)
  for b,v in zip(bars,ratios): bx.text(b.get_x()+b.get_width()/2,v+2,f"{v:.1f}%",ha="center",fontsize=8)
 fig.suptitle("NVIDIA H200 GEMM: from naive kernels to Hopper scheduling",fontsize=15,fontweight="bold")
 fig.savefig(a.output,dpi=200); print(a.output)
if __name__=="__main__": main()
