#!/usr/bin/env python3
"""从受 Git 跟踪的原始 CSV 重建 canonical timing 与精选 NCU 指标表。

教学原则：不手抄性能、不把 mean 冒充 median，也不把未运行 reference 写成正确。
"""
from __future__ import annotations
import argparse, csv, re, subprocess
from pathlib import Path

OPT = {
 "fp32-v01":"naive", "fp32-v02":"coalesced thread mapping", "fp32-v03":"shared-memory tiling",
 "fp32-v04":"1D register tiling", "fp32-v05":"2D register tiling + float4", "fp32-v06":"async double buffer",
 "bf16-v01":"naive CUDA cores", "bf16-v02":"shared-memory tiling", "bf16-v03":"WMMA Tensor Cores",
 "bf16-v04":"Hopper WGMMA + cp.async", "bf16-v05":"TMA + WGMMA", "bf16-v06":"4-stage pipeline (regression)",
 "bf16-v07":"CUTLASS Builder ping-pong", "bf16-v08":"CUTLASS raster=N + swizzle=2",
}
NCU_METRICS = [
 "gpu__time_duration.avg",
 "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
 "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed",
 "sm__throughput.avg.pct_of_peak_sustained_elapsed",
 "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed",
 "sm__ops_path_tensor_op_hgmma_src_bf16_dst_fp32_sparsity_off.avg.pct_of_peak_sustained_elapsed",
 "sm__warps_active.avg.pct_of_peak_sustained_active",
 "launch__registers_per_thread", "launch__shared_mem_per_block_allocated",
]

def read_result(path: Path):
 """按列名兼容旧 schema 与 v1.2 schema，并跳过 CUTLASS 的文字前缀。"""
 lines=[line for line in path.read_text().splitlines() if line.strip()]
 start=next((i for i,line in enumerate(lines) if line.startswith("version,")), None)
 if start is None: raise ValueError(f"missing CSV header: {path}")
 for row in csv.DictReader(lines[start:]):
  if row.get("version") != "version": yield row

def clean_num(s: str) -> str: return s.replace(",", "")

def main():
 ap=argparse.ArgumentParser(); ap.add_argument("--root",type=Path,default=Path(".")); ap.add_argument("--git-sha"); a=ap.parse_args(); root=a.root
 if not a.git_sha:
  try: a.git_sha=subprocess.check_output(["git","rev-parse","--short","HEAD"],cwd=root,text=True,stderr=subprocess.DEVNULL).strip()
  except Exception: a.git_sha="unknown"
 lib=list(read_result(root/"results/library-baselines-8192.csv"))
 ceilings={p["dtype"]:float(p["tflops"]) for p in lib if p["version"].startswith("cublaslt_")}
 fields="timestamp git_sha gpu version track dtype m n k time_ms timing_statistic p10_ms p90_ms tflops cublaslt_tflops ratio_to_cublas validation max_abs max_rel optimization".split()
 rows=[]
 for path in sorted((root/"results").glob("*-v??-8192.csv")):
  m=re.match(r"(fp32|bf16)-v(\d+)-8192",path.stem)
  if not m: continue
  track,num=m.groups(); p=list(read_result(path))[-1]; ceiling=ceilings[track]
  # 历史实验采用了两种统计方式；保留真实口径，不重新包装旧数据。
  if "avg_ms" in p:
   time_ms, statistic = p["avg_ms"], "mean"
  else:
   time_ms, statistic = p["median_ms"], "median"
  validation = p.get("validation", p.get("correct", "unknown"))
  rows.append(dict(timestamp="2026-08-08",git_sha=a.git_sha,gpu="NVIDIA H200",version=f"v{int(num):02d}",track=track,dtype=track,m=p["m"],n=p["n"],k=p["k"],time_ms=time_ms,timing_statistic=statistic,p10_ms="",p90_ms="",tflops=p["tflops"],cublaslt_tflops=f"{ceiling:.6f}",ratio_to_cublas=f"{float(p['tflops'])/ceiling:.6f}",validation=validation,max_abs=p["max_abs"],max_rel="",optimization=OPT[f"{track}-v{num}"]))
 with (root/"results/timings.csv").open("w",newline="") as f: w=csv.DictWriter(f,fields);w.writeheader();w.writerows(rows)
 nfields=["version","track","m","n","k","metric_name","metric_unit","metric_value","report_path"]
 nrows=[]
 for path in sorted((root/"results/ncu").glob("*/*/8192x8192x8192/full.csv")):
  track=path.parts[-4]; name=path.parts[-3]; vm=re.search(r"v(\d+)",name); version=f"v{int(vm.group(1)):02d}" if vm else name
  with path.open(newline="") as f: r=csv.reader(f); h=next(r); units=next(r); vals=next(r)
  index={x:i for i,x in enumerate(h)}
  for metric in NCU_METRICS:
   if metric in index:
    i=index[metric]; nrows.append(dict(version=version,track=track,m=8192,n=8192,k=8192,metric_name=metric,metric_unit=units[i],metric_value=clean_num(vals[i]),report_path=str(path.relative_to(root))))
 with (root/"results/ncu_summary.csv").open("w",newline="") as f: w=csv.DictWriter(f,nfields);w.writeheader();w.writerows(nrows)
 print(f"wrote {len(rows)} timings and {len(nrows)} NCU metrics")
if __name__=="__main__": main()
