#!/usr/bin/env python3
"""Generate version-to-version H200 GEMM performance charts from timings.csv."""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


VERSION_ORDER = {f"v{i:02d}": i for i in range(12)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("results/timings.csv"))
    parser.add_argument("--output", type=Path, default=Path("reports/figures/progress.png"))
    parser.add_argument("--m", type=int, default=4096)
    parser.add_argument("--n", type=int, default=4096)
    parser.add_argument("--k", type=int, default=4096)
    return parser.parse_args()


def as_float(value: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def load_rows(path: Path, shape: tuple[int, int, int]) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    m, n, k = shape
    selected = [
        row
        for row in rows
        if row.get("version") in VERSION_ORDER
        and (int(row["m"]), int(row["n"]), int(row["k"])) == (m, n, k)
        and row.get("correct", "").lower() == "true"
        and math.isfinite(as_float(row.get("tflops", "")))
    ]
    selected.sort(key=lambda row: VERSION_ORDER[row["version"]])
    return selected


def latest_per_version(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row["version"]].append(row)
    return [grouped[v][-1] for v in sorted(grouped, key=VERSION_ORDER.get)]


def annotate(ax: plt.Axes, xs: list[int], ys: list[float], rows: list[dict[str, str]]) -> None:
    for x, y, row in zip(xs, ys, rows):
        action = row.get("optimization", "").strip() or row["version"]
        ax.annotate(
            f"{row['version']}\n{action}",
            (x, y),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            fontsize=8,
        )


def main() -> None:
    args = parse_args()
    rows = latest_per_version(load_rows(args.input, (args.m, args.n, args.k)))
    if not rows:
        raise SystemExit(
            f"No correct timing rows for {args.m}x{args.n}x{args.k} in {args.input}"
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(13, 10), constrained_layout=True)

    for track, color in (("fp32", "#4C78A8"), ("bf16", "#F58518")):
        track_rows = [row for row in rows if row["track"] == track]
        if not track_rows:
            continue
        xs = [VERSION_ORDER[row["version"]] for row in track_rows]
        ys = [as_float(row["tflops"]) for row in track_rows]
        axes[0].plot(xs, ys, marker="o", linewidth=2, color=color, label=track.upper())
        annotate(axes[0], xs, ys, track_rows)

    bf16_rows = [
        row
        for row in rows
        if row["track"] == "bf16" and math.isfinite(as_float(row["ratio_to_cublas"]))
    ]
    if bf16_rows:
        xs = [VERSION_ORDER[row["version"]] for row in bf16_rows]
        ys = [as_float(row["ratio_to_cublas"]) for row in bf16_rows]
        axes[1].plot(xs, ys, marker="o", linewidth=2, color="#E45756")
        axes[1].axhline(1.0, color="black", linestyle="--", linewidth=1, label="cuBLASLt")
        annotate(axes[1], xs, ys, bf16_rows)

    shape_text = f"M={args.m}, N={args.n}, K={args.k}"
    axes[0].set_title(f"H200 GEMM Optimization Progress — {shape_text}")
    axes[0].set_ylabel("TFLOP/s")
    axes[0].grid(alpha=0.25)
    axes[0].legend()
    axes[0].axvline(5.5, color="gray", linestyle=":", linewidth=1)
    axes[0].text(5.55, axes[0].get_ylim()[0], "dtype / Tensor Core track boundary", fontsize=8)

    axes[1].set_title("BF16 performance relative to cuBLASLt")
    axes[1].set_xlabel("Optimization version")
    axes[1].set_ylabel("Self / cuBLASLt")
    axes[1].grid(alpha=0.25)
    if bf16_rows:
        axes[1].legend()

    all_ticks = sorted({VERSION_ORDER[row["version"]] for row in rows})
    tick_labels = [f"v{tick:02d}" for tick in all_ticks]
    for ax in axes:
        ax.set_xticks(all_ticks, tick_labels)

    fig.savefig(args.output, dpi=180)
    print(args.output)


if __name__ == "__main__":
    main()

