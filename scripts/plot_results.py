#!/usr/bin/env python3
"""
Generates benchmark result plots from results/benchmark_results.csv.

Usage:
    python3 scripts/plot_results.py

Outputs:
    results/miss_rate_comparison.png
    results/latency_cdf.png        (if per-request log exists)
    results/latency_by_class.png
"""

import csv
import sys
import os
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
CSV_PATH    = os.path.join(RESULTS_DIR, "benchmark_results.csv")

POLICY_COLORS = {
    "EDF":            "#2c7bb6",
    "FCFS":           "#d7191c",
    "STATIC_PRIORITY": "#fdae61",
}


def load_csv(path):
    rows = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({k: float(v) if k != "policy" else v
                         for k, v in row.items()})
    return rows


def plot_miss_rate(rows):
    policies    = [r["policy"]        for r in rows]
    miss_rates  = [r["miss_rate_pct"] for r in rows]
    colors      = [POLICY_COLORS.get(p, "#888888") for p in policies]

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(policies, miss_rates, color=colors, edgecolor="black", linewidth=0.7)

    for bar, val in zip(bars, miss_rates):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.3,
                f"{val:.1f}%",
                ha="center", va="bottom", fontsize=10, fontweight="bold")

    ax.set_ylabel("Deadline miss rate (%)")
    ax.set_title("Deadline miss rate by scheduling policy\n"
                 "Workload: 70% utilization, mixed INTERACTIVE/BATCH/BACKGROUND",
                 fontsize=10)
    ax.set_ylim(0, max(miss_rates) * 1.3 + 2)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    out = os.path.join(RESULTS_DIR, "miss_rate_comparison.png")
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Saved: {out}")


def plot_latency_bars(rows):
    metrics = ["mean_ms", "p50_ms", "p95_ms", "p99_ms"]
    labels  = ["Mean", "P50", "P95", "P99"]

    x     = np.arange(len(metrics))
    width = 0.25
    fig, ax = plt.subplots(figsize=(9, 5))

    for i, row in enumerate(rows):
        vals   = [row[m] for m in metrics]
        offset = (i - 1) * width
        color  = POLICY_COLORS.get(row["policy"], "#888888")
        ax.bar(x + offset, vals, width, label=row["policy"],
               color=color, edgecolor="black", linewidth=0.6)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Latency (ms)")
    ax.set_title("Latency percentiles by scheduling policy", fontsize=10)
    ax.legend()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    out = os.path.join(RESULTS_DIR, "latency_percentiles.png")
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Saved: {out}")


def main():
    if not os.path.exists(CSV_PATH):
        print(f"Error: {CSV_PATH} not found.\n"
              "Run the benchmark first: ./build/benchmark --model <path>")
        sys.exit(1)

    rows = load_csv(CSV_PATH)
    if not rows:
        print("CSV is empty — nothing to plot.")
        sys.exit(1)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    plot_miss_rate(rows)
    plot_latency_bars(rows)
    print("Done.")


if __name__ == "__main__":
    main()
