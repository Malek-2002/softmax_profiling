#!/usr/bin/env python3
"""
plot_results.py  —  Publication-quality visualiser for softmax_profiling_results.csv

Usage:
    python3 plot_results.py                          # reads CSV in CWD
    python3 plot_results.py path/to/results.csv      # explicit path

Outputs  (in the same directory as the CSV):
    softmax_bandwidth.png        — grouped bar chart: GB/s per variant per shape
    softmax_time_breakdown.png   — stacked bar: H2D / Kernel / D2H per variant per shape
    softmax_wall_clock.png       — grouped bar: total wall-clock time per variant per shape
"""

import sys
import os
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.ticker import AutoMinorLocator

warnings.filterwarnings("ignore")

# ── Aesthetics ────────────────────────────────────────────────────────────────

PALETTE = {
    "block_sync": "#4C72B0",
    "warp_sync":  "#DD8452",
    "block_bfs":  "#55A868",
    "block_dfs":  "#C44E52",
    "warp_bfs":   "#8172B2",
    "warp_dfs":   "#937860",
}

VARIANT_ORDER = ["block_sync", "warp_sync", "block_bfs", "block_dfs", "warp_bfs", "warp_dfs"]
VARIANT_LABELS = {
    "block_sync": "Block Sync",
    "warp_sync":  "Warp Sync",
    "block_bfs":  "Block BFS",
    "block_dfs":  "Block DFS",
    "warp_bfs":   "Warp BFS",
    "warp_dfs":   "Warp DFS",
}

# Shape category tags
SHAPE_CATEGORIES = {
    "square_1k":   "Square",
    "square_4k":   "Square",
    "tall_65k32":  "Tall-Skinny",
    "tall_131k64": "Tall-Skinny",
    "wide_32_65k": "Short-Wide",
    "wide_64_131k":"Short-Wide",
}

# Human-readable axis labels
SHAPE_AXIS_LABELS = {
    "square_1k":    "1024×1024\n(Square)",
    "square_4k":    "4096×4096\n(Square)",
    "tall_65k32":   "65536×32\n(Tall)",
    "tall_131k64":  "131072×64\n(Tall)",
    "wide_32_65k":  "32×65536\n(Wide)",
    "wide_64_131k": "64×131072\n(Wide)",
}

RC = {
    "figure.facecolor":  "white",
    "axes.facecolor":    "#F8F8F8",
    "axes.edgecolor":    "#CCCCCC",
    "axes.grid":         True,
    "grid.color":        "#DDDDDD",
    "grid.linewidth":    0.8,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "font.family":       "sans-serif",
    "font.size":         10,
    "axes.titlesize":    13,
    "axes.labelsize":    11,
    "legend.fontsize":   9,
    "xtick.labelsize":   9,
    "ytick.labelsize":   9,
}
plt.rcParams.update(RC)


def load_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["variant"] = pd.Categorical(df["variant"], categories=VARIANT_ORDER, ordered=True)
    df["shape_label"] = df["shape_label"].astype(str)
    df.sort_values(["shape_label", "variant"], inplace=True)
    return df


def grouped_bar(ax, shapes, variant_data: dict, ylabel: str, title: str,
                color_map: dict, annotate: bool = True):
    """
    Generic grouped bar chart.
    variant_data: { variant_name: [value_per_shape, ...] }
    """
    n_shapes   = len(shapes)
    n_variants = len(VARIANT_ORDER)
    width      = 0.13
    gap        = 0.02
    group_w    = n_variants * (width + gap)
    x          = np.arange(n_shapes) * (group_w + 0.25)

    for vi, v in enumerate(VARIANT_ORDER):
        vals   = variant_data.get(v, [0.0] * n_shapes)
        offset = vi * (width + gap) - group_w / 2 + width / 2
        bars   = ax.bar(x + offset, vals, width,
                        color=color_map[v], label=VARIANT_LABELS[v],
                        edgecolor="white", linewidth=0.4, zorder=3)
        if annotate:
            for bar, val in zip(bars, vals):
                if val > 0:
                    ax.text(bar.get_x() + bar.get_width() / 2,
                            bar.get_height() * 1.015,
                            f"{val:.1f}", ha="center", va="bottom",
                            fontsize=6.5, color="#333333", rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels([SHAPE_AXIS_LABELS.get(s, s) for s in shapes],
                       fontsize=9, linespacing=1.4)
    ax.set_ylabel(ylabel)
    ax.set_title(title, pad=10)
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.legend(ncol=3, framealpha=0.9, loc="upper right")

    # Category dividers
    prev_cat = None
    for xi, sh in enumerate(shapes):
        cat = SHAPE_CATEGORIES.get(sh, "")
        if cat != prev_cat and prev_cat is not None:
            ax.axvline(x=x[xi] - group_w / 2 - 0.1,
                       color="#AAAAAA", linewidth=1.2, linestyle="--", zorder=1)
        prev_cat = cat


def chart_bandwidth(df: pd.DataFrame, out_path: str):
    shapes = list(df["shape_label"].unique())
    variant_data = {}
    for v in VARIANT_ORDER:
        sub = df[df["variant"] == v].set_index("shape_label")
        variant_data[v] = [sub.loc[s, "bandwidth_GBs"] if s in sub.index else 0.0
                           for s in shapes]

    fig, ax = plt.subplots(figsize=(14, 6))
    grouped_bar(ax, shapes, variant_data,
                ylabel="Effective Memory Bandwidth (GB/s)",
                title="Softmax Variants — Effective Memory Bandwidth by Matrix Shape",
                color_map=PALETTE, annotate=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  → {out_path}")


def chart_wall_clock(df: pd.DataFrame, out_path: str):
    shapes = list(df["shape_label"].unique())
    variant_data = {}
    for v in VARIANT_ORDER:
        sub = df[df["variant"] == v].set_index("shape_label")
        variant_data[v] = [sub.loc[s, "total_wall_ms"] if s in sub.index else 0.0
                           for s in shapes]

    fig, ax = plt.subplots(figsize=(14, 6))
    grouped_bar(ax, shapes, variant_data,
                ylabel="Total Wall-Clock Time (ms)",
                title="Softmax Variants — End-to-End Wall-Clock Time by Matrix Shape",
                color_map=PALETTE, annotate=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  → {out_path}")


def chart_time_breakdown(df: pd.DataFrame, out_path: str):
    """
    Stacked horizontal bar for each shape showing H2D / Kernel / D2H.
    One sub-plot per shape category.
    """
    shapes = list(df["shape_label"].unique())
    n      = len(shapes)

    fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 5), sharey=True)
    if n == 1:
        axes = [axes]

    h2d_c   = "#5B8DB8"
    kern_c  = "#E07B54"
    d2h_c   = "#72B573"

    for si, sh in enumerate(shapes):
        ax    = axes[si]
        sub   = df[df["shape_label"] == sh].copy()
        sub["variant"] = pd.Categorical(sub["variant"], categories=VARIANT_ORDER, ordered=True)
        sub   = sub.sort_values("variant")

        labels = [VARIANT_LABELS.get(str(v), str(v)) for v in sub["variant"]]
        y      = np.arange(len(labels))
        h2d    = sub["h2d_ms"].values
        kern   = sub["kernel_ms"].values
        d2h    = sub["d2h_ms"].values

        ax.barh(y, h2d,  color=h2d_c,  label="H2D",   edgecolor="white", linewidth=0.4, zorder=3)
        ax.barh(y, kern, left=h2d,     color=kern_c, label="Kernel", edgecolor="white", linewidth=0.4, zorder=3)
        ax.barh(y, d2h,  left=h2d+kern, color=d2h_c, label="D2H",   edgecolor="white", linewidth=0.4, zorder=3)

        ax.set_yticks(y)
        ax.set_yticklabels(labels if si == 0 else [])
        ax.set_xlabel("Time (ms)", fontsize=9)
        ax.set_title(SHAPE_AXIS_LABELS.get(sh, sh), fontsize=10, pad=6)
        ax.xaxis.set_minor_locator(AutoMinorLocator())
        ax.grid(axis="x", zorder=0)
        ax.set_axisbelow(True)

    # Single legend
    patches = [mpatches.Patch(color=h2d_c,  label="H2D (approx)"),
               mpatches.Patch(color=kern_c, label="Kernel"),
               mpatches.Patch(color=d2h_c,  label="D2H (approx)")]
    fig.legend(handles=patches, loc="lower center", ncol=3,
               framealpha=0.9, bbox_to_anchor=(0.5, -0.04))

    fig.suptitle("Softmax Variants — H2D / Kernel / D2H Time Breakdown",
                 fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  → {out_path}")


def main():
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "/home/malek/work/cuda/profile_softmax/softmax_profiling_results.csv"
    if not os.path.isfile(csv_path):
        print(f"[ERROR] CSV file not found: {csv_path}")
        sys.exit(1)

    out_dir = os.path.dirname(os.path.abspath(csv_path))
    print(f"Reading {csv_path}")
    df = load_data(csv_path)

    failed = df[~df["passed"]]["variant"].unique()
    if len(failed):
        print(f"[WARNING] The following variants failed validation: {list(failed)}")

    print("Generating charts …")
    chart_bandwidth(      df, os.path.join(out_dir, "softmax_bandwidth.png"))
    chart_wall_clock(     df, os.path.join(out_dir, "softmax_wall_clock.png"))
    chart_time_breakdown( df, os.path.join(out_dir, "softmax_time_breakdown.png"))
    print("Done.")


if __name__ == "__main__":
    main()