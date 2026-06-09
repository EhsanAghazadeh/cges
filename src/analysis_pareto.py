"""Pareto efficiency frontier: Accuracy vs Avg LLM Calls.

For each method, varying threshold/budget traces a curve in (avg_calls, acc)
space.  SC forms the reference staircase.  Points above and to the left of SC
are Pareto-dominant — same accuracy with fewer calls.

Reads aggregate CSVs (from aggregate_results.py --out_csv).
Produces one PDF per task plus a combined multi-panel figure.

Usage:
    python src/analysis_pareto.py \\
        --csvs results/GSM8K/Qwen/aggregate.csv \\
               results/MATH500/Qwen/aggregate.csv \\
               results/MMLU_Pro/Qwen/aggregate.csv \\
               results/GPQA/QwenR1/aggregate.csv \\
               results/AIME24/QwenR1/aggregate.csv \\
        --budget 16 \\
        --out_dir figures/pareto
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ── visual config ─────────────────────────────────────────────────────────────
METHOD_STYLE = {
    "SC":               dict(color="black",    lw=2,   ls="-",  marker="o",  ms=5,  label="SC"),
    "ASC_beta":         dict(color="#e41a1c",  lw=1.5, ls="--", marker="^",  ms=6,  label="ASC-β"),
    "ASC_dir":          dict(color="#ff7f00",  lw=1.5, ls="--", marker="v",  ms=6,  label="ASC-Dir"),
    "ESC":              dict(color="#984ea3",  lw=1.5, ls="--", marker="D",  ms=6,  label="ESC"),
    "DSC":              dict(color="#a65628",  lw=1.5, ls="--", marker="s",  ms=6,  label="DSC"),
    "CGES_LNS_arith":   dict(color="#377eb8",  lw=2,   ls="-",  marker=None, ms=0,  label="CGES-LNS (arith)"),
    "CGES_MARS":        dict(color="#4daf4a",  lw=2,   ls="-",  marker=None, ms=0,  label="CGES-MARS"),
    "CGES_RM":          dict(color="#f781bf",  lw=2,   ls="-",  marker=None, ms=0,  label="CGES-RM"),
}

# CGES methods sweep gamma at fixed budget — their natural parameter.
# DSC, ASC, ESC vary budget B — their natural parameter — shown as scatter points.
# Original DSC has no gamma: use highest gamma (full allocated budget) at each B.
CURVE_METHODS   = {"CGES_LNS_arith", "CGES_MARS", "CGES_RM"}
SCATTER_METHODS = {"ASC_beta", "ASC_dir", "ESC", "DSC"}


def load_csvs(paths):
    dfs = [pd.read_csv(p) for p in paths if os.path.exists(p)]
    if not dfs:
        raise FileNotFoundError("No aggregate CSVs found.")
    return pd.concat(dfs, ignore_index=True)


def plot_task(ax, df_task, task, budget):
    """Draw all methods on a single axes for one task."""
    plotted = set()

    # ── SC reference staircase ────────────────────────────────────────────────
    sc = df_task[df_task["method"] == "SC"].sort_values("limit")
    if not sc.empty:
        style = METHOD_STYLE["SC"]
        ax.plot(sc["mean_calls"], sc["mean_acc"],
                color=style["color"], lw=style["lw"], ls=style["ls"],
                marker=style["marker"], ms=style["ms"], zorder=3,
                label=style["label"])
        plotted.add("SC")

    # ── Baselines: one scatter point per limit value ──────────────────────────
    for method in SCATTER_METHODS:
        if method == "ESC":
            rows = df_task[df_task["method"] == "ESC"].sort_values("mean_calls")
        elif method == "DSC":
            # Original DSC has no gamma parameter — vary B at max-gamma (full budget)
            rows_list = []
            for lim in [4, 8, 16]:
                sub = df_task[(df_task["method"] == "DSC") & (df_task["limit"] == lim)]
                if not sub.empty:
                    rows_list.append(sub.loc[sub["gamma"].idxmax()])
            rows = pd.DataFrame(rows_list).sort_values("mean_calls") if rows_list else pd.DataFrame()
        else:
            rows = df_task[
                (df_task["method"] == method) &
                (df_task["limit"] <= budget)
            ].sort_values("mean_calls")
        if rows.empty:
            continue
        style = METHOD_STYLE.get(method, {})
        ax.scatter(rows["mean_calls"], rows["mean_acc"],
                   color=style.get("color", "gray"),
                   marker=style.get("marker", "o"),
                   s=style.get("ms", 6) ** 2,
                   zorder=4,
                   label=style.get("label", method) if method not in plotted else "_")
        # connect with thin dashed line to show progression
        ax.plot(rows["mean_calls"], rows["mean_acc"],
                color=style.get("color", "gray"), lw=0.8, ls="--", zorder=2)
        plotted.add(method)

    # ── Curves: fixed budget=16, vary gamma (same for CGES and DSC) ─────────────
    for method in CURVE_METHODS:
        rows = df_task[
            (df_task["method"] == method) &
            (df_task["limit"] == budget)
        ].sort_values("mean_calls")
        if rows.empty:
            continue
        style = METHOD_STYLE.get(method, {})
        mk = style.get("marker") or "o"
        ax.plot(rows["mean_calls"], rows["mean_acc"],
                color=style.get("color", "blue"),
                lw=style.get("lw", 2),
                ls=style.get("ls", "-"),
                marker=mk, ms=4,
                zorder=3,
                label=style.get("label", method) if method not in plotted else "_")
        plotted.add(method)

    ax.set_xlabel("Avg LLM Calls", fontsize=9)
    ax.set_ylabel("Accuracy (%)", fontsize=9)
    ax.set_title(task, fontsize=10, fontweight="bold")
    ax.set_xlim(left=0)
    ax.grid(alpha=0.3)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csvs",    nargs="+", required=True)
    parser.add_argument("--budget",  type=int,  default=16)
    parser.add_argument("--out_dir", default="figures/pareto")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    df = load_csvs(args.csvs)
    tasks = list(df["task"].unique())

    # ── Per-task individual PDFs ──────────────────────────────────────────────
    for task in tasks:
        fig, ax = plt.subplots(figsize=(5, 4))
        plot_task(ax, df[df["task"] == task], task, args.budget)
        ax.legend(fontsize=7, loc="lower right")
        plt.tight_layout()
        out = os.path.join(args.out_dir, f"pareto_{task}.pdf")
        plt.savefig(out, bbox_inches="tight")
        plt.close()
        print(f"Saved → {out}")

    # ── Combined multi-panel figure ───────────────────────────────────────────
    n = len(tasks)
    ncols = min(3, n)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
    axes_flat = axes.flat if n > 1 else [axes]

    for ax, task in zip(axes_flat, tasks):
        plot_task(ax, df[df["task"] == task], task, args.budget)

    # shared legend from first axes
    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8,
               bbox_to_anchor=(0.5, -0.02))

    # hide unused axes
    for ax in list(axes_flat)[n:]:
        ax.set_visible(False)

    plt.tight_layout(rect=[0, 0.05, 1, 1])
    out_combined = os.path.join(args.out_dir, "pareto_all.pdf")
    plt.savefig(out_combined, bbox_inches="tight")
    plt.close()
    print(f"Saved → {out_combined}")


if __name__ == "__main__":
    main()
