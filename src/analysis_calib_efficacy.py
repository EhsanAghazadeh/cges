"""Calibration quality vs CGES efficiency correlation.

Tests the hypothesis raised by reviewers: "tasks/methods where confidence is
better calibrated (lower ECE) should yield larger CGES efficiency gains."

Reads:
  - calibration_summary.csv files produced by analysis_calibration.py
    (one per task, in --calib_dirs)
  - aggregate CSVs produced by aggregate_results.py --out_csv

For each (confidence_method, task) pair:
  - ECE from calibration_summary.csv
  - Efficiency gain = 1 - (avg_calls_CGES / budget) at gamma=0.999, limit=budget

Produces a scatter plot with regression line, one point per (method, task).

Usage:
    python src/analysis_calib_efficacy.py \\
        --calib_dirs figures/calibration/GSM8K \\
                     figures/calibration/MATH500 \\
                     figures/calibration/MMLU_Pro \\
                     figures/calibration/GPQA \\
                     figures/calibration/AIME24 \\
        --agg_csvs   results/GSM8K/Qwen/aggregate.csv \\
                     results/MATH500/Qwen/aggregate.csv \\
                     results/MMLU_Pro/Qwen/aggregate.csv \\
                     results/GPQA/QwenR1/aggregate.csv \\
                     results/AIME24/QwenR1/aggregate.csv \\
        --budget 16 --gamma 0.999 \\
        --out_dir figures/calib_efficacy
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

# Map calibration method names → aggregate method names
CALIB_TO_AGG = {
    "LNS-Arith":     "CGES_LNS_arith",
    "LNS-Geom":      "CGES_LNS_geom",
    "DeepConf-B10":  "CGES_DeepConf_bot10",
    "DeepConf-Tail": "CGES_DeepConf_tail",
    "CGES-MARS":     "CGES_MARS",
    "CGES-RM":       "CGES_RM",
}

COLORS = {
    "LNS-Arith":     "#377eb8",
    "LNS-Geom":      "#e41a1c",
    "DeepConf-B10":  "#4daf4a",
    "DeepConf-Tail": "#984ea3",
    "CGES-MARS":     "#ff7f00",
    "CGES-RM":       "#f781bf",
}

MARKERS = ["o", "s", "^", "D", "P", "*"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--calib_dirs", nargs="+", required=True,
                        help="Directories containing calibration_summary.csv per task")
    parser.add_argument("--agg_csvs",   nargs="+", required=True,
                        help="Aggregate CSV files from aggregate_results.py")
    parser.add_argument("--budget",  type=int,   default=16)
    parser.add_argument("--gamma",   type=float, default=0.999)
    parser.add_argument("--out_dir", default="figures/calib_efficacy")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # ── Load calibration summaries (ECE) ─────────────────────────────────────
    calib_records = []
    for d in args.calib_dirs:
        p = os.path.join(d, "calibration_summary.csv")
        if not os.path.exists(p):
            print(f"WARNING: {p} not found — run analysis_calibration.py first")
            continue
        task = os.path.basename(d)
        df_c = pd.read_csv(p)
        for _, row in df_c.iterrows():
            calib_records.append({
                "task":         task,
                "calib_method": row["method"],
                "ECE":          float(row["ECE"]),
            })
    df_calib = pd.DataFrame(calib_records)

    # ── Load AUC values (precomputed by compute_auc.py) ──────────────────────
    auc_path = os.path.join(args.out_dir, "auc_per_method_task.csv")
    if os.path.exists(auc_path):
        df_auc = pd.read_csv(auc_path)
        df_calib = df_calib.merge(df_auc, on=["task", "calib_method"], how="left")
    else:
        print(f"WARNING: {auc_path} not found — AUC column will be missing")
        df_calib["AUC"] = float("nan")

    # ── Load aggregate results ────────────────────────────────────────────────
    agg_dfs = [pd.read_csv(p) for p in args.agg_csvs if os.path.exists(p)]
    if not agg_dfs:
        raise FileNotFoundError("No aggregate CSVs found.")
    df_agg = pd.concat(agg_dfs, ignore_index=True)

    # ── SC reference calls (= budget, deterministic) ──────────────────────────
    # Efficiency gain = 1 - avg_calls_CGES / budget
    gamma_rounded = round(args.gamma, 4)

    records = []
    for _, calib_row in df_calib.iterrows():
        task         = calib_row["task"]
        calib_method = calib_row["calib_method"]
        ece          = calib_row["ECE"]

        agg_method = CALIB_TO_AGG.get(calib_method)
        if agg_method is None:
            continue

        rows = df_agg[
            (df_agg["task"]   == task) &
            (df_agg["method"] == agg_method) &
            (df_agg["limit"]  == args.budget) &
            (df_agg["gamma"].round(4) == gamma_rounded)
        ]
        if rows.empty:
            continue

        avg_calls = float(rows["mean_calls"].iloc[0])
        efficiency = 1.0 - avg_calls / args.budget

        auc_val = float(calib_row.get("AUC", float("nan"))) if "AUC" in calib_row.index else float("nan")

        records.append({
            "task":         task,
            "calib_method": calib_method,
            "ECE":          ece,
            "AUC":          auc_val,
            "avg_calls":    avg_calls,
            "efficiency":   efficiency,
        })

    if not records:
        print("No matching records found. Check task names match between calib_dirs and agg_csvs.")
        return

    df_plot = pd.DataFrame(records)
    print(df_plot.to_string(index=False))

    # ── Two-panel scatter plot: ECE (left) and AUC (right) ───────────────────
    tasks   = df_plot["task"].unique()
    markers = {t: MARKERS[i % len(MARKERS)] for i, t in enumerate(tasks)}
    method_list = list(df_plot["calib_method"].unique())

    def _scatter_panel(ax, x_col, xlabel, jitter_scale):
        for method, grp in df_plot.groupby("calib_method"):
            color = COLORS.get(method, "gray")
            m_idx = method_list.index(method)
            angle = 2 * np.pi * m_idx / len(method_list)
            dx = jitter_scale * np.cos(angle)
            dy = jitter_scale * 0.5 * np.sin(angle)
            for _, row in grp.iterrows():
                xv = row[x_col]
                if np.isnan(xv): continue
                ax.scatter(xv + dx, row["efficiency"] + dy,
                           color=color, marker=markers[row["task"]],
                           s=80, zorder=3,
                           label=method if row["task"] == grp["task"].iloc[0] else "_")
        valid = df_plot.dropna(subset=[x_col])
        x_all, y_all = valid[x_col].values, valid["efficiency"].values
        if len(x_all) >= 2:
            slope, intercept, r, p_val, _ = stats.linregress(x_all, y_all)
            x_line = np.linspace(x_all.min(), x_all.max(), 100)
            ax.plot(x_line, slope * x_line + intercept, "k--", lw=1.5,
                    label=f"Trend (r={r:.2f}, p={p_val:.3f})")
            print(f"{x_col}: r={r:.3f}, p={p_val:.4f}")
        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_ylabel(f"Efficiency (1 − avg\_calls/{args.budget})", fontsize=10)
        ax.grid(alpha=0.3)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)

    _scatter_panel(axes[0], "ECE",
                   "ECE (Expected Calibration Error) ↓  [lower = better calibrated]",
                   jitter_scale=0.008)
    axes[0].set_title("Calibration (ECE) vs Efficiency", fontsize=10, fontweight="bold")

    _scatter_panel(axes[1], "AUC",
                   "AUC-ROC (Discriminative Power) ↑  [higher = better discriminates correct/wrong]",
                   jitter_scale=0.005)
    axes[1].set_title("Discrimination (AUC) vs Efficiency", fontsize=10, fontweight="bold")
    axes[1].set_ylabel("")

    # Shared legends
    method_handles = [
        plt.Line2D([0], [0], marker="o", color="w",
                   markerfacecolor=COLORS.get(m, "gray"), markersize=8, label=m)
        for m in method_list
    ]
    task_handles = [
        plt.Line2D([0], [0], marker=markers[t], color="gray",
                   markersize=8, linestyle="none", label=t)
        for t in tasks
    ]
    leg1 = axes[1].legend(handles=method_handles, loc="upper left", fontsize=7,
                          title="Method", title_fontsize=8)
    axes[1].add_artist(leg1)
    axes[0].legend(handles=task_handles, loc="lower left", fontsize=7,
                   title="Task", title_fontsize=8)

    plt.tight_layout()
    out = os.path.join(args.out_dir, "calib_vs_efficacy.pdf")
    plt.savefig(out, bbox_inches="tight")

    # Also save AUC-only figure for main body
    fig2, ax2 = plt.subplots(figsize=(5.5, 4))
    _scatter_panel(ax2, "AUC",
                   "AUC-ROC (Discriminative Power) ↑", jitter_scale=0.005)
    ax2.set_title(f"Discrimination vs CGES Efficiency (γ={args.gamma})", fontsize=11)
    leg1b = ax2.legend(handles=method_handles, loc="upper left", fontsize=7,
                       title="Method", title_fontsize=8)
    ax2.add_artist(leg1b)
    ax2.legend(handles=task_handles, loc="lower right", fontsize=7,
               title="Task", title_fontsize=8)
    plt.tight_layout()
    out_auc = os.path.join(args.out_dir, "auc_vs_efficacy.pdf")
    plt.savefig(out_auc, bbox_inches="tight")
    print(f"Saved → {out_auc}")
    print(f"\nSaved → {out}")

    # Save data table
    df_plot.to_csv(os.path.join(args.out_dir, "calib_vs_efficacy.csv"), index=False)


if __name__ == "__main__":
    main()
