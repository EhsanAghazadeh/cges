"""Threshold (γ) sensitivity analysis for CGES methods.

Reads per-seed txt files and plots accuracy + average #calls as a function
of the stopping threshold γ, for each budget limit.  Shaded bands show ±1 std
across seeds.

Usage:
    python src/analysis_threshold.py \
        --seeds_dir results/GSM8K/seeds \
        --out_dir   figures/threshold_GSM8K \
        --seeds 0 1 2 3 4 5 6 7 8 9

    # New directory layout:
    python src/analysis_threshold.py \
        --seeds_dir results/MATH500/Qwen/seeds \
        --out_dir   figures/threshold_MATH500_Qwen
"""

import argparse
import os
import re
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------------------
# Parsers (mirrors aggregate_results.py)
# ---------------------------------------------------------------------------

def parse_cges(text):
    rows = defaultdict(list)
    for line in text.splitlines():
        m = re.match(r"\s*(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)", line)
        if m:
            limit = int(m[1])
            gamma, calls, acc = float(m[2]), float(m[3]), float(m[4])
            rows[(limit, gamma)].append((calls, acc))
    return rows


CGES_FILES = {
    "LNS-Arith":    "cges_lns_arith",
    "LNS-Geom":     "cges_lns_geom",
    "DeepConf-B10": "cges_deepconf_bottom10",
    "DeepConf-Tail":"cges_deepconf_tail",
    "MARS":         "cges_mars",
}

LIMIT_STYLES = {4: "solid", 8: "dashed", 16: "dotted"}
COLORS = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00"]


def load_method(seeds_dir, fname, seeds):
    """Return {(limit, gamma): [(calls, acc), …]} across seeds."""
    combined = defaultdict(list)
    for s in seeds:
        path = os.path.join(seeds_dir, f"seed{s}_{fname}.txt")
        if not os.path.exists(path):
            continue
        with open(path) as f:
            rows = parse_cges(f.read())
        for key, vals in rows.items():
            combined[key].extend(vals)
    return combined


def plot_method(ax_acc, ax_calls, label, data, color):
    limits = sorted({k[0] for k in data})
    for limit in limits:
        gammas = sorted({k[1] for k in data if k[0] == limit})
        mean_acc, std_acc, mean_calls = [], [], []
        for g in gammas:
            vals = data[(limit, g)]
            if not vals:
                continue
            calls_arr = np.array([v[0] for v in vals])
            acc_arr   = np.array([v[1] for v in vals])
            mean_acc.append(acc_arr.mean())
            std_acc.append(acc_arr.std())
            mean_calls.append(calls_arr.mean())

        gammas_used = [g for g in gammas if (limit, g) in data and data[(limit, g)]]
        ls = LIMIT_STYLES.get(limit, "solid")
        lbl = f"{label} (B={limit})"

        ax_acc.plot(gammas_used, mean_acc, color=color, linestyle=ls, label=lbl, marker="o", ms=4)
        ax_acc.fill_between(
            gammas_used,
            np.array(mean_acc) - np.array(std_acc),
            np.array(mean_acc) + np.array(std_acc),
            alpha=0.15, color=color,
        )
        ax_calls.plot(gammas_used, mean_calls, color=color, linestyle=ls, marker="s", ms=4)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds_dir", required=True)
    parser.add_argument("--out_dir",   default="figures")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    parser.add_argument("--methods", nargs="+", default=list(CGES_FILES.keys()),
                        help="Subset of methods to plot")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    ax_acc, ax_calls = axes

    for color, (label, fname) in zip(COLORS, CGES_FILES.items()):
        if label not in args.methods:
            continue
        data = load_method(args.seeds_dir, fname, args.seeds)
        if not data:
            print(f"  No data for {label} — skipping")
            continue
        plot_method(ax_acc, ax_calls, label, data, color)
        print(f"  Plotted {label}")

    ax_acc.set_ylabel("Accuracy (%)", fontsize=12)
    ax_acc.legend(fontsize=7, ncol=3, loc="lower right")
    ax_acc.grid(True, alpha=0.3)

    ax_calls.set_ylabel("Avg #Calls", fontsize=12)
    ax_calls.set_xlabel("Threshold γ", fontsize=12)
    ax_calls.grid(True, alpha=0.3)

    title = os.path.basename(args.seeds_dir.rstrip("/")).replace("/seeds", "")
    fig.suptitle(f"Threshold Sensitivity — {title}", fontsize=13, y=1.01)
    plt.tight_layout()

    out_path = os.path.join(args.out_dir, "threshold_sensitivity.pdf")
    plt.savefig(out_path, bbox_inches="tight")
    print(f"Saved → {out_path}")

    # Also save a CSV summary
    csv_lines = ["method,limit,gamma,mean_acc,std_acc,mean_calls,n_seeds"]
    for label, fname in CGES_FILES.items():
        if label not in args.methods:
            continue
        data = load_method(args.seeds_dir, fname, args.seeds)
        for (limit, gamma), vals in sorted(data.items()):
            if not vals:
                continue
            acc_arr   = np.array([v[1] for v in vals])
            calls_arr = np.array([v[0] for v in vals])
            csv_lines.append(
                f"{label},{limit},{gamma:.4f},"
                f"{acc_arr.mean():.3f},{acc_arr.std():.3f},"
                f"{calls_arr.mean():.3f},{len(vals)}"
            )
    csv_path = os.path.join(args.out_dir, "threshold_sensitivity.csv")
    with open(csv_path, "w") as f:
        f.write("\n".join(csv_lines))
    print(f"Saved → {csv_path}")


if __name__ == "__main__":
    main()
