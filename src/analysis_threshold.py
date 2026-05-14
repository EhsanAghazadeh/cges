"""Threshold (γ) sensitivity — Δ accuracy over SC@B baseline.

For each budget B, plots CGES_acc − SC@B_acc (percentage points) vs γ,
averaged across seeds with ±1 std shading.  Because CGES and SC share the
same seed's subsample, the difference is correlated and its std is much
smaller than either method's individual std.

Produces one PDF per budget level (budget4.pdf, budget8.pdf, budget16.pdf)
plus a combined CSV summary.

Usage:
    python src/analysis_threshold.py \
        --seeds_dir results/GSM8K/Qwen/seeds \
        --out_dir   figures/threshold_GSM8K \
        --seeds 0 1 2 3 4 5 6 7 8 9
"""

import argparse
import os
import re
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------------------
# Parsers
# ---------------------------------------------------------------------------

def parse_sc(text):
    """Return {budget: acc} from a sc_baseline txt file."""
    out = {}
    for line in text.splitlines():
        m = re.match(r"\s*(\d+)\s+([\d.]+)\s+([\d.]+)", line)
        if m:
            out[int(m[1])] = float(m[2])
    return out


def parse_cges(text):
    """Return {(limit, gamma): acc} from a cges txt file."""
    out = {}
    for line in text.splitlines():
        m = re.match(r"\s*(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)", line)
        if m:
            limit, gamma, acc = int(m[1]), float(m[2]), float(m[4])
            out[(limit, gamma)] = acc
    return out


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

CGES_FILES = {
    "LNS-Arith":     "cges_lns_arith",
    "LNS-Geom":      "cges_lns_geom",
    "DeepConf-B10":  "cges_deepconf_bottom10",
    "DeepConf-Tail": "cges_deepconf_tail",
    "MARS":          "cges_mars",
}

COLORS = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00"]
BUDGETS = [4, 8, 16]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds_dir", required=True)
    parser.add_argument("--out_dir",   default="figures")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    parser.add_argument("--methods", nargs="+", default=list(CGES_FILES.keys()))
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # ── Load per-seed SC baseline ───────────────────────────────────────────
    # sc_acc[seed][budget] = accuracy
    sc_acc = {}
    for s in args.seeds:
        path = os.path.join(args.seeds_dir, f"seed{s}_sc.txt")
        if os.path.exists(path):
            with open(path) as f:
                sc_acc[s] = parse_sc(f.read())

    # ── Load per-seed CGES results ──────────────────────────────────────────
    # cges_acc[method][seed][(limit, gamma)] = accuracy
    cges_acc = {m: {} for m in CGES_FILES}
    for s in args.seeds:
        for method, fname in CGES_FILES.items():
            path = os.path.join(args.seeds_dir, f"seed{s}_{fname}.txt")
            if os.path.exists(path):
                with open(path) as f:
                    cges_acc[method][s] = parse_cges(f.read())

    # ── Discover gamma grid from data ───────────────────────────────────────
    all_gammas = sorted({
        g
        for method in CGES_FILES
        for s_data in cges_acc[method].values()
        for (_, g) in s_data
    })

    # ── Plot one file per budget ─────────────────────────────────────────────
    csv_rows = ["method,budget,gamma,delta_mean,delta_std,n_seeds"]

    for budget in BUDGETS:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.axhline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.5)

        for color, (label, _) in zip(COLORS, CGES_FILES.items()):
            if label not in args.methods:
                continue

            gammas_used, delta_means, delta_stds = [], [], []

            for g in all_gammas:
                deltas = []
                for s in args.seeds:
                    if s not in sc_acc or budget not in sc_acc[s]:
                        continue
                    if s not in cges_acc[label]:
                        continue
                    if (budget, g) not in cges_acc[label][s]:
                        continue
                    delta = cges_acc[label][s][(budget, g)] - sc_acc[s][budget]
                    deltas.append(delta)

                if len(deltas) < 2:
                    continue

                dmean = np.mean(deltas)
                dstd  = np.std(deltas)
                gammas_used.append(g)
                delta_means.append(dmean)
                delta_stds.append(dstd)
                csv_rows.append(
                    f"{label},{budget},{g:.4f},{dmean:.4f},{dstd:.4f},{len(deltas)}"
                )

            if not gammas_used:
                continue

            gammas_arr = np.array(gammas_used)
            means_arr  = np.array(delta_means)
            stds_arr   = np.array(delta_stds)

            ax.plot(gammas_arr, means_arr, color=color, marker="o",
                    markersize=4, linewidth=1.5, label=label)
            ax.fill_between(gammas_arr,
                            means_arr - stds_arr,
                            means_arr + stds_arr,
                            alpha=0.15, color=color)

        ax.set_xlabel("Threshold γ", fontsize=12)
        ax.set_ylabel(f"Δ Accuracy over SC@{budget} (pp)", fontsize=12)
        ax.legend(fontsize=8, loc="upper left")
        ax.grid(True, alpha=0.3)
        plt.tight_layout()

        out_path = os.path.join(args.out_dir, f"budget{budget}.pdf")
        plt.savefig(out_path, bbox_inches="tight")
        plt.close()
        print(f"Saved → {out_path}")

    # ── CSV summary ─────────────────────────────────────────────────────────
    csv_path = os.path.join(args.out_dir, "threshold_sensitivity.csv")
    with open(csv_path, "w") as f:
        f.write("\n".join(csv_rows))
    print(f"Saved → {csv_path}")


if __name__ == "__main__":
    main()
