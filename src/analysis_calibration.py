"""Calibration analysis for CGES confidence variants.

For each confidence method, groups responses into bins by confidence score
and checks whether the fraction of correct responses matches the confidence
value (reliability diagram).  Also reports ECE (Expected Calibration Error)
and Brier score.

Reads the merged pool CSV (100 responses/question) — no new generation needed.

Usage:
    python src/analysis_calibration.py \
        --pool_csv results/GSM8K/self_con_seed0_budget100_acc93.62_models[Qwen]_with_logprobs.csv \
        --out_dir  figures/calibration_GSM8K

    # New layout:
    python src/analysis_calibration.py \
        --pool_csv results/GSM8K/Qwen/self_con_seed0_budget100_acc93.62_with_logprobs.csv \
        --out_dir  figures/calibration_GSM8K_Qwen
"""

import argparse
import ast
import math
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
sys.set_int_max_str_digits(0)

from utils import is_math_equiv


# ---------------------------------------------------------------------------
# Confidence functions (mirrors cges_lns.py)
# ---------------------------------------------------------------------------

def lns_arith(probs):
    return float(np.mean(probs)) if probs else 0.0


def lns_geom(probs):
    if not probs:
        return 0.0
    return float(np.exp(np.mean(np.log(np.clip(probs, 1e-10, 1.0)))))


def bottom10(probs, window=1024):
    probs = np.asarray(probs)
    if len(probs) == 0:
        return 0.0
    groups = [probs[i: i + window].mean() for i in range(0, len(probs), window) if len(probs[i:i+window]) > 0]
    n_bot  = max(1, math.ceil(len(groups) * 0.10))
    return float(np.mean(sorted(groups)[:n_bot]))


def tail_conf(probs, tail_len=2048):
    tail = probs[-tail_len:] if len(probs) > tail_len else probs
    return float(np.mean(tail)) if len(tail) > 0 else 0.0


CONF_METHODS = {
    "LNS-Arith":    lns_arith,
    "LNS-Geom":     lns_geom,
    "DeepConf-B10": bottom10,
    "DeepConf-Tail": tail_conf,
}

COLORS = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3"]


# ---------------------------------------------------------------------------
# Calibration metrics
# ---------------------------------------------------------------------------

def calibration_curve(confs, correct, n_bins=10):
    """Return (bin_centers, bin_acc, bin_weight) for a reliability diagram."""
    bins = np.linspace(0, 1, n_bins + 1)
    centers, accs, weights = [], [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (confs >= lo) & (confs < hi)
        if mask.sum() == 0:
            continue
        centers.append((lo + hi) / 2)
        accs.append(correct[mask].mean())
        weights.append(mask.sum() / len(confs))
    return np.array(centers), np.array(accs), np.array(weights)


def ece(centers, accs, weights):
    return float(np.sum(weights * np.abs(accs - centers)))


def brier_score(confs, correct):
    return float(np.mean((confs - correct.astype(float)) ** 2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool_csv", required=True)
    parser.add_argument("--out_dir",  default="figures")
    parser.add_argument("--n_bins",   type=int, default=10)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print(f"Loading {args.pool_csv} …")
    df = pd.read_csv(args.pool_csv)
    print(f"  {len(df)} questions")

    # Per-response correctness: does this response's answer match gold?
    raw_probs    = [ast.literal_eval(df["logprobs"].iloc[i])       for i in range(len(df))]
    all_answers  = [ast.literal_eval(df["all_answers"].iloc[i])    for i in range(len(df))]
    golds        = list(df["gold_answer"])

    per_resp_correct = []   # flat list of booleans
    per_resp_conf    = {m: [] for m in CONF_METHODS}

    print("Computing per-response correctness and confidence scores …")
    for q in range(len(df)):
        gold    = str(golds[q])
        answers = all_answers[q]
        probs_q = raw_probs[q]

        for ans, probs in zip(answers, probs_q):
            correct = is_math_equiv(str(ans), gold)
            per_resp_correct.append(correct)
            for name, fn in CONF_METHODS.items():
                per_resp_conf[name].append(fn(probs))

    correct_arr = np.array(per_resp_correct, dtype=float)
    total = len(correct_arr)
    print(f"  Total responses: {total} | overall correctness: {correct_arr.mean()*100:.1f}%")

    # ── Reliability diagram ─────────────────────────────────────────────────
    fig, axes = plt.subplots(1, len(CONF_METHODS), figsize=(4 * len(CONF_METHODS), 4),
                             sharey=True)

    summary_rows = []
    for ax, (color, (name, fn)) in zip(axes, zip(COLORS, CONF_METHODS.items())):
        confs = np.array(per_resp_conf[name])
        centers, accs, weights = calibration_curve(confs, correct_arr, args.n_bins)

        ece_val    = ece(centers, accs, weights)
        brier_val  = brier_score(confs, correct_arr)
        mean_conf  = confs.mean()
        mean_acc   = correct_arr.mean()

        # Perfect calibration line
        ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5, label="Perfect")
        # Bars for each bin
        ax.bar(centers, accs, width=0.9 / args.n_bins, color=color, alpha=0.6,
               edgecolor="white", label=name)
        ax.set_title(f"{name}\nECE={ece_val:.3f} | Brier={brier_val:.3f}", fontsize=10)
        ax.set_xlabel("Confidence", fontsize=10)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)

        summary_rows.append({
            "method":     name,
            "ECE":        round(ece_val, 4),
            "Brier":      round(brier_val, 4),
            "mean_conf":  round(mean_conf, 4),
            "mean_acc":   round(mean_acc, 4),
            "gap":        round(abs(mean_conf - mean_acc), 4),
        })
        print(f"  {name}: ECE={ece_val:.4f}  Brier={brier_val:.4f}  "
              f"mean_conf={mean_conf:.3f}  mean_acc={mean_acc:.3f}")

    axes[0].set_ylabel("Accuracy", fontsize=10)
    plt.suptitle("Confidence Calibration (per-response)", fontsize=12)
    plt.tight_layout()

    out_pdf = os.path.join(args.out_dir, "calibration.pdf")
    plt.savefig(out_pdf, bbox_inches="tight")
    print(f"\nSaved → {out_pdf}")

    # ── Summary CSV ─────────────────────────────────────────────────────────
    summary = pd.DataFrame(summary_rows)
    csv_path = os.path.join(args.out_dir, "calibration_summary.csv")
    summary.to_csv(csv_path, index=False)
    print(f"Saved → {csv_path}")
    print(f"\n{summary.to_string(index=False)}")


if __name__ == "__main__":
    main()
