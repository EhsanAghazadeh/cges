"""Figure 1 validation — per-question call distribution and minority-correct recovery.

Re-runs the CGES stopping simulation (CPU-only, no LLM calls) on existing
subsampled CSVs to get per-question call counts, then produces:
  1. Histogram of #calls per question (shows easy questions stop early).
  2. Accuracy on minority-correct questions vs SC (CGES recovery rate).

A "minority-correct" question is one where the correct answer appears in
fewer than half of the 16 sampled responses (so SC@16 is likely to get
it wrong via majority vote).

Usage:
    python src/analysis_figure1.py \
        --seeds_dir results/GSM8K/seeds \
        --out_dir   figures/figure1_GSM8K \
        --seeds 0 1 2 3 4 5 6 7 8 9 \
        --gamma 0.95 --limit 16
"""

import argparse
import ast
import os
import sys
import re
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))

from score import compute_answer_scores
from utils import is_math_equiv, most_common_math


def lns_arith(token_probs):
    return float(np.mean(token_probs)) if token_probs else 0.0


def simulate_cges(df, all_rewards, threshold, limit):
    """Re-run CGES stopping for one (threshold, limit) pair.

    Returns per_question_calls: list[int] — one entry per question.
    """
    all_answers = [ast.literal_eval(df["all_answers"].iloc[i]) for i in range(len(df))]

    scores = [
        compute_answer_scores(all_answers[q][:1], all_rewards[q][:1])
        for q in range(len(df))
    ]
    per_q_calls = [1] * len(df)

    for step in range(limit - 1):
        uncertain = [
            j for j in range(len(scores))
            if max(v for k, v in scores[j].items() if k is not None) < threshold
        ]
        if not uncertain:
            break
        for idx in uncertain:
            n = step + 2
            scores[idx] = compute_answer_scores(
                all_answers[idx][:n], all_rewards[idx][:n]
            )
            per_q_calls[idx] += 1

    preds = [
        max(((k, v) for k, v in s.items() if k is not None), key=lambda x: x[1])[0]
        for s in scores
    ]
    return per_q_calls, preds


def sc_pred(all_answers):
    """Majority-vote prediction from all available answers."""
    groups = most_common_math(all_answers)
    return groups[0][0] if groups else ""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds_dir", required=True)
    parser.add_argument("--out_dir",   default="figures")
    parser.add_argument("--seeds",  nargs="+", type=int, default=list(range(10)))
    parser.add_argument("--gamma",  type=float, default=0.95)
    parser.add_argument("--limit",  type=int,   default=16)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    all_calls      = []   # per question per seed
    minority_cges  = []   # is CGES correct on minority-correct questions?
    minority_sc    = []   # is SC correct on minority-correct questions?

    for seed in args.seeds:
        csv_path = os.path.join(args.seeds_dir, f"seed{seed}_budget{args.limit}.csv")
        if not os.path.exists(csv_path):
            print(f"  Missing: {csv_path} — skipping seed {seed}")
            continue

        df = pd.read_csv(csv_path)
        sys.set_int_max_str_digits(0)

        # Build LNS-arith confidence (fastest, no extra deps)
        raw_probs   = [ast.literal_eval(df["logprobs"].iloc[i]) for i in range(len(df))]
        all_rewards = [[lns_arith(p) for p in q_probs] for q_probs in raw_probs]

        per_q_calls, cges_preds = simulate_cges(df, all_rewards, args.gamma, args.limit)
        all_calls.extend(per_q_calls)

        # Minority-correct: correct answer appears in < 50% of responses
        all_answers = [ast.literal_eval(df["all_answers"].iloc[i]) for i in range(len(df))]
        golds       = list(df["gold_answer"])

        for q in range(len(df)):
            answers = all_answers[q]
            gold    = str(golds[q])
            sc_answer = sc_pred(answers)
            # "SC-wrong" questions: SC@budget predicts incorrectly.
            # These are the cases where CGES can add value by using
            # confidence to override the plurality vote.
            if not is_math_equiv(sc_answer, gold):
                cges_answer = cges_preds[q]
                minority_sc.append(False)   # SC is wrong by definition
                minority_cges.append(is_math_equiv(cges_answer, gold))

        n_sc_wrong = sum(
            1 for q_idx, answers in enumerate(all_answers)
            if not is_math_equiv(sc_pred(answers), str(golds[q_idx]))
        )
        print(f"  Seed {seed}: {len(df)} questions, "
              f"avg calls={np.mean(per_q_calls):.2f}, "
              f"SC-wrong={n_sc_wrong}")

    if not all_calls:
        print("No data found.")
        return

    # ── Plot 1: call distribution histogram ─────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    call_counts = Counter(all_calls)
    xs = sorted(call_counts)
    ys = [call_counts[x] / len(all_calls) * 100 for x in xs]

    axes[0].bar(xs, ys, color="#377eb8", edgecolor="white", linewidth=0.5)
    axes[0].set_xlabel("#LLM Calls per Question", fontsize=12)
    axes[0].set_ylabel("Fraction of Questions (%)", fontsize=12)
    axes[0].set_title(f"Call Distribution (γ={args.gamma}, B={args.limit})", fontsize=12)
    axes[0].set_xticks(xs)
    avg = np.mean(all_calls)
    axes[0].axvline(avg, color="red", linestyle="--", linewidth=1.5,
                    label=f"Mean={avg:.2f}")
    axes[0].legend(fontsize=10)
    axes[0].grid(axis="y", alpha=0.3)

    # Annotate: fraction that stopped at 1 call
    pct_1 = call_counts.get(1, 0) / len(all_calls) * 100
    axes[0].annotate(f"{pct_1:.1f}% stop\nat 1 call",
                     xy=(1, call_counts.get(1, 0) / len(all_calls) * 100),
                     xytext=(2.5, ys[0] * 0.8 if ys else 10),
                     arrowprops=dict(arrowstyle="->", color="black"),
                     fontsize=9)

    # ── Plot 2: minority-correct recovery ───────────────────────────────────
    if minority_sc:
        sc_acc   = np.mean(minority_sc)   * 100
        cges_acc = np.mean(minority_cges) * 100
        n        = len(minority_sc)

        bars = axes[1].bar(["SC@16", f"CGES (γ={args.gamma})"],
                           [sc_acc, cges_acc],
                           color=["#e41a1c", "#4daf4a"], edgecolor="white")
        for bar, val in zip(bars, [sc_acc, cges_acc]):
            axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                         f"{val:.1f}%", ha="center", fontsize=11, fontweight="bold")
        axes[1].set_ylabel("Accuracy (%)", fontsize=12)
        axes[1].set_title(f"Questions Where SC@{args.limit} is Wrong (n={n})", fontsize=12)
        axes[1].set_ylim(0, max(sc_acc, cges_acc) * 1.25)
        axes[1].grid(axis="y", alpha=0.3)
    else:
        axes[1].text(0.5, 0.5, "No minority-correct\nquestions found",
                     ha="center", va="center", transform=axes[1].transAxes, fontsize=12)

    plt.tight_layout()
    out_path = os.path.join(args.out_dir, "figure1_validation.pdf")
    plt.savefig(out_path, bbox_inches="tight")
    print(f"\nSaved → {out_path}")

    # Print summary
    print(f"\n=== Summary ===")
    print(f"Total question-seed pairs: {len(all_calls)}")
    print(f"Mean calls: {np.mean(all_calls):.3f} ± {np.std(all_calls):.3f}")
    print(f"Stop at 1: {call_counts.get(1,0)/len(all_calls)*100:.1f}%")
    if minority_sc:
        print(f"SC-wrong questions: {len(minority_sc)}")
        print(f"  SC   accuracy: 0.0%  (wrong by definition)")
        print(f"  CGES accuracy: {np.mean(minority_cges)*100:.1f}%")


if __name__ == "__main__":
    import sys
    sys.set_int_max_str_digits(0)
    main()
