"""Minority-correct recovery analysis.

Finds questions where SC@16 / DSC / ASC all predict wrong but CGES-LNS is
correct — demonstrating that confidence-weighted stopping recovers minority
answers that frequency-only methods miss.

For each such question the script shows the vote distribution (how many of
the 16 responses voted for each candidate answer) alongside the average LNS
confidence per candidate, making clear WHY CGES succeeds: the minority-correct
responses have distinctly higher confidence.

Usage:
    python src/analysis_minority_recovery.py \\
        --pool_csvs \\
            results/AIME24/QwenR1/self_con_seed0_budget100_acc80.0_with_logprobs.csv \\
            results/MATH500/Qwen/self_con_seed0_budget100_acc76.8_with_logprobs.csv \\
        --diff_csvs \\
            results/AIME24/QwenR1/seeds/dsc_difficulty.csv \\
            results/MATH500/Qwen/seeds/dsc_difficulty.csv \\
        --budget 16 --gamma 0.95 \\
        --out_dir figures/minority_recovery
"""

import argparse
import ast
import os
import sys
sys.set_int_max_str_digits(0)
from collections import Counter
from math import prod

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

from utils import is_math_equiv
from score import compute_answer_scores


# ── Confidence ────────────────────────────────────────────────────────────────

def lns_arith(token_probs):
    return float(np.mean(token_probs)) if len(token_probs) else 0.0


def _get_confidences(df, budget):
    """Return list of lists: confidences[q][r] for r in 0..budget-1."""
    confs = []
    for i in range(len(df)):
        lps = ast.literal_eval(df["logprobs"].iloc[i])
        row = [lns_arith(lp) for lp in lps[:budget]]
        confs.append(row)
    return confs


# ── Per-question prediction helpers ──────────────────────────────────────────

def sc_pred(answers):
    """Standard majority vote."""
    groups = []
    for ans in answers:
        placed = False
        for grp in groups:
            if is_math_equiv(grp[0], ans):
                grp[1] += 1
                placed = True
                break
        if not placed:
            groups.append([ans, 1])
    return max(groups, key=lambda g: g[1])[0]


def cges_pred(answers, confidences, threshold, budget):
    """CGES-LNS stopping — returns (prediction, n_calls)."""
    scores = compute_answer_scores(answers[:1], confidences[:1])
    n_calls = 1
    for step in range(budget - 1):
        best = max(v for k, v in scores.items() if k is not None)
        if best >= threshold:
            break
        n_calls += 1
        scores = compute_answer_scores(answers[:n_calls], confidences[:n_calls])
    pred = max(((k, v) for k, v in scores.items() if k is not None),
               key=lambda x: x[1])[0]
    return pred, n_calls


def dsc_pred(answers, budget, threshold, diff_score=None, global_limit=16):
    """DSC frequency-threshold stopping with optional difficulty budget."""
    if diff_score is not None:
        # tertile-based budget (hard/medium/easy) — approximated with global_limit
        q_budget = budget   # passed in already adjusted
    else:
        q_budget = budget

    groups = []
    cur_top = 0
    for n, ans in enumerate(answers[:q_budget]):
        placed = False
        for g in groups:
            if is_math_equiv(g[0], ans):
                g[1] += 1
                if g[1] > cur_top:
                    cur_top = g[1]
                placed = True
                break
        if not placed:
            groups.append([ans, 1])
            if cur_top == 0:
                cur_top = 1
        if n + 1 >= 2 and cur_top / (n + 1) >= threshold:
            break
    return max(groups, key=lambda g: g[1])[0]


def asc_beta_pred(answers, budget):
    """ASC-Beta: use full budget (ASC stops based on posterior — approximated
    here by assuming it uses all budget responses since we don't have the
    saved per-question stopping point; using all budget is the safe upper
    bound and gives the same final answer as SC@budget)."""
    return sc_pred(answers[:budget])


# ── Group answers by equivalence ──────────────────────────────────────────────

def group_answers(answers, confidences):
    """Returns list of (representative, [indices]) sorted by count desc."""
    groups = []   # (rep, [indices])
    for i, ans in enumerate(answers):
        placed = False
        for g in groups:
            if is_math_equiv(g[0], ans):
                g[1].append(i)
                placed = True
                break
        if not placed:
            groups.append([ans, [i]])
    groups.sort(key=lambda g: len(g[1]), reverse=True)
    return groups   # [(rep, [indices]), ...]


# ── Main analysis ─────────────────────────────────────────────────────────────

def find_recovery_cases(df, diff_csv, budget, gamma_cges, gamma_dsc, task):
    confs   = _get_confidences(df, budget)
    answers = [ast.literal_eval(df["all_answers"].iloc[i]) for i in range(len(df))]
    golds   = [str(df["gold_answer"].iloc[i]) for i in range(len(df))]

    # DSC difficulty budget per question (tertile)
    dsc_budgets = [budget] * len(df)
    if diff_csv and os.path.exists(diff_csv):
        df_diff   = pd.read_csv(diff_csv)
        q_to_sc   = dict(zip(df_diff["question"], df_diff["difficulty_score"]))
        scores_d  = np.array([q_to_sc.get(q, np.nan) for q in df["question"]], dtype=float)
        if np.any(np.isnan(scores_d)):
            scores_d = np.where(np.isnan(scores_d), float(np.nanmedian(scores_d)), scores_d)
        t33, t66  = np.percentile(scores_d, [33, 66])
        for i, s in enumerate(scores_d):
            if s >= t66:
                dsc_budgets[i] = budget
            elif s >= t33:
                dsc_budgets[i] = max(2, budget // 2)
            else:
                dsc_budgets[i] = max(2, budget // 4)

    cases = []
    for q in range(len(df)):
        ans = answers[q][:budget]
        con = confs[q][:budget]
        gold = golds[q]

        p_sc    = sc_pred(ans)
        p_cges, n_calls = cges_pred(ans, con, gamma_cges, budget)
        p_dsc   = dsc_pred(ans, dsc_budgets[q], gamma_dsc)
        p_asc   = asc_beta_pred(ans, budget)  # same final answer as SC@budget

        sc_ok   = is_math_equiv(p_sc,   gold)
        cges_ok = is_math_equiv(p_cges, gold)
        dsc_ok  = is_math_equiv(p_dsc,  gold)
        asc_ok  = is_math_equiv(p_asc,  gold)

        if cges_ok and not sc_ok:
            groups = group_answers(ans, con)
            # minority fraction = fraction of responses for the correct answer
            correct_grp = next(
                (g for g in groups if is_math_equiv(g[0], gold)), None)
            if correct_grp is None:
                continue
            minority_frac = len(correct_grp[1]) / len(ans)
            avg_conf_correct = np.mean([con[i] for i in correct_grp[1]])
            avg_conf_wrong   = np.mean(
                [con[i] for g in groups for i in g[1]
                 if not is_math_equiv(g[0], gold)])

            cases.append({
                "task":             task,
                "q_idx":            q,
                "question":         df["question"].iloc[q][:120] + "…",
                "gold":             gold,
                "minority_frac":    minority_frac,
                "avg_conf_correct": avg_conf_correct,
                "avg_conf_wrong":   avg_conf_wrong,
                "conf_gap":         avg_conf_correct - avg_conf_wrong,
                "n_calls_cges":     n_calls,
                "sc_ok":            sc_ok,
                "cges_ok":          cges_ok,
                "dsc_ok":           dsc_ok,
                "asc_ok":           asc_ok,
                "groups":           groups,
                "confs":            con,
                "answers":          ans,
            })

    # Sort by conf_gap descending (clearest examples first)
    cases.sort(key=lambda c: c["conf_gap"], reverse=True)
    return cases


# ── Figure ────────────────────────────────────────────────────────────────────

def plot_examples(cases, out_dir, n_examples=6, budget=16):
    os.makedirs(out_dir, exist_ok=True)

    selected = cases[:n_examples]
    if not selected:
        print("No minority-correct recovery cases found.")
        return

    ncols = min(3, len(selected))
    nrows = (len(selected) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(5.5 * ncols, 4.2 * nrows))
    axes_flat = np.array(axes).flatten() if len(selected) > 1 else [axes]

    for ax, case in zip(axes_flat, selected):
        groups  = case["groups"]
        confs   = case["confs"]
        gold    = case["gold"]

        bar_labels, bar_counts, bar_colors, bar_avg_conf = [], [], [], []
        for rep, indices in groups:
            correct = is_math_equiv(rep, gold)
            label   = (rep[:18] + "…") if len(rep) > 18 else rep
            avg_c   = float(np.mean([confs[i] for i in indices]))
            bar_labels.append(label)
            bar_counts.append(len(indices))
            bar_colors.append("#2ca02c" if correct else "#d62728")
            bar_avg_conf.append(avg_c)

        x = np.arange(len(bar_labels))
        bars = ax.bar(x, bar_counts, color=bar_colors, alpha=0.85, width=0.6)

        # Annotate bars with avg confidence
        for bar, avg_c in zip(bars, bar_avg_conf):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.08,
                    f"conf={avg_c:.3f}",
                    ha="center", va="bottom", fontsize=7.5, fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels(bar_labels, fontsize=8, rotation=15, ha="right")
        ax.set_ylabel("# responses", fontsize=9)
        ax.set_ylim(0, budget + 2)
        ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))

        # Method result legend inside axes
        method_lines = [
            f"SC   {'✓' if case['sc_ok']   else '✗'}",
            f"DSC  {'✓' if case['dsc_ok']  else '✗'}",
            f"ASC  {'✓' if case['asc_ok']  else '✗'}",
            f"CGES {'✓' if case['cges_ok'] else '✗'}  ({case['n_calls_cges']} calls)",
        ]
        colors_m = [
            "#555" if case["sc_ok"]   else "#d62728",
            "#555" if case["dsc_ok"]  else "#d62728",
            "#555" if case["asc_ok"]  else "#d62728",
            "#2ca02c" if case["cges_ok"] else "#d62728",
        ]
        for k, (txt, col) in enumerate(zip(method_lines, colors_m)):
            ax.text(0.98, 0.97 - k * 0.10, txt,
                    transform=ax.transAxes,
                    ha="right", va="top", fontsize=8,
                    color=col, fontfamily="monospace")

        title = f"[{case['task']}] minority={case['minority_frac']*100:.0f}%"
        ax.set_title(title, fontsize=9, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)

    # Legend
    patches = [
        mpatches.Patch(color="#2ca02c", label="Correct answer"),
        mpatches.Patch(color="#d62728", label="Wrong answer"),
    ]
    fig.legend(handles=patches, loc="lower center", ncol=2,
               fontsize=9, bbox_to_anchor=(0.5, -0.02))

    # Hide unused axes
    for ax in axes_flat[len(selected):]:
        ax.set_visible(False)

    plt.tight_layout(rect=[0, 0.04, 1, 1])
    out = os.path.join(out_dir, "minority_recovery.pdf")
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"Saved → {out}")


def print_summary(all_cases, budget):
    total_recoveries = len(all_cases)
    sc_also_wrong_dsc  = sum(1 for c in all_cases if not c["dsc_ok"])
    sc_also_wrong_asc  = sum(1 for c in all_cases if not c["asc_ok"])
    sc_also_wrong_both = sum(1 for c in all_cases if not c["dsc_ok"] and not c["asc_ok"])

    print(f"\n{'='*60}")
    print(f"CGES minority-correct recovery (budget={budget})")
    print(f"{'='*60}")
    print(f"Total cases CGES correct, SC wrong:          {total_recoveries}")
    print(f"  of which DSC also wrong:                   {sc_also_wrong_dsc}")
    print(f"  of which ASC also wrong:                   {sc_also_wrong_asc}")
    print(f"  of which BOTH DSC and ASC also wrong:      {sc_also_wrong_both}")
    print()

    by_task = {}
    for c in all_cases:
        by_task.setdefault(c["task"], []).append(c)
    for task, cases in sorted(by_task.items()):
        n = len(cases)
        n_dsc = sum(1 for c in cases if not c["dsc_ok"])
        n_asc = sum(1 for c in cases if not c["asc_ok"])
        avg_frac = np.mean([c["minority_frac"] for c in cases])
        avg_gap  = np.mean([c["conf_gap"]      for c in cases])
        print(f"  {task:<12}: {n:>3} recovered  "
              f"(DSC also wrong: {n_dsc}, ASC also wrong: {n_asc}, "
              f"avg minority={avg_frac*100:.1f}%, avg conf_gap={avg_gap:.3f})")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool_csvs",  nargs="+", required=True,
                        help="Pool CSVs with logprobs (one per task)")
    parser.add_argument("--diff_csvs",  nargs="*", default=[],
                        help="DSC difficulty CSVs aligned to pool_csvs")
    parser.add_argument("--task_names", nargs="*", default=[],
                        help="Task name labels (inferred from paths if omitted)")
    parser.add_argument("--budget",     type=int,   default=16)
    parser.add_argument("--gamma",      type=float, default=0.95,
                        help="CGES stopping threshold (default 0.95)")
    parser.add_argument("--gamma_dsc",  type=float, default=0.9,
                        help="DSC frequency threshold (default 0.9)")
    parser.add_argument("--n_examples", type=int,   default=6)
    parser.add_argument("--out_dir",    default="figures/minority_recovery")
    args = parser.parse_args()

    all_cases = []
    diff_csvs = args.diff_csvs + [None] * len(args.pool_csvs)

    for i, pool_csv in enumerate(args.pool_csvs):
        if not os.path.exists(pool_csv):
            print(f"WARNING: {pool_csv} not found — skipping")
            continue

        # Infer task name
        if i < len(args.task_names):
            task = args.task_names[i]
        else:
            parts = os.path.normpath(pool_csv).split(os.sep)
            task = parts[-3] if len(parts) >= 3 else f"task{i}"

        diff_csv = diff_csvs[i] if i < len(diff_csvs) else None

        df = pd.read_csv(pool_csv)
        print(f"Loaded {task}: {len(df)} questions")

        cases = find_recovery_cases(
            df, diff_csv, args.budget, args.gamma, args.gamma_dsc, task)
        print(f"  → {len(cases)} minority-correct recovery cases")
        all_cases.extend(cases)

    if not all_cases:
        print("No recovery cases found across all tasks.")
        return

    print_summary(all_cases, args.budget)

    # Filter to strongest examples: CGES right, all of SC/DSC/ASC wrong
    strong = [c for c in all_cases if not c["dsc_ok"] and not c["asc_ok"]]
    plot_cases = strong if strong else all_cases
    plot_examples(plot_cases, args.out_dir, args.n_examples, args.budget)

    # Save summary CSV
    os.makedirs(args.out_dir, exist_ok=True)
    summary = [{k: v for k, v in c.items()
                if k not in ("groups", "confs", "answers")}
               for c in all_cases]
    pd.DataFrame(summary).to_csv(
        os.path.join(args.out_dir, "minority_recovery_cases.csv"), index=False)
    print(f"Cases saved → {args.out_dir}/minority_recovery_cases.csv")


if __name__ == "__main__":
    main()
