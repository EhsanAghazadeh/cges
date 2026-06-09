"""DSC — Difficulty-Adaptive Self-Consistency baseline.

Pure frequency-threshold adaptive early stopping: sample one response at a
time and stop once the top-answer fraction >= gamma, or budget is exhausted.
No external confidence signal — this distinguishes it from CGES (which uses
token logprobs / MARS / RM) and from ASC (which uses a Bayesian Beta/Dirichlet
posterior). DSC uses raw vote counts only.

Reference: "Make Every Penny Count: Difficulty-Adaptive Self-Consistency
for Cost-Efficient Reasoning" (NAACL 2025)

Output format matches parse_cges in aggregate_results.py so it plugs in
without changes to the aggregation pipeline.

Usage:
    python src/dsc_baseline.py results/AIME24/QwenR1/seeds/seed0_budget16.csv \\
        --thresholds 0.5 0.6 0.7 0.8 0.9 0.95 0.99 0.999 \\
        --llm_call_limit_list 4 8 16
"""

import argparse
import ast
import sys
import time

sys.set_int_max_str_digits(0)

import numpy as np
import pandas as pd

from utils import is_math_equiv


def _precompute(all_answers, gold_answers, max_budget):
    """Pre-compute per-question group assignments and gold correctness.

    For each question q:
      group_ids[q][n]   = group index assigned to answer n (0-indexed)
      top_counts[q][n]  = cumulative top-group count after seeing n+1 answers
      reps[q]           = group representative strings
      correct[q]        = True if the majority-group representative == gold

    Doing this once avoids re-running is_math_equiv 27× per answer.
    """
    n_q = len(all_answers)
    group_ids_list  = []
    top_counts_list = []
    reps_list       = []
    correct_list    = []

    for q in range(n_q):
        answers = [str(a) for a in all_answers[q][:max_budget]]
        gold    = str(gold_answers[q])

        groups: list[list] = []  # [[representative, count], ...]
        gids   = []
        tops   = []
        cur_top = 0

        for ans in answers:
            placed = False
            for gi, g in enumerate(groups):
                if is_math_equiv(g[0], ans):
                    g[1] += 1
                    gids.append(gi)
                    placed = True
                    if g[1] > cur_top:
                        cur_top = g[1]
                    break
            if not placed:
                groups.append([ans, 1])
                gids.append(len(groups) - 1)
                if cur_top == 0:
                    cur_top = 1
            tops.append(cur_top)

        group_ids_list.append(gids)
        top_counts_list.append(tops)
        reps_list.append([g[0] for g in groups])

        # Majority group representative (after seeing all max_budget answers)
        if groups:
            pred = max(groups, key=lambda g: g[1])[0]
            correct_list.append(is_math_equiv(pred, gold))
        else:
            correct_list.append(False)

    return group_ids_list, top_counts_list, reps_list, correct_list


def evaluate(df, threshold, llm_call_limit, n_init=2,
             _precomp=None, per_q_budgets=None):
    """DSC: stop when top-answer fraction >= threshold, or per-question budget exhausted.

    per_q_budgets: list of per-question max budgets (from difficulty ranking).
                   If None, all questions share llm_call_limit.
    """
    if _precomp is None:
        all_answers  = [ast.literal_eval(df["all_answers"].iloc[i]) for i in range(len(df))]
        gold_answers = [df["gold_answer"].iloc[i] for i in range(len(df))]
        group_ids_list, top_counts_list, reps_list, correct_list = \
            _precompute(all_answers, gold_answers, llm_call_limit)
    else:
        group_ids_list, top_counts_list, reps_list, correct_list = _precomp

    preds            = []
    per_sample_calls = []
    total_calls      = 0

    for q in range(len(df)):
        q_limit    = per_q_budgets[q] if per_q_budgets is not None else llm_call_limit
        top_counts = top_counts_list[q]
        budget     = min(q_limit, len(top_counts))
        stopped_at = budget

        for n in range(budget):
            top_count = top_counts[n]
            if n + 1 >= n_init and top_count / (n + 1) >= threshold:
                stopped_at = n + 1
                break

        # Majority representative from all answers up to stopped_at
        # Use group with highest count among first stopped_at answers
        group_counts: dict[int, int] = {}
        for gi in group_ids_list[q][:stopped_at]:
            group_counts[gi] = group_counts.get(gi, 0) + 1
        if group_counts:
            best_gi = max(group_counts, key=lambda k: group_counts[k])
            pred = reps_list[q][best_gi]
        else:
            pred = ""

        preds.append(pred)
        per_sample_calls.append(stopped_at)
        total_calls += stopped_at

    # Correctness: re-check preds vs gold (preds may differ from full-budget pred)
    correct = [is_math_equiv(p, str(df["gold_answer"].iloc[i]))
               for i, p in enumerate(preds)]
    acc = round(sum(correct) / len(correct) * 100, 2)
    return total_calls / len(df), acc, per_sample_calls, preds


def _load_per_question_budgets(difficulty_csv, df_seed, global_limit):
    """Map difficulty scores to per-question max budgets.

    Replicates the DSC budget allocation: split questions into hard/medium/easy
    thirds and assign limits proportionally (hard=global_limit,
    medium=global_limit//2, easy=global_limit//4, min 2).

    Returns a list of per-question budget limits aligned to df_seed row order.
    """
    df_diff = pd.read_csv(difficulty_csv)
    # Match on question text — difficulty CSV was built from the pool CSV
    # which has the same questions as the seed CSV.
    q_to_score = dict(zip(df_diff["question"], df_diff["difficulty_score"]))

    scores = []
    for q in df_seed["question"]:
        scores.append(q_to_score.get(q, float("nan")))
    scores = np.array(scores, dtype=float)

    # Fill missing with median
    if np.any(np.isnan(scores)):
        median = float(np.nanmedian(scores))
        scores = np.where(np.isnan(scores), median, scores)

    # Tertile-based allocation (hard=top-third, easy=bottom-third)
    t33, t66 = np.percentile(scores, [33, 66])
    budgets = []
    for s in scores:
        if s >= t66:                          # hard
            budgets.append(global_limit)
        elif s >= t33:                        # medium
            budgets.append(max(2, global_limit // 2))
        else:                                 # easy
            budgets.append(max(2, global_limit // 4))
    return budgets


def main():
    parser = argparse.ArgumentParser(
        description="DSC frequency-threshold adaptive SC baseline")
    parser.add_argument("csv_file")
    parser.add_argument("--thresholds", nargs="+", type=float,
                        default=[0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 0.999, 0.9999])
    parser.add_argument("--llm_call_limit_list", nargs="+", type=int, default=[16])
    parser.add_argument("--n_init", type=int, default=2,
                        help="Minimum responses before checking consistency (default 2)")
    parser.add_argument("--difficulty_csv", default=None,
                        help="Per-question difficulty scores from dsc_difficulty_rank.py "
                             "(enables full DSC with prior difficulty allocation)")
    parser.add_argument("--output_file", default=None)
    args = parser.parse_args()

    df = pd.read_csv(args.csv_file)

    if args.difficulty_csv:
        print("Confidence: DSC (frequency threshold + difficulty-based budget allocation)")
    else:
        print("Confidence: DSC (frequency threshold, no external signal)")
    print(f"{0.0:.4f}ms per response")

    print(f"{'limit':>6}  {'gamma':>7}  {'#Calls':>8}  {'Acc (%)':>8}  {'Eval time (s)':>14}")
    print("-" * 52)

    max_budget = max(args.llm_call_limit_list)
    print(f"Pre-computing equivalences (budget={max_budget})…", flush=True)
    all_answers  = [ast.literal_eval(df["all_answers"].iloc[i]) for i in range(len(df))]
    gold_answers = [df["gold_answer"].iloc[i] for i in range(len(df))]
    precomp = _precompute(all_answers, gold_answers, max_budget)
    print("Done.", flush=True)

    preds = per_sample_calls = None
    for limit in args.llm_call_limit_list:
        # Per-question budget: use difficulty allocation if provided, else uniform
        if args.difficulty_csv:
            per_q_budgets = _load_per_question_budgets(args.difficulty_csv, df, limit)
        else:
            per_q_budgets = None

        for thr in args.thresholds:
            t0 = time.time()
            avg_calls, acc, per_sample_calls, preds = evaluate(
                df, thr, limit, args.n_init, _precomp=precomp,
                per_q_budgets=per_q_budgets)
            t_eval = time.time() - t0
            print(f"{limit:>6}  {thr:>7.4f}  {avg_calls:>8.2f}  {acc:>8.2f}  {t_eval:>14.4f}",
                  flush=True)

    if args.output_file and preds is not None:
        df["preds"]                    = preds
        df["each_sample_num_llm_calls"] = per_sample_calls
        df.to_csv(args.output_file, index=False)


if __name__ == "__main__":
    main()
