"""Create a seed-specific subsampled CSV from a large response pool.

Takes a CSV with N_pool samples per question, shuffles each question's
responses with the given seed, and writes a new CSV with only budget
samples per question.  This lets you simulate multiple experimental seeds
from a single expensive LLM generation run.

Usage:
    python src/subsample.py results/MATH500/self_con_seed0_budget100_...csv \\
        --seed 42 --budget 16 \\
        --output results/MATH500/self_con_seed42_budget16_...csv
"""

import argparse
import ast
import sys
sys.set_int_max_str_digits(0)
import json

import numpy as np
import pandas as pd

from utils import is_math_equiv, most_common_math


def is_correct(pred, gold, is_mc):
    if is_mc:
        return (is_math_equiv(pred, str(gold).upper()) or
                is_math_equiv(pred, str(gold).lower()))
    return is_math_equiv(pred, str(gold))


def subsample(df, seed: int, budget: int, is_mc: bool):
    rng = np.random.default_rng(seed)
    rows = []

    for i in range(len(df)):
        answers     = ast.literal_eval(df["all_answers"][i])
        predictions = ast.literal_eval(df["all_predictions"][i])
        logprobs    = ast.literal_eval(df["logprobs"][i])

        pool = list(range(len(answers)))
        rng.shuffle(pool)
        idx = pool[:budget]

        sub_answers     = [answers[j]     for j in idx]
        sub_predictions = [predictions[j] for j in idx]
        sub_logprobs    = [logprobs[j]    for j in idx]

        row = df.iloc[i].to_dict()
        row["all_answers"]     = json.dumps(sub_answers)
        row["all_predictions"] = json.dumps(sub_predictions)
        row["logprobs"]        = json.dumps(sub_logprobs)
        rows.append(row)

    out = pd.DataFrame(rows)

    # Recompute majority-vote pred and accuracy on the subsampled responses
    all_gold = list(df["gold_answer"])
    final_preds = [
        most_common_math(ast.literal_eval(out["all_answers"][i]))[0][0]
        for i in range(len(out))
    ]
    correctness = [is_correct(p, g, is_mc) for p, g in zip(final_preds, all_gold)]
    acc = round(sum(correctness) / len(correctness) * 100, 2)
    out["pred"]        = final_preds
    out["correctness"] = correctness
    return out, acc


def main():
    parser = argparse.ArgumentParser(
        description="Subsample budget responses per question from a large pool CSV")
    parser.add_argument("csv_file",
                        help="Pool CSV produced by generate_responses.py (large budget)")
    parser.add_argument("--seed",   type=int, required=True,
                        help="Random seed for shuffling")
    parser.add_argument("--budget", type=int, default=16,
                        help="Number of responses to keep per question (default: 16)")
    parser.add_argument("--is_mc",  action="store_true", default=False,
                        help="MC task — use case-insensitive correctness check")
    parser.add_argument("--output", default=None,
                        help="Output CSV path (auto-named if omitted)")
    args = parser.parse_args()

    df        = pd.read_csv(args.csv_file)
    out, acc  = subsample(df, args.seed, args.budget, args.is_mc)

    if args.output:
        out_path = args.output
    else:
        base     = args.csv_file.replace(".csv", "")
        out_path = f"{base}_subseed{args.seed}_budget{args.budget}_acc{acc}.csv"

    out.to_csv(out_path, index=False)
    print(f"Seed {args.seed:>3} | budget {args.budget} | acc {acc:.2f}% → {out_path}")


if __name__ == "__main__":
    main()
