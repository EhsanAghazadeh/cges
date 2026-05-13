"""Self-Consistency (SC) baseline evaluation.

Reads a pre-generated response CSV and reports majority-vote accuracy at every
budget level from 1 to max_budget, so a single run produces the full SC curve.

Usage:
    python src/sc_baseline.py results/MATH500/self_con_seed42_budget16_...csv
    python src/sc_baseline.py results/GPQA/...csv --is_mc --max_budget 16
"""

import argparse
import ast
import sys
sys.set_int_max_str_digits(0)
import time

import pandas as pd

from utils import is_math_equiv, most_common_math


def is_correct(pred, gold, is_mc: bool) -> bool:
    if is_mc:
        return (is_math_equiv(pred, str(gold).upper()) or
                is_math_equiv(pred, str(gold).lower()))
    return is_math_equiv(pred, str(gold))


def evaluate(all_answers, all_gold, is_mc: bool, budget: int):
    preds = [
        most_common_math(a[:budget])[0][0] if a else ""
        for a in all_answers
    ]
    correct = [is_correct(p, g, is_mc) for p, g in zip(preds, all_gold)]
    return round(sum(correct) / len(correct) * 100, 2), preds


def main():
    parser = argparse.ArgumentParser(description="SC baseline: majority-vote accuracy vs budget")
    parser.add_argument("csv_file", help="CSV produced by generate_responses.py")
    parser.add_argument("--is_mc", action="store_true", default=False,
                        help="MC task — use case-insensitive gold comparison")
    parser.add_argument("--max_budget", type=int, default=None,
                        help="Maximum budget to evaluate (default: all available)")
    args = parser.parse_args()

    df = pd.read_csv(args.csv_file)
    all_answers = [ast.literal_eval(df["all_answers"][i]) for i in range(len(df))]
    all_gold    = list(df["gold_answer"])

    max_budget = args.max_budget or max(len(a) for a in all_answers)

    print(f"{'#Calls':>7}  {'Acc (%)':>8}  {'Eval time (s)':>14}")
    print("-" * 35)
    for budget in range(1, max_budget + 1):
        t0 = time.time()
        acc, _ = evaluate(all_answers, all_gold, args.is_mc, budget)
        t_eval = time.time() - t0
        print(f"{budget:>7}  {acc:>8.2f}  {t_eval:>14.4f}")


if __name__ == "__main__":
    main()
