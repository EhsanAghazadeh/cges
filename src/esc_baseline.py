"""Early-Stopping Self-Consistency (ESC) baseline — Li et al. (2024).

Processes pre-collected answers in non-overlapping windows of size w.
Stops as soon as all w answers in a window are mutually equivalent.
The final prediction is the majority over all answers seen so far.

Usage:
    python src/esc_baseline.py results/MATH500/self_con_...csv --window_size 4 8
"""

import argparse
import ast
import sys
sys.set_int_max_str_digits(0)
import time

import pandas as pd

from utils import is_math_equiv, most_common_math


def esc_evaluate(all_answers, all_gold, window_size: int):
    """Evaluate ESC for one window size.  Returns (avg_calls, accuracy)."""
    final_preds = []
    total_calls = 0

    for answers in all_answers:
        collected = []
        n_windows = len(answers) // window_size + min(1, len(answers) % window_size)

        for i in range(n_windows):
            window = answers[i * window_size: (i + 1) * window_size]
            collected.extend(window)
            # Stop when all answers in this window agree
            if most_common_math(window)[0][1] == window_size:
                break

        final_preds.append(most_common_math(collected)[0][0])
        total_calls += len(collected)

    correct = [is_math_equiv(p, str(g)) for p, g in zip(final_preds, all_gold)]
    acc = round(sum(correct) / len(correct) * 100, 2)
    return total_calls / len(all_answers), acc


def main():
    parser = argparse.ArgumentParser(description="ESC baseline evaluation")
    parser.add_argument("csv_file", help="CSV produced by generate_responses.py")
    parser.add_argument("--window_size", nargs="+", type=int, default=[4, 8],
                        help="Window size(s) to evaluate (default: 4 8)")
    args = parser.parse_args()

    df = pd.read_csv(args.csv_file)
    all_answers = [ast.literal_eval(df["all_answers"][i]) for i in range(len(df))]
    all_gold    = list(df["gold_answer"])

    print(f"{'w':>4}  {'#Calls':>8}  {'Acc (%)':>8}  {'Eval time (s)':>14}")
    print("-" * 42)
    for w in args.window_size:
        t0 = time.time()
        avg_calls, acc = esc_evaluate(all_answers, all_gold, w)
        t_eval = time.time() - t0
        print(f"{w:>4}  {avg_calls:>8.2f}  {acc:>8.2f}  {t_eval:>14.4f}")


if __name__ == "__main__":
    main()
