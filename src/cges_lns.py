"""CGES with Length-Normalised Scoring (LNS) confidence.

Confidence C_t is the arithmetic (or geometric) mean of per-token probabilities
of the generated response.  Token probabilities are read from the logprobs
column saved by generate_responses.py.

Usage:
    # Arithmetic mean (default):
    python src/cges_lns.py results/MATH500/self_con_...csv \\
        --thresholds 0.8 0.9 0.95 0.99 --llm_call_limit_list 4 8 16

    # Geometric mean:
    python src/cges_lns.py results/MATH500/self_con_...csv \\
        --aggregation geom --thresholds 0.9 0.95
"""

import argparse
import ast
import math
import time

import numpy as np
import pandas as pd

from score import compute_answer_scores
from utils import is_math_equiv


# ---------------------------------------------------------------------------
# Confidence from token probabilities
# ---------------------------------------------------------------------------

def lns_arith(token_probs):
    """Arithmetic mean: (1/L) * sum(p_l)."""
    return float(np.mean(token_probs))


def lns_geom(token_probs):
    """Geometric mean: exp((1/L) * sum(log p_l))."""
    return float(np.exp(np.mean(np.log(np.clip(token_probs, 1e-10, 1.0)))))


# ---------------------------------------------------------------------------
# CGES evaluation loop (Algorithm 2)
# ---------------------------------------------------------------------------

def evaluate(df, all_rewards, threshold, llm_call_limit):
    """Run CGES early-stopping simulation for one (threshold, budget) pair."""
    # all_rewards[q][s] is the scalar confidence for question q, sample s
    all_answers = [ast.literal_eval(df["all_answers"][i]) for i in range(len(df))]

    scores = [
        compute_answer_scores(all_answers[q][:1], all_rewards[q][:1])
        for q in range(len(df))
    ]
    num_calls        = len(df)
    per_sample_calls = [1] * len(df)

    for step in range(llm_call_limit - 1):
        # Questions whose best candidate has not yet crossed gamma
        mask    = [max(v for k, v in scores[j].items() if k is not None) < threshold
                   for j in range(len(scores))]
        indices = np.nonzero(mask)[0]
        if not indices.size:
            break
        num_calls += len(indices)
        for idx in indices:
            n = step + 2
            scores[idx] = compute_answer_scores(all_answers[idx][:n],
                                                all_rewards[idx][:n])
            per_sample_calls[idx] += 1

    preds = [
        max(((k, v) for k, v in s.items() if k is not None), key=lambda x: x[1])[0]
        for s in scores
    ]
    correct = [is_math_equiv(p, str(df["gold_answer"][i]))
               for i, p in enumerate(preds)]
    acc = round(sum(correct) / len(correct) * 100, 2)
    return num_calls / len(df), acc, per_sample_calls, preds


def main():
    parser = argparse.ArgumentParser(description="CGES with LNS confidence")
    parser.add_argument("csv_file")
    parser.add_argument("--thresholds", nargs="+", type=float,
                        default=[0.8, 0.9, 0.95, 0.99, 0.999])
    parser.add_argument("--llm_call_limit_list", nargs="+", type=int, default=[16])
    parser.add_argument("--aggregation", choices=["arith", "geom"], default="arith",
                        help="arith = arithmetic mean (LNS[Arith]), "
                             "geom = geometric mean (LNS[Geom])")
    parser.add_argument("--output_file", default=None)
    args = parser.parse_args()

    df    = pd.read_csv(args.csv_file)
    agg   = lns_arith if args.aggregation == "arith" else lns_geom
    label = "LNS[Arithmetic mean]" if args.aggregation == "arith" else "LNS[Geometric mean]"

    # Build confidence scores from pre-computed token probabilities
    t0          = time.time()
    raw_probs   = [ast.literal_eval(df["logprobs"][i]) for i in range(len(df))]
    all_rewards = [[agg(sample_probs) for sample_probs in q_probs]
                   for q_probs in raw_probs]
    t_conf      = time.time() - t0
    n_responses = sum(len(q) for q in all_rewards)
    t_conf_per  = t_conf / n_responses if n_responses else 0.0
    print(f"Confidence: {label}")
    print(f"Confidence computation: {t_conf:.4f}s total | "
          f"{t_conf_per*1000:.4f}ms per response")

    print(f"{'limit':>6}  {'gamma':>7}  {'#Calls':>8}  {'Acc (%)':>8}  {'Eval time (s)':>14}")
    print("-" * 52)

    preds = per_sample_calls = None
    for limit in args.llm_call_limit_list:
        for thr in args.thresholds:
            t0 = time.time()
            avg_calls, acc, per_sample_calls, preds = evaluate(
                df, all_rewards, thr, limit)
            t_eval = time.time() - t0
            print(f"{limit:>6}  {thr:>7.4f}  {avg_calls:>8.2f}  {acc:>8.2f}  {t_eval:>14.4f}")

    if args.output_file and preds is not None:
        df["preds"]                    = preds
        df["each_sample_num_llm_calls"] = per_sample_calls
        df.to_csv(args.output_file, index=False)


if __name__ == "__main__":
    main()
