"""CGES with token-probability-based confidence (LNS and DeepConf variants).

All methods read the per-token probabilities stored in the logprobs column
by generate_responses.py — no additional model calls are needed.

Aggregation choices
-------------------
arith        LNS arithmetic mean : (1/L) Σ p_l
geom         LNS geometric mean  : exp((1/L) Σ log p_l)
bottom10     DeepConf bottom-10% : mean of the lowest 10% group confidences
             (sliding-window groups of --window tokens).  Captures worst
             reasoning segments; most informative for long reasoning chains.
tail         DeepConf tail       : mean of the last --tail_len token probs.
             Motivated by final-step correctness being critical in math.

Usage:
    python src/cges_lns.py results/AIME24/self_con_...csv \\
        --aggregation bottom10 --thresholds 0.8 0.9 0.95 --llm_call_limit_list 4 8 16

    python src/cges_lns.py results/AIME24/self_con_...csv \\
        --aggregation tail --thresholds 0.8 0.9 0.95 --llm_call_limit_list 4 8 16
"""

import argparse
import ast
import sys
sys.set_int_max_str_digits(0)
import math
import time

import numpy as np
import pandas as pd

from score import compute_answer_scores
from utils import is_math_equiv


# ---------------------------------------------------------------------------
# Confidence from token probabilities
# ---------------------------------------------------------------------------

def lns_arith(token_probs, **_):
    """LNS arithmetic mean: (1/L) Σ p_l."""
    return float(np.mean(token_probs))


def lns_geom(token_probs, **_):
    """LNS geometric mean: exp((1/L) Σ log p_l)."""
    return float(np.exp(np.mean(np.log(np.clip(token_probs, 1e-10, 1.0)))))


# --- DeepConf-inspired metrics (Jiang et al., 2025) -------------------------

def _group_confidences(token_probs, window: int) -> list:
    """Split token_probs into non-overlapping windows, return per-window mean."""
    probs = np.asarray(token_probs)
    if len(probs) == 0:
        return [0.0]
    groups = [probs[i: i + window] for i in range(0, len(probs), window)]
    return [float(np.mean(g)) for g in groups if len(g) > 0]


def bottom10_confidence(token_probs, window: int = 1024, **_):
    """DeepConf bottom-10% group confidence.

    Averages the lowest 10% of non-overlapping window-mean confidences.
    Captures the worst reasoning segments; for short responses (<= window
    tokens) this collapses to the arithmetic mean.
    """
    groups = _group_confidences(token_probs, window)
    n_bottom = max(1, math.ceil(len(groups) * 0.10))
    return float(np.mean(sorted(groups)[:n_bottom]))


def tail_confidence(token_probs, tail_len: int = 2048, **_):
    """DeepConf tail confidence: mean of the last tail_len token probabilities.

    Captures final-step quality; for short responses uses all tokens.
    """
    tail = token_probs[-tail_len:] if len(token_probs) > tail_len else token_probs
    return float(np.mean(tail)) if len(tail) > 0 else 0.0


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
    parser = argparse.ArgumentParser(
        description="CGES with token-probability confidence (LNS + DeepConf variants)")
    parser.add_argument("csv_file")
    parser.add_argument("--thresholds", nargs="+", type=float,
                        default=[0.8, 0.9, 0.95, 0.99, 0.999])
    parser.add_argument("--llm_call_limit_list", nargs="+", type=int, default=[16])
    parser.add_argument("--aggregation",
                        choices=["arith", "geom", "bottom10", "tail"],
                        default="arith",
                        help="Confidence aggregation strategy")
    parser.add_argument("--window", type=int, default=1024,
                        help="Token window size for bottom10 (default 1024). "
                             "Use 2048 for very long reasoning chains.")
    parser.add_argument("--tail_len", type=int, default=2048,
                        help="Number of tail tokens for tail confidence (default 2048).")
    parser.add_argument("--output_file", default=None)
    args = parser.parse_args()

    AGG_FN = {
        "arith":    (lns_arith,          "LNS[Arithmetic mean]"),
        "geom":     (lns_geom,           "LNS[Geometric mean]"),
        "bottom10": (bottom10_confidence, f"DeepConf[Bottom-10% w={args.window}]"),
        "tail":     (tail_confidence,     f"DeepConf[Tail len={args.tail_len}]"),
    }
    agg_fn, label = AGG_FN[args.aggregation]
    kwargs = {"window": args.window, "tail_len": args.tail_len}

    df = pd.read_csv(args.csv_file)

    # Build confidence scores from pre-computed token probabilities
    t0          = time.time()
    raw_probs   = [ast.literal_eval(df["logprobs"][i]) for i in range(len(df))]
    all_rewards = [[agg_fn(sample_probs, **kwargs) for sample_probs in q_probs]
                   for q_probs in raw_probs]
    t_conf      = time.time() - t0
    n_responses = sum(len(q) for q in all_rewards)
    t_conf_per  = t_conf / n_responses if n_responses else 0.0
    print(f"Confidence: {label}")
    print(f"Confidence computation: {t_conf:.4f}s total | "
          f"{t_conf_per*1000:.4f}ms per response")

    print(f"{'limit':>6}  {'gamma':>7}  {'#Calls':>8}  {'Acc (%)':>8}  {'Eval time (s)':>14}")
    print("-" * 55)

    preds = per_sample_calls = None
    for limit in args.llm_call_limit_list:
        for thr in args.thresholds:
            t0 = time.time()
            avg_calls, acc, per_sample_calls, preds = evaluate(
                df, all_rewards, thr, limit)
            t_eval = time.time() - t0
            print(f"{limit:>6}  {thr:>7.4f}  {avg_calls:>8.2f}  {acc:>8.2f}  {t_eval:>14.4f}")

    if args.output_file and preds is not None:
        df["preds"]                     = preds
        df["each_sample_num_llm_calls"] = per_sample_calls
        df.to_csv(args.output_file, index=False)


if __name__ == "__main__":
    main()
