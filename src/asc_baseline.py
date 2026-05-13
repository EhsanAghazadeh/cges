"""Adaptive-Consistency (ASC) baseline — Aggarwal et al. (2023).

Stops sampling once the Bayesian posterior probability that the most common
answer is correct exceeds a confidence threshold.  Supports two posterior
models: Beta (two-class) and Dirichlet (multi-class, Monte Carlo).

Usage:
    python src/asc_baseline.py results/AIME24/self_con_...csv \\
        --method beta --conf_thresh 0.95 --llm_call_limit 16
"""

import argparse
import ast
import sys
sys.set_int_max_str_digits(0)
import time
from collections import Counter
from typing import List, Tuple

import numpy as np
import pandas as pd
from scipy import integrate

from utils import is_math_equiv


# ---------------------------------------------------------------------------
# Equivalence grouping
# ---------------------------------------------------------------------------

def group_equivalent_answers(answers: List[str]) -> List[str]:
    """Replace each answer with its equivalence-class representative."""
    groups: List[Tuple[str, List[str]]] = []
    for ans in answers:
        for rep, members in groups:
            if is_math_equiv(rep, ans):
                members.append(ans)
                break
        else:
            groups.append((ans, [ans]))
    result = []
    for rep, members in groups:
        result.extend([rep] * len(members))
    return result


# ---------------------------------------------------------------------------
# Stopping criteria
# ---------------------------------------------------------------------------

def beta_should_stop(answers: List[str], threshold: float) -> dict:
    """Beta-distribution posterior: P(majority proportion > 0.5 | data)."""
    mc = Counter(answers).most_common(2)
    a = float(mc[0][1])
    b = float(mc[1][1]) if len(mc) > 1 else 0.0
    try:
        prob = (integrate.quad(lambda x: x**a * (1 - x)**b, 0.5, 1)[0] /
                integrate.quad(lambda x: x**a * (1 - x)**b, 0.0, 1)[0])
        stop = prob >= threshold
    except Exception:
        prob, stop = -1.0, False
    return {"most_common": mc[0][0], "prob": prob, "stop": stop}


def _monte_carlo_integral(f, limits, N=50000):
    """Approximate a multi-dimensional integral via Monte Carlo sampling."""
    ranges, samples = [], []
    for func in reversed(limits):
        lo, hi = func(*samples[::-1]) if samples else func()
        try:
            lo = lo[0]
        except (TypeError, IndexError):
            pass
        s = np.random.uniform(lo, hi, size=N)
        ranges.append((lo, hi))
        samples.append(s)
    vol = np.prod([r[1] - r[0] for r in ranges], axis=0)
    return float(np.mean(f(*samples) * vol))


def dirichlet_should_stop(answers, threshold, top_k=5, use_mc=True):
    """Dirichlet-distribution posterior over the top-k answer classes."""
    counts = dict(Counter(answers))
    if len(counts) < 3:
        return beta_should_stop(answers, threshold)

    most_common = Counter(answers).most_common(1)[0][0]
    # Keep only top-k answer classes (by count, ascending so last k = highest)
    counts = dict(sorted(counts.items(), key=lambda x: x[1])[-top_k:])
    K = len(counts)

    # Build integration limits over the probability simplex
    # The last variable is the "most common" answer's probability (> 0.5)
    num_vars = K - 1

    def make_inner_limit():
        if use_mc:
            return lambda *args: [
                np.zeros(len(args[0])) if args else [0],
                np.maximum(
                    np.zeros(len(args[0])) if args else [0],
                    np.minimum(
                        np.full(len(args[0]), 0.5) if args else [0.5],
                        1 - np.sum(args, axis=0) - np.max(args, axis=0),
                        (1 - np.sum(args, axis=0)) / 2,
                    ),
                ),
            ]
        return lambda *args: [0, max(0, min(
            0.5,
            1 - sum(args) - max(args) if args else 1,
            (1 - sum(args)) / 2 if args else 0.5,
        ))]

    num_limits = [make_inner_limit() for _ in range(num_vars - 1)]
    num_limits.append(lambda *args: [0, 0.5])  # outermost: < 0.5

    denom_limits = [lambda *args: [0, 1 - np.sum(args, axis=0)] for _ in range(num_vars - 1)]
    denom_limits.append(lambda *args: [0, 1])

    count_vals = list(counts.values())

    def integrand(*args):
        result = np.ones(len(args[0]) if hasattr(args[0], "__len__") else 1)
        for i, (a, cnt) in enumerate(zip(args, count_vals[:-1])):
            result = result * a**cnt
        last = 1 - np.sum(args, axis=0)
        return result * last**count_vals[-1]

    prob, stop = -1.0, False
    try:
        N = 50000 * max(1, 2 ** ((num_vars - 3) // 2))
        num   = _monte_carlo_integral(integrand, num_limits,   N=N)
        denom = _monte_carlo_integral(integrand, denom_limits, N=N)
        prob  = num / denom if denom > 0 else 0.0
        stop  = prob >= threshold
    except Exception:
        pass
    return {"most_common": most_common, "prob": prob, "stop": stop}


# ---------------------------------------------------------------------------
# Evaluation loop
# ---------------------------------------------------------------------------

def evaluate(df, conf_thresh, method, llm_call_limit, top_k, use_mc):
    all_answers = [ast.literal_eval(df["all_answers"][i]) for i in range(len(df))]
    current     = [group_equivalent_answers(a[:1]) for a in all_answers]
    stop_flags  = [False] * len(df)
    num_calls   = len(df)
    per_sample_calls = [1] * len(df)

    def check(answers):
        if method == "beta":
            return beta_should_stop(answers, conf_thresh)
        return dirichlet_should_stop(answers, conf_thresh, top_k, use_mc)

    remaining = np.arange(len(df))
    for step in range(llm_call_limit - 1):
        continuing = []
        for idx in remaining:
            result = check(current[idx])
            if result["stop"]:
                stop_flags[idx] = True
            else:
                continuing.append(idx)
        if not continuing:
            break
        remaining  = np.array(continuing)
        num_calls += len(remaining)
        for idx in remaining:
            if len(all_answers[idx]) > step + 1:
                current[idx] = group_equivalent_answers(all_answers[idx][: step + 2])
                per_sample_calls[idx] += 1

    preds = [check(current[i])["most_common"] for i in range(len(df))]
    correct = [is_math_equiv(p, str(df["gold_answer"][i]))
               for i, p in enumerate(preds)]
    acc = round(sum(correct) / len(correct) * 100, 2)
    return num_calls / len(df), acc, per_sample_calls, preds


def main():
    parser = argparse.ArgumentParser(description="ASC baseline evaluation")
    parser.add_argument("csv_file")
    parser.add_argument("--method", choices=["beta", "dirichlet"], default="beta")
    parser.add_argument("--conf_thresh", type=float, default=0.95)
    parser.add_argument("--top_k_elements", type=int, default=5)
    parser.add_argument("--no_markov", dest="use_markov", action="store_false", default=True)
    parser.add_argument("--llm_call_limit_list", nargs="+", type=int, default=[16])
    parser.add_argument("--output_file", default=None)
    args = parser.parse_args()

    df = pd.read_csv(args.csv_file)
    print(f"Method: {args.method}  |  threshold: {args.conf_thresh}")
    print(f"{'limit':>6}  {'#Calls':>8}  {'Acc (%)':>8}  {'Eval time (s)':>14}")
    print("-" * 44)

    preds = per_sample_calls = None
    for limit in args.llm_call_limit_list:
        t0 = time.time()
        avg_calls, acc, per_sample_calls, preds = evaluate(
            df, args.conf_thresh, args.method,
            limit, args.top_k_elements, args.use_markov,
        )
        t_eval = time.time() - t0
        print(f"{limit:>6}  {avg_calls:>8.2f}  {acc:>8.2f}  {t_eval:>14.4f}")

    if args.output_file and preds is not None:
        df["preds"]                   = preds
        df["each_sample_num_llm_calls"] = per_sample_calls
        df.to_csv(args.output_file, index=False)


if __name__ == "__main__":
    main()
