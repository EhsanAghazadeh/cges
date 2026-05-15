"""CGES with Reward-Model (PRM) confidence.

Uses Qwen2.5-Math-PRM-72B as a process reward model.  The confidence C_t for
each response is the reward score at the *last* reasoning step (which captures
the overall solution quality).

This script has two modes:
  1. Compute rewards (slow, GPU required):
        python src/cges_rm.py results/MATH500/self_con_...csv \\
            --output_file results/MATH500/rewards.csv
  2. Evaluate thresholds from pre-computed rewards (CPU only):
        python src/cges_rm.py results/MATH500/self_con_...csv \\
            --rewards_file results/MATH500/rewards.csv \\
            --thresholds 0.8 0.9 0.95 --llm_call_limit_list 4 8 16

Usage note: reward computation requires ~150 GB GPU memory (four A100s).
"""

import argparse
import ast
import sys
sys.set_int_max_str_digits(0)
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from score import compute_answer_scores
from utils import is_math_equiv

# Path to the PRM checkpoint — update for your cluster
DEFAULT_PRM_PATH = (
    "/datasets/ai/qwen/hub/"
    "models--Qwen--Qwen2.5-Math-PRM-72B/snapshots/"
    "9df429b02adb5f764cd6e30e76a0cca16d501ae1/"
)


# ---------------------------------------------------------------------------
# PRM reward extraction
# ---------------------------------------------------------------------------

def _make_step_rewards(logits, token_masks):
    """Extract per-step positive-class probabilities from PRM logits."""
    probs = F.softmax(logits, dim=-1) * token_masks.unsqueeze(-1)
    rewards = []
    for i in range(probs.size(0)):
        nonzero = probs[i][probs[i] != 0].view(-1, 2)[:, 1]
        rewards.append(nonzero.cpu().tolist())
    return rewards


def compute_prm_rewards(df, model, tokenizer, is_mc: bool):
    """Run the PRM over all responses and return rewards[q][s] = list of step scores."""
    all_rewards = []
    for idx, question in enumerate(df["question"]):
        preds = ast.literal_eval(df["all_predictions"].iloc[idx])
        row   = []
        for response in preds:
            if is_mc:
                system = ("Provide your step-by-step reasoning first, and then "
                          'print "The answer is (X)", where X is the answer '
                          "choice (one capital letter), at the end of your response.")
            else:
                system = ("Provide your step-by-step reasoning first, and then "
                          'print "The answer is \\boxed{X}", where X is the '
                          "final answer, at the end of your response.")

            messages = [
                {"role": "system",    "content": system},
                {"role": "user",      "content": question},
                {"role": "assistant", "content": response + "<extra_0>"},
            ]
            text     = tokenizer.apply_chat_template(messages, tokenize=False,
                                                     add_generation_prompt=False)
            input_ids = tokenizer.encode(text, return_tensors="pt").to(model.device)
            step_sep  = tokenizer.encode("<extra_0>")[0]
            masks     = (input_ids == step_sep)

            with torch.no_grad():
                logits = model(input_ids=input_ids).logits
            row.append(_make_step_rewards(logits, masks)[0])

        all_rewards.append(row)
        if idx % 50 == 0:
            print(f"  PRM: {idx}/{len(df)} questions done")
    return all_rewards


# ---------------------------------------------------------------------------
# CGES evaluation loop (Algorithm 2)
# ---------------------------------------------------------------------------

def evaluate(df, all_rewards, threshold, llm_call_limit):
    # Use the last step's reward as the response-level confidence
    confidences = [[steps[-1] for steps in q_rewards] for q_rewards in all_rewards]
    all_answers = [ast.literal_eval(df["all_answers"].iloc[i]) for i in range(len(df))]

    scores = [
        compute_answer_scores(all_answers[q][:1], confidences[q][:1])
        for q in range(len(df))
    ]
    num_calls        = len(df)
    per_sample_calls = [1] * len(df)

    for step in range(llm_call_limit - 1):
        mask    = [max(v for k, v in scores[j].items() if k is not None) < threshold
                   for j in range(len(scores))]
        indices = np.nonzero(mask)[0]
        if not indices.size:
            break
        num_calls += len(indices)
        for idx in indices:
            n = step + 2
            scores[idx] = compute_answer_scores(all_answers[idx][:n],
                                                confidences[idx][:n])
            per_sample_calls[idx] += 1

    preds = [
        max(((k, v) for k, v in s.items() if k is not None), key=lambda x: x[1])[0]
        for s in scores
    ]
    correct = [is_math_equiv(p, str(df["gold_answer"].iloc[i]))
               for i, p in enumerate(preds)]
    acc = round(sum(correct) / len(correct) * 100, 2)
    return num_calls / len(df), acc, per_sample_calls, preds


def main():
    parser = argparse.ArgumentParser(description="CGES with PRM reward-model confidence")
    parser.add_argument("csv_file")
    parser.add_argument("--prm_path", default=DEFAULT_PRM_PATH,
                        help="Path to PRM checkpoint")
    parser.add_argument("--is_mc", action="store_true", default=False,
                        help="MC task — use letter-answer PRM prompt")
    parser.add_argument("--rewards_file", default=None,
                        help="Pre-computed rewards CSV (skips PRM inference)")
    parser.add_argument("--t_conf_ms", type=float, default=None,
                        help="PRM ms/response from the pool-scoring run "
                             "(for wall-clock reporting in per-seed txt files)")
    parser.add_argument("--thresholds", nargs="+", type=float,
                        default=[0.8, 0.9, 0.95, 0.99, 0.999])
    parser.add_argument("--llm_call_limit_list", nargs="+", type=int, default=[16])
    parser.add_argument("--output_file", default=None)
    args = parser.parse_args()

    df = pd.read_csv(args.csv_file)

    if args.rewards_file:
        print(f"Loading pre-computed rewards from {args.rewards_file}")
        df_r        = pd.read_csv(args.rewards_file)
        all_rewards = [ast.literal_eval(df_r["rewards"][i]) for i in range(len(df_r))]
    else:
        print("Loading PRM…")
        model = AutoModel.from_pretrained(
            args.prm_path, device_map="auto",
            torch_dtype=torch.bfloat16, trust_remote_code=True,
        ).eval()
        tokenizer = AutoTokenizer.from_pretrained(args.prm_path, trust_remote_code=True)
        t0          = time.time()
        all_rewards = compute_prm_rewards(df, model, tokenizer, args.is_mc)
        t_rm        = time.time() - t0
        n_responses = sum(len(r) for r in all_rewards)
        t_rm_per    = t_rm / n_responses if n_responses else 0.0
        print(f"PRM scoring: {t_rm:.1f}s total | "
              f"{t_rm_per*1000:.1f}ms per response | "
              f"{n_responses} responses")
        if args.output_file:
            df["rewards"] = all_rewards
            df.to_csv(args.output_file, index=False)
            print(f"Rewards saved → {args.output_file}")

    n_responses = sum(len(r) for r in all_rewards)
    if args.rewards_file:
        # Use the timing passed from the pool-scoring run so that
        # aggregate_results.py can compute accurate wall-clock estimates.
        t_conf_per = args.t_conf_ms if args.t_conf_ms is not None else 0.0
        print(f"Confidence: RM (pre-computed rewards, {n_responses} responses)")
    else:
        t_conf_per = t_rm_per * 1000   # already computed above
        print(f"Confidence: RM (PRM last-step reward, {n_responses} responses)")
    print(f"{t_conf_per:.4f}ms per response")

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
        out = args.output_file.replace(".csv", "_with_preds.csv")
        df.to_csv(out, index=False)


if __name__ == "__main__":
    main()
