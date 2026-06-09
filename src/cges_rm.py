"""CGES with Reward-Model (PRM) confidence.

Uses Qwen2.5-Math-PRM-7B as a process reward model.  The confidence C_t for
each response is the reward score at the last reasoning step (which captures
the overall solution quality).

This script has two modes:
  1. Compute rewards (GPU required, chunked for parallelism):
        python src/cges_rm.py results/MATH500/Qwen/self_con_...csv \\
            --output_file results/MATH500/Qwen/prm_rewards_chunk0of4.csv \\
            --chunk 0 --n_chunks 4 --max_responses 32 --batch_size 16
  2. Evaluate thresholds from pre-computed rewards (CPU only):
        python src/cges_rm.py results/MATH500/Qwen/seeds/seed0_budget16.csv \\
            --rewards_file results/MATH500/Qwen/prm_rewards.csv \\
            --thresholds 0.8 0.9 0.95 0.99 0.999 --llm_call_limit_list 4 8 16
"""

import argparse
import ast
import os
import sys
sys.set_int_max_str_digits(0)
import time
from collections import defaultdict

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from score import compute_answer_scores
from utils import is_math_equiv

DEFAULT_PRM_PATH = (
    "/datasets/ai/qwen2/hub/"
    "models--Qwen--Qwen2.5-Math-PRM-7B/snapshots/"
    "0610740060112df12585d00a1c5f4624d2f59051"
)

_SYSTEM_MATH = (
    "Provide your step-by-step reasoning first, and then print "
    '"The answer is \\boxed{X}", where X is the final answer, '
    "at the end of your response."
)
_SYSTEM_MC = (
    "Provide your step-by-step reasoning first, and then "
    'print "The answer is (X)", where X is the answer choice '
    "(one capital letter), at the end of your response."
)


# ---------------------------------------------------------------------------
# PRM scoring helpers (official Qwen2.5-Math-PRM interface)
# ---------------------------------------------------------------------------

def _make_step_rewards(logits, token_masks):
    """Extract per-step positive-class probabilities from PRM logits.

    logits:      [B, seq_len, 2]
    token_masks: [B, seq_len]  — True at <extra_0> separator positions
    Returns list of length B, each entry a list of per-step scores.
    """
    probs = F.softmax(logits, dim=-1) * token_masks.unsqueeze(-1)
    rewards = []
    for i in range(probs.size(0)):
        nonzero = probs[i][probs[i] != 0].view(-1, 2)[:, 1]
        rewards.append(nonzero.cpu().tolist())
    return rewards


def compute_prm_rewards(df, model, tokenizer, is_mc: bool,
                         batch_size: int = 16, max_responses: int = 32):
    """Batched Qwen-PRM scoring. Returns rewards[q][r] = [step_score, ...].

    Processes batch_size (question, response) pairs per GPU call.
    max_responses caps how many pool responses are scored per question.
    """
    system    = _SYSTEM_MC if is_mc else _SYSTEM_MATH
    sep_id    = tokenizer.encode("<extra_0>", add_special_tokens=False)[0]

    # Build flat list of all (q_idx, formatted_text) pairs
    items = []
    for idx in range(len(df)):
        question = df["question"].iloc[idx]
        preds    = ast.literal_eval(df["all_predictions"].iloc[idx])[:max_responses]
        for response in preds:
            messages = [
                {"role": "system",    "content": system},
                {"role": "user",      "content": question},
                {"role": "assistant", "content": response + "<extra_0>"},
            ]
            text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False)
            items.append((idx, text))

    n_batches  = (len(items) + batch_size - 1) // batch_size
    q_rewards  = defaultdict(list)   # q_idx -> [reward_list_per_response]

    for b in range(n_batches):
        batch      = items[b * batch_size:(b + 1) * batch_size]
        q_indices  = [q for q, _ in batch]
        texts      = [t for _, t in batch]

        enc = tokenizer(texts, return_tensors="pt", padding=True,
                        truncation=False).to(model.device)
        token_masks = (enc["input_ids"] == sep_id)

        with torch.no_grad():
            logits = model(input_ids=enc["input_ids"],
                           attention_mask=enc["attention_mask"],
                           use_cache=False).logits

        for q_idx, reward in zip(q_indices, _make_step_rewards(logits, token_masks)):
            q_rewards[q_idx].append(reward)

        torch.cuda.empty_cache()

        if b % 20 == 0:
            n_done = len(set(q for q, _ in items[:b * batch_size + len(batch)]))
            print(f"  Qwen-PRM: batch {b}/{n_batches}  "
                  f"({n_done}/{len(df)} questions)", flush=True)

    return [q_rewards.get(i, []) for i in range(len(df))]


# ---------------------------------------------------------------------------
# CGES evaluation loop (Algorithm 2)
# ---------------------------------------------------------------------------

def evaluate(df, all_rewards, threshold, llm_call_limit):
    confidences  = [[steps[-1] for steps in q_rewards] for q_rewards in all_rewards]
    all_answers  = [ast.literal_eval(df["all_answers"].iloc[i]) for i in range(len(df))]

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
    parser = argparse.ArgumentParser(description="CGES with Qwen2.5-Math-PRM-7B")
    parser.add_argument("csv_file")
    parser.add_argument("--prm_path",    default=None)
    parser.add_argument("--is_mc",       action="store_true", default=False)
    parser.add_argument("--batch_size",  type=int, default=4,
                        help="Responses per GPU batch (default 4)")
    parser.add_argument("--max_responses", type=int, default=32,
                        help="Max pool responses scored per question (default 32)")
    parser.add_argument("--chunk",    type=int, default=None)
    parser.add_argument("--n_chunks", type=int, default=None)
    parser.add_argument("--rewards_file", default=None)
    parser.add_argument("--t_conf_ms",   type=float, default=None)
    parser.add_argument("--thresholds",  nargs="+", type=float,
                        default=[0.8, 0.9, 0.95, 0.99, 0.999])
    parser.add_argument("--llm_call_limit_list", nargs="+", type=int, default=[16])
    parser.add_argument("--output_file", default=None)
    args = parser.parse_args()

    df_full = pd.read_csv(args.csv_file)

    if args.chunk is not None and args.n_chunks is not None:
        chunk_size = (len(df_full) + args.n_chunks - 1) // args.n_chunks
        start = args.chunk * chunk_size
        end   = min(start + chunk_size, len(df_full))
        df    = df_full.iloc[start:end].reset_index(drop=True)
        print(f"Chunk {args.chunk}/{args.n_chunks}: questions {start}–{end-1} "
              f"({len(df)} of {len(df_full)})", flush=True)
    else:
        df = df_full

    if args.rewards_file:
        print(f"Loading pre-computed rewards from {args.rewards_file}")
        df_r = pd.read_csv(args.rewards_file)

        # Align pool rewards to seed response order.
        # Pool stores rewards in pool-draw order (up to 100); seed CSV stores
        # responses in a different shuffle. Match by response text so that
        # confidences[q][k] corresponds to all_answers[q][k].
        pool_preds_col   = [ast.literal_eval(df_r["all_predictions"].iloc[i])
                            for i in range(len(df_r))]
        pool_rewards_col = [ast.literal_eval(df_r["rewards"].iloc[i])
                            for i in range(len(df_r))]
        seed_preds_col   = [ast.literal_eval(df["all_predictions"].iloc[i])
                            for i in range(len(df))]

        all_rewards = []
        for q in range(len(df)):
            pool_pred_to_reward = {p: r for p, r in
                                   zip(pool_preds_col[q], pool_rewards_col[q])}
            aligned = [pool_pred_to_reward[sp]
                       for sp in seed_preds_col[q]
                       if sp in pool_pred_to_reward]
            all_rewards.append(aligned)
        t_rm_per = 0.0
    else:
        prm_path = (args.prm_path or DEFAULT_PRM_PATH).rstrip("/")
        print(f"Loading Qwen-PRM from {prm_path} …")
        tokenizer = AutoTokenizer.from_pretrained(
            prm_path, trust_remote_code=True, local_files_only=True)
        model = AutoModel.from_pretrained(
            prm_path, device_map="auto", dtype=torch.bfloat16,
            trust_remote_code=True, local_files_only=True,
        ).eval()

        t0          = time.time()
        all_rewards = compute_prm_rewards(
            df, model, tokenizer, args.is_mc, args.batch_size, args.max_responses)
        t_rm        = time.time() - t0
        n_responses = sum(len(r) for r in all_rewards)
        t_rm_per    = t_rm / n_responses if n_responses else 0.0
        print(f"PRM scoring: {t_rm:.1f}s total | "
              f"{t_rm_per*1000:.1f}ms/response | {n_responses} responses")

        if args.output_file:
            df["rewards"] = [str(r) for r in all_rewards]
            df.to_csv(args.output_file, index=False)
            print(f"Rewards saved → {args.output_file}")

    n_responses = sum(len(r) for r in all_rewards)
    if args.rewards_file:
        t_conf_per = args.t_conf_ms or 0.0
        print(f"Confidence: RM (pre-computed, {n_responses} responses)")
    else:
        t_conf_per = t_rm_per * 1000
        print(f"Confidence: RM (Qwen-PRM-7B last-step, {n_responses} responses)")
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
        df.to_csv(args.output_file.replace(".csv", "_with_preds.csv"), index=False)


if __name__ == "__main__":
    main()
