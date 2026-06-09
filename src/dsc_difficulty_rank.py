"""DSC difficulty ranking — faithful reimplementation of the official DSC prior step.

Official prompts and batchify logic from github.com/WangXinglin/DSC
(batch_hard_eval_dataset.py). Adapted for local vLLM inference instead of
GPT-3.5/4 API.

Algorithm:
  For R rounds:
    1. Randomly shuffle all N questions into batches of size B.
    2. For each batch, prompt the LLM to rank questions easy→hard.
    3. Parse "Q1, Q3, Q2, ..." response into position scores.
  Average position scores across rounds → difficulty_score[q] ∈ [1, N].
  Higher score = harder.

Usage:
    python src/dsc_difficulty_rank.py \
        results/MATH500/Qwen/self_con_seed0_budget100_acc*.csv \
        --agent Qwen \
        --out_csv results/MATH500/Qwen/dsc_difficulty.csv \
        --rounds 3 --batch_size 5

    # Then evaluate DSC with difficulty-based budgets:
    python src/dsc_baseline.py results/MATH500/Qwen/seeds/seed0_budget16.csv \
        --difficulty_csv results/MATH500/Qwen/dsc_difficulty.csv \
        --thresholds 0.7 0.8 0.9 0.95 0.99 0.999 \
        --llm_call_limit_list 4 8 16
"""

import argparse
import ast
import json
import math
import os
import random
import re
import sys
import time
sys.set_int_max_str_digits(0)

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import pandas as pd
from vllm import LLM, SamplingParams

# ── Official DSC prompts (exact copy from WangXinglin/DSC) ───────────────────

SHORT_PRE = (
    "Your task is to rank the given questions from easy to hard based on "
    "their difficulty level. Questions to be evaluated:\n"
)
SHORT_POST = (
    "The output format should be a comma-separated list containing the "
    "Q{number of corresponding question}. Do not give any explain. "
    "Difficulty Ranking result (from easy to hard):"
)

# Model paths indexed by agent name
MODEL_PATHS = {
    "Qwen":    "/datasets/ai/qwen2/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28/",
    "QwenR1":  "/datasets/ai/deepseek/hub/models--deepseek-ai--DeepSeek-R1-Distill-Qwen-7B/snapshots/6602cadec947dbb53e64f3d8d6425320b2197247/",
}


# ── Batchify (random strategy, exact logic from official code) ────────────────

def batchify(questions, batch_size, seed=None):
    """Randomly shuffle questions into batches of batch_size.

    Pads the last batch to batch_size by borrowing from the previous batch
    (matches official DSC implementation).
    """
    rng = random.Random(seed)
    index_list = list(range(len(questions)))
    rng.shuffle(index_list)
    raw_batches = [index_list[i:i + batch_size]
                   for i in range(0, len(index_list), batch_size)]

    batches = []
    for j, batch in enumerate(raw_batches):
        if len(batch) < batch_size:
            # Pad from previous batch (official code behaviour)
            prev = raw_batches[j - 1]
            batch = batch + prev[:batch_size - len(batch)]
        batches.append([(i, questions[i]) for i in batch])
    return batches


# ── Prompt construction ───────────────────────────────────────────────────────

def build_prompt(batch):
    """Format a batch of (original_idx, question) pairs into the DSC prompt."""
    qs = ""
    for local_idx, (_, question) in enumerate(batch, start=1):
        qs += f"Q{local_idx}: {question}\n"
    return SHORT_PRE + qs + SHORT_POST


# ── Response parsing ──────────────────────────────────────────────────────────

def parse_ranking(response: str, batch_size: int):
    """Extract list of Q-numbers from response, return as 0-indexed list.

    Returns None if parsing fails.
    """
    # Match all Q<number> occurrences in order
    matches = re.findall(r"Q(\d+)", response)
    if not matches:
        return None
    nums = [int(m) for m in matches]
    # Keep only valid 1-based indices within batch
    nums = [n for n in nums if 1 <= n <= batch_size]
    if len(nums) < batch_size:
        return None
    # Remove duplicates while preserving order
    seen, result = set(), []
    for n in nums:
        if n not in seen:
            seen.add(n)
            result.append(n)
    if len(result) != batch_size:
        return None
    return result  # 1-based, easy→hard


# ── Main ranking loop ─────────────────────────────────────────────────────────

def rank_difficulty(questions, llm, tokenizer_or_none, rounds, batch_size):
    """Run R rounds of difficulty ranking. Returns difficulty_scores[i] ∈ [1, N].

    Higher = harder.
    """
    N = len(questions)
    # Accumulate sum of positions across all rounds × batches
    position_sum   = np.zeros(N, dtype=float)
    position_count = np.zeros(N, dtype=float)
    error_count = 0

    sampling = SamplingParams(temperature=0, max_tokens=128, n=1)

    for r in range(rounds):
        batches = batchify(questions, batch_size, seed=r * 1000)
        prompts = [build_prompt(b) for b in batches]

        outputs = llm.generate(prompts, sampling)

        for batch, out in zip(batches, outputs):
            response = out.outputs[0].text.strip()
            ranking  = parse_ranking(response, len(batch))

            if ranking is None:
                error_count += 1
                # Fallback: assign random positions
                ranking = list(range(1, len(batch) + 1))
                random.shuffle(ranking)

            # ranking[k] = 1-based local index of the question at easy→hard pos k+1
            # position of batch question at local_idx in easy→hard order:
            #   find where local_idx appears in ranking
            local_to_pos = {}
            for easy_hard_pos, local_idx in enumerate(ranking, start=1):
                local_to_pos[local_idx] = easy_hard_pos  # 1=easiest, B=hardest

            for local_idx, (orig_idx, _) in enumerate(batch, start=1):
                pos = local_to_pos.get(local_idx, len(batch))
                position_sum[orig_idx]   += pos
                position_count[orig_idx] += 1

    if error_count > 0:
        print(f"  WARNING: {error_count} batches had unparseable rankings (used random fallback)")

    # Average position across rounds (higher = harder)
    avg_pos = np.where(position_count > 0,
                       position_sum / position_count,
                       float(N) / 2)
    return avg_pos


def main():
    parser = argparse.ArgumentParser(
        description="DSC difficulty ranking (official prior step)")
    parser.add_argument("pool_csv",
                        help="Pool CSV with 'question' column")
    parser.add_argument("--agent",      default="Qwen",
                        choices=list(MODEL_PATHS.keys()))
    parser.add_argument("--model_path", default=None,
                        help="Override model path")
    parser.add_argument("--out_csv",    required=True,
                        help="Output CSV: question_idx, difficulty_score")
    parser.add_argument("--rounds",     type=int, default=3,
                        help="Number of ranking rounds R (default 3)")
    parser.add_argument("--batch_size", type=int, default=5,
                        help="Questions per ranking batch B (default 5)")
    args = parser.parse_args()

    df = pd.read_csv(args.pool_csv)
    questions = df["question"].tolist()
    N = len(questions)
    print(f"Loaded {N} questions from {args.pool_csv}")
    print(f"Ranking with R={args.rounds} rounds, B={args.batch_size} batch size")

    model_path = (args.model_path or MODEL_PATHS[args.agent]).rstrip("/")
    print(f"Loading model: {model_path}")
    llm = LLM(model=model_path, dtype="bfloat16", gpu_memory_utilization=0.5,
              max_model_len=4096)

    print("Running difficulty ranking…")
    t0 = time.time()
    scores = rank_difficulty(questions, llm, None, args.rounds, args.batch_size)
    ranking_time_s = time.time() - t0

    out_df = pd.DataFrame({
        "question_idx":    list(range(N)),
        "question":        questions,
        "difficulty_score": scores,          # higher = harder
    })
    out_df = out_df.sort_values("difficulty_score", ascending=False)
    out_df.to_csv(args.out_csv, index=False)
    print(f"Saved difficulty scores → {args.out_csv}")
    print(f"  Score range: {scores.min():.2f} – {scores.max():.2f}")
    print(f"  Top-5 hardest questions (indices): "
          f"{list(out_df['question_idx'].head(5))}")

    total_calls = args.rounds * math.ceil(N / args.batch_size)
    stats = {
        "n_questions":          N,
        "rounds":               args.rounds,
        "batch_size":           args.batch_size,
        "total_ranking_calls":  total_calls,
        "ranking_time_s":       round(ranking_time_s, 2),
        "amortized_calls_per_q": round(total_calls / N, 4),
        "amortized_ms_per_q":   round(ranking_time_s / N * 1000, 2),
    }
    stats_path = args.out_csv.replace(".csv", "_stats.json")
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"  Difficulty stats → {stats_path}")
    print(f"  Amortized cost: {stats['amortized_calls_per_q']:.3f} calls/q, "
          f"{stats['amortized_ms_per_q']:.1f} ms/q")


if __name__ == "__main__":
    main()
