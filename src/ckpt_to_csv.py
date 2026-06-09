"""Convert a completed generation checkpoint to a CSV without loading the model.

Use this when all inference batches are already saved in the checkpoint but the
job crashed before writing the CSV (e.g. due to the vLLM model_executor bug on
vLLM 0.20.x).  No GPU required.

Usage:
    cd /work/pi_ebagdasaryan_umass_edu/eaghazadeh/cges
    source .../venv/bin/activate

    python src/ckpt_to_csv.py --task AIME24 --agent Qwen3.5 --chunk 0 --n_chunks 4
    python src/ckpt_to_csv.py --task AIME24 --agent Qwen3.5 --chunk 1 --n_chunks 4
    python src/ckpt_to_csv.py --task AIME24 --agent Qwen3.5 --chunk 3 --n_chunks 4
"""

import argparse
import json
import math
import os
import pickle
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
sys.set_int_max_str_digits(0)

from utils import (
    get_alphabet_choice,
    is_math_equiv,
    last_boxed_only_string,
    most_common_math,
    read_json,
    remove_boxed,
)

THINKING_MODELS   = {"QwenR1", "LlamaR1", "Llama70BR1", "Qwen3.5"}
OPEN_ENDED_TASKS  = {"MATH500", "AIME24", "AIME25", "GSM8K"}


def strip_thinking(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def extract_answers(responses, is_mc, num_choice, agent=None):
    clean = (
        [[strip_thinking(r) for r in rs] for rs in responses]
        if agent in THINKING_MODELS else responses
    )
    if is_mc:
        return [[get_alphabet_choice(r, num_choice=num_choice) for r in rs]
                for rs in clean]
    return [[remove_boxed(last_boxed_only_string(r)) for r in rs]
            for rs in clean]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task",      required=True)
    p.add_argument("--agent",     required=True)
    p.add_argument("--chunk",     type=int, default=0)
    p.add_argument("--n_chunks",  type=int, default=1)
    p.add_argument("--n_sampling", type=int, default=100)
    p.add_argument("--seed",      type=int, default=0)
    p.add_argument("--output_dir", default="./results")
    p.add_argument("--test_file", default=None)
    args = p.parse_args()

    test_file   = args.test_file or f"./data/{args.task}_test.json"
    all_samples = read_json(test_file)

    if args.n_chunks > 1:
        chunk_size = math.ceil(len(all_samples) / args.n_chunks)
        start = args.chunk * chunk_size
        end   = min(start + chunk_size, len(all_samples))
        samples = all_samples[start:end]
        chunk_tag = f"chunk{args.chunk}of{args.n_chunks}"
        print(f"Chunk {args.chunk}/{args.n_chunks}: questions {start}–{end-1} "
              f"({len(samples)} questions)")
    else:
        samples   = all_samples
        chunk_tag = "single"

    task_agent_dir = os.path.join(args.output_dir, args.task, args.agent)
    ckpt_path      = os.path.join(task_agent_dir, f".ckpt_{chunk_tag}.pkl")

    if not os.path.exists(ckpt_path):
        print(f"ERROR: checkpoint not found: {ckpt_path}", file=sys.stderr)
        sys.exit(1)

    print(f"Loading checkpoint: {ckpt_path} ({os.path.getsize(ckpt_path)//1024//1024} MB)")
    with open(ckpt_path, "rb") as f:
        ckpt = pickle.load(f)

    responses   = ckpt["responses"]
    logprobs    = ckpt["logprobs"]
    t_inference = ckpt["t_inference"]
    next_batch  = ckpt["next_batch"]

    n_responses = len(responses[0]) if responses else 0
    print(f"Checkpoint: {next_batch} batches done | "
          f"{n_responses}/{args.n_sampling} responses per question")
    if n_responses < args.n_sampling:
        print("WARNING: checkpoint is not fully complete — some responses may be missing.")

    is_mc     = args.task not in OPEN_ENDED_TASKS
    num_choice = 10 if args.task == "MMLU_Pro" else 4

    print("Extracting answers…")
    all_answers = extract_answers(responses, is_mc, num_choice, agent=args.agent)

    final_preds = [
        most_common_math(a)[0][0] if a else ""
        for a in all_answers
    ]

    def _is_correct(pred, gold):
        if is_mc:
            return is_math_equiv(pred, str(gold).upper()) or \
                   is_math_equiv(pred, str(gold).lower())
        return is_math_equiv(pred, str(gold))

    correctness = [_is_correct(p, s["gold_answer"]) for p, s in zip(final_preds, samples)]
    acc = round(sum(correctness) / len(correctness) * 100, 2)
    print(f"Self-consistency accuracy (budget={args.n_sampling}): {acc}%")

    t_per_call = t_inference / (len(samples) * args.n_sampling) if t_inference else 0.0

    chunk_suffix = f"_{chunk_tag}" if args.n_chunks > 1 else ""
    out_path = os.path.join(
        task_agent_dir,
        f"self_con_seed{args.seed}_budget{args.n_sampling}"
        f"_acc{acc}{chunk_suffix}_with_logprobs.csv",
    )

    df = pd.DataFrame(samples)
    df["pred"]            = final_preds
    df["correctness"]     = correctness
    df["all_answers"]     = all_answers
    df["logprobs"]        = logprobs
    df["all_predictions"] = responses
    df.to_csv(out_path, index=False)
    print(f"Saved → {out_path}")

    os.remove(ckpt_path)
    print(f"Deleted checkpoint: {ckpt_path}")

    timing_path = os.path.join(task_agent_dir, "timing.json")
    timing = {
        "task":             args.task,
        "agent":            args.agent,
        "n_questions":      len(samples),
        "n_sampling":       args.n_sampling,
        "t_per_llm_call_s": t_per_call,
    }
    with open(timing_path, "w") as f:
        json.dump(timing, f, indent=2)
    print(f"Timing → {timing_path}  (t_per_llm_call={t_per_call:.4f}s)")


if __name__ == "__main__":
    main()
