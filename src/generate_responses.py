"""Generate LLM responses for a benchmark and save them to CSV.

This script supports two inference backends:

  vLLM (local)   — all models in MODEL_PATHS (default)
  OpenAI API     — models in OPENAI_MODELS (requires OPENAI_API_KEY env var)

Thinking-mode models (QwenR1, LlamaR1, Qwen3.5, …) output <think>…</think>
blocks that are stripped before answer extraction; logprobs cover the full
sequence including reasoning tokens.

Usage:
    # Local vLLM model
    python src/generate_responses.py --task MATH500 --agent Qwen3.5 --gpus 1

    # OpenAI API reasoning model (no GPU needed, set OPENAI_API_KEY)
    python src/generate_responses.py --task AIME24 --agent o3-mini
"""

import ast
import contextlib
import gc
import math
import os
import pickle
import random
import re
import subprocess
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
)

from utils import (
    get_alphabet_choice,
    last_boxed_only_string,
    most_common_math,
    read_json,
    remove_boxed,
)

# ---------------------------------------------------------------------------
# Model registry  —  update paths for your cluster
# ---------------------------------------------------------------------------

MODEL_PATHS = {
    # ── Non-reasoning instruction models ────────────────────────────────────
    "Qwen":      "/datasets/ai/qwen2/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28/",
    "Llama":     "/datasets/ai/llama3/hub/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659/",
    "Gemma":     "/datasets/ai/gemma/hub/models--google--gemma-2-9b-it/snapshots/1937c70277fcc5f7fb0fc772fc5bc69378996e71/",
    "Mathstral": "/datasets/ai/mixtral/hub/models--mistralai--Mathstral-7B-v0.1/snapshots/b6408c37979d6805935973ab06468089ff72ce95/",
    # OSS20B (openai/gpt-oss-20b) uses architecture 'GptOssForCausalLM' which
    # is not registered in vLLM 0.7.1.  Requires vLLM ≥ 0.8+ to run.
    # ── Thinking / reasoning models (output <think>…</think>) ───────────────
    "Qwen3.5":   "/datasets/ai/qwen3/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a/",
    "QwenR1":    "/datasets/ai/deepseek/hub/models--deepseek-ai--DeepSeek-R1-Distill-Qwen-7B/snapshots/6602cadec947dbb53e64f3d8d6425320b2197247/",
    "QwenR1-14B":"/datasets/ai/deepseek/hub/models--deepseek-ai--DeepSeek-R1-Distill-Qwen-14B/snapshots/5ee96d8a09692e87087a6e0496d87124a1cdc3fe/",
    "LlamaR1":   "/datasets/ai/deepseek/hub/models--deepseek-ai--DeepSeek-R1-Distill-Llama-8B/snapshots/74fbf131a939963dd1e244389bb61ad0d0440a4d/",
    # ── 70B-scale models ────────────────────────────────────────────────────
    "Qwen72B":   "/datasets/ai/qwen/hub/models--Qwen--Qwen2.5-72B-Instruct/snapshots/495f39366efef23836d0cfae4fbe635880d2be31/",
    "Llama70B":  "/datasets/ai/llama3/hub/models--meta-llama--Llama-3.3-70B-Instruct/snapshots/6f6073b423013f6a7d4d9f39144961bfbfbc386b/",
    "Llama70BR1":"/datasets/ai/deepseek/hub/models--deepseek-ai--DeepSeek-R1-Distill-Llama-70B/snapshots/0d6d11a6ea1187363aa7b78543f824fc02e06b14/",
}

# OpenAI API models (no local weights — requires OPENAI_API_KEY).
# Note: these models do not return per-token logprobs, so LNS/MARS confidence
# variants are unavailable.  Only SC, ESC, ASC, and RM-based CGES will work.
OPENAI_MODELS = {
    "o1":      "o1",
    "o3":      "o3",
    "o3-mini": "o3-mini",
    "o4-mini": "o4-mini",
}

# Models that emit <think>…</think> reasoning blocks before the final answer.
# The blocks are stripped before answer extraction; logprobs still cover them.
THINKING_MODELS = {"QwenR1", "QwenR1-14B", "LlamaR1", "Llama70BR1", "Qwen3.5"}

# OpenAI reasoning models: temperature is always 1 and n>1 is not supported.
OPENAI_REASONING_MODELS = {"o1", "o3", "o3-mini", "o4-mini"}

# Default model per task used in our experiments
TASK_MODEL = {
    "AIME24":   "QwenR1",
    "MATH500":  "Qwen",
    "GSM8K":    "Qwen",
    "MMLU_Pro": "Qwen",
    "GPQA":     "Mathstral",
}

# Tasks that use open-ended (boxed) answers vs. multiple-choice letter answers
OPEN_ENDED_TASKS = {"MATH500", "AIME24", "AIME25", "GSM8K"}

MAX_TOKENS  = 32768
TEMPERATURE = 0.7

os.environ["OMP_NUM_THREADS"] = "20"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def seed_everything(seed: int):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True


def strip_thinking(text: str) -> str:
    """Remove <think>…</think> blocks emitted by reasoning models."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def build_prompts(samples, is_mc):
    """Return one prompt string per sample."""
    prompts = []
    for s in samples:
        if is_mc:
            p = (
                f"Question: {s['question']}\n"
                "Provide your step-by-step reasoning first, and then print "
                '"The answer is (X)", where X is the answer choice '
                "(one capital letter), at the end of your response."
            )
        else:
            p = (
                f"Question: {s['question']}\n"
                "Provide your step-by-step reasoning first, and then print "
                '"The answer is \\boxed{X}", where X is the final answer, '
                "at the end of your response."
            )
        prompts.append(p)
    return prompts


def release_model(llm):
    """Cleanly destroy a vLLM engine and free GPU memory."""
    destroy_model_parallel()
    destroy_distributed_environment()
    # Attribute name changed between vLLM versions — ignore if absent
    try:
        del llm.llm_engine.model_executor
    except AttributeError:
        pass
    if hasattr(llm, "engine"):
        del llm.engine
    del llm
    gc.collect()
    torch.cuda.empty_cache()
    import torch.distributed as dist
    if dist.is_initialized():
        dist.destroy_process_group()
    with contextlib.suppress(AssertionError):
        torch.distributed.destroy_process_group()
    time.sleep(10)
    subprocess.run(["nvidia-smi"], check=True)


def _apply_chat_template(tokenizer, prompt: str, agent: str) -> str:
    """Apply the model's chat template, enabling thinking mode where supported.

    Qwen3 models (Qwen3.5, …) expose an enable_thinking kwarg in their
    tokenizer's apply_chat_template.  We try it first; if the tokenizer does
    not recognise the kwarg we fall back to appending the /think control token
    directly to the user message.
    """
    messages = [{"role": "user", "content": prompt}]
    if agent in THINKING_MODELS and agent.startswith("Qwen3"):
        try:
            return tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
                enable_thinking=True,
            )
        except TypeError:
            # Tokenizer version does not support enable_thinking — use token
            messages = [{"role": "user", "content": prompt + "\n/think"}]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
    )


def _preregister_config(model_id: str):
    """Load the HuggingFace config with trust_remote_code and register its
    class in transformers' global CONFIG_MAPPING so that subsequent calls
    (including vLLM's internal AutoConfig.from_pretrained) succeed even when
    the model_type is not built into the installed transformers version."""
    from transformers import AutoConfig
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING
    try:
        cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
        model_type = cfg.model_type
        if model_type not in CONFIG_MAPPING:
            CONFIG_MAPPING.register(model_type, type(cfg))
            print(f"Pre-registered custom config type '{model_type}' for {model_id}")
    except Exception as e:
        print(f"Warning: could not pre-register config for {model_id}: {e}")


def get_responses(samples, agent, n_gpus, n_sampling, seed, is_mc,
                  batch_size=10, checkpoint_path=None):
    """Run vLLM inference and return (responses, n_tokens, logprobs).

    logprobs shape: [n_questions][n_sampling][seq_len]  — values are token
    probabilities (not log-probabilities) of the actually generated tokens.
    For thinking models the logprobs include the <think> block tokens.
    """
    model_id  = MODEL_PATHS[agent]
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)

    raw_prompts = build_prompts(samples, is_mc)
    messages    = [_apply_chat_template(tokenizer, p, agent) for p in raw_prompts]

    # Some models (e.g. OSS20B with model_type='gpt_oss') use custom config
    # classes that are not registered in older transformers versions.  vLLM
    # v0.7.x does not always propagate trust_remote_code to its AutoConfig
    # call, so we pre-register the config class here before vLLM loads it.
    _preregister_config(model_id)

    if agent in ("Phi", "Mistral"):
        llm = LLM(model=model_id, max_model_len=16000,
                  tensor_parallel_size=n_gpus, trust_remote_code=True)
    elif agent == "DeepSeekMath":
        llm = LLM(model=model_id, max_model_len=4096,
                  tensor_parallel_size=n_gpus, trust_remote_code=True)
    else:
        llm = LLM(model=model_id, tensor_parallel_size=n_gpus,
                  trust_remote_code=True)

    # Generate in batches to avoid overwhelming the KV cache.
    # With reasoning models (long outputs), n=100 parallel sequences
    # causes thousands of preemptions on a single GPU.  batch_size=10
    # keeps at most 10 × n_questions sequences live at once.
    responses = [[] for _ in range(len(samples))]
    n_tokens  = [[] for _ in range(len(samples))]
    logprobs  = [[] for _ in range(len(samples))]

    t_inference = 0.0
    batch_size  = min(batch_size, n_sampling)
    n_batches   = math.ceil(n_sampling / batch_size)

    # Resume from checkpoint if this job was preempted mid-run.
    ckpt_path = checkpoint_path
    b_start   = 0
    if ckpt_path and os.path.exists(ckpt_path):
        with open(ckpt_path, "rb") as f:
            ckpt = pickle.load(f)
        responses   = ckpt["responses"]
        n_tokens    = ckpt["n_tokens"]
        logprobs    = ckpt["logprobs"]
        t_inference = ckpt["t_inference"]
        b_start     = ckpt["next_batch"]
        print(f"Resuming from checkpoint: batches 0–{b_start-1} already done "
              f"({b_start}/{n_batches})")

    for b in range(b_start, n_batches):
        this_n = min(batch_size, n_sampling - b * batch_size)
        params  = SamplingParams(
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
            n=this_n,
            seed=seed + b,      # different seed per batch for diversity
            logprobs=1,
        )
        t0      = time.time()
        outputs = llm.generate(messages, params)
        t_inference += time.time() - t0
        print(f"  Batch {b+1}/{n_batches} done ({this_n} samples/question)")

        for q, out in enumerate(outputs):
            for v in out.outputs:
                responses[q].append(v.text)
                n_tokens[q].append(len(v.token_ids))
                logprobs[q].append([
                    math.exp(v.logprobs[pos][v.token_ids[pos]].logprob)
                    for pos in range(len(v.token_ids))
                ])

        if ckpt_path:
            with open(ckpt_path, "wb") as f:
                pickle.dump({
                    "responses": responses, "n_tokens": n_tokens,
                    "logprobs": logprobs, "t_inference": t_inference,
                    "next_batch": b + 1,
                }, f)

    n_questions  = len(samples)
    total_calls  = n_questions * n_sampling
    t_per_call   = t_inference / total_calls
    print(f"Inference: {t_inference:.1f}s total | "
          f"{t_per_call:.4f}s per call | "
          f"{n_questions} questions × {n_sampling} samples "
          f"({n_batches} batches of {batch_size})")

    release_model(llm)
    return responses, n_tokens, logprobs, t_per_call


def get_responses_openai(samples, agent, n_sampling, seed, is_mc):
    """Collect responses from an OpenAI API reasoning model.

    Returns the same (responses, n_tokens, logprobs, t_per_call) tuple as
    get_responses().  logprobs are empty lists because the OpenAI API does not
    expose per-token log-probabilities for reasoning models; downstream scripts
    that require logprobs (LNS, MARS) will therefore be unavailable.

    Requires OPENAI_API_KEY to be set in the environment.
    """
    from openai import OpenAI
    client   = OpenAI()
    model_id = OPENAI_MODELS[agent]
    is_reasoning = agent in OPENAI_REASONING_MODELS

    raw_prompts = build_prompts(samples, is_mc)
    responses   = [[] for _ in range(len(samples))]
    logprobs    = [[] for _ in range(len(samples))]

    t0 = time.time()
    for q, prompt in enumerate(raw_prompts):
        if is_reasoning:
            # o1/o3/o4-mini: temperature is fixed, n>1 not supported — loop
            for i in range(n_sampling):
                resp = client.chat.completions.create(
                    model=model_id,
                    messages=[{"role": "user", "content": prompt}],
                    max_completion_tokens=MAX_TOKENS,
                )
                responses[q].append(resp.choices[0].message.content or "")
                logprobs[q].append([])
        else:
            # Standard API model: use n= for efficiency
            resp = client.chat.completions.create(
                model=model_id,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=MAX_TOKENS,
                temperature=TEMPERATURE,
                n=n_sampling,
            )
            for choice in resp.choices:
                responses[q].append(choice.message.content or "")
                logprobs[q].append([])

    t_total  = time.time() - t0
    t_per_call = t_total / (len(samples) * n_sampling)
    print(f"OpenAI API: {t_total:.1f}s total | {t_per_call:.4f}s per call")
    return responses, [[]] * len(samples), logprobs, t_per_call


def extract_answers(responses, is_mc, num_choice, agent=None):
    """Extract final answers from raw model outputs.

    For thinking models the <think>…</think> block is stripped first so that
    answer-extraction regexes only see the final answer portion.
    """
    clean = (
        [[strip_thinking(r) for r in rs] for rs in responses]
        if agent in THINKING_MODELS else responses
    )
    if is_mc:
        return [
            [get_alphabet_choice(r, num_choice=num_choice) for r in rs]
            for rs in clean
        ]
    return [
        [remove_boxed(last_boxed_only_string(r)) for r in rs]
        for rs in clean
    ]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    import argparse
    p = argparse.ArgumentParser(description="Generate LLM responses for a benchmark")
    p.add_argument("--task",       required=True, help="Benchmark name, e.g. MATH500")
    p.add_argument("--agent",      default=None,
                   help="Model key from MODEL_PATHS (defaults to TASK_MODEL[task])")
    p.add_argument("--gpus",       type=int, default=1)
    p.add_argument("--seed",       type=int, default=42)
    p.add_argument("--n_sampling", type=int, default=16,
                   help="Responses to collect per question")
    p.add_argument("--test_file",  default=None,
                   help="Path to test JSON (defaults to ./data/{task}_test.json)")
    p.add_argument("--max_questions", type=int, default=None,
                   help="Truncate dataset to this many questions (useful for smoke tests)")
    p.add_argument("--output_dir", default="./results",
                   help="Directory for output CSV files")
    p.add_argument("--batch_size", type=int, default=10,
                   help="Samples per vLLM call (default 10). Lower = less KV cache "
                        "pressure. Use 4-8 for long reasoning models (AIME/GPQA), "
                        "16-32 for shorter models (MATH500/GSM8K/MMLU_Pro).")
    # Data-parallel chunking: split questions across N GPU jobs
    p.add_argument("--n_chunks", type=int, default=1,
                   help="Total number of parallel GPU jobs (default 1 = no split).")
    p.add_argument("--chunk",    type=int, default=0,
                   help="Index of this job's chunk, 0-based (default 0).")
    return p.parse_args()


def main():
    args = parse_args()
    seed_everything(args.seed)

    agent     = args.agent or TASK_MODEL[args.task]
    test_file    = args.test_file or f"./data/{args.task}_test.json"
    all_samples  = read_json(test_file)

    # Slice this job's chunk out of the full dataset
    if args.n_chunks > 1:
        chunk_size = math.ceil(len(all_samples) / args.n_chunks)
        start      = args.chunk * chunk_size
        end        = min(start + chunk_size, len(all_samples))
        samples    = all_samples[start:end]
        print(f"Chunk {args.chunk}/{args.n_chunks}: "
              f"questions {start}–{end-1} ({len(samples)} questions)")
    else:
        samples = all_samples

    if args.max_questions:
        samples = samples[:args.max_questions]
        print(f"Smoke-test mode: using first {len(samples)} questions only")

    # Determine question type per sample (falls back to task-level heuristic)
    def sample_is_mc(s):
        flag = s.get("is_multiple_choice")
        if flag is None:
            return args.task not in OPEN_ENDED_TASKS
        return bool(flag)

    num_choice = 10 if args.task == "MMLU_Pro" else 4

    print(f"Generating {args.n_sampling} responses per question "
          f"({len(samples)} questions) with {agent}…")

    is_openai = agent in OPENAI_MODELS
    # Each (task, agent) pair gets its own subdirectory so multiple models
    # for the same task don't collide: results/{TASK}/{AGENT}/
    task_agent_dir = os.path.join(args.output_dir, args.task, agent)
    os.makedirs(task_agent_dir, exist_ok=True)
    ckpt_dir = task_agent_dir

    if is_openai:
        # No chunking / checkpointing for API models
        responses, _, logprobs, t_per_call = get_responses_openai(
            samples, agent, args.n_sampling, args.seed,
            is_mc=sample_is_mc(samples[0]),
        )
    else:
        chunk_tag = f"chunk{args.chunk}of{args.n_chunks}" if args.n_chunks > 1 else "single"
        ckpt_path = os.path.join(ckpt_dir, f".ckpt_{chunk_tag}.pkl")
        responses, _, logprobs, t_per_call = get_responses(
            samples, agent, args.gpus, args.n_sampling, args.seed,
            is_mc=sample_is_mc(samples[0]),
            batch_size=args.batch_size,
            checkpoint_path=ckpt_path,
        )

    all_answers = [
        extract_answers([resp], sample_is_mc(s), num_choice, agent=agent)[0]
        for s, resp in zip(samples, responses)
    ]

    # Majority-vote prediction (full budget)
    final_preds = [
        most_common_math(a)[0][0] if a else ""
        for a in all_answers
    ]

    def _is_correct(pred, gold, is_mc):
        from utils import is_math_equiv
        if is_mc:
            return is_math_equiv(pred, str(gold).upper()) or \
                   is_math_equiv(pred, str(gold).lower())
        return is_math_equiv(pred, str(gold))

    correctness = [
        _is_correct(p, s["gold_answer"], sample_is_mc(s))
        for p, s in zip(final_preds, samples)
    ]
    acc = round(sum(correctness) / len(correctness) * 100, 2)
    avg_calls = args.n_sampling

    print(f"Self-consistency accuracy (budget={args.n_sampling}): {acc}%")

    chunk_suffix = f"_chunk{args.chunk}of{args.n_chunks}" if args.n_chunks > 1 else ""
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
    # Delete checkpoint only after CSV is safely on disk (vLLM path only)
    if not is_openai and os.path.exists(ckpt_path):
        os.remove(ckpt_path)

    # Save timing so downstream scripts can compute effective wall-clock
    import json
    timing = {
        "task":               args.task,
        "agent":              agent,
        "n_questions":        len(samples),
        "n_sampling":         args.n_sampling,
        "t_per_llm_call_s":   t_per_call,
    }
    timing_path = os.path.join(task_agent_dir, "timing.json")
    with open(timing_path, "w") as f:
        json.dump(timing, f, indent=2)
    print(f"Timing → {timing_path}  (t_per_llm_call={t_per_call:.4f}s)")


if __name__ == "__main__":
    main()
