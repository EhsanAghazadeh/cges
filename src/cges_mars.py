"""CGES with MARS (step-weighted) confidence — Bakman et al. (2024).

Each response is split into segments (paragraph breaks).  Semantic importance
of each segment is measured as 1 − cosine_similarity(masked_text, original),
using a small sentence-transformer (~50 M params).  The confidence C_t is the
importance-weighted geometric mean of segment-level log-probabilities.

Usage:
    python src/cges_mars.py results/MATH500/self_con_...csv \\
        --tokenizer_name <path-to-qwen-tokenizer> \\
        --thresholds 0.8 0.9 0.95 0.99 --llm_call_limit_list 4 8 16
"""

import argparse
import ast
import re
import sys
import time
from typing import List, Tuple

sys.set_int_max_str_digits(0)

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoTokenizer

from score import compute_answer_scores
from utils import is_math_equiv

# Paragraph-level segment delimiter
SEGMENT_DELIMITER = "\n\n"


# ---------------------------------------------------------------------------
# MARS scoring helpers
# ---------------------------------------------------------------------------

def split_into_segments(text: str) -> List[str]:
    """Split on paragraph breaks; discard empty segments."""
    parts = re.split(rf"(?={re.escape(SEGMENT_DELIMITER)})", text)
    return [p for p in parts if p.strip()]


def make_masked_texts(segments: List[str]) -> List[str]:
    """Return one version of the text per segment with that segment removed."""
    return ["".join(s for j, s in enumerate(segments) if j != i)
            for i in range(len(segments))]


def segment_token_spans(text: str, segments: List[str],
                        tokenizer) -> List[Tuple[int, int]]:
    """Map each segment to (token_start, token_end) in the full tokenisation."""
    enc     = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    offsets = enc["offset_mapping"]

    spans = []
    pos   = 0
    for seg in segments:
        idx = text.find(seg, pos)
        if idx < 0:
            raise ValueError(f"Segment not found in text: {seg!r}")
        cs, ce = idx, idx + len(seg) - 1
        ts = next(i for i, (s, e) in enumerate(offsets) if e > cs)
        te = max(i for i, (s, e) in enumerate(offsets) if s <= ce)
        spans.append((ts, te))
        pos = idx + len(seg)
    return spans


def mars_confidence(question: str, response: str,
                    token_probs: List[float],
                    tokenizer, embedder) -> float:
    """Compute MARS confidence for one (question, response) pair."""
    # Guard against NaN/None from pandas or non-str numpy types
    question = str(question) if question is not None else ""
    response = str(response) if response is not None else ""

    segments = split_into_segments(response)
    if not segments:
        return float(np.mean(np.log(np.clip(token_probs, 1e-10, 1.0))))

    masked   = [str(m) for m in make_masked_texts(segments)]
    base_emb = embedder.encode(question + "\n" + response, convert_to_numpy=True)
    mask_emb = embedder.encode(masked, convert_to_numpy=True)
    sims     = cosine_similarity(mask_emb, base_emb.reshape(1, -1)).reshape(-1)
    weights  = 1.0 - sims
    if weights.sum() == 0:
        weights = np.ones(len(segments)) / len(segments)
    else:
        weights /= weights.sum()

    spans = segment_token_spans(response, segments, tokenizer)
    seg_log_means = []
    for ts, te in spans:
        probs = np.clip(token_probs[ts: te + 1], 1e-10, 1.0)
        seg_log_means.append(float(np.mean(np.log(probs))))

    return float(np.exp(np.dot(weights, seg_log_means)))


# ---------------------------------------------------------------------------
# CGES evaluation loop (Algorithm 2)
# ---------------------------------------------------------------------------

def evaluate(df, all_rewards, threshold, llm_call_limit):
    all_answers = [ast.literal_eval(df["all_answers"][i]) for i in range(len(df))]

    scores = [
        compute_answer_scores(all_answers[q][:1], [all_rewards[q][0]])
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
    parser = argparse.ArgumentParser(description="CGES with MARS confidence")
    parser.add_argument("csv_file")
    parser.add_argument("--embedder_name", default="all-MiniLM-L6-v2",
                        help="Sentence-transformer model for segment importance")
    parser.add_argument("--tokenizer_name", required=True,
                        help="Path or name of the LLM tokeniser (for span alignment)")
    parser.add_argument("--thresholds", nargs="+", type=float,
                        default=[0.8, 0.9, 0.95, 0.99, 0.999])
    parser.add_argument("--llm_call_limit_list", nargs="+", type=int, default=[16])
    parser.add_argument("--output_file", default=None)
    args = parser.parse_args()

    df        = pd.read_csv(args.csv_file)
    embedder  = SentenceTransformer(args.embedder_name)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_name)

    print("Computing MARS confidence scores…")
    t0          = time.time()
    raw_probs   = [ast.literal_eval(df["logprobs"][i]) for i in range(len(df))]
    predictions = [ast.literal_eval(df["all_predictions"][i]) for i in range(len(df))]
    all_rewards = [
        [mars_confidence(df["question"].iloc[q], pred, probs, tokenizer, embedder)
         for pred, probs in zip(predictions[q], raw_probs[q])]
        for q in range(len(df))
    ]
    t_conf      = time.time() - t0
    n_responses = sum(len(q) for q in all_rewards)
    t_conf_per  = t_conf / n_responses if n_responses else 0.0
    print(f"Confidence: MARS")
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
