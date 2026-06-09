"""Merge PRM chunk files into a single prm_rewards.csv.

Usage:
    python src/merge_thinkprm_chunks.py --task MATH500 --agent Qwen --n_chunks 4
    python src/merge_thinkprm_chunks.py --task GSM8K   --agent Qwen --n_chunks 4
"""

import argparse
import os
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task",     required=True)
    parser.add_argument("--agent",    required=True)
    parser.add_argument("--n_chunks", type=int, required=True)
    parser.add_argument("--results_dir", default="results")
    args = parser.parse_args()

    out_dir = os.path.join(args.results_dir, args.task, args.agent)
    chunks = []
    for c in range(args.n_chunks):
        path = os.path.join(out_dir, f"prm_rewards_chunk{c}of{args.n_chunks}.csv")
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing chunk: {path}")
        chunks.append(pd.read_csv(path))
        print(f"Loaded chunk {c}: {len(chunks[-1])} rows")

    merged = pd.concat(chunks, ignore_index=True)
    out = os.path.join(out_dir, "prm_rewards.csv")
    merged.to_csv(out, index=False)
    print(f"Merged {len(merged)} rows → {out}")


if __name__ == "__main__":
    main()
