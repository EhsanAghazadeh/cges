"""Merge per-chunk CSVs produced by parallel generate_responses.py runs.

Usage:
    python src/merge_chunks.py --task AIME24 --n_chunks 4 --results_dir ./results
"""

import argparse
import glob
import os

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description="Merge chunk CSVs into one pool CSV")
    parser.add_argument("--task",        required=True)
    parser.add_argument("--n_chunks",    type=int, required=True)
    parser.add_argument("--results_dir", default="./results")
    parser.add_argument("--output",      default=None,
                        help="Output path (auto-named if omitted)")
    args = parser.parse_args()

    task_dir = os.path.join(args.results_dir, args.task)
    pattern  = os.path.join(task_dir, f"*_chunk*of{args.n_chunks}_with_logprobs.csv")
    chunks   = sorted(glob.glob(pattern))

    if len(chunks) != args.n_chunks:
        found = len(chunks)
        print(f"WARNING: expected {args.n_chunks} chunks, found {found}.")
        print(f"  Pattern: {pattern}")
        if not chunks:
            raise SystemExit("No chunk files found — check the path and pattern.")

    dfs = [pd.read_csv(f) for f in chunks]
    merged = pd.concat(dfs, ignore_index=True)

    # Derive output name from the first chunk (strip chunk suffix)
    if args.output:
        out_path = args.output
    else:
        first    = os.path.basename(chunks[0])
        out_name = first.replace(f"_chunk0of{args.n_chunks}", "")
        out_path = os.path.join(task_dir, out_name)

    merged.to_csv(out_path, index=False)
    print(f"Merged {len(chunks)} chunks ({len(merged)} questions) → {out_path}")


if __name__ == "__main__":
    main()
