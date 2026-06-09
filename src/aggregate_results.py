"""Aggregate results across seeds and compute effective wall-clock time.

Reads:
  results/<TASK>/timing.json            — T_llm per call (from generation)
  results/<TASK>/seeds/seed*_<method>.txt — per-seed output from each script

Outputs a table with, for each method × budget/threshold:
  - mean Acc ± std across seeds
  - mean #Calls ± std
  - T_confidence per response (from script output)
  - Effective wall-clock per question = avg_calls × (T_llm + T_conf)

Usage:
    python src/aggregate_results.py --task MATH500 --seeds 0 1 2 3 4 5 6 7 8 9
    python src/aggregate_results.py --task AIME24  --seeds 0 1 2 3 4 5 6 7 8 9 \\
        --budget 16                   # only show results at budget=16
"""

import argparse
import json
import os
import re
from collections import defaultdict

import numpy as np


def _load_dsc_difficulty_stats(seeds_dir):
    """Load amortized difficulty ranking cost for DSC (if available)."""
    path = os.path.join(seeds_dir, "dsc_difficulty_stats.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------

def parse_sc(text):
    """Parse sc_baseline output. Returns {budget: (calls, acc, eval_time)}."""
    out = {}
    for line in text.splitlines():
        m = re.match(r"\s*(\d+)\s+([\d.]+)\s+([\d.]+)", line)
        if m:
            budget, acc, t_eval = int(m[1]), float(m[2]), float(m[3])
            out[budget] = (float(budget), acc, t_eval)
    return out


def parse_esc(text):
    """Parse esc_baseline output. Returns {w: (calls, acc, eval_time)}."""
    out = {}
    for line in text.splitlines():
        m = re.match(r"\s*(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)", line)
        if m:
            w, calls, acc, t_eval = int(m[1]), float(m[2]), float(m[3]), float(m[4])
            out[w] = (calls, acc, t_eval)
    return out


def parse_asc(text):
    """Parse asc_baseline output. Returns {limit: (calls, acc, eval_time)}."""
    out = {}
    for line in text.splitlines():
        m = re.match(r"\s*(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)", line)
        if m:
            limit, calls, acc, t = int(m[1]), float(m[2]), float(m[3]), float(m[4])
            out[limit] = (calls, acc, t)
    return out


def parse_cges(text):
    """Parse cges_lns / cges_mars / cges_rm output.
    Returns (t_conf_per_ms, {(limit, gamma): (calls, acc, eval_time)}).
    """
    t_conf_ms = 0.0
    m_conf = re.search(r"([\d.]+)ms per response", text)
    if m_conf:
        t_conf_ms = float(m_conf[1])

    rows = {}
    for line in text.splitlines():
        m = re.match(r"\s*(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)", line)
        if m:
            limit = int(m[1])
            gamma, calls, acc, t = float(m[2]), float(m[3]), float(m[4]), float(m[5])
            rows[(limit, gamma)] = (calls, acc, t)
    return t_conf_ms, rows


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def load_results(task_dir, seeds):
    """Load all per-seed result files for a task."""
    seeds_dir  = os.path.join(task_dir, "seeds")
    dsc_stats  = _load_dsc_difficulty_stats(seeds_dir)
    methods   = {
        "SC":                   ("sc",                       parse_sc),
        "ESC":                  ("esc",                      parse_esc),
        "ASC_beta":             ("asc_beta",                 parse_asc),
        "ASC_dir":              ("asc_dirichlet",            parse_asc),
        "DSC":                  ("dsc_full",                 parse_cges),
        "CGES_LNS_arith":       ("cges_lns_arith",           parse_cges),
        "CGES_LNS_geom":        ("cges_lns_geom",            parse_cges),
        "CGES_DeepConf_bot10":  ("cges_deepconf_bottom10",   parse_cges),
        "CGES_DeepConf_tail":   ("cges_deepconf_tail",       parse_cges),
        "CGES_MARS":            ("cges_mars",                parse_cges),
        "CGES_RM":              ("cges_rm",                  parse_cges),
    }

    # {method: {key: [(calls, acc, t_eval), ...]}}  across seeds
    collected = defaultdict(lambda: defaultdict(list))
    t_conf    = {}   # method → ms per response

    for seed in seeds:
        for method, (fname, parser) in methods.items():
            path = os.path.join(seeds_dir, f"seed{seed}_{fname}.txt")
            if not os.path.exists(path):
                continue
            with open(path) as f:
                text = f.read()

            if parser is parse_cges:
                ms, rows = parser(text)
                t_conf[method] = ms
                for key, vals in rows.items():
                    collected[method][key].append(vals)
            else:
                rows = parser(text)
                for key, vals in rows.items():
                    collected[method][key].append(vals)

    return collected, t_conf, dsc_stats


def build_rows(task, t_llm_s, collected, t_conf, budget_filter=None, dsc_stats=None):
    """Return list of result dicts, one per (method, key)."""
    rows = []
    for method, key_data in sorted(collected.items()):
        tc_ms = t_conf.get(method, 0.0)
        for key, seed_vals in sorted(key_data.items()):
            if budget_filter is not None:
                # ESC's key is the window size (4/8), not the budget limit —
                # always include ESC rows so they appear in the saved CSV.
                if method != "ESC":
                    budget_key = key if not isinstance(key, tuple) else key[0]
                    if budget_key != budget_filter:
                        continue

            calls_arr  = np.array([v[0] for v in seed_vals])
            acc_arr    = np.array([v[1] for v in seed_vals])
            mean_calls = calls_arr.mean()
            std_calls  = calls_arr.std()
            mean_acc   = acc_arr.mean()
            std_acc    = acc_arr.std()
            wall_ms    = mean_calls * (t_llm_s * 1000 + tc_ms)

            # DSC: add amortized difficulty-ranking overhead
            diff_calls_per_q = 0.0
            diff_ms_per_q    = 0.0
            if method == "DSC" and dsc_stats is not None:
                diff_calls_per_q = dsc_stats["amortized_calls_per_q"]
                diff_ms_per_q    = dsc_stats["amortized_ms_per_q"]
                wall_ms         += diff_ms_per_q

            limit = key if not isinstance(key, tuple) else key[0]
            gamma = None if not isinstance(key, tuple) else key[1]

            rows.append({
                "task":               task,
                "method":             method,
                "limit":              limit,
                "gamma":              gamma,
                "mean_calls":         round(mean_calls,        4),
                "std_calls":          round(std_calls,         4),
                "mean_acc":           round(mean_acc,          4),
                "std_acc":            round(std_acc,           4),
                "t_conf_ms":          round(tc_ms,             4),
                "diff_rank_calls_q":  round(diff_calls_per_q,  4),
                "diff_rank_ms_q":     round(diff_ms_per_q,     2),
                "wall_ms_q":          round(wall_ms,           2),
                "n_seeds":            len(seed_vals),
            })
    return rows


def print_table(task, t_llm_s, collected, t_conf, budget_filter=None, dsc_stats=None):
    print(f"\n{'='*90}")
    print(f"Task: {task}   |   T_llm = {t_llm_s*1000:.2f} ms/call")
    print(f"{'='*90}")
    print(f"{'Method':<22} {'Key':<12} {'#Calls':>8} {'Acc(%)':>8} "
          f"{'T_conf(ms)':>11} {'DiffRank(s/q)':>14} {'WallClk(s/q)':>13}")
    print(f"{'-'*90}")

    for row in build_rows(task, t_llm_s, collected, t_conf, budget_filter, dsc_stats):
        key_str = (str(row["limit"]) if row["gamma"] is None
                   else f"B={row['limit']} γ={row['gamma']:.3f}")
        diff_s = row["diff_rank_ms_q"] / 1000
        wall_s = row["wall_ms_q"] / 1000
        print(f"{row['method']:<22} {key_str:<12} "
              f"{row['mean_calls']:>6.2f}±{row['std_calls']:.2f}  "
              f"{row['mean_acc']:>6.2f}±{row['std_acc']:.2f}  "
              f"{row['t_conf_ms']:>11.2f}  "
              f"{diff_s:>14.2f}  "
              f"{wall_s:>13.2f}")

    print()


def main():
    parser = argparse.ArgumentParser(
        description="Aggregate multi-seed results and compute wall-clock time")
    parser.add_argument("--task",        required=True)
    parser.add_argument("--agent",       required=True,
                        help="Model key used in phase1 (e.g. Qwen, QwenR1, Qwen3.5)")
    parser.add_argument("--results_dir", default="./results")
    parser.add_argument("--seeds",       nargs="+", type=int,
                        default=list(range(10)))
    parser.add_argument("--budget",      type=int, default=None,
                        help="Only show results at this budget/limit (e.g. 16)")
    parser.add_argument("--out_csv",     default=None,
                        help="Save results table to this CSV path")
    args = parser.parse_args()

    task_dir    = os.path.join(args.results_dir, args.task, args.agent)
    timing_path = os.path.join(task_dir, "timing.json")

    if not os.path.exists(timing_path):
        print(f"WARNING: {timing_path} not found. "
              "Set T_llm=0 (re-run generate_responses.py to get real timing).")
        t_llm_s = 0.0
    else:
        with open(timing_path) as f:
            timing = json.load(f)
        t_llm_s = timing["t_per_llm_call_s"]
        print(f"Loaded timing: T_llm = {t_llm_s*1000:.2f} ms/call  "
              f"(agent={timing['agent']}, n_sampling={timing['n_sampling']})")

    collected, t_conf, dsc_stats = load_results(task_dir, args.seeds)

    if not collected:
        print(f"No results found in {task_dir}/seeds/. "
              f"Run: sbatch --array=0-9 scripts/phase2_evaluate.sh {args.task} {args.agent}")
        return

    if dsc_stats:
        print(f"DSC difficulty overhead: {dsc_stats['amortized_calls_per_q']:.3f} calls/q, "
              f"{dsc_stats['amortized_ms_per_q']:.1f} ms/q  "
              f"(R={dsc_stats['rounds']}, B={dsc_stats['batch_size']}, "
              f"N={dsc_stats['n_questions']})")

    print_table(args.task, t_llm_s, collected, t_conf,
                budget_filter=args.budget, dsc_stats=dsc_stats)

    if args.out_csv:
        import csv
        rows = build_rows(args.task, t_llm_s, collected, t_conf,
                          budget_filter=args.budget, dsc_stats=dsc_stats)
        with open(args.out_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved → {args.out_csv}")


if __name__ == "__main__":
    main()
