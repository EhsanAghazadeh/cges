"""Generate LaTeX and plain-text tables for the CGES paper.

Reads aggregate CSVs produced by aggregate_results.py --out_csv and
produces three tables:

  Table 1 — Main results: Acc (%) and avg #Calls at budget B=16.
             CGES rows use the "efficient" γ: smallest γ whose accuracy
             is within EPSILON pp of SC@16 (i.e. no worse than SC).
             Also includes the "conservative" γ (highest accuracy).

  Table 2 — Wall-clock: effective ms/question at B=16 for the same
             efficient γ, allowing direct latency comparison.

  Table 3 — Budget sensitivity: Acc and #Calls at B=4, 8, 16 for the
             best CGES variant vs all baselines (one task at a time).

Usage:
    # First generate per-task CSVs:
    python src/aggregate_results.py --task GSM8K  --agent Qwen   \
        --seeds 0..9 --out_csv results/GSM8K/Qwen/aggregate.csv

    # Then build paper tables:
    python src/paper_tables.py \
        --csvs results/GSM8K/Qwen/aggregate.csv \
               results/MATH500/Qwen/aggregate.csv \
               results/MMLU_Pro/Qwen/aggregate.csv \
               results/GPQA/QwenR1/aggregate.csv  \
               results/AIME24/QwenR1/aggregate.csv \
        --out_dir figures/paper_tables \
        --budget 16 \
        --gamma_fixed 0.95
"""

import argparse
import os
from collections import defaultdict

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Display names for methods (LaTeX-safe)
METHOD_LABELS = {
    "SC":                   r"SC",
    "ESC_w4":               r"ESC ($w$=4)",
    "ESC_w8":               r"ESC ($w$=8)",
    "ASC_beta":             r"ASC-$\beta$",
    "ASC_dir":              r"ASC-Dir",
    "CGES_LNS_arith":       r"CGES-LNS (arith)",
    "CGES_LNS_geom":        r"CGES-LNS (geom)",
    "CGES_DeepConf_bot10":  r"CGES-DeepConf (B10)",
    "CGES_DeepConf_tail":   r"CGES-DeepConf (tail)",
    "CGES_MARS":            r"CGES-MARS",
    "CGES_RM":              r"CGES-RM",
}

BASELINE_METHODS = ["SC", "ESC_w4", "ESC_w8", "ASC_beta", "ASC_dir"]
CGES_METHODS     = ["CGES_LNS_arith", "CGES_LNS_geom",
                    "CGES_DeepConf_bot10", "CGES_DeepConf_tail",
                    "CGES_MARS", "CGES_RM"]

EPSILON = 0.2   # pp — CGES is "efficient" if acc >= SC@budget - EPSILON


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------

def load_csvs(csv_paths):
    """Load and concatenate per-task aggregate CSVs."""
    dfs = []
    for p in csv_paths:
        if not os.path.exists(p):
            print(f"WARNING: {p} not found — skipping")
            continue
        dfs.append(pd.read_csv(p))
    if not dfs:
        raise FileNotFoundError("No aggregate CSVs found.")
    return pd.concat(dfs, ignore_index=True)


def sc_acc(df, task, budget):
    """SC accuracy at a given budget for a task."""
    row = df[(df["task"] == task) & (df["method"] == "SC") &
             (df["limit"] == budget)]
    if row.empty:
        return None, None
    return float(row["mean_acc"].iloc[0]), float(row["std_acc"].iloc[0])


def get_baseline_row(df, task, method, budget):
    """Return the best row for a baseline method at the given budget.

    SC  — limit column = budget value → filter limit == budget.
    ASC — limit column = llm_call_limit → filter limit == budget.
    ESC — limit column = window size (4 or 8), independent of budget
          → no limit filter; pick the window with highest accuracy.
    """
    if method == "ESC_w4":
        rows = df[(df["task"] == task) & (df["method"] == "ESC") &
                  (df["limit"] == 4)]
    elif method == "ESC_w8":
        rows = df[(df["task"] == task) & (df["method"] == "ESC") &
                  (df["limit"] == 8)]
    else:
        rows = df[(df["task"] == task) & (df["method"] == method) &
                  (df["limit"] == budget)]
    if rows.empty:
        return None
    best = rows.loc[rows["mean_acc"].idxmax()]
    return {
        "mean_acc":   float(best["mean_acc"]),
        "std_acc":    float(best["std_acc"]),
        "mean_calls": float(best["mean_calls"]),
        "std_calls":  float(best["std_calls"]),
        "wall_ms":    float(best["wall_ms_q"]),
    }


def get_cges_efficient(df, task, method, budget, sc_mean):
    """Return the efficient γ row: smallest γ with acc >= sc_mean - EPSILON."""
    rows = df[(df["task"] == task) & (df["method"] == method) &
              (df["limit"] == budget)].copy()
    if rows.empty:
        return None, None
    rows = rows.sort_values("gamma")
    efficient = rows[rows["mean_acc"] >= sc_mean - EPSILON]
    if efficient.empty:
        efficient_row = rows.iloc[-1]   # fallback: highest γ
    else:
        efficient_row = efficient.iloc[0]  # smallest qualifying γ

    conservative_row = rows.loc[rows["mean_acc"].idxmax()]
    return efficient_row, conservative_row


# ---------------------------------------------------------------------------
# Table 1 + 2: Main results and wall-clock at fixed budget
# ---------------------------------------------------------------------------

def make_table1_and_2(df, tasks, budget, gamma_fixed, out_dir):
    """
    Table 1: Acc (mean±std) and #Calls (mean±std) for each method × task.
    Table 2: Wall-clock (ms/question) for each method × task.
    Both at the specified budget.  CGES rows use the efficient γ unless
    --gamma_fixed is set, in which case that exact γ is used for all.
    """
    all_methods = BASELINE_METHODS + CGES_METHODS

    # ── Collect cell data ────────────────────────────────────────────────────
    # data[method][task] = {"acc": "X.X±Y.Y", "calls": "X.X±Y.Y", "wall": X.X,
    #                        "gamma": g or None}
    data = defaultdict(dict)

    for task in tasks:
        sc_mean, sc_std = sc_acc(df, task, budget)
        if sc_mean is None:
            continue

        for method in BASELINE_METHODS:
            r = get_baseline_row(df, task, method, budget)
            if r is None:
                continue
            data[method][task] = {
                "acc":   f"{r['mean_acc']:.1f}$_{{\\pm{r['std_acc']:.1f}}}$",
                "calls": f"{r['mean_calls']:.2f}$_{{\\pm{r['std_calls']:.2f}}}$",
                "wall":  r["wall_ms"],
                "gamma": None,
            }

        # SC row
        rows_sc = df[(df["task"] == task) & (df["method"] == "SC") &
                     (df["limit"] == budget)]
        if not rows_sc.empty:
            r = rows_sc.iloc[0]
            data["SC"][task] = {
                "acc":   f"{r['mean_acc']:.1f}$_{{\\pm{r['std_acc']:.1f}}}$",
                "calls": f"{budget:.0f}",
                "wall":  float(r["wall_ms_q"]),
                "gamma": None,
            }

        for method in CGES_METHODS:
            if gamma_fixed is not None:
                rows = df[(df["task"] == task) & (df["method"] == method) &
                          (df["limit"] == budget) &
                          (df["gamma"].round(4) == round(gamma_fixed, 4))]
                if rows.empty:
                    continue
                r = rows.iloc[0]
                data[method][task] = {
                    "acc":   f"{r['mean_acc']:.1f}$_{{\\pm{r['std_acc']:.1f}}}$",
                    "calls": f"{r['mean_calls']:.2f}$_{{\\pm{r['std_calls']:.2f}}}$",
                    "wall":  float(r["wall_ms_q"]),
                    "gamma": gamma_fixed,
                }
            else:
                eff_row, _ = get_cges_efficient(df, task, method, budget, sc_mean)
                if eff_row is None:
                    continue
                data[method][task] = {
                    "acc":   f"{eff_row['mean_acc']:.1f}$_{{\\pm{eff_row['std_acc']:.1f}}}$",
                    "calls": f"{eff_row['mean_calls']:.2f}$_{{\\pm{eff_row['std_calls']:.2f}}}$",
                    "wall":  float(eff_row["wall_ms_q"]),
                    "gamma": float(eff_row["gamma"]),
                }

    # ── Build LaTeX: Table 1 (Acc + Calls) ──────────────────────────────────
    task_header = " & ".join([f"\\multicolumn{{2}}{{c}}{{{t}}}" for t in tasks])
    col_sub     = " & ".join(["Acc (\\%) & \\#Calls"] * len(tasks))
    col_spec    = "l" + "cc" * len(tasks)

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        f"\\caption{{Main results at budget $B={budget}$. "
        r"CGES rows use the efficient $\gamma$ (smallest $\gamma$ matching SC±"
        f"{EPSILON}\\,pp). Mean$\\pm$std across 10 seeds.}}",
        r"\label{tab:main_results}",
        f"\\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        f"Method & {task_header} \\\\",
        r"\cmidrule(lr){2-" + str(1 + 2 * len(tasks)) + "}",
        f"& {col_sub} \\\\",
        r"\midrule",
    ]

    for i, method in enumerate(all_methods):
        label = METHOD_LABELS.get(method, method)
        if i == len(BASELINE_METHODS):
            lines.append(r"\midrule")
        cells = []
        for task in tasks:
            d = data[method].get(task)
            if d is None:
                cells += ["--", "--"]
            else:
                gamma_note = (f" ($\\gamma$={d['gamma']:.2f})"
                              if d["gamma"] is not None and gamma_fixed is None
                              else "")
                cells += [d["acc"], d["calls"] + gamma_note]
        lines.append(f"{label} & {' & '.join(cells)} \\\\")

    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]

    t1_path = os.path.join(out_dir, f"table1_main_B{budget}.tex")
    with open(t1_path, "w") as f:
        f.write("\n".join(lines))
    print(f"Saved → {t1_path}")

    # ── Build LaTeX: Table 2 (Wall-clock) ───────────────────────────────────
    col_spec2 = "l" + "r" * len(tasks)
    lines2 = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        f"\\caption{{Effective wall-clock time per question (ms) at $B={budget}$. "
        r"Wall-clock = avg\_calls $\times$ ($T_{\rm LLM}$ + $T_{\rm conf}$).}}",
        r"\label{tab:wallclock}",
        f"\\begin{{tabular}}{{{col_spec2}}}",
        r"\toprule",
        f"Method & {' & '.join(tasks)} \\\\",
        r"\midrule",
    ]

    for i, method in enumerate(all_methods):
        label = METHOD_LABELS.get(method, method)
        if i == len(BASELINE_METHODS):
            lines2.append(r"\midrule")
        cells = []
        for task in tasks:
            d = data[method].get(task)
            cells.append(f"{d['wall']:.0f}" if d else "--")
        lines2.append(f"{label} & {' & '.join(cells)} \\\\")

    lines2 += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]

    t2_path = os.path.join(out_dir, f"table2_wallclock_B{budget}.tex")
    with open(t2_path, "w") as f:
        f.write("\n".join(lines2))
    print(f"Saved → {t2_path}")

    # ── Plain-text preview ───────────────────────────────────────────────────
    print(f"\n=== Table 1 preview (B={budget}) ===")
    hdr = f"{'Method':<25}" + "".join(f"  {t:<22}" for t in tasks)
    print(hdr)
    print("-" * len(hdr))
    for method in all_methods:
        label = METHOD_LABELS.get(method, method).replace("$", "").replace("\\", "")
        row_str = f"{label:<25}"
        for task in tasks:
            d = data[method].get(task)
            if d is None:
                row_str += "  " + f"{'--':<10}{'--':<12}"
            else:
                acc_plain   = d["acc"].replace("$", "").replace("\\", "")
                calls_plain = d["calls"].replace("$", "").replace("\\", "")
                row_str += f"  {acc_plain:<10}{calls_plain:<12}"
        print(row_str)


# ---------------------------------------------------------------------------
# Table 3: Budget sensitivity for one task
# ---------------------------------------------------------------------------

def make_table3(df, task, budgets, best_cges, out_dir):
    """
    Table 3: Acc and #Calls for baselines + one CGES method at B=4,8,16.
    best_cges: the CGES method name to feature (e.g. 'CGES_LNS_arith').
    """
    col_spec = "l" + "cc" * len(budgets)
    budget_header = " & ".join(
        [f"\\multicolumn{{2}}{{c}}{{$B={b}$}}" for b in budgets])
    col_sub = " & ".join(["Acc (\\%) & \\#Calls"] * len(budgets))

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        f"\\caption{{Budget sensitivity on {task}. "
        f"{METHOD_LABELS.get(best_cges, best_cges)} uses efficient $\\gamma$.}}",
        r"\label{tab:budget_sensitivity}",
        f"\\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        f"Method & {budget_header} \\\\",
        r"\cmidrule(lr){{2-{end}}}".replace("{end}", str(1 + 2 * len(budgets))),
        f"& {col_sub} \\\\",
        r"\midrule",
    ]

    methods_to_show = BASELINE_METHODS + [best_cges]
    for i, method in enumerate(methods_to_show):
        label = METHOD_LABELS.get(method, method)
        if i == len(BASELINE_METHODS):
            lines.append(r"\midrule")
        cells = []
        for b in budgets:
            sc_mean, _ = sc_acc(df, task, b)
            if method in BASELINE_METHODS:
                r = get_baseline_row(df, task, method, b)
                if r is None and method == "SC":
                    rows_sc = df[(df["task"] == task) & (df["method"] == "SC") &
                                 (df["limit"] == b)]
                    if not rows_sc.empty:
                        r = {"mean_acc": float(rows_sc.iloc[0]["mean_acc"]),
                             "std_acc":  float(rows_sc.iloc[0]["std_acc"]),
                             "mean_calls": b,
                             "std_calls": 0.0}
                if r is None:
                    cells += ["--", "--"]
                else:
                    cells += [f"{r['mean_acc']:.1f}$_{{\\pm{r['std_acc']:.1f}}}$",
                              f"{r['mean_calls']:.1f}"]
            else:
                eff, _ = get_cges_efficient(df, task, method, b, sc_mean or 0)
                if eff is None:
                    cells += ["--", "--"]
                else:
                    cells += [
                        f"{eff['mean_acc']:.1f}$_{{\\pm{eff['std_acc']:.1f}}}$",
                        f"{eff['mean_calls']:.2f}"
                    ]
        lines.append(f"{label} & {' & '.join(cells)} \\\\")

    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]

    t3_path = os.path.join(out_dir, f"table3_budget_sensitivity_{task}.tex")
    with open(t3_path, "w") as f:
        f.write("\n".join(lines))
    print(f"Saved → {t3_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csvs", nargs="+", required=True,
                        help="Aggregate CSVs from aggregate_results.py --out_csv")
    parser.add_argument("--out_dir",     default="figures/paper_tables")
    parser.add_argument("--budget",      type=int, default=16)
    parser.add_argument("--budgets_all", nargs="+", type=int, default=[4, 8, 16],
                        help="Budget levels for Table 3")
    parser.add_argument("--gamma_fixed", type=float, default=None,
                        help="Fix γ for all CGES rows (default: auto efficient γ)")
    parser.add_argument("--best_cges",   default="CGES_LNS_arith",
                        help="CGES method to feature in Table 3")
    parser.add_argument("--table3_task", default=None,
                        help="Task for Table 3 (default: first task found)")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    df = load_csvs(args.csvs)
    tasks = list(df["task"].unique())
    print(f"Tasks found: {tasks}")

    make_table1_and_2(df, tasks, args.budget, args.gamma_fixed, args.out_dir)

    t3_task = args.table3_task or tasks[0]
    make_table3(df, t3_task, args.budgets_all, args.best_cges, args.out_dir)


if __name__ == "__main__":
    main()
