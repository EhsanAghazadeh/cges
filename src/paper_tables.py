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
    "DSC":                  r"DSC",
    "CGES_LNS_arith":       r"CGES-LNS (arith)",
    "CGES_LNS_geom":        r"CGES-LNS (geom)",
    "CGES_DeepConf_bot10":  r"CGES-DeepConf (B10)",
    "CGES_DeepConf_tail":   r"CGES-DeepConf (tail)",
    "CGES_MARS":            r"CGES-MARS",
    "CGES_RM":              r"CGES-RM",
}

BASELINE_METHODS = ["SC", "ESC_w4", "ESC_w8", "ASC_beta", "ASC_dir", "DSC"]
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
    elif method == "DSC":
        # DSC sweeps gamma like CGES — pick the efficient gamma (fewest calls
        # while matching SC accuracy within EPSILON pp)
        sc_mean, _ = sc_acc(df, task, budget)
        eff, _ = get_cges_efficient(df, task, "DSC", budget, sc_mean or 0)
        if eff is None:
            return None
        return {
            "mean_acc":   float(eff["mean_acc"]),
            "std_acc":    float(eff["std_acc"]),
            "mean_calls": float(eff["mean_calls"]),
            "std_calls":  float(eff["std_calls"]),
            "wall_ms":    float(eff["wall_ms_q"]),
        }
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

def _tex(s):
    """Escape LaTeX special characters in a plain string (e.g. task names)."""
    return s.replace("_", r"\_")


def _latex_colored(val, is_positive_good, fmt=".1f"):
    """Return a LaTeX-colored diff value: green if improvement, red otherwise.
    Requires \\usepackage[dvipsnames]{xcolor} in the LaTeX preamble.
    """
    prefix = "+" if val >= 0 else ""
    s = f"{prefix}{val:{fmt}}"
    if abs(val) < 0.005:
        return f"${s}$"
    good  = (val > 0) == is_positive_good
    color = "ForestGreen" if good else "BrickRed"
    return f"\\textcolor{{{color}}}{{${s}$}}"


def make_table1_and_2(df, tasks, budget, gamma_fixed, out_dir):
    """
    Table 1: Acc (mean±std) and #Calls (mean±std) for each method × task.
    Features:
      - Bold best Acc and best (fewest) Calls per task column
      - Underline second-best Acc and second-best Calls per task column
      - \cmidrule (thin hatch) between every method row
      - \midrule (thick line) between baselines and CGES variants
      - Vertical | separators between task column groups
      - DSC avg calls footnote (†) for difficulty ranking overhead
      - Avg column: average Acc and Calls over all tasks
    """
    all_methods = BASELINE_METHODS + CGES_METHODS

    # ── Collect cell data ─────────────────────────────────────────────────────
    data    = defaultdict(dict)
    sc_vals = {}

    for task in tasks:
        sc_mean, sc_std = sc_acc(df, task, budget)
        if sc_mean is None:
            continue
        sc_vals[task] = {"mean_acc": sc_mean, "mean_calls": float(budget)}

        for method in BASELINE_METHODS:
            r = get_baseline_row(df, task, method, budget)
            if r is None:
                continue
            data[method][task] = {
                "wall": r["wall_ms"], "gamma": None,
                "mean_acc": r["mean_acc"], "std_acc": r["std_acc"],
                "mean_calls": r["mean_calls"], "std_calls": r["std_calls"],
            }

        rows_sc = df[(df["task"] == task) & (df["method"] == "SC") &
                     (df["limit"] == budget)]
        if not rows_sc.empty:
            r = rows_sc.iloc[0]
            data["SC"][task] = {
                "wall": float(r["wall_ms_q"]), "gamma": None,
                "mean_acc": float(r["mean_acc"]), "std_acc": float(r["std_acc"]),
                "mean_calls": float(budget), "std_calls": 0.0,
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
                    "wall": float(r["wall_ms_q"]), "gamma": gamma_fixed,
                    "mean_acc": float(r["mean_acc"]), "std_acc": float(r["std_acc"]),
                    "mean_calls": float(r["mean_calls"]), "std_calls": float(r["std_calls"]),
                }
            else:
                eff_row, _ = get_cges_efficient(df, task, method, budget, sc_mean)
                if eff_row is None:
                    continue
                data[method][task] = {
                    "wall": float(eff_row["wall_ms_q"]), "gamma": float(eff_row["gamma"]),
                    "mean_acc": float(eff_row["mean_acc"]), "std_acc": float(eff_row["std_acc"]),
                    "mean_calls": float(eff_row["mean_calls"]), "std_calls": float(eff_row["std_calls"]),
                }

    # ── Best / second-best per task (for bold / underline) ───────────────────
    def _rank_per_task(key, higher_better=True):
        """For each task return sorted list of (method, value) best-first."""
        rank = {}
        for task in tasks:
            vals = [(m, data[m][task][key])
                    for m in all_methods if task in data[m]]
            vals.sort(key=lambda x: x[1], reverse=higher_better)
            rank[task] = {m: i for i, (m, _) in enumerate(vals)}
        return rank

    acc_rank   = _rank_per_task("mean_acc",   higher_better=True)
    calls_rank = _rank_per_task("mean_calls",  higher_better=False)  # fewer = better

    def _wrap(value_str, rank):
        """Bold rank-0, underline rank-1."""
        if rank == 0:
            return r"\textbf{" + value_str + "}"
        if rank == 1:
            return r"\underline{" + value_str + "}"
        return value_str

    # ── Avg helper ────────────────────────────────────────────────────────────
    def _avg_and_delta(method):
        accs, calls, daccs, dcalls = [], [], [], []
        for task in tasks:
            d  = data[method].get(task)
            sc = sc_vals.get(task)
            if d is None or sc is None:
                continue
            accs.append(d["mean_acc"])
            calls.append(d["mean_calls"])
            daccs.append(d["mean_acc"]   - sc["mean_acc"])
            dcalls.append(d["mean_calls"] - sc["mean_calls"])
        if not accs:
            return None, None, None, None
        return np.mean(accs), np.mean(calls), np.mean(daccs), np.mean(dcalls)

    # ── Best / second-best for Avg column ────────────────────────────────────
    avg_acc_vals   = {}
    avg_calls_vals = {}
    for method in all_methods:
        aa, ac, _, _ = _avg_and_delta(method)
        if aa is not None:
            avg_acc_vals[method]   = aa
            avg_calls_vals[method] = ac

    avg_acc_sorted   = sorted(avg_acc_vals.items(),   key=lambda x: -x[1])
    avg_calls_sorted = sorted(avg_calls_vals.items(), key=lambda x:  x[1])
    avg_acc_rank   = {m: i for i, (m, _) in enumerate(avg_acc_sorted)}
    avg_calls_rank = {m: i for i, (m, _) in enumerate(avg_calls_sorted)}

    # ── Column spec: vertical bars between task groups ────────────────────────
    # l | cc | cc | cc | cc | cc | cc  (tasks + Avg)
    all_col_labels = tasks + ["Avg"]
    n_task_groups  = len(all_col_labels)
    col_spec = "l" + ("|cc" * n_task_groups)
    n_data_cols = 1 + 2 * n_task_groups

    # cmidrule spans for each task group (for header separator)
    task_cmidrules = []
    for k in range(n_task_groups):
        start = 2 + 2 * k
        end   = start + 1
        task_cmidrules.append(f"\\cmidrule(lr){{{start}-{end}}}")

    task_header = " & ".join(
        [f"\\multicolumn{{2}}{{c|}}{{{_tex(t)}}}" for t in tasks] +
        [f"\\multicolumn{{2}}{{c}}{{\\textbf{{Avg}}}}"])
    col_sub = " & ".join(["Acc (\\%) & \\#Calls"] * n_task_groups)

    lines = [
        r"% Requires \usepackage[dvipsnames]{xcolor}, \usepackage{booktabs}, \usepackage{arydshln} in preamble",
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        f"\\caption{{Main results at budget $B={budget}$. "
        r"CGES rows use the efficient $\gamma$ (smallest $\gamma$ matching SC$\pm$"
        f"{EPSILON}\\,pp). Mean$\\pm$std across 10 seeds. "
        r"$\Delta$ rows show difference vs.\ SC "
        r"(\textcolor{ForestGreen}{green}=improvement, \textcolor{BrickRed}{red}=regression). "
        r"Last column: avg over tasks. Bold = best, underline = second-best per column.}}",
        f"\\label{{tab:main_results_B{budget}}}",
        r"\resizebox{\linewidth}{!}{%",
        f"\\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        f"Method & {task_header} \\\\",
        " ".join(task_cmidrules),
        f"& {col_sub} \\\\",
        r"\midrule",
    ]

    for i, method in enumerate(all_methods):
        label = METHOD_LABELS.get(method, method)

        # Thick separator between baselines and CGES
        if i == len(BASELINE_METHODS):
            lines.append(r"\midrule")

        # Build cells for each task
        cells = []
        for task in tasks:
            d = data[method].get(task)
            if d is None:
                cells += ["--", "--"]
            else:
                acc_str   = f"{d['mean_acc']:.1f}$_{{\\pm{d['std_acc']:.1f}}}$"
                calls_str = f"{d['mean_calls']:.2f}$_{{\\pm{d['std_calls']:.2f}}}$"
                acc_str   = _wrap(acc_str,   acc_rank.get(task, {}).get(method, 99))
                calls_str = _wrap(calls_str, calls_rank.get(task, {}).get(method, 99))
                cells += [acc_str, calls_str]

        # Avg column
        avg_acc, avg_calls, _, _ = _avg_and_delta(method)
        if avg_acc is None:
            avg_acc_str   = "--"
            avg_calls_str = "--"
        else:
            avg_acc_str   = _wrap(f"{avg_acc:.1f}",  avg_acc_rank.get(method, 99))
            dagger = r"$^{\dagger}$" if method == "DSC" else ""
            avg_calls_str = _wrap(f"{avg_calls:.2f}", avg_calls_rank.get(method, 99)) + dagger
        cells += [avg_acc_str, avg_calls_str]

        lines.append(f"{label} & {' & '.join(cells)} \\\\")

        # Δ-vs-SC sub-row (SC is the reference — no delta)
        if method == "SC":
            continue

        diff_cells = []
        per_task_da, per_task_dc = [], []
        for task in tasks:
            d  = data[method].get(task)
            sc = sc_vals.get(task)
            if d is None or sc is None:
                diff_cells += ["--", "--"]
            else:
                # Round to displayed precision first so displayed number + Δ = SC exactly
                da = round(d["mean_acc"],   1) - round(sc["mean_acc"],   1)
                dc = round(d["mean_calls"], 2) - round(sc["mean_calls"], 2)
                per_task_da.append(da)
                per_task_dc.append(dc)
                diff_cells += [
                    _latex_colored(da, is_positive_good=True),
                    _latex_colored(dc, is_positive_good=False),
                ]
        if per_task_da:
            diff_cells += [
                _latex_colored(np.mean(per_task_da), is_positive_good=True),
                _latex_colored(np.mean(per_task_dc), is_positive_good=False),
            ]
        else:
            diff_cells += ["--", "--"]
        lines.append(r"\quad\small$\Delta$ & " + " & ".join(diff_cells) + r" \\")

        pass  # no thin rules between methods

    dagger_note = (
        r"\multicolumn{" + str(n_data_cols) + r"}{l}{"
        r"\footnotesize $^{\dagger}$DSC requires an additional LLM-based difficulty "
        r"ranking step using the same inference model "
        r"(${\approx}0.6$ amortized calls/question; each call ranks $B{=}5$ "
        r"questions jointly), excluded from \#Calls but included in wall-clock time.} \\"
    )
    lines += [r"\bottomrule", dagger_note, r"\end{tabular}", r"}% end resizebox", r"\end{table*}"]

    t1_path = os.path.join(out_dir, f"table1_main_B{budget}.tex")
    with open(t1_path, "w") as f:
        f.write("\n".join(lines))
    print(f"Saved → {t1_path}")

    # ── Build LaTeX: Table 2 (Wall-clock, single-column for EMNLP) ──────────
    # Abbreviated task names to fit one column
    task_abbr = {
        "AIME24": "A24", "GPQA": "GPQA", "MATH500": "M500",
        "GSM8K": "GSM", "MMLU_Pro": "MMLUP",
    }
    abbr_labels = [task_abbr.get(t, t[:5]) for t in tasks] + ["Avg"]
    col_spec2 = "l" + "r" * len(abbr_labels)
    lines2 = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        f"\\caption{{Wall-clock time per question (s) at $B={budget}$. "
        r"Wall $=$ avg\_calls $\times$ ($T_{\rm LLM}$ + $T_{\rm conf}$).}}",
        r"\label{tab:wallclock}",
        f"\\begin{{tabular}}{{{col_spec2}}}",
        r"\toprule",
        f"Method & {' & '.join(abbr_labels)} \\\\",
        r"\midrule",
    ]

    for i, method in enumerate(all_methods):
        label = METHOD_LABELS.get(method, method)
        if i == len(BASELINE_METHODS):
            lines2.append(r"\midrule")
        cells = []
        walls = []
        for task in tasks:
            d = data[method].get(task)
            if d:
                wall_s = d["wall"] / 1000.0
                cells.append(f"{wall_s:.2f}")
                walls.append(wall_s)
            else:
                cells.append("--")
        cells.append(f"{np.mean(walls):.2f}" if walls else "--")
        lines2.append(f"{label} & {' & '.join(cells)} \\\\")

    lines2 += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]

    t2_path = os.path.join(out_dir, f"table2_wallclock_B{budget}.tex")
    with open(t2_path, "w") as f:
        f.write("\n".join(lines2))
    print(f"Saved → {t2_path}")

    # ── Plain-text preview ───────────────────────────────────────────────────
    col_w = 22
    print(f"\n=== Table 1 preview (B={budget}) ===")
    hdr = f"{'Method':<25}" + "".join(f"  {t:<{col_w}}" for t in all_col_labels)
    print(hdr)
    print("-" * len(hdr))
    for method in all_methods:
        label = METHOD_LABELS.get(method, method).replace("$", "").replace("\\", "")
        row_str = f"{label:<25}"
        for task in tasks:
            d = data[method].get(task)
            if d is None:
                row_str += "  " + f"{'--':<10}{'--':<{col_w-10}}"
            else:
                acc_p   = f"{d['mean_acc']:.1f}±{d['std_acc']:.1f}"
                calls_p = f"{d['mean_calls']:.2f}±{d['std_calls']:.2f}"
                row_str += f"  {acc_p:<10}{calls_p:<{col_w-10}}"
        avg_acc, avg_calls, _, _ = _avg_and_delta(method)
        row_str += f"  {f'{avg_acc:.1f}':<10}{f'{avg_calls:.2f}':<{col_w-10}}" \
                   if avg_acc is not None else f"  {'--':<10}{'--':<{col_w-10}}"
        print(row_str)

        # Diff sub-row
        if method == "SC":
            continue
        diff_str = f"  {'Δ vs SC':<23}"
        daccs, dcalls = [], []
        for task in tasks:
            d  = data[method].get(task)
            sc = sc_vals.get(task)
            if d is None or sc is None:
                diff_str += f"  {'--':<10}{'--':<{col_w - 10}}"
            else:
                da = d["mean_acc"]   - sc["mean_acc"]
                dc = d["mean_calls"] - sc["mean_calls"]
                daccs.append(da); dcalls.append(dc)
                da_s = f"{'+' if da>=0 else ''}{da:.1f}"
                dc_s = f"{'+' if dc>=0 else ''}{dc:.2f}"
                diff_str += f"  {da_s:<10}{dc_s:<{col_w-10}}"
        if daccs:
            avg_da_s = f"{'+' if np.mean(daccs)>=0 else ''}{np.mean(daccs):.1f}"
            avg_dc_s = f"{'+' if np.mean(dcalls)>=0 else ''}{np.mean(dcalls):.2f}"
            diff_str += f"  {avg_da_s:<10}{avg_dc_s:<{col_w-10}}"
        print(diff_str)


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
