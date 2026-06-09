"""Create Figure-1(b)-style diagram for minority-correct recovery examples.

Shows 2-3 example questions where SC / DSC / ASC vote for the wrong majority
answer but CGES picks the minority-correct answer via confidence weighting.

Usage:
    python src/plot_minority_examples.py \
        --cases_csv   figures/minority_recovery/minority_recovery_cases.csv \
        --pool_csvs \
            results/MMLU_Pro/Qwen/self_con_seed0_budget100_acc66.86_with_logprobs.csv \
            results/GSM8K/Qwen/self_con_seed0_budget100_acc93.62_with_logprobs.csv \
        --out figures/minority_recovery/minority_recovery_diagram.pdf \
        --n_examples 2
"""

import argparse
import ast
import os
import sys
sys.set_int_max_str_digits(0)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as FancyBboxPatch
import numpy as np
import pandas as pd

from utils import is_math_equiv
from score import compute_answer_scores


# ── Confidence ────────────────────────────────────────────────────────────────

def lns_arith(token_probs):
    return float(np.mean(token_probs)) if len(token_probs) else 0.0


def cges_pred_with_scores(answers, confidences, threshold=0.95, budget=16):
    scores = compute_answer_scores(answers[:1], confidences[:1])
    n_calls = 1
    for step in range(budget - 1):
        best = max(v for k, v in scores.items() if k is not None)
        if best >= threshold:
            break
        n_calls += 1
        scores = compute_answer_scores(answers[:n_calls], confidences[:n_calls])
    pred = max(((k, v) for k, v in scores.items() if k is not None),
               key=lambda x: x[1])[0]
    return pred, n_calls, scores


def sc_pred(answers):
    groups = []
    for ans in answers:
        placed = False
        for g in groups:
            if is_math_equiv(g[0], ans):
                g[1] += 1
                placed = True
                break
        if not placed:
            groups.append([ans, 1])
    return max(groups, key=lambda g: g[1])[0]


# ── Load pool data for a specific question ────────────────────────────────────

def load_question_data(pool_csv, question_text, budget=16):
    df = pd.read_csv(pool_csv)
    for i in range(len(df)):
        if df["question"].iloc[i].strip()[:60] == question_text.strip()[:60]:
            answers = ast.literal_eval(df["all_answers"].iloc[i])[:budget]
            lps     = ast.literal_eval(df["logprobs"].iloc[i])
            confs   = [lns_arith(lp) for lp in lps[:budget]]
            gold    = str(df["gold_answer"].iloc[i])
            return answers, confs, gold
    return None, None, None


# ── Wrap text to fixed width ──────────────────────────────────────────────────

def wrap(text, width=52):
    words, lines, cur = text.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 <= width:
            cur = (cur + " " + w).strip()
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return "\n".join(lines[:6])          # cap at 6 lines


# ── Draw one example panel ────────────────────────────────────────────────────

CORRECT_COLOR = "#2ca02c"
WRONG_COLOR   = "#d62728"
SC_BG         = "#fef9c3"    # light yellow (SC box)
CGES_BG       = "#ffe8cc"    # light orange (CGES box)
SC_EDGE       = "#c8a800"
CGES_EDGE     = "#e07000"
Q_BG          = "#1e3a5f"    # dark navy (question box)


def draw_panel(ax, answers, confs, gold, question_text,
               gamma=0.95, budget=16, show_dsc_wrong=True, show_asc_wrong=True):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # ── Question box ──────────────────────────────────────────────────────────
    q_text = wrap(question_text, width=48)
    q_box  = FancyBboxPatch.FancyBboxPatch(
        (0.01, 0.52), 0.30, 0.44,
        boxstyle="round,pad=0.01", linewidth=1.5,
        edgecolor="#1e3a5f", facecolor=Q_BG, zorder=2)
    ax.add_patch(q_box)
    ax.text(0.16, 0.74, q_text, ha="center", va="center",
            fontsize=6.5, color="white", wrap=True,
            zorder=3, linespacing=1.35)

    # ── Arrow ─────────────────────────────────────────────────────────────────
    ax.annotate("", xy=(0.38, 0.74), xytext=(0.32, 0.74),
                arrowprops=dict(arrowstyle="->", color="black", lw=1.5))
    ax.text(0.35, 0.785, "Sampling", ha="center", va="bottom", fontsize=7,
            style="italic", color="#444")

    # ── Answer sequence ───────────────────────────────────────────────────────
    # Abbreviate answers to single chars / short labels
    unique = []
    for ans in answers:
        placed = False
        for u in unique:
            if is_math_equiv(u, ans):
                placed = True
                break
        if not placed:
            unique.append(ans)
    label_map = {u: chr(65 + i) if len(u) > 6 else u for i, u in enumerate(unique)}

    seq_y    = 0.74
    x_start  = 0.39
    x_step   = 0.038
    for j, (ans, conf) in enumerate(zip(answers, confs)):
        lbl   = label_map.get(next((u for u in unique if is_math_equiv(u, ans)), ans), "?")
        color = CORRECT_COLOR if is_math_equiv(ans, gold) else WRONG_COLOR
        ax.text(x_start + j * x_step, seq_y, lbl,
                ha="center", va="center", fontsize=9,
                fontweight="bold", color=color)

    # vertical separator after 2 (to mirror the figure style)
    sep_x = x_start + 1.5 * x_step
    ax.plot([sep_x, sep_x], [seq_y - 0.06, seq_y + 0.06],
            color="#888", lw=0.8, ls="--")

    # ── SC box (top) ──────────────────────────────────────────────────────────
    p_sc = sc_pred(answers)
    sc_correct = is_math_equiv(p_sc, gold)
    sc_lbl = label_map.get(next((u for u in unique if is_math_equiv(u, p_sc)), p_sc), p_sc[:6])
    sc_color = CORRECT_COLOR if sc_correct else WRONG_COLOR

    sc_box = FancyBboxPatch.FancyBboxPatch(
        (0.38, 0.855), 0.60, 0.115,
        boxstyle="round,pad=0.01", linewidth=1.5,
        edgecolor=SC_EDGE, facecolor=SC_BG, zorder=2)
    ax.add_patch(sc_box)
    # Header
    ax.text(0.68, 0.955, "Self-Consistency", ha="center", va="center",
            fontsize=8, fontweight="bold", color="#555")
    ax.text(0.46, 0.905, f"Samples: {budget}", ha="left", va="center", fontsize=7.5)
    ax.text(0.80, 0.905, "Voting: ", ha="right", va="center", fontsize=7.5)
    ax.text(0.83, 0.905, sc_lbl, ha="left", va="center", fontsize=8.5,
            fontweight="bold", color=sc_color)

    # Arrow from sequence to SC box
    ax.annotate("", xy=(0.68, 0.855), xytext=(0.68, 0.795),
                arrowprops=dict(arrowstyle="->", color="black", lw=1.2))

    # ── CGES box (bottom) ────────────────────────────────────────────────────
    p_cges, n_calls, final_scores = cges_pred_with_scores(answers, confs, gamma, budget)
    cges_correct = is_math_equiv(p_cges, gold)
    cges_color   = CORRECT_COLOR if cges_correct else WRONG_COLOR

    cges_box = FancyBboxPatch.FancyBboxPatch(
        (0.38, 0.52), 0.60, 0.200,
        boxstyle="round,pad=0.01", linewidth=1.5,
        edgecolor=CGES_EDGE, facecolor=CGES_BG, zorder=2)
    ax.add_patch(cges_box)
    ax.text(0.68, 0.698, "CGES", ha="center", va="center",
            fontsize=8, fontweight="bold", color="#555")

    # Score line — show top-3 answer scores
    not_none = sorted(((k, v) for k, v in final_scores.items() if k is not None),
                      key=lambda x: -x[1])[:4]
    score_parts = []
    for k, v in not_none:
        lbl_k = label_map.get(next((u for u in unique if is_math_equiv(u, k)), k), str(k)[:6])
        score_parts.append((f"Score({lbl_k})={v:.2f}", is_math_equiv(k, gold)))

    x_s = 0.40
    for txt, correct in score_parts:
        col = CORRECT_COLOR if correct else "#444"
        ax.text(x_s, 0.645, txt, ha="left", va="center",
                fontsize=6.8, color=col, fontweight="bold" if correct else "normal")
        x_s += len(txt) * 0.013 + 0.01

    # Prediction
    p_lbl = label_map.get(next((u for u in unique if is_math_equiv(u, p_cges)), p_cges), str(p_cges)[:6])
    ax.annotate("", xy=(0.68, 0.598), xytext=(0.68, 0.635),
                arrowprops=dict(arrowstyle="->", color=cges_color, lw=1.5))
    ax.text(0.68, 0.568, p_lbl, ha="center", va="center",
            fontsize=11, fontweight="bold", color=cges_color)

    # Dashed arrow from sequence down to CGES box
    ax.annotate("", xy=(0.68, 0.720), xytext=(0.68, 0.795),
                arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.2,
                                linestyle="dashed"))

    # Method result tags (right side)
    tags = [("SC", sc_correct), ("DSC", not show_dsc_wrong), ("ASC", not show_asc_wrong)]
    for ti, (name, ok) in enumerate(tags):
        col = CORRECT_COLOR if ok else WRONG_COLOR
        sym = "✓" if ok else "✗"
        ax.text(0.97, 0.90 - ti * 0.08, f"{name} {sym}",
                ha="right", va="center", fontsize=7.5,
                color=col, fontfamily="monospace",
                transform=ax.transAxes)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases_csv",  required=True)
    parser.add_argument("--pool_csvs",  nargs="+", required=True)
    parser.add_argument("--out",        default="figures/minority_recovery/minority_recovery_diagram.pdf")
    parser.add_argument("--n_examples", type=int, default=2)
    parser.add_argument("--gamma",      type=float, default=0.95)
    parser.add_argument("--budget",     type=int,   default=16)
    args = parser.parse_args()

    df_cases = pd.read_csv(args.cases_csv)
    strong   = df_cases[~df_cases["dsc_ok"] & ~df_cases["asc_ok"]] \
                   .sort_values("conf_gap", ascending=False)

    # Build pool lookup
    pool_map = {}
    for p in args.pool_csvs:
        df_p = pd.read_csv(p)
        parts = os.path.normpath(p).split(os.sep)
        task  = parts[-3] if len(parts) >= 3 else "task"
        pool_map[task] = df_p

    # Collect examples with actual answer sequences
    examples = []
    for _, row in strong.iterrows():
        task = row["task"]
        if task not in pool_map:
            continue
        df_p = pool_map[task]
        q_text = row["question"]
        # Match question
        for i in range(len(df_p)):
            if df_p["question"].iloc[i].strip()[:60] == q_text.strip()[:60]:
                answers = ast.literal_eval(df_p["all_answers"].iloc[i])[:args.budget]
                lps     = ast.literal_eval(df_p["logprobs"].iloc[i])
                confs   = [lns_arith(lp) for lp in lps[:args.budget]]
                gold    = str(df_p["gold_answer"].iloc[i])
                examples.append({
                    "task":    task,
                    "q_text":  df_p["question"].iloc[i],
                    "answers": answers,
                    "confs":   confs,
                    "gold":    gold,
                    "dsc_ok":  row["dsc_ok"],
                    "asc_ok":  row["asc_ok"],
                })
                break
        if len(examples) >= args.n_examples:
            break

    if not examples:
        print("No examples found — check pool_csvs task names match cases_csv.")
        return

    n = len(examples)
    fig, axes = plt.subplots(1, n, figsize=(7.5 * n, 5))
    if n == 1:
        axes = [axes]

    for ax, ex in zip(axes, examples):
        draw_panel(ax, ex["answers"], ex["confs"], ex["gold"], ex["q_text"],
                   gamma=args.gamma, budget=args.budget,
                   show_dsc_wrong=not ex["dsc_ok"],
                   show_asc_wrong=not ex["asc_ok"])
        ax.set_title(f"[{ex['task']}]", fontsize=9, fontweight="bold", pad=4)

    fig.suptitle(
        "CGES recovers minority-correct answers that SC, DSC, and ASC miss\n"
        "(green = correct answer, red = wrong answer; conf = avg LNS confidence)",
        fontsize=9, y=1.01)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    plt.tight_layout()
    plt.savefig(args.out, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"Saved → {args.out}")


if __name__ == "__main__":
    main()
