"""Confidence miscalibration robustness: noise injection experiment.

Addresses reviewer 5UEf's request: "How robust is CGES to miscalibrated
confidence? Can synthetic noise injection experiments be provided?"

Takes a seed CSV, computes LNS-arith confidence from logprobs, adds Gaussian
noise at increasing sigma levels, re-runs CGES and records accuracy + avg_calls.
Repeats n_trials times per noise level (different random seeds) and averages.

Expected result: CGES degrades gracefully — at sigma→∞ it converges to SC
(uniform confidence → pure majority vote) rather than collapsing.

Usage:
    python src/analysis_noise_injection.py \\
        --seed_csvs results/GSM8K/Qwen/seeds/seed0_budget16.csv \\
                    results/MATH500/Qwen/seeds/seed0_budget16.csv \\
        --gamma 0.999 --limit 16 \\
        --noise_levels 0.0 0.05 0.1 0.2 0.3 0.5 \\
        --n_trials 30 \\
        --out_dir figures/noise_injection
"""

import argparse
import ast
import os
import sys

sys.set_int_max_str_digits(0)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utils import is_math_equiv


def lns_arith(token_probs):
    """LNS-arith confidence: arithmetic mean of token probs."""
    probs = np.clip(token_probs, 1e-10, 1.0)
    return float(np.mean(probs))


def _precompute_groups(all_answers, gold_answers, max_budget):
    """Pre-compute answer group assignments and gold correctness (once per CSV).

    Returns per question:
      group_ids[q]     — int array of group ID for each answer (len = max_budget)
      n_groups[q]      — number of distinct groups seen in first max_budget answers
      gold_match[q][g] — True if group g matches gold answer
    """
    group_ids_list  = []
    n_groups_list   = []
    gold_match_list = []

    for q, (answers, gold) in enumerate(zip(all_answers, gold_answers)):
        answers = [str(a) for a in answers[:max_budget]]
        gold    = str(gold)

        reps: list[str] = []
        gids: list[int] = []

        for ans in answers:
            placed = False
            for gi, rep in enumerate(reps):
                if is_math_equiv(rep, ans):
                    gids.append(gi)
                    placed = True
                    break
            if not placed:
                gids.append(len(reps))
                reps.append(ans)

        gold_match = [is_math_equiv(rep, gold) for rep in reps]

        group_ids_list.append(np.array(gids, dtype=np.int32))
        n_groups_list.append(len(reps))
        gold_match_list.append(gold_match)

    return group_ids_list, n_groups_list, gold_match_list


def _run_cges_fast(group_ids_list, n_groups_list, gold_match_list,
                   confidences, gamma, llm_call_limit):
    """CGES Algorithm 2 using pre-computed group assignments.

    No is_math_equiv calls — all equivalences are pre-computed.
    The scoring formula follows score.py exactly:
      score(g) ∝ prod(C_t for t in g) * prod((1-C_t)/K for t NOT in g)
    K is the number of distinct groups seen SO FAR (not total K).
    """
    max_K   = max(n_groups_list)
    n_q     = len(group_ids_list)
    total_calls = 0
    n_correct   = 0

    for q in range(n_q):
        gids     = group_ids_list[q]
        gm       = gold_match_list[q]
        confs_q  = confidences[q]
        budget   = min(llm_call_limit, len(gids))

        # Running sums for fast incremental scoring (O(budget) total per question).
        # log_Lg[g]     = sum log(C_t) for answers in group g
        # log_Lg_neg[g] = sum log((1-C_t)/K) for answers in group g, using current K
        # log_L_neg     = sum log((1-C_t)/K) for ALL answers, using current K
        #
        # When K increases: adjust existing sums by -log(K_new/K_old) per stored entry.
        log_Lg     = np.zeros(max_K)
        log_Lg_neg = np.zeros(max_K)
        log_L_neg  = 0.0
        log_1mc    = np.zeros(max_K)  # sum log(1-C_t) per group (K-independent)
        log_1mc_all = 0.0             # sum log(1-C_t) for ALL answers (K-independent)
        n_per_g    = np.zeros(max_K, dtype=np.int32)  # count of answers per group
        n_seen     = 0
        K_current  = 0

        stopped_at = budget
        for n in range(budget):
            c   = confs_q[n]
            gid = int(gids[n])
            lc  = np.log(max(c, 1e-15))
            l1mc = np.log(max(1 - c, 1e-15))

            # Handle K increase: adjust all stored log_neg sums
            if gid >= K_current:
                K_new = gid + 1
                if K_current > 0:
                    delta = np.log(K_current) - np.log(K_new)  # log(K_old/K_new) < 0
                    log_Lg_neg[:K_current] += delta * n_per_g[:K_current].astype(float)
                    log_L_neg += delta * n_seen
                K_current = K_new

            log_lneg = l1mc - np.log(K_current)

            log_Lg[gid]     += lc
            log_Lg_neg[gid] += log_lneg
            log_L_neg       += log_lneg
            log_1mc[gid]    += l1mc
            log_1mc_all     += l1mc
            n_per_g[gid]    += 1
            n_seen          += 1

            if n + 1 < 2:
                continue

            # score(g) = log_Lg[g] + log_L_neg - log_Lg_neg[g]
            # (argmax is the same since log_L_neg cancels)
            log_scores = log_Lg[:K_current] + log_L_neg - log_Lg_neg[:K_current]
            log_none   = log_L_neg

            max_ls = max(log_scores.max(), log_none)
            s      = np.exp(log_scores - max_ls)
            s_none = np.exp(log_none - max_ls)
            total  = s.sum() + s_none
            best   = s.max() / total if total > 0 else 0.0

            if best >= gamma:
                stopped_at = n + 1
                break

        # Prediction: use the same scoring formula as compute_answer_scores at stopped_at.
        # score(g) ∝ prod(C_t in g) * prod((1-C_t)/K for t NOT in g)
        # log score(g) = log_Lg[g] + log_neg_all - log_neg_g[g]  (argmax independent of log_neg_all)
        # so argmax = argmax_g (log_Lg[g] - log_neg_g[g])
        seen_gids  = gids[:stopped_at]
        seen_confs = confs_q[:stopped_at]
        K_stop     = int(seen_gids.max()) + 1 if stopped_at > 0 else 1

        log_Lg_stop     = np.zeros(K_stop)
        log_neg_g_stop  = np.zeros(K_stop)
        for i in range(stopped_at):
            gi = int(seen_gids[i])
            ci = seen_confs[i]
            log_Lg_stop[gi]    += np.log(max(ci, 1e-15))
            log_neg_g_stop[gi] += np.log(max((1 - ci) / K_stop, 1e-15))

        log_score_final = log_Lg_stop - log_neg_g_stop
        pred_gid        = int(np.argmax(log_score_final))
        is_correct      = gm[pred_gid] if pred_gid < len(gm) else False

        total_calls += stopped_at
        n_correct   += int(is_correct)

    avg_calls = total_calls / n_q
    acc       = round(n_correct / n_q * 100, 2)
    return avg_calls, acc


def evaluate_noise(group_ids_list, n_groups_list, gold_match_list,
                   raw_confs, sigma, gamma, llm_call_limit, n_trials, rng):
    """Average CGES results over n_trials noise draws at a given sigma."""
    accs, calls = [], []
    for trial in range(n_trials):
        noisy = [
            np.clip(np.array(q_confs) + rng.normal(0, sigma, len(q_confs)),
                    1e-6, 1 - 1e-6).tolist()
            for q_confs in raw_confs
        ]
        avg_calls, acc = _run_cges_fast(
            group_ids_list, n_groups_list, gold_match_list,
            noisy, gamma, llm_call_limit)
        accs.append(acc)
        calls.append(avg_calls)
    return np.mean(accs), np.std(accs), np.mean(calls), np.std(calls)


def process_csv(csv_path, gamma, limit, noise_levels, n_trials, out_dir):
    # Extract task name: path is results/<TASK>/<AGENT>/seeds/filename
    parts = os.path.normpath(csv_path).split(os.sep)
    task  = parts[-4] if len(parts) >= 4 else os.path.basename(os.path.dirname(os.path.dirname(csv_path)))
    print(f"\n{'='*60}\nTask: {task}  |  CSV: {csv_path}", flush=True)

    # Load only the columns needed — avoids parsing the large logprobs column twice.
    df_answers = pd.read_csv(csv_path, usecols=["all_answers", "gold_answer", "logprobs"])
    n_q = len(df_answers)
    print(f"  Loaded {n_q} questions. Parsing logprobs…", flush=True)

    raw_probs = [ast.literal_eval(df_answers["logprobs"].iloc[i]) for i in range(n_q)]
    raw_confs = [[lns_arith(probs) for probs in q_probs] for q_probs in raw_probs]
    del raw_probs  # free memory

    print(f"  Pre-computing answer groups…", flush=True)
    all_answers  = [ast.literal_eval(df_answers["all_answers"].iloc[i]) for i in range(n_q)]
    gold_answers = [df_answers["gold_answer"].iloc[i] for i in range(n_q)]
    group_ids_list, n_groups_list, gold_match_list = \
        _precompute_groups(all_answers, gold_answers, limit)
    del all_answers  # free memory

    rng = np.random.default_rng(42)

    print(f"{'sigma':>8}  {'Acc (%)':>10}  {'± std':>8}  {'Avg Calls':>10}  {'± std':>8}", flush=True)
    print("-" * 52, flush=True)

    results = []
    for sigma in noise_levels:
        mean_acc, std_acc, mean_calls, std_calls = evaluate_noise(
            group_ids_list, n_groups_list, gold_match_list,
            raw_confs, sigma, gamma, limit, n_trials, rng)
        results.append(dict(sigma=sigma, mean_acc=mean_acc, std_acc=std_acc,
                            mean_calls=mean_calls, std_calls=std_calls))
        print(f"{sigma:>8.3f}  {mean_acc:>10.2f}  {std_acc:>8.2f}  "
              f"{mean_calls:>10.2f}  {std_calls:>8.2f}", flush=True)

    df_res = pd.DataFrame(results)

    # ── Plot ──────────────────────────────────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 4))

    sigmas   = df_res["sigma"].values
    mean_acc = df_res["mean_acc"].values
    std_acc  = df_res["std_acc"].values
    mean_c   = df_res["mean_calls"].values
    std_c    = df_res["std_calls"].values

    # SC@limit reference (accuracy without CGES — use sigma=0.0 SC as proxy via
    # running with gamma=0 which forces full budget)
    sc_acc_row = df_res[df_res["sigma"] == 0.0]

    ax1.plot(sigmas, mean_acc, "o-", color="#377eb8", lw=2)
    ax1.fill_between(sigmas, mean_acc - std_acc, mean_acc + std_acc,
                     color="#377eb8", alpha=0.2)
    ax1.set_xlabel("Noise level (σ)", fontsize=11)
    ax1.set_ylabel("Accuracy (%)", fontsize=11)
    ax1.set_title(f"Accuracy vs Noise — {task}", fontsize=11)
    ax1.grid(alpha=0.3)

    ax2.plot(sigmas, mean_c, "o-", color="#e41a1c", lw=2)
    ax2.fill_between(sigmas, mean_c - std_c, mean_c + std_c,
                     color="#e41a1c", alpha=0.2)
    ax2.axhline(limit, color="black", ls="--", lw=1.5, label=f"SC budget={limit}")
    ax2.set_xlabel("Noise level (σ)", fontsize=11)
    ax2.set_ylabel("Avg LLM Calls", fontsize=11)
    ax2.set_title(f"Avg Calls vs Noise — {task}", fontsize=11)
    ax2.legend(fontsize=9)
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"noise_{task}.pdf")
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"Saved → {out}")

    df_res["task"] = task
    return df_res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed_csvs",    nargs="+", required=True)
    parser.add_argument("--gamma",        type=float, default=0.999)
    parser.add_argument("--limit",        type=int,   default=16)
    parser.add_argument("--noise_levels", nargs="+",  type=float,
                        default=[0.0, 0.05, 0.1, 0.2, 0.3, 0.5])
    parser.add_argument("--n_trials",     type=int,   default=30)
    parser.add_argument("--out_dir",      default="figures/noise_injection")
    args = parser.parse_args()

    all_results = []
    for csv_path in args.seed_csvs:
        if not os.path.exists(csv_path):
            print(f"WARNING: {csv_path} not found — skipping")
            continue
        df_res = process_csv(csv_path, args.gamma, args.limit,
                             args.noise_levels, args.n_trials, args.out_dir)
        all_results.append(df_res)

    if len(all_results) > 1:
        # Combined figure: accuracy across tasks
        fig, axes = plt.subplots(1, len(all_results), figsize=(5 * len(all_results), 4),
                                 sharey=False)
        if len(all_results) == 1:
            axes = [axes]
        for ax, df_r in zip(axes, all_results):
            task = df_r["task"].iloc[0]
            ax.plot(df_r["sigma"], df_r["mean_acc"], "o-", color="#377eb8", lw=2)
            ax.fill_between(df_r["sigma"],
                            df_r["mean_acc"] - df_r["std_acc"],
                            df_r["mean_acc"] + df_r["std_acc"],
                            color="#377eb8", alpha=0.2)
            ax.set_title(task, fontsize=10, fontweight="bold")
            ax.set_xlabel("Noise σ", fontsize=9)
            ax.set_ylabel("Accuracy (%)", fontsize=9)
            ax.grid(alpha=0.3)
        plt.tight_layout()
        out_all = os.path.join(args.out_dir, "noise_all_tasks.pdf")
        plt.savefig(out_all, bbox_inches="tight")
        plt.close()
        print(f"Saved → {out_all}")


if __name__ == "__main__":
    main()
