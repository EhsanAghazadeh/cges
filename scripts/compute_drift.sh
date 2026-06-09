#!/bin/bash
#SBATCH --job-name=compute_drift
#SBATCH --output=./slurm_output/%j_compute_drift.out
#SBATCH --error=./slurm_output/%j_compute_drift.err
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=64GB
#SBATCH --time=02:00:00

cd /work/pi_ebagdasaryan_umass_edu/eaghazadeh/cges
source /work/pi_ebagdasaryan_umass_edu/eaghazadeh/LLM_R/Symbolic-MoE/venv/bin/activate
mkdir -p ./slurm_output

python - <<'EOF'
import ast, math, os, sys
import numpy as np, pandas as pd
from scipy import stats
sys.set_int_max_str_digits(0)
sys.path.insert(0, "src")
from utils import is_math_equiv

matplotlib_ok = True
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    matplotlib_ok = False

tasks_agents = [
    ("GSM8K",    "Qwen"),
    ("MATH500",  "Qwen"),
    ("MMLU_Pro", "Qwen"),
    ("GPQA",     "QwenR1"),
    ("AIME24",   "QwenR1"),
]

def logit(c, eps=1e-6):
    c = np.clip(c, eps, 1 - eps)
    return np.log(c / (1 - c))

def lns_arith(probs): return float(np.mean(probs)) if probs else 0.5
def lns_geom(probs):
    return float(np.exp(np.mean(np.log(np.clip(probs,1e-10,1))))) if probs else 0.5
def bottom10(probs, window=1024):
    probs = np.asarray(probs)
    if not len(probs): return 0.5
    groups = [probs[i:i+window].mean() for i in range(0,len(probs),window)]
    return float(np.mean(sorted(groups)[:max(1,math.ceil(len(groups)*.10))]))
def tail_conf(probs, tail_len=2048):
    tail = probs[-tail_len:] if len(probs)>tail_len else probs
    return float(np.mean(tail)) if len(tail) else 0.5

LOGPROB_METHODS = {
    "LNS-Arith":    lns_arith,
    "LNS-Geom":     lns_geom,
    "DeepConf-B10": bottom10,
    "DeepConf-Tail": tail_conf,
}

# Load efficiency from existing CSV
df_eff = pd.read_csv("figures/calib_efficacy/calib_vs_efficacy.csv")

all_records = []

for task, agent in tasks_agents:
    pool_csv = next((f for f in os.listdir(f"results/{task}/{agent}")
                     if f.startswith("self_con_seed0") and f.endswith("_with_logprobs.csv")), None)
    if not pool_csv: print(f"{task}: no pool CSV"); continue
    print(f"Processing {task}...", flush=True)

    per_resp_correct = []
    per_resp_conf = {m: [] for m in LOGPROB_METHODS}

    for chunk in pd.read_csv(f"results/{task}/{agent}/{pool_csv}", chunksize=1):
        row = chunk.iloc[0]
        gold = str(row["gold_answer"])
        answers = ast.literal_eval(row["all_answers"])
        probs_q = ast.literal_eval(row["logprobs"])
        for ans, probs in zip(answers, probs_q):
            per_resp_correct.append(float(is_math_equiv(str(ans), gold)))
            for name, fn in LOGPROB_METHODS.items():
                per_resp_conf[name].append(fn(probs))

    correct_arr = np.array(per_resp_correct, dtype=float)

    for name in LOGPROB_METHODS:
        confs = np.array(per_resp_conf[name])
        ll = logit(confs)
        mu = ll[correct_arr==1].mean() - ll[correct_arr==0].mean()
        print(f"  {name}: mu_hat={mu:.4f}", flush=True)
        all_records.append({"task":task,"calib_method":name,"mu_hat":round(mu,4)})

    # MARS
    mars_path = f"results/{task}/{agent}/mars_conf_seed0.csv"
    if os.path.exists(mars_path):
        df_m = pd.read_csv(mars_path)
        mc = np.array(df_m["mars_conf"]); cc = np.array(df_m["correct"],dtype=float)
        ll = logit(mc)
        mu = ll[cc==1].mean() - ll[cc==0].mean()
        print(f"  CGES-MARS: mu_hat={mu:.4f}", flush=True)
        all_records.append({"task":task,"calib_method":"CGES-MARS","mu_hat":round(mu,4)})

    # CGES-RM (from prm_rewards.csv)
    rw_path = f"results/{task}/{agent}/prm_rewards.csv"
    if os.path.exists(rw_path):
        rm_correct, rm_conf = [], []
        for chunk in pd.read_csv(rw_path, chunksize=1):
            row = chunk.iloc[0]
            gold = str(row["gold_answer"])
            answers = ast.literal_eval(row["all_answers"])
            rewards_list = ast.literal_eval(row["rewards"])
            for ans, steps in zip(answers, rewards_list):
                if not steps: continue
                rm_correct.append(float(is_math_equiv(str(ans), gold)))
                rm_conf.append(float(steps[-1]))
        rc = np.array(rm_correct); rcc = np.array(rm_conf)
        ll = logit(rcc)
        mu = ll[rc==1].mean() - ll[rc==0].mean()
        print(f"  CGES-RM: mu_hat={mu:.4f}", flush=True)
        all_records.append({"task":task,"calib_method":"CGES-RM","mu_hat":round(mu,4)})

df_mu = pd.DataFrame(all_records)
df_mu.to_csv("figures/calib_efficacy/mu_hat_per_method_task.csv", index=False)

# Merge with efficiency
df_merged = df_mu.merge(df_eff[["task","calib_method","ECE","efficiency"]], on=["task","calib_method"])
print("\n=== mu_hat vs efficiency ===")
print(df_merged[["task","calib_method","mu_hat","ECE","efficiency"]].to_string(index=False))

x = df_merged["mu_hat"].values
y = df_merged["efficiency"].values
slope, intercept, r, p, _ = stats.linregress(x, y)
print(f"\nDrift mu_hat: r={r:.3f}, p={p:.4f}, slope={slope:.3f}")
x2 = df_merged["ECE"].values
_, _, r2, p2, _ = stats.linregress(-x2, y)
print(f"ECE (negated): r={r2:.3f}, p={p2:.4f}")

# Pivot for readable table
piv = df_merged.pivot(index="calib_method", columns="task", values="mu_hat").round(3)
print("\nmu_hat pivot:")
print(piv.to_string())

# Plot
if matplotlib_ok:
    COLORS = {
        "LNS-Arith":"#377eb8","LNS-Geom":"#e41a1c","DeepConf-B10":"#4daf4a",
        "DeepConf-Tail":"#984ea3","CGES-MARS":"#ff7f00","CGES-RM":"#f781bf",
    }
    MARKERS = {"GSM8K":"o","MATH500":"s","MMLU_Pro":"^","GPQA":"D","AIME24":"P"}
    methods = list(df_merged["calib_method"].unique())
    fig, ax = plt.subplots(figsize=(6,4))
    for method, grp in df_merged.groupby("calib_method"):
        m_idx = methods.index(method)
        dx = 0.02*np.cos(2*np.pi*m_idx/len(methods))
        dy = 0.005*np.sin(2*np.pi*m_idx/len(methods))
        for _, row in grp.iterrows():
            ax.scatter(row["mu_hat"]+dx, row["efficiency"]+dy,
                       color=COLORS.get(method,"gray"),
                       marker=MARKERS.get(row["task"],"o"),
                       s=90, zorder=3,
                       label=method if row["task"]==grp["task"].iloc[0] else "_")
    x_line = np.linspace(x.min(), x.max(), 100)
    ax.plot(x_line, slope*x_line+intercept, "k--", lw=1.5,
            label=f"Trend ($r={r:.2f}$, $p={p:.3f}$)")
    ax.set_xlabel(r"Empirical drift $\hat{\mu}$ (log-odds gap: correct $-$ incorrect) $\uparrow$", fontsize=10)
    ax.set_ylabel(f"Efficiency (1 - avg_calls/16)", fontsize=10)
    ax.set_title(r"Theoretical drift $\hat{\mu}$ vs CGES Efficiency", fontsize=11)
    ax.grid(alpha=0.3)
    method_handles = [plt.Line2D([0],[0],marker="o",color="w",
                      markerfacecolor=COLORS.get(m,"gray"),markersize=8,label=m)
                      for m in methods]
    task_handles = [plt.Line2D([0],[0],marker=MARKERS[t],color="gray",
                    markersize=8,linestyle="none",label=t)
                    for t in MARKERS]
    leg1 = ax.legend(handles=method_handles,loc="upper left",fontsize=7,title="Method")
    ax.add_artist(leg1)
    ax.legend(handles=task_handles,loc="lower right",fontsize=7,title="Task")
    plt.tight_layout()
    plt.savefig("figures/calib_efficacy/drift_vs_efficacy.pdf", bbox_inches="tight")
    print("\nSaved -> figures/calib_efficacy/drift_vs_efficacy.pdf")
EOF
