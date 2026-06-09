#!/bin/bash
#SBATCH --job-name=compute_auc
#SBATCH --output=./slurm_output/%j_compute_auc.out
#SBATCH --error=./slurm_output/%j_compute_auc.err
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64GB
#SBATCH --time=02:00:00

cd /work/pi_ebagdasaryan_umass_edu/eaghazadeh/cges
source /work/pi_ebagdasaryan_umass_edu/eaghazadeh/LLM_R/Symbolic-MoE/venv/bin/activate
mkdir -p ./slurm_output

python - <<'EOF'
import ast, math, os, sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
sys.set_int_max_str_digits(0)
sys.path.insert(0, "src")
from utils import is_math_equiv

tasks_agents = [
    ("GSM8K",    "Qwen"),
    ("MATH500",  "Qwen"),
    ("MMLU_Pro", "Qwen"),
    ("GPQA",     "QwenR1"),
    ("AIME24",   "QwenR1"),
]

def lns_arith(probs): return float(np.mean(probs)) if probs else 0.0
def lns_geom(probs):
    return float(np.exp(np.mean(np.log(np.clip(probs, 1e-10, 1.0))))) if probs else 0.0
def bottom10(probs, window=1024):
    probs = np.asarray(probs)
    if not len(probs): return 0.0
    groups = [probs[i:i+window].mean() for i in range(0,len(probs),window)]
    return float(np.mean(sorted(groups)[:max(1, math.ceil(len(groups)*0.10))]))
def tail_conf(probs, tail_len=2048):
    tail = probs[-tail_len:] if len(probs)>tail_len else probs
    return float(np.mean(tail)) if len(tail) else 0.0

LOGPROB_METHODS = {
    "LNS-Arith":    lns_arith,
    "LNS-Geom":     lns_geom,
    "DeepConf-B10": bottom10,
    "DeepConf-Tail": tail_conf,
}

RM_AUC = {"GSM8K":0.9400,"MATH500":0.9541,"MMLU_Pro":0.7578,"GPQA":0.6850,"AIME24":0.6817}

all_records = []

for task, agent in tasks_agents:
    pool_csv = next((f for f in os.listdir(f"results/{task}/{agent}")
                     if f.startswith("self_con_seed0") and f.endswith("_with_logprobs.csv")), None)
    if pool_csv is None:
        print(f"{task}: no pool CSV"); continue

    pool_path = f"results/{task}/{agent}/{pool_csv}"
    print(f"Processing {task}...", flush=True)

    per_resp_correct = []
    per_resp_conf = {m: [] for m in LOGPROB_METHODS}

    for chunk in pd.read_csv(pool_path, chunksize=1):
        row = chunk.iloc[0]
        gold = str(row["gold_answer"])
        answers = ast.literal_eval(row["all_answers"])
        probs_q = ast.literal_eval(row["logprobs"])
        for ans, probs in zip(answers, probs_q):
            per_resp_correct.append(float(is_math_equiv(str(ans), gold)))
            for name, fn in LOGPROB_METHODS.items():
                per_resp_conf[name].append(fn(probs))

    correct_arr = np.array(per_resp_correct)
    has_both = len(np.unique(correct_arr)) == 2

    for name in LOGPROB_METHODS:
        confs = np.array(per_resp_conf[name])
        auc = roc_auc_score(correct_arr, confs) if has_both else float('nan')
        print(f"  {name}: AUC={auc:.4f}", flush=True)
        all_records.append({"task": task, "calib_method": name, "AUC": round(auc, 4)})

    mars_path = f"results/{task}/{agent}/mars_conf_seed0.csv"
    if os.path.exists(mars_path):
        df_m = pd.read_csv(mars_path)
        mc, cc = np.array(df_m["mars_conf"]), np.array(df_m["correct"])
        auc = roc_auc_score(cc, mc) if len(np.unique(cc))==2 else float('nan')
        print(f"  CGES-MARS: AUC={auc:.4f}", flush=True)
        all_records.append({"task": task, "calib_method": "CGES-MARS", "AUC": round(auc, 4)})

    all_records.append({"task": task, "calib_method": "CGES-RM", "AUC": RM_AUC[task]})

df_auc = pd.DataFrame(all_records)
df_auc.to_csv("figures/calib_efficacy/auc_per_method_task.csv", index=False)
print("\nDone.")
print(df_auc.pivot(index="calib_method", columns="task", values="AUC").round(3).to_string())
EOF
