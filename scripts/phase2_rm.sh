#!/bin/bash
# Phase 2 (RM only) — compute PRM rewards for the full 100-sample pool,
# then evaluate CGES-RM across all 10 seeds.
#
# Run ONCE per task after phase1 completes (needs 4x A100 for PRM-72B).
#
# Usage:
#   sbatch scripts/phase2_rm.sh MATH500  Qwen
#   sbatch scripts/phase2_rm.sh GSM8K    Qwen
#   sbatch scripts/phase2_rm.sh MMLU_Pro Qwen   --is_mc
#   sbatch scripts/phase2_rm.sh AIME24   QwenR1
#   sbatch scripts/phase2_rm.sh GPQA     QwenR1 --is_mc
#
#SBATCH --job-name=phase2_rm
#SBATCH --output=./slurm_output/%j_phase2_rm_%x.out
#SBATCH --error=./slurm_output/%j_phase2_rm_%x.err
#SBATCH --partition=gpu-preempt
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:a100:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=80GB
#SBATCH --time=12:00:00

TASK=${1:-MATH500}
AGENT=${2:-Qwen}
IS_MC=${3:-""}
BUDGET=16
THRESHOLDS="0.7 0.75 0.8 0.85 0.9 0.95 0.99 0.999 0.9999"

cd /work/pi_ebagdasaryan_umass_edu/eaghazadeh/cges
module load cuda/11.8
source /work/pi_ebagdasaryan_umass_edu/eaghazadeh/LLM_R/Symbolic-MoE/venv/bin/activate
mkdir -p ./slurm_output

# Pool CSV and seeds dir live under results/{TASK}/{AGENT}/
TASK_AGENT_DIR="./results/${TASK}/${AGENT}"
POOL_CSV=$(ls "${TASK_AGENT_DIR}"/self_con_seed0_budget100_*_with_logprobs.csv 2>/dev/null | grep -v chunk | head -1)
if [[ -z "$POOL_CSV" ]]; then
    echo "ERROR: no merged pool CSV found in ${TASK_AGENT_DIR}." >&2; exit 1
fi
echo "Pool CSV: $POOL_CSV"

REWARDS_FILE="${TASK_AGENT_DIR}/prm_rewards_pool100.csv"
SUB_DIR="${TASK_AGENT_DIR}/seeds"
mkdir -p "$SUB_DIR"

# -- Compute PRM rewards for the full pool (once) ----------------------------
echo "Computing PRM rewards for $POOL_CSV ..."
POOL_LOG="${TASK_AGENT_DIR}/prm_pool_timing.txt"
python src/cges_rm.py "$POOL_CSV" \
    $IS_MC \
    --output_file "$REWARDS_FILE" | tee "$POOL_LOG"

# Extract ms/response from the pool run for accurate wall-clock reporting
T_CONF_MS=$(grep "ms per response" "$POOL_LOG" | grep -oP "[\d.]+(?=ms per response)" | head -1)
T_CONF_MS=${T_CONF_MS:-0.0}
echo "PRM timing: ${T_CONF_MS}ms per response (will be passed to seed evaluations)"

# -- Evaluate CGES-RM for each seed using subsampled rewards -----------------
for SEED in $(seq 0 9); do
    SUB_CSV="${SUB_DIR}/seed${SEED}_budget${BUDGET}.csv"
    if [[ ! -f "$SUB_CSV" ]]; then
        echo "WARNING: $SUB_CSV not found (run phase2_evaluate first)"; continue
    fi

    # Build a subsampled rewards file matching the seed's response ordering
    SEED_REWARDS="${SUB_DIR}/seed${SEED}_prm_rewards.csv"
    python - << PYEOF
import ast, json, pandas as pd, numpy as np

df_pool = pd.read_csv("$POOL_CSV")
df_sub  = pd.read_csv("$SUB_CSV")
df_rew  = pd.read_csv("$REWARDS_FILE")
rng     = np.random.default_rng($SEED)

rows = []
for i in range(len(df_pool)):
    pool_size = len(ast.literal_eval(df_pool["all_answers"].iloc[i]))
    idx       = list(range(pool_size))
    rng.shuffle(idx)
    idx = idx[:$BUDGET]

    all_rewards = ast.literal_eval(df_rew["rewards"].iloc[i])
    sub_rewards = [all_rewards[j] for j in idx]

    row = df_rew.iloc[i].to_dict()
    row["rewards"] = json.dumps(sub_rewards)
    rows.append(row)

pd.DataFrame(rows).to_csv("$SEED_REWARDS", index=False)
print(f"Seed $SEED rewards written to $SEED_REWARDS")
PYEOF

    echo "--- CGES RM seed $SEED ---"
    python src/cges_rm.py "$SUB_CSV" \
        --rewards_file "$SEED_REWARDS" \
        --t_conf_ms    "$T_CONF_MS"   \
        --thresholds $THRESHOLDS \
        --llm_call_limit_list 4 8 16 \
        | tee "${SUB_DIR}/seed${SEED}_cges_rm.txt"
done

echo "Phase 2 RM complete for ${TASK}/${AGENT}."
