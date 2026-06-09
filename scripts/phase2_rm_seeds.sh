#!/bin/bash
# Phase 2 RM — Step 2: subsample pool rewards per seed and evaluate CGES-RM.
# CPU only — no GPU needed.  Run after phase2_rm_pool.sh completes.
#
# Usage:
#   sbatch --array=0-9 scripts/phase2_rm_seeds.sh MATH500  Qwen
#   sbatch --array=0-9 scripts/phase2_rm_seeds.sh GSM8K    Qwen
#   sbatch --array=0-9 scripts/phase2_rm_seeds.sh MMLU_Pro Qwen   --is_mc
#   sbatch --array=0-9 scripts/phase2_rm_seeds.sh AIME24   QwenR1
#   sbatch --array=0-9 scripts/phase2_rm_seeds.sh GPQA     QwenR1 --is_mc
#
#SBATCH --job-name=phase2_rm_seeds
#SBATCH --output=./slurm_output/%j_%a_rm_seeds_%x.out
#SBATCH --error=./slurm_output/%j_%a_rm_seeds_%x.err
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16GB
#SBATCH --time=01:00:00

TASK=${1:-MATH500}
AGENT=${2:-Qwen}
IS_MC=${3:-""}
BUDGET=16
SEED=$SLURM_ARRAY_TASK_ID
THRESHOLDS="0.7 0.75 0.8 0.85 0.9 0.95 0.99 0.999 0.9999"

cd /work/pi_ebagdasaryan_umass_edu/eaghazadeh/cges
source /work/pi_ebagdasaryan_umass_edu/eaghazadeh/LLM_R/Symbolic-MoE/venv/bin/activate
mkdir -p ./slurm_output

TASK_AGENT_DIR="./results/${TASK}/${AGENT}"
POOL_CSV=$(ls "${TASK_AGENT_DIR}"/self_con_seed0_budget100_*_with_logprobs.csv 2>/dev/null | grep -v chunk | head -1)
REWARDS_FILE="${TASK_AGENT_DIR}/prm_rewards_pool100.csv"
SUB_DIR="${TASK_AGENT_DIR}/seeds"

if [[ ! -f "$REWARDS_FILE" ]]; then
    echo "ERROR: $REWARDS_FILE not found. Run phase2_rm_pool.sh first." >&2; exit 1
fi

# Extract PRM timing from pool log for accurate wall-clock reporting
POOL_LOG="${TASK_AGENT_DIR}/prm_pool_timing.txt"
T_CONF_MS=$(grep "ms per response" "$POOL_LOG" 2>/dev/null | grep -oP "[\d.]+(?=ms per response)" | head -1)
T_CONF_MS=${T_CONF_MS:-0.0}

SUB_CSV="${SUB_DIR}/seed${SEED}_budget${BUDGET}.csv"
if [[ ! -f "$SUB_CSV" ]]; then
    echo "ERROR: $SUB_CSV not found (run phase2_evaluate first)." >&2; exit 1
fi

# Skip if already done
SEED_RM_OUT="${SUB_DIR}/seed${SEED}_cges_rm.txt"
if [[ -s "$SEED_RM_OUT" ]] && grep -q "limit" "$SEED_RM_OUT" 2>/dev/null; then
    echo "Seed $SEED RM already complete — skipping."
    exit 0
fi

# Build subsampled rewards for this seed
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
    | tee "$SEED_RM_OUT"

echo "RM complete for ${TASK}/${AGENT} seed ${SEED}."
