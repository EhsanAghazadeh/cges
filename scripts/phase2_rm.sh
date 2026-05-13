#!/bin/bash
# Phase 2 (RM only) — compute PRM rewards for the full 100-sample pool,
# then evaluate CGES-RM across all 10 seeds.
#
# Run ONCE per task after phase1 completes (needs 4× A100 for PRM-72B).
#
# Usage:
#   sbatch scripts/phase2_rm.sh MATH500
#   sbatch scripts/phase2_rm.sh GSM8K
#   sbatch scripts/phase2_rm.sh MMLU_Pro --is_mc
#   sbatch scripts/phase2_rm.sh AIME24
#   sbatch scripts/phase2_rm.sh GPQA     --is_mc
#
#SBATCH --job-name=phase2_rm
#SBATCH --output=./slurm_output/%j_phase2_rm_%x.out
#SBATCH --error=./slurm_output/%j_phase2_rm_%x.err
#SBATCH --partition=gpu-preempt
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:a100:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=200GB
#SBATCH --time=12:00:00

TASK=${1:-MATH500}
IS_MC=${2:-""}
BUDGET=16
THRESHOLDS="0.7 0.75 0.8 0.85 0.9 0.95 0.99 0.999 0.9999"

module load cuda/11.8
source /path/to/your/venv/bin/activate   # <-- update
mkdir -p ./slurm_output

POOL_CSV=$(ls ./results/${TASK}/self_con_seed0_budget100_*.csv 2>/dev/null | head -1)
if [[ -z "$POOL_CSV" ]]; then
    echo "ERROR: no pool CSV found for ${TASK}." >&2; exit 1
fi

REWARDS_FILE="./results/${TASK}/prm_rewards_pool100.csv"
SUB_DIR="./results/${TASK}/seeds"
mkdir -p "$SUB_DIR"

# ── Compute PRM rewards for the full 100-sample pool (once) ─────────────────
echo "Computing PRM rewards for $POOL_CSV …"
python src/cges_rm.py "$POOL_CSV" \
    $IS_MC \
    --output_file "$REWARDS_FILE"

# ── Evaluate CGES-RM for each seed using subsampled rewards ─────────────────
for SEED in $(seq 0 9); do
    SUB_CSV="${SUB_DIR}/seed${SEED}_budget${BUDGET}.csv"
    if [[ ! -f "$SUB_CSV" ]]; then
        echo "WARNING: $SUB_CSV not found (run phase2_evaluate first)" ; continue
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
    pool_size = len(ast.literal_eval(df_pool["all_answers"][i]))
    idx       = list(range(pool_size))
    rng.shuffle(idx)
    idx = idx[:$BUDGET]

    all_rewards = ast.literal_eval(df_rew["rewards"][i])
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
        --thresholds $THRESHOLDS \
        --llm_call_limit_list 4 8 16 \
        | tee "${SUB_DIR}/seed${SEED}_cges_rm.txt"
done

echo "Phase 2 RM complete for ${TASK}."
