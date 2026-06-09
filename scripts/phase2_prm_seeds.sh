#!/bin/bash
# Phase 2 — Run CGES-RM for all seeds (CPU only — uses pre-computed PRM rewards).
# Requires phase2_prm_pool.sh + merge_prm_chunks.py to have completed first.
#
# Usage:
#   sbatch --array=0-9 scripts/phase2_prm_seeds.sh MATH500  Qwen
#   sbatch --array=0-9 scripts/phase2_prm_seeds.sh GSM8K    Qwen
#   sbatch --array=0-9 scripts/phase2_prm_seeds.sh AIME24   QwenR1
#   sbatch --array=0-9 scripts/phase2_prm_seeds.sh GPQA     QwenR1  --is_mc
#   sbatch --array=0-9 scripts/phase2_prm_seeds.sh MMLU_Pro Qwen    --is_mc
#
#SBATCH --job-name=prm_seeds
#SBATCH --output=./slurm_output/%j_%a_prm_seeds_%x.out
#SBATCH --error=./slurm_output/%j_%a_prm_seeds_%x.err
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8GB
#SBATCH --time=04:00:00

TASK=${1:-MATH500}
AGENT=${2:-Qwen}
IS_MC=${3:-""}
BUDGET=16
SEED=$SLURM_ARRAY_TASK_ID
THRESHOLDS="0.7 0.75 0.8 0.85 0.9 0.95 0.99 0.999 0.9999"

cd /work/pi_ebagdasaryan_umass_edu/eaghazadeh/cges
source /work/pi_ebagdasaryan_umass_edu/eaghazadeh/LLM_R/Symbolic-MoE/venv/bin/activate
mkdir -p ./slurm_output

SUB_DIR="./results/${TASK}/${AGENT}/seeds"
SUB_CSV="${SUB_DIR}/seed${SEED}_budget${BUDGET}.csv"
REWARDS_CSV="./results/${TASK}/${AGENT}/prm_rewards.csv"
OUT_TXT="${SUB_DIR}/seed${SEED}_cges_rm.txt"

if [[ ! -f "$SUB_CSV" ]]; then
    echo "ERROR: $SUB_CSV not found. Run phase2_evaluate.sh first." >&2
    exit 1
fi

if [[ ! -f "$REWARDS_CSV" ]]; then
    echo "ERROR: $REWARDS_CSV not found. Run phase2_prm_pool.sh + merge first." >&2
    exit 1
fi

if [[ -s "$OUT_TXT" ]] && grep -q "limit" "$OUT_TXT" 2>/dev/null; then
    echo "Seed $SEED PRM already complete — skipping."
    exit 0
fi

MC_FLAG=""
[[ -n "$IS_MC" ]] && MC_FLAG="--is_mc"

echo "--- CGES-RM seed $SEED (${TASK}/${AGENT}) ---"
python src/cges_rm.py "$SUB_CSV" \
    $MC_FLAG \
    --rewards_file "$REWARDS_CSV" \
    --thresholds $THRESHOLDS \
    --llm_call_limit_list 4 8 16 \
    | tee "$OUT_TXT"

echo "CGES-RM complete for ${TASK}/${AGENT} seed ${SEED}."
