#!/bin/bash
# Phase 2 — DSC difficulty ranking (LLM-based prior).
# Runs dsc_difficulty_rank.py to score question difficulty, then reruns
# dsc_baseline.py with difficulty-based budget allocation.
#
# Usage:
#   sbatch scripts/phase2_dsc_difficulty.sh AIME24   QwenR1
#   sbatch scripts/phase2_dsc_difficulty.sh GPQA     QwenR1
#   sbatch scripts/phase2_dsc_difficulty.sh MATH500  Qwen
#   sbatch scripts/phase2_dsc_difficulty.sh GSM8K    Qwen
#   sbatch scripts/phase2_dsc_difficulty.sh MMLU_Pro Qwen
#
# After this completes, re-run aggregate_results.py to update aggregate CSVs.
#
#SBATCH --job-name=dsc_difficulty
#SBATCH --output=./slurm_output/%j_dsc_difficulty_%x.out
#SBATCH --error=./slurm_output/%j_dsc_difficulty_%x.err
#SBATCH --partition=gpu-preempt
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20GB
#SBATCH --time=02:00:00

TASK=${1:-MATH500}
AGENT=${2:-Qwen}
BUDGET=16
ROUNDS=3
BATCH_SIZE=5
THRESHOLDS="0.7 0.75 0.8 0.85 0.9 0.95 0.99 0.999 0.9999"

cd /work/pi_ebagdasaryan_umass_edu/eaghazadeh/cges
module load cuda/11.8
source /work/pi_ebagdasaryan_umass_edu/eaghazadeh/LLM_R/Symbolic-MoE/venv/bin/activate
mkdir -p ./slurm_output

SEEDS_DIR="./results/${TASK}/${AGENT}/seeds"
POOL_CSV="${SEEDS_DIR}/seed0_budget${BUDGET}.csv"
DIFF_CSV="${SEEDS_DIR}/dsc_difficulty.csv"

if [[ ! -f "$POOL_CSV" ]]; then
    echo "ERROR: $POOL_CSV not found. Run phase2_evaluate.sh first." >&2
    exit 1
fi

echo "=== DSC difficulty ranking: ${TASK}/${AGENT} ==="
echo "Pool CSV:  $POOL_CSV"
echo "Output:    $DIFF_CSV"
echo "Rounds=${ROUNDS}, BatchSize=${BATCH_SIZE}"

# Step 1: rank question difficulty
python src/dsc_difficulty_rank.py "$POOL_CSV" \
    --agent    "$AGENT"    \
    --out_csv  "$DIFF_CSV" \
    --rounds   "$ROUNDS"   \
    --batch_size "$BATCH_SIZE"

if [[ $? -ne 0 ]]; then
    echo "ERROR: difficulty ranking failed." >&2
    exit 1
fi

echo ""
echo "=== DSC evaluation with difficulty-based budgets ==="

# Step 2: run DSC baseline with difficulty priors for all seeds
for SEED in $(seq 0 9); do
    SUB_CSV="${SEEDS_DIR}/seed${SEED}_budget${BUDGET}.csv"
    DSC_OUT="${SEEDS_DIR}/seed${SEED}_dsc_full.txt"

    if [[ ! -f "$SUB_CSV" ]]; then
        echo "Skipping seed ${SEED}: $SUB_CSV not found."
        continue
    fi

    echo "--- Seed ${SEED} ---"
    python src/dsc_baseline.py "$SUB_CSV" \
        --difficulty_csv "$DIFF_CSV" \
        --thresholds $THRESHOLDS \
        --llm_call_limit_list 4 8 16 \
        | tee "$DSC_OUT"
done

echo "DSC-full complete for ${TASK}/${AGENT}."
