#!/bin/bash
# Phase 2 — DSC only.  Runs on existing seed CSVs produced by phase2_evaluate.sh.
# No GPU required (pure vote counting).
#
# Usage:
#   sbatch --array=0-9 scripts/phase2_dsc.sh AIME24   QwenR1
#   sbatch --array=0-9 scripts/phase2_dsc.sh MATH500  Qwen
#   sbatch --array=0-9 scripts/phase2_dsc.sh GSM8K    Qwen
#   sbatch --array=0-9 scripts/phase2_dsc.sh MMLU_Pro Qwen
#   sbatch --array=0-9 scripts/phase2_dsc.sh GPQA     QwenR1
#
#SBATCH --job-name=phase2_dsc
#SBATCH --output=./slurm_output/%j_%a_dsc_%x.out
#SBATCH --error=./slurm_output/%j_%a_dsc_%x.err
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8GB
#SBATCH --time=01:00:00

TASK=${1:-MATH500}
AGENT=${2:-Qwen}
BUDGET=16
SEED=$SLURM_ARRAY_TASK_ID
THRESHOLDS="0.7 0.75 0.8 0.85 0.9 0.95 0.99 0.999 0.9999"

cd /work/pi_ebagdasaryan_umass_edu/eaghazadeh/cges
source /work/pi_ebagdasaryan_umass_edu/eaghazadeh/LLM_R/Symbolic-MoE/venv/bin/activate
mkdir -p ./slurm_output

SUB_DIR="./results/${TASK}/${AGENT}/seeds"
SUB_CSV="${SUB_DIR}/seed${SEED}_budget${BUDGET}.csv"
DSC_OUT="${SUB_DIR}/seed${SEED}_dsc.txt"

if [[ ! -f "$SUB_CSV" ]]; then
    echo "ERROR: $SUB_CSV not found. Run phase2_evaluate.sh first." >&2
    exit 1
fi

if [[ -s "$DSC_OUT" ]] && grep -q "limit" "$DSC_OUT" 2>/dev/null; then
    echo "Seed $SEED DSC already complete — skipping."
    exit 0
fi

echo "--- DSC seed $SEED (${TASK}/${AGENT}) ---"
python src/dsc_baseline.py "$SUB_CSV" \
    --thresholds $THRESHOLDS \
    --llm_call_limit_list 4 8 16 \
    | tee "$DSC_OUT"

echo "DSC complete for ${TASK}/${AGENT} seed ${SEED}."
