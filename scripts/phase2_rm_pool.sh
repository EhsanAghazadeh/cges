#!/bin/bash
# Phase 2 RM — Step 1: score the full 100-response pool with PRM-72B.
# GPU-intensive; run once per task.  After this completes, run phase2_rm_seeds.sh
# on the CPU partition (no GPU needed).
#
# Usage:
#   sbatch scripts/phase2_rm_pool.sh MATH500  Qwen
#   sbatch scripts/phase2_rm_pool.sh GSM8K    Qwen
#   sbatch scripts/phase2_rm_pool.sh MMLU_Pro Qwen   --is_mc
#   sbatch scripts/phase2_rm_pool.sh AIME24   QwenR1
#   sbatch scripts/phase2_rm_pool.sh GPQA     QwenR1 --is_mc
#
#SBATCH --job-name=phase2_rm_pool
#SBATCH --output=./slurm_output/%j_rm_pool_%x.out
#SBATCH --error=./slurm_output/%j_rm_pool_%x.err
#SBATCH --partition=gpu-preempt
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:a100:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=10GB
#SBATCH --time=06:00:00

TASK=${1:-MATH500}
AGENT=${2:-Qwen}
IS_MC=${3:-""}

cd /work/pi_ebagdasaryan_umass_edu/eaghazadeh/cges
module load cuda/11.8
source /work/pi_ebagdasaryan_umass_edu/eaghazadeh/LLM_R/Symbolic-MoE/venv/bin/activate
mkdir -p ./slurm_output

TASK_AGENT_DIR="./results/${TASK}/${AGENT}"
POOL_CSV=$(ls "${TASK_AGENT_DIR}"/self_con_seed0_budget100_*_with_logprobs.csv 2>/dev/null | grep -v chunk | head -1)
if [[ -z "$POOL_CSV" ]]; then
    echo "ERROR: no merged pool CSV found in ${TASK_AGENT_DIR}." >&2; exit 1
fi
echo "Pool CSV: $POOL_CSV"

REWARDS_FILE="${TASK_AGENT_DIR}/prm_rewards_pool100.csv"
POOL_LOG="${TASK_AGENT_DIR}/prm_pool_timing.txt"

if [[ -f "$REWARDS_FILE" ]]; then
    echo "Pool rewards already exist at $REWARDS_FILE — skipping PRM scoring."
    exit 0
fi

echo "Computing PRM rewards for $POOL_CSV ..."
python src/cges_rm.py "$POOL_CSV" \
    $IS_MC \
    --output_file "$REWARDS_FILE" | tee "$POOL_LOG"

echo "Pool rewards saved → $REWARDS_FILE"
echo "Now run: sbatch scripts/phase2_rm_seeds.sh $TASK $AGENT $IS_MC"
