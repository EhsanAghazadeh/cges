#!/bin/bash
# Phase 2 — Score pool CSV with ThinkPRM-7B (GPU required), chunked array job.
# Each array element processes a subset of questions in parallel.
#
# Usage:
#   # N_CHUNKS must match --array upper bound + 1
#   sbatch --array=0-3 scripts/phase2_thinkprm_pool.sh MATH500  Qwen
#   sbatch --array=0-3 scripts/phase2_thinkprm_pool.sh GSM8K    Qwen
#   sbatch --array=0-1 scripts/phase2_thinkprm_pool.sh AIME24   QwenR1
#   sbatch --array=0-1 scripts/phase2_thinkprm_pool.sh GPQA     QwenR1  --is_mc
#   sbatch --array=0-3 scripts/phase2_thinkprm_pool.sh MMLU_Pro Qwen    --is_mc
#
# After all chunks finish, merge:
#   python src/merge_thinkprm_chunks.py --task MATH500 --agent Qwen --n_chunks 4
#
#SBATCH --job-name=thinkprm_pool
#SBATCH --output=./slurm_output/%j_%a_thinkprm_pool_%x.out
#SBATCH --error=./slurm_output/%j_%a_thinkprm_pool_%x.err
#SBATCH --partition=gpu-preempt
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=20GB
#SBATCH --time=12:00:00
#SBATCH --requeue

TASK=${1:-MATH500}
AGENT=${2:-Qwen}
IS_MC=${3:-""}

N_CHUNKS=$((SLURM_ARRAY_TASK_MAX + 1))
CHUNK=$SLURM_ARRAY_TASK_ID

MAX_RESPONSES=32   # score 32 per question — covers all seeds at budget=16

cd /work/pi_ebagdasaryan_umass_edu/eaghazadeh/cges
module load cuda/11.8
source /work/pi_ebagdasaryan_umass_edu/eaghazadeh/LLM_R/Symbolic-MoE/venv/bin/activate
mkdir -p ./slurm_output

POOL_CSV=$(ls results/${TASK}/${AGENT}/self_con_seed0_budget100_*_with_logprobs.csv 2>/dev/null | grep -v chunk | head -1)
if [[ -z "$POOL_CSV" ]]; then
    echo "ERROR: no pool CSV found for ${TASK}/${AGENT}" >&2
    exit 1
fi

OUT_DIR="results/${TASK}/${AGENT}"
CHUNK_OUT="${OUT_DIR}/thinkprm_rewards_chunk${CHUNK}of${N_CHUNKS}.csv"

if [[ -f "$CHUNK_OUT" ]]; then
    echo "Chunk $CHUNK already done at $CHUNK_OUT — skipping."
    exit 0
fi

MC_FLAG=""
[[ -n "$IS_MC" ]] && MC_FLAG="--is_mc"

echo "ThinkPRM pool scoring: ${TASK}/${AGENT} | chunk ${CHUNK}/${N_CHUNKS}"
echo "Pool CSV: $POOL_CSV"
echo "Max responses/question: ${MAX_RESPONSES}"

python src/cges_rm.py "$POOL_CSV" \
    --prm_type thinkprm \
    $MC_FLAG \
    --max_responses "$MAX_RESPONSES" \
    --chunk   "$CHUNK"    \
    --n_chunks "$N_CHUNKS" \
    --output_file "$CHUNK_OUT"

echo "Done. Chunk saved to $CHUNK_OUT"
