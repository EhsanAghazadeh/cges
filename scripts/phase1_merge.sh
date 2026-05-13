#!/bin/bash
# Merge chunk CSVs after phase1_generate_parallel.sh array finishes.
#
# Usage (run after all array jobs complete):
#   sbatch scripts/phase1_merge.sh AIME24   4
#   sbatch scripts/phase1_merge.sh GPQA     4
#   sbatch scripts/phase1_merge.sh MATH500  8
#   sbatch scripts/phase1_merge.sh GSM8K    8
#   sbatch scripts/phase1_merge.sh MMLU_Pro 8
#
# Or use --dependency to chain automatically:
#   JID=$(sbatch --array=0-3 --parsable scripts/phase1_generate_parallel.sh AIME24 QwenR1)
#   sbatch --dependency=afterok:$JID scripts/phase1_merge.sh AIME24 4
#
#SBATCH --job-name=phase1_merge
#SBATCH --output=./slurm_output/%j_phase1_merge_%x.out
#SBATCH --error=./slurm_output/%j_phase1_merge_%x.err
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8GB
#SBATCH --time=00:30:00

TASK=${1:-AIME24}
N_CHUNKS=${2:-4}

cd /work/pi_ebagdasaryan_umass_edu/eaghazadeh/cges
source /work/pi_ebagdasaryan_umass_edu/eaghazadeh/LLM_R/Symbolic-MoE/venv/bin/activate

python src/merge_chunks.py \
    --task        "$TASK"     \
    --n_chunks    "$N_CHUNKS" \
    --results_dir ./results

echo "Merge complete for ${TASK} (${N_CHUNKS} chunks)."
