#!/bin/bash
# Phase 1 — Generate 100 responses per question for one task.
# Submit one job per task (5 total).  Results go into results/<TASK>/.
#
# Usage:
#   sbatch scripts/phase1_generate.sh MATH500 Qwen
#   sbatch scripts/phase1_generate.sh GSM8K   Qwen
#   sbatch scripts/phase1_generate.sh MMLU_Pro Qwen
#   sbatch scripts/phase1_generate.sh AIME24  QwenR1
#   sbatch scripts/phase1_generate.sh GPQA    QwenR1
#
#SBATCH --job-name=phase1_generate
#SBATCH --output=./slurm_output/%j_phase1_%x.out
#SBATCH --error=./slurm_output/%j_phase1_%x.err
#SBATCH --partition=gpu-preempt
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40GB
#SBATCH --time=12:00:00

TASK=${1:-MATH500}
AGENT=${2:-Qwen}

# batch_size controls how many samples are generated per vLLM call.
# Reasoning models (QwenR1) produce very long outputs — use a small
# batch to avoid KV cache preemptions that crater throughput.
# Shorter-output models (Qwen, Mathstral) can use a larger batch.
if [[ "$AGENT" == *"R1"* ]]; then
    BATCH=4     # long reasoning chains: 4 samples at a time
else
    BATCH=16    # shorter outputs: 16 samples at a time
fi

module load cuda/11.8
source /work/pi_ebagdasaryan_umass_edu/eaghazadeh/LLM_R/Symbolic-MoE/venv/bin/activate
mkdir -p ./slurm_output

python src/generate_responses.py \
    --task        "$TASK"   \
    --agent       "$AGENT"  \
    --gpus        1         \
    --seed        0         \
    --n_sampling  100       \
    --batch_size  "$BATCH"  \
    --output_dir  ./results
