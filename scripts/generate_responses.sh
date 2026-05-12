#!/bin/bash
# Step 1 — Generate n_sampling responses per question with vLLM.
# Produces a CSV that is the shared input for all evaluation scripts.
#
# Adjust --task, --agent, --seed, --n_sampling as needed.
# Run once per (task, model, seed) combination.
#
#SBATCH --job-name=generate_responses
#SBATCH --output=./slurm_output/%j_generate_responses.out
#SBATCH --error=./slurm_output/%j_generate_responses.err
#SBATCH --partition=gpu-preempt
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40GB
#SBATCH --time=4:00:00

module load cuda/11.8
source /path/to/your/venv/bin/activate   # <-- update this path
mkdir -p ./slurm_output

python src/generate_responses.py \
    --task      MATH500 \
    --agent     Qwen    \
    --gpus      1       \
    --seed      42      \
    --n_sampling 16     \
    --output_dir ./results
