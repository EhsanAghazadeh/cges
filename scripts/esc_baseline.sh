#!/bin/bash
# Step 3 — Early-Stopping Self-Consistency (ESC) baseline (Li et al., 2024).
# Evaluates window sizes w=4 and w=8 (paper settings).
#
#SBATCH --job-name=esc_baseline
#SBATCH --output=./slurm_output/%j_esc_baseline.out
#SBATCH --error=./slurm_output/%j_esc_baseline.err
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=10GB
#SBATCH --time=01:00:00

source /path/to/your/venv/bin/activate   # <-- update this path
mkdir -p ./slurm_output

python src/esc_baseline.py \
    ./results/MATH500/self_con_seed42_budget16_acc82.2_models\[Qwen\]_with_logprobs.csv \
    --window_size 4 8
