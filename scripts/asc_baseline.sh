#!/bin/bash
# Step 4 — Adaptive-Consistency (ASC) baseline (Aggarwal et al., 2023).
# Run once with --method beta and once with --method dirichlet.
#
#SBATCH --job-name=asc_baseline
#SBATCH --output=./slurm_output/%j_asc_baseline.out
#SBATCH --error=./slurm_output/%j_asc_baseline.err
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=10GB
#SBATCH --time=04:00:00

source /path/to/your/venv/bin/activate   # <-- update this path
mkdir -p ./slurm_output

CSV=./results/MATH500/self_con_seed42_budget16_acc82.2_models\[Qwen\]_with_logprobs.csv

python src/asc_baseline.py "$CSV" \
    --method         beta  \
    --conf_thresh    0.95  \
    --llm_call_limit_list 4 8 16

python src/asc_baseline.py "$CSV" \
    --method         dirichlet \
    --conf_thresh    0.95      \
    --top_k_elements 5         \
    --llm_call_limit_list 4 8 16
