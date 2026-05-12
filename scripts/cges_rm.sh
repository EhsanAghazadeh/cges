#!/bin/bash
# Step 7 — CGES with Reward-Model (PRM) confidence (upper-bound reference).
# Two-phase: first compute rewards (GPU, slow), then evaluate thresholds (CPU).
#
# Phase 1: compute and cache PRM rewards (~150 GB GPU, run once per CSV)
#SBATCH --job-name=cges_rm_compute
#SBATCH --output=./slurm_output/%j_cges_rm.out
#SBATCH --error=./slurm_output/%j_cges_rm.err
#SBATCH --partition=gpu-preempt
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:a100:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=200GB
#SBATCH --time=08:00:00

module load cuda/11.8
source /path/to/your/venv/bin/activate   # <-- update this path
mkdir -p ./slurm_output

CSV=./results/MATH500/self_con_seed42_budget16_acc82.2_models\[Qwen\]_with_logprobs.csv
REWARDS=./results/MATH500/prm_rewards_seed42.csv

# --- Phase 1: compute rewards (comment out after first run) ---
python src/cges_rm.py "$CSV" \
    --output_file "$REWARDS"

# --- Phase 2: evaluate thresholds from cached rewards (CPU-only) ---
# Uncomment and run separately on a CPU partition after Phase 1 completes:
# python src/cges_rm.py "$CSV" \
#     --rewards_file "$REWARDS" \
#     --thresholds 0.7 0.75 0.8 0.85 0.9 0.95 0.99 0.999 0.9999 \
#     --llm_call_limit_list 4 8 16 \
#     --output_file "$REWARDS"
