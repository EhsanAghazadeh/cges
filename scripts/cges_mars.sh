#!/bin/bash
# Step 6 — CGES with MARS (step-weighted) confidence (our method).
# Requires a GPU for the sentence-transformer embedder (~50 M params, fast).
#
#SBATCH --job-name=cges_mars
#SBATCH --output=./slurm_output/%j_cges_mars.out
#SBATCH --error=./slurm_output/%j_cges_mars.err
#SBATCH --partition=gpu,gpu-preempt
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40GB
#SBATCH --time=04:00:00

module load cuda/11.8
source /path/to/your/venv/bin/activate   # <-- update this path
mkdir -p ./slurm_output

# Update --tokenizer_name to the LLM used during response generation
python src/cges_mars.py \
    ./results/MATH500/self_con_seed42_budget16_acc82.2_models\[Qwen\]_with_logprobs.csv \
    --tokenizer_name /datasets/ai/qwen2/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28/ \
    --embedder_name  all-MiniLM-L6-v2 \
    --thresholds 0.7 0.75 0.8 0.85 0.9 0.95 0.99 0.999 0.9999 \
    --llm_call_limit_list 4 8 16
