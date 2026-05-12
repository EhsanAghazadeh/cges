#!/bin/bash
# Step 5 — CGES with LNS confidence (our method).
# Sweeps gamma thresholds and budget limits; run for arith and geom variants.
#
#SBATCH --job-name=cges_lns
#SBATCH --output=./slurm_output/%j_cges_lns.out
#SBATCH --error=./slurm_output/%j_cges_lns.err
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=10GB
#SBATCH --time=04:00:00

source /path/to/your/venv/bin/activate   # <-- update this path
mkdir -p ./slurm_output

CSV=./results/MATH500/self_con_seed42_budget16_acc82.2_models\[Qwen\]_with_logprobs.csv

# LNS[Arithmetic mean]
python src/cges_lns.py "$CSV" \
    --aggregation arith \
    --thresholds 0.7 0.75 0.8 0.85 0.9 0.95 0.99 0.999 0.9999 \
    --llm_call_limit_list 4 8 16

# LNS[Geometric mean]
python src/cges_lns.py "$CSV" \
    --aggregation geom \
    --thresholds 0.7 0.75 0.8 0.85 0.9 0.95 0.99 0.999 0.9999 \
    --llm_call_limit_list 4 8 16
