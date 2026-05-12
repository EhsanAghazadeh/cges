#!/bin/bash
# Step 2 — Self-Consistency (SC) baseline.
# Reports majority-vote accuracy at every budget from 1 to max_budget.
# Add --is_mc for multiple-choice tasks (GPQA, MMLU_Pro).
#
#SBATCH --job-name=sc_baseline
#SBATCH --output=./slurm_output/%j_sc_baseline.out
#SBATCH --error=./slurm_output/%j_sc_baseline.err
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=10GB
#SBATCH --time=01:00:00

source /path/to/your/venv/bin/activate   # <-- update this path
mkdir -p ./slurm_output

python src/sc_baseline.py \
    ./results/MATH500/self_con_seed42_budget16_acc82.2_models\[Qwen\]_with_logprobs.csv \
    --max_budget 16

# For MC tasks add --is_mc:
# python src/sc_baseline.py ./results/GPQA/...csv --is_mc --max_budget 16
