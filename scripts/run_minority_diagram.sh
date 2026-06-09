#!/bin/bash
#SBATCH --job-name=minority_diagram
#SBATCH --output=./slurm_output/%j_minority_diagram.out
#SBATCH --error=./slurm_output/%j_minority_diagram.err
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=32GB
#SBATCH --time=00:30:00

cd /work/pi_ebagdasaryan_umass_edu/eaghazadeh/cges
source /work/pi_ebagdasaryan_umass_edu/eaghazadeh/LLM_R/Symbolic-MoE/venv/bin/activate

python src/plot_minority_examples.py \
    --cases_csv figures/minority_recovery/minority_recovery_cases.csv \
    --pool_csvs \
        results/MMLU_Pro/Qwen/self_con_seed0_budget100_acc66.86_with_logprobs.csv \
        results/GSM8K/Qwen/self_con_seed0_budget100_acc93.62_with_logprobs.csv \
    --n_examples 2 \
    --gamma 0.95 --budget 16 \
    --out figures/minority_recovery/minority_recovery_diagram.pdf
