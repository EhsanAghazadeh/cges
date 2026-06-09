#!/bin/bash
#SBATCH --job-name=minority_recovery
#SBATCH --output=./slurm_output/%j_minority_recovery.out
#SBATCH --error=./slurm_output/%j_minority_recovery.err
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=32GB
#SBATCH --time=02:00:00

cd /work/pi_ebagdasaryan_umass_edu/eaghazadeh/cges
source /work/pi_ebagdasaryan_umass_edu/eaghazadeh/LLM_R/Symbolic-MoE/venv/bin/activate

python src/analysis_minority_recovery.py \
    --pool_csvs \
        results/AIME24/QwenR1/self_con_seed0_budget100_acc80.0_with_logprobs.csv \
        results/MATH500/Qwen/self_con_seed0_budget100_acc76.8_with_logprobs.csv \
        results/GPQA/QwenR1/self_con_seed0_budget100_acc50.0_with_logprobs.csv \
        results/GSM8K/Qwen/self_con_seed0_budget100_acc93.62_with_logprobs.csv \
        results/MMLU_Pro/Qwen/self_con_seed0_budget100_acc66.86_with_logprobs.csv \
    --diff_csvs \
        results/AIME24/QwenR1/seeds/dsc_difficulty.csv \
        results/MATH500/Qwen/seeds/dsc_difficulty.csv \
        results/GPQA/QwenR1/seeds/dsc_difficulty.csv \
        results/GSM8K/Qwen/seeds/dsc_difficulty.csv \
        results/MMLU_Pro/Qwen/seeds/dsc_difficulty.csv \
    --budget 16 --gamma 0.95 --gamma_dsc 0.9 \
    --n_examples 6 \
    --out_dir figures/minority_recovery
