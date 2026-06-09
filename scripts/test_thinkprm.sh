#!/bin/bash
# Quick test: does ThinkPRM-7B return confidences in [0,1]?
# Uses 2 questions × 2 responses = 4 scoring calls on GSM8K seed0.
#
# Usage:
#   sbatch scripts/test_thinkprm.sh
#
#SBATCH --job-name=test_thinkprm
#SBATCH --output=./slurm_output/%j_test_thinkprm.out
#SBATCH --error=./slurm_output/%j_test_thinkprm.err
#SBATCH --partition=gpu-preempt
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20GB
#SBATCH --time=00:30:00

cd /work/pi_ebagdasaryan_umass_edu/eaghazadeh/cges
source /work/pi_ebagdasaryan_umass_edu/eaghazadeh/LLM_R/Symbolic-MoE/venv/bin/activate

python src/test_thinkprm.py \
    results/GSM8K/Qwen/seeds/seed0_budget16.csv \
    --n_examples 2 \
    --prm_path /datasets/ai/launch/hub/models--launch--ThinkPRM-7B/snapshots/b61c5be0cfaa4b2851590c0e99a514e1f8379312
