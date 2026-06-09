#!/bin/bash
# Phase 1 (parallel) — Generate 100 responses across N GPUs as a SLURM job array.
# Each array element handles one chunk of questions independently.
#
# Usage:
#   sbatch --array=0-3 scripts/phase1_generate_parallel.sh AIME24   QwenR1
#   sbatch --array=0-3 scripts/phase1_generate_parallel.sh GPQA     QwenR1
#   sbatch --array=0-7 scripts/phase1_generate_parallel.sh MATH500  Qwen
#   sbatch --array=0-7 scripts/phase1_generate_parallel.sh GSM8K    Qwen
#   sbatch --array=0-7 scripts/phase1_generate_parallel.sh MMLU_Pro Qwen
# sbatch --array=0-3 scripts/phase1_generate_parallel.sh MATH500  QwenR1-14
#
# N_CHUNKS must match the --array upper bound + 1  (e.g. --array=0-3 → N_CHUNKS=4).
# After all array jobs finish, run merge_chunks.py to combine into one CSV:
#   python src/merge_chunks.py --task AIME24 --n_chunks 4
#
#SBATCH --job-name=phase1_generate
#SBATCH --output=./slurm_output/%j_%a_phase1_%x.out
#SBATCH --error=./slurm_output/%j_%a_phase1_%x.err
#SBATCH --partition=gpu-preempt
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=20GB
#SBATCH --time=10:00:00
#SBATCH --requeue

TASK=${1:-AIME24}
AGENT=${2:-QwenR1}

# Total number of chunks = array size = SLURM_ARRAY_TASK_MAX + 1
N_CHUNKS=$((SLURM_ARRAY_TASK_MAX + 1))
CHUNK=$SLURM_ARRAY_TASK_ID

# Batch size controls how many samples are generated per vLLM call.
# Reasoning models produce very long outputs — keep it small to avoid
# KV cache preemptions.  Larger models also need smaller batches.
if [[ "$AGENT" == *"R1"* ]] || [[ "$AGENT" == "Qwen3.5" ]]; then
    BATCH=4     # reasoning models: long chains
else
    BATCH=16    # standard 7–9B instruction models
fi

cd /work/pi_ebagdasaryan_umass_edu/eaghazadeh/cges
module load cuda/11.8

# Load API keys from a private file (not committed to git).
# Create this file once: echo 'export OPENAI_API_KEY="sk-..."' > ~/.cges_secrets
[[ -f ~/.cges_secrets ]] && source ~/.cges_secrets

# Qwen3.5 and OSS20B require vLLM >= 0.8 (Qwen3_5ForConditionalGeneration /
# GptOssForCausalLM not in vLLM 0.7.1).  All other models use the main venv.
VENV_MAIN=/work/pi_ebagdasaryan_umass_edu/eaghazadeh/LLM_R/Symbolic-MoE/venv
VENV_NEW=/work/pi_ebagdasaryan_umass_edu/eaghazadeh/cges/venv_new

if [[ "$AGENT" == "Qwen3.5" ]] || [[ "$AGENT" == "OSS20B" ]]; then
    source "${VENV_NEW}/bin/activate"
else
    source "${VENV_MAIN}/bin/activate"
fi

mkdir -p ./slurm_output

echo "Task: ${TASK} | Agent: ${AGENT} | Chunk: ${CHUNK}/${N_CHUNKS} | Batch: ${BATCH}"

python src/generate_responses.py \
    --task        "$TASK"     \
    --agent       "$AGENT"    \
    --gpus        1           \
    --seed        0           \
    --n_sampling  100         \
    --batch_size  "$BATCH"    \
    --n_chunks    "$N_CHUNKS" \
    --chunk       "$CHUNK"    \
    --output_dir  ./results
