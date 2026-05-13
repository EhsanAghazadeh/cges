#!/bin/bash
# Phase 1 (parallel) — Generate 100 responses across N GPUs simultaneously.
#
# Submits N_GPUS array jobs, each handling questions[k/N .. (k+1)/N].
# After all jobs finish, run merge_chunks.py to combine into one CSV.
#
# Usage:
#   bash scripts/phase1_generate_parallel.sh AIME24  QwenR1 4
#   bash scripts/phase1_generate_parallel.sh GPQA    QwenR1 4
#   bash scripts/phase1_generate_parallel.sh MATH500 Qwen   4
#   bash scripts/phase1_generate_parallel.sh GSM8K   Qwen   8
#   bash scripts/phase1_generate_parallel.sh MMLU_Pro Qwen  8

TASK=${1:-AIME24}
AGENT=${2:-QwenR1}
N_GPUS=${3:-4}        # number of parallel GPU jobs

if [[ "$AGENT" == *"R1"* ]]; then
    BATCH=4
else
    BATCH=16
fi

source /work/pi_ebagdasaryan_umass_edu/eaghazadeh/LLM_R/Symbolic-MoE/venv/bin/activate
mkdir -p ./slurm_output

echo "Submitting ${N_GPUS} parallel generation jobs for ${TASK} with ${AGENT}..."

JOB_IDS=()
for (( CHUNK=0; CHUNK<N_GPUS; CHUNK++ )); do
    JOB_ID=$(sbatch --parsable \
        --job-name="gen_${TASK}_c${CHUNK}" \
        --output="./slurm_output/%j_gen_${TASK}_chunk${CHUNK}.out" \
        --error="./slurm_output/%j_gen_${TASK}_chunk${CHUNK}.err" \
        --partition=gpu-preempt \
        --nodes=1 \
        --ntasks-per-node=1 \
        --gres=gpu:a100:1 \
        --cpus-per-task=8 \
        --mem=40GB \
        --time=06:00:00 \
        --wrap="
            module load cuda/11.8
            source /work/pi_ebagdasaryan_umass_edu/eaghazadeh/LLM_R/Symbolic-MoE/venv/bin/activate
            cd $(pwd)
            python src/generate_responses.py \
                --task       ${TASK}   \
                --agent      ${AGENT}  \
                --gpus       1         \
                --seed       0         \
                --n_sampling 100       \
                --batch_size ${BATCH}  \
                --n_chunks   ${N_GPUS} \
                --chunk      ${CHUNK}  \
                --output_dir ./results
        ")
    JOB_IDS+=("$JOB_ID")
    echo "  Chunk ${CHUNK}/${N_GPUS}: job ${JOB_ID}"
done

# Submit merge job that waits for all chunks to finish
DEPENDENCY=$(IFS=:; echo "${JOB_IDS[*]}")
sbatch \
    --job-name="merge_${TASK}" \
    --output="./slurm_output/%j_merge_${TASK}.out" \
    --error="./slurm_output/%j_merge_${TASK}.err" \
    --partition=cpu \
    --nodes=1 \
    --ntasks-per-node=1 \
    --cpus-per-task=2 \
    --mem=8GB \
    --time=00:30:00 \
    --dependency=afterok:${DEPENDENCY} \
    --wrap="
        source /work/pi_ebagdasaryan_umass_edu/eaghazadeh/LLM_R/Symbolic-MoE/venv/bin/activate
        cd $(pwd)
        python src/merge_chunks.py \
            --task      ${TASK}   \
            --n_chunks  ${N_GPUS} \
            --results_dir ./results
        echo 'Merge complete for ${TASK}.'
    "

echo ""
echo "All ${N_GPUS} chunk jobs submitted. Merge will run automatically when they finish."
echo "Monitor with: squeue -u \$USER"
