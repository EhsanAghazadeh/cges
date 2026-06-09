#!/bin/bash
# Re-run CGES MARS only for seeds whose mars txt file is missing or empty.
# Runs on GPU (sentence-transformer is ~20-50x faster on GPU than CPU).
# Use after phase2_evaluate.sh if MARS timed out on the CPU partition.
#
# Usage:
#   sbatch --array=0-9 scripts/phase2_mars_only.sh MMLU_Pro Qwen
#   sbatch --array=0-9 scripts/phase2_mars_only.sh AIME24   QwenR1
#
#SBATCH --job-name=phase2_mars
#SBATCH --output=./slurm_output/%j_%a_mars_%x.out
#SBATCH --error=./slurm_output/%j_%a_mars_%x.err
#SBATCH --partition=gpu-preempt
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:2080ti:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=5GB
#SBATCH --time=04:00:00

TASK=${1:-MMLU_Pro}
AGENT=${2:-Qwen}
BUDGET=16
SEED=$SLURM_ARRAY_TASK_ID
THRESHOLDS="0.7 0.75 0.8 0.85 0.9 0.95 0.99 0.999 0.9999"

cd /work/pi_ebagdasaryan_umass_edu/eaghazadeh/cges
module load cuda/11.8
source /work/pi_ebagdasaryan_umass_edu/eaghazadeh/LLM_R/Symbolic-MoE/venv/bin/activate
mkdir -p ./slurm_output

SUB_DIR="./results/${TASK}/${AGENT}/seeds"
SUB_CSV="${SUB_DIR}/seed${SEED}_budget${BUDGET}.csv"
MARS_OUT="${SUB_DIR}/seed${SEED}_cges_mars.txt"

if [[ ! -f "$SUB_CSV" ]]; then
    echo "ERROR: $SUB_CSV not found. Run phase2_evaluate.sh first." >&2
    exit 1
fi

# Skip only if already completed with the new cges_mars.py output format
if [[ -s "$MARS_OUT" ]] && grep -q "Confidence: MARS" "$MARS_OUT" 2>/dev/null; then
    echo "Seed $SEED MARS already complete — skipping."
    exit 0
fi

case "$AGENT" in
    QwenR1)      TOKENIZER_PATH="/datasets/ai/deepseek/hub/models--deepseek-ai--DeepSeek-R1-Distill-Qwen-7B/snapshots/6602cadec947dbb53e64f3d8d6425320b2197247/" ;;
    QwenR1-14B)  TOKENIZER_PATH="/datasets/ai/deepseek/hub/models--deepseek-ai--DeepSeek-R1-Distill-Qwen-14B/snapshots/5ee96d8a09692e87087a6e0496d87124a1cdc3fe/" ;;
    LlamaR1)     TOKENIZER_PATH="/datasets/ai/deepseek/hub/models--deepseek-ai--DeepSeek-R1-Distill-Llama-8B/snapshots/74fbf131a939963dd1e244389bb61ad0d0440a4d/" ;;
    Qwen3.5)   TOKENIZER_PATH="/datasets/ai/qwen3/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a/" ;;
    Llama)     TOKENIZER_PATH="/datasets/ai/llama3/hub/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659/" ;;
    Mathstral) TOKENIZER_PATH="/datasets/ai/mixtral/hub/models--mistralai--Mathstral-7B-v0.1/snapshots/b6408c37979d6805935973ab06468089ff72ce95/" ;;
    *)         TOKENIZER_PATH="/datasets/ai/qwen2/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28/" ;;
esac

echo "--- CGES MARS (seed $SEED, task $TASK, GPU) ---"
python src/cges_mars.py "$SUB_CSV" \
    --agent          "$AGENT"       \
    --tokenizer_name "$TOKENIZER_PATH" \
    --thresholds $THRESHOLDS \
    --llm_call_limit_list 4 8 16 \
    | tee "$MARS_OUT"

echo "MARS complete for ${TASK}/${AGENT} seed ${SEED}."
