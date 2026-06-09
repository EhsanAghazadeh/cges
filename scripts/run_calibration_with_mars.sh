#!/bin/bash
# Run calibration including MARS confidence variant.
# Needs a GPU for the sentence-transformer embedder.
#
# Usage:
#   sbatch scripts/run_calibration_with_mars.sh GSM8K  Qwen
#   sbatch scripts/run_calibration_with_mars.sh MATH500 Qwen
#   sbatch scripts/run_calibration_with_mars.sh AIME24  QwenR1
#   sbatch scripts/run_calibration_with_mars.sh GPQA    QwenR1
#   sbatch scripts/run_calibration_with_mars.sh MMLU_Pro Qwen
#
#SBATCH --job-name=calib_mars
#SBATCH --output=./slurm_output/%j_calib_mars_%x.out
#SBATCH --error=./slurm_output/%j_calib_mars_%x.err
#SBATCH --partition=gpu-preempt
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=5GB
#SBATCH --time=02:00:00

TASK=${1:-GSM8K}
AGENT=${2:-Qwen}
SEED=0

cd /work/pi_ebagdasaryan_umass_edu/eaghazadeh/cges
source /work/pi_ebagdasaryan_umass_edu/eaghazadeh/LLM_R/Symbolic-MoE/venv/bin/activate
mkdir -p ./slurm_output

SEED_CSV="results/${TASK}/${AGENT}/seeds/seed${SEED}_budget16.csv"
MARS_CONF_CSV="results/${TASK}/${AGENT}/mars_conf_seed${SEED}.csv"
OUT_DIR="figures/calibration/${TASK}"

if [[ ! -f "$SEED_CSV" ]]; then
    echo "ERROR: $SEED_CSV not found" >&2
    exit 1
fi

# Select tokenizer path by agent
case "$AGENT" in
    QwenR1)    TOKENIZER="/datasets/ai/deepseek/hub/models--deepseek-ai--DeepSeek-R1-Distill-Qwen-7B/snapshots/6602cadec947dbb53e64f3d8d6425320b2197247/" ;;
    QwenR1-14B) TOKENIZER="/datasets/ai/deepseek/hub/models--deepseek-ai--DeepSeek-R1-Distill-Qwen-14B/snapshots/5ee96d8a09692e87087a6e0496d87124a1cdc3fe/" ;;
    *)         TOKENIZER="/datasets/ai/qwen2/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28/" ;;
esac

echo "Computing MARS confidences for ${TASK}/${AGENT} seed${SEED}…"
python src/cges_mars.py "$SEED_CSV" \
    --agent "$AGENT" \
    --tokenizer_name "$TOKENIZER" \
    --thresholds 0.9 0.95 0.99 0.999 \
    --llm_call_limit_list 16 \
    --save_conf_csv "$MARS_CONF_CSV"

echo "Running calibration with MARS…"
POOL_CSV=$(ls results/${TASK}/${AGENT}/self_con_seed0_budget100_*_with_logprobs.csv 2>/dev/null | grep -v chunk | head -1)
if [[ -z "$POOL_CSV" ]]; then
    echo "ERROR: No pool CSV found for ${TASK}/${AGENT}" >&2
    exit 1
fi

mkdir -p "$OUT_DIR"
python src/analysis_calibration.py \
    --pool_csv "$POOL_CSV" \
    --out_dir  "$OUT_DIR" \
    --mars_conf_csv "$MARS_CONF_CSV"

echo "Done."
