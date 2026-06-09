#!/bin/bash
# Phase 2 — Subsample + evaluate all methods for one (task, seed) pair.
# Submit as a SLURM job array: one job per seed (10 total per task).
#
# Usage (run after phase1 completes for a task):
#   sbatch --array=0-9 scripts/phase2_evaluate.sh MATH500 Qwen
#   sbatch --array=0-9 scripts/phase2_evaluate.sh GSM8K   Qwen
#   sbatch --array=0-9 scripts/phase2_evaluate.sh MMLU_Pro Qwen  --is_mc
#   sbatch --array=0-9 scripts/phase2_evaluate.sh AIME24  QwenR1
#   sbatch --array=0-9 scripts/phase2_evaluate.sh GPQA    QwenR1 --is_mc
#
# Each array element corresponds to one seed (SLURM_ARRAY_TASK_ID = 0..9).
#
#SBATCH --job-name=phase2_eval
#SBATCH --output=./slurm_output/%j_%a_phase2_%x.out
#SBATCH --error=./slurm_output/%j_%a_phase2_%x.err
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=20GB
#SBATCH --time=04:00:00

TASK=${1:-MATH500}
AGENT=${2:-Qwen}
IS_MC=${3:-""}           # pass "--is_mc" for GPQA / MMLU_Pro
BUDGET=16
SEED=$SLURM_ARRAY_TASK_ID

cd /work/pi_ebagdasaryan_umass_edu/eaghazadeh/cges
source /work/pi_ebagdasaryan_umass_edu/eaghazadeh/LLM_R/Symbolic-MoE/venv/bin/activate
mkdir -p ./slurm_output

# ── locate the pool CSV produced by phase1 ──────────────────────────────────
# Results are stored under results/{TASK}/{AGENT}/ since multiple models
# can be evaluated on the same task.
POOL_CSV=$(ls ./results/${TASK}/${AGENT}/self_con_seed0_budget100_*_with_logprobs.csv 2>/dev/null | grep -v chunk | head -1)
if [[ -z "$POOL_CSV" ]]; then
    echo "ERROR: no merged pool CSV found in ./results/${TASK}/${AGENT}/. Run phase1 + merge first." >&2
    exit 1
fi
echo "Pool CSV: $POOL_CSV"

# ── Step 1: subsample budget responses for this seed ────────────────────────
SUB_DIR="./results/${TASK}/${AGENT}/seeds"
mkdir -p "$SUB_DIR"
SUB_CSV="${SUB_DIR}/seed${SEED}_budget${BUDGET}.csv"

python src/subsample.py "$POOL_CSV" \
    --seed   "$SEED"   \
    --budget "$BUDGET" \
    $IS_MC             \
    --output "$SUB_CSV"

# ── Step 2: SC baseline ──────────────────────────────────────────────────────
echo "--- SC ---"
python src/sc_baseline.py "$SUB_CSV" \
    $IS_MC \
    --max_budget "$BUDGET" \
    | tee "${SUB_DIR}/seed${SEED}_sc.txt"

# ── Step 3: ESC baseline ─────────────────────────────────────────────────────
echo "--- ESC ---"
python src/esc_baseline.py "$SUB_CSV" \
    --window_size 4 8 \
    | tee "${SUB_DIR}/seed${SEED}_esc.txt"

# ── Step 4a: DSC baseline (frequency-threshold adaptive stopping) ─────────────
echo "--- DSC ---"
python src/dsc_baseline.py "$SUB_CSV" \
    --thresholds $THRESHOLDS \
    --llm_call_limit_list 4 8 16 \
    | tee "${SUB_DIR}/seed${SEED}_dsc.txt"

# ── Step 4b: ASC baseline (beta + dirichlet) ─────────────────────────────────
echo "--- ASC beta ---"
python src/asc_baseline.py "$SUB_CSV" \
    --method beta --conf_thresh 0.95 \
    --llm_call_limit_list 4 8 16 \
    | tee "${SUB_DIR}/seed${SEED}_asc_beta.txt"

echo "--- ASC dirichlet ---"
python src/asc_baseline.py "$SUB_CSV" \
    --method dirichlet --conf_thresh 0.95 \
    --llm_call_limit_list 4 8 16 \
    | tee "${SUB_DIR}/seed${SEED}_asc_dirichlet.txt"

# ── Step 5: CGES LNS + DeepConf variants ─────────────────────────────────────
THRESHOLDS="0.7 0.75 0.8 0.85 0.9 0.95 0.99 0.999 0.9999"

echo "--- CGES LNS arith ---"
python src/cges_lns.py "$SUB_CSV" \
    --aggregation arith \
    --thresholds $THRESHOLDS \
    --llm_call_limit_list 4 8 16 \
    | tee "${SUB_DIR}/seed${SEED}_cges_lns_arith.txt"

echo "--- CGES LNS geom ---"
python src/cges_lns.py "$SUB_CSV" \
    --aggregation geom \
    --thresholds $THRESHOLDS \
    --llm_call_limit_list 4 8 16 \
    | tee "${SUB_DIR}/seed${SEED}_cges_lns_geom.txt"

# DeepConf-inspired metrics (most informative for long reasoning chains)
echo "--- CGES DeepConf bottom10 ---"
python src/cges_lns.py "$SUB_CSV" \
    --aggregation bottom10 \
    --window 1024 \
    --thresholds $THRESHOLDS \
    --llm_call_limit_list 4 8 16 \
    | tee "${SUB_DIR}/seed${SEED}_cges_deepconf_bottom10.txt"

echo "--- CGES DeepConf tail ---"
python src/cges_lns.py "$SUB_CSV" \
    --aggregation tail \
    --tail_len 2048 \
    --thresholds $THRESHOLDS \
    --llm_call_limit_list 4 8 16 \
    | tee "${SUB_DIR}/seed${SEED}_cges_deepconf_tail.txt"

# ── Step 6: CGES MARS ────────────────────────────────────────────────────────
# Tokenizer path is inferred automatically from AGENT.
case "$AGENT" in
    QwenR1)      TOKENIZER_PATH="/datasets/ai/deepseek/hub/models--deepseek-ai--DeepSeek-R1-Distill-Qwen-7B/snapshots/6602cadec947dbb53e64f3d8d6425320b2197247/" ;;
    QwenR1-14B)  TOKENIZER_PATH="/datasets/ai/deepseek/hub/models--deepseek-ai--DeepSeek-R1-Distill-Qwen-14B/snapshots/5ee96d8a09692e87087a6e0496d87124a1cdc3fe/" ;;
    LlamaR1)     TOKENIZER_PATH="/datasets/ai/deepseek/hub/models--deepseek-ai--DeepSeek-R1-Distill-Llama-8B/snapshots/74fbf131a939963dd1e244389bb61ad0d0440a4d/" ;;
    Qwen3.5)   TOKENIZER_PATH="/datasets/ai/qwen3/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a/" ;;
    OSS20B)    TOKENIZER_PATH="/datasets/ai/gpt/hub/models--openai--gpt-oss-20b/snapshots/2e8f8052ee2aeee907f76e08c08b9fdde8677ca8/" ;;
    Llama)     TOKENIZER_PATH="/datasets/ai/llama3/hub/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659/" ;;
    Mathstral) TOKENIZER_PATH="/datasets/ai/mixtral/hub/models--mistralai--Mathstral-7B-v0.1/snapshots/b6408c37979d6805935973ab06468089ff72ce95/" ;;
    *)         TOKENIZER_PATH="/datasets/ai/qwen2/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28/" ;;
esac

echo "--- CGES MARS ---"
python src/cges_mars.py "$SUB_CSV" \
    --agent          "$AGENT"       \
    --tokenizer_name "$TOKENIZER_PATH" \
    --thresholds $THRESHOLDS \
    --llm_call_limit_list 4 8 16 \
    | tee "${SUB_DIR}/seed${SEED}_cges_mars.txt"

echo "Phase 2 complete for ${TASK} seed ${SEED}."
