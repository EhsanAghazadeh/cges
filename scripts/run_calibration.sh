#!/bin/bash
# Run calibration analysis for a given task/agent.
#
# Usage:
#   sbatch scripts/run_calibration.sh AIME24  QwenR1
#   sbatch scripts/run_calibration.sh MMLU_Pro Qwen
#
#SBATCH --job-name=calibration
#SBATCH --output=./slurm_output/%j_calibration_%x.out
#SBATCH --error=./slurm_output/%j_calibration_%x.err
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128GB
#SBATCH --time=01:00:00

TASK=${1:-MATH500}
AGENT=${2:-Qwen}

cd /work/pi_ebagdasaryan_umass_edu/eaghazadeh/cges
source /work/pi_ebagdasaryan_umass_edu/eaghazadeh/LLM_R/Symbolic-MoE/venv/bin/activate
mkdir -p ./slurm_output

POOL_CSV=$(ls results/${TASK}/${AGENT}/self_con_seed0_budget100_*_with_logprobs.csv 2>/dev/null | grep -v chunk | head -1)
if [[ -z "$POOL_CSV" ]]; then
    echo "ERROR: No pool CSV found for ${TASK}/${AGENT}" >&2
    exit 1
fi

OUT_DIR="figures/calibration/${TASK}"
mkdir -p "$OUT_DIR"

echo "Running calibration for ${TASK}/${AGENT}"
echo "Pool CSV: $POOL_CSV"
echo "Output dir: $OUT_DIR"

python src/analysis_calibration.py \
    --pool_csv "$POOL_CSV" \
    --out_dir "$OUT_DIR"

echo "Done."
