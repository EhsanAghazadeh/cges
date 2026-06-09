#!/bin/bash
# Full pipeline for GPQA with Qwen2.5-7B (instruction model, not reasoning model).
# Submits phase1 (8-GPU array) → merge → phase2 (10 seeds) as a dependency chain.
#
# Usage:
#   bash scripts/run_gpqa_qwen.sh

set -euo pipefail
cd /work/pi_ebagdasaryan_umass_edu/eaghazadeh/cges

TASK=GPQA
AGENT=Qwen
N_CHUNKS=8

mkdir -p slurm_output

# ── Phase 1: generate 100 responses in 8 parallel chunks ──────────────────
JID_P1=$(sbatch \
    --array=0-7 \
    --mem=10GB \
    --parsable \
    scripts/phase1_generate_parallel.sh "$TASK" "$AGENT")
echo "Phase 1 submitted: job array $JID_P1"

# ── Phase 1 merge: combine 8 chunk CSVs into one pool CSV ─────────────────
JID_MERGE=$(sbatch \
    --dependency=afterok:"$JID_P1" \
    --parsable \
    scripts/phase1_merge.sh "$TASK" "$AGENT" "$N_CHUNKS")
echo "Merge submitted:   job $JID_MERGE (depends on $JID_P1)"

# ── Phase 2: subsample 10 seeds + evaluate all methods ────────────────────
JID_P2=$(sbatch \
    --array=0-9 \
    --dependency=afterok:"$JID_MERGE" \
    --parsable \
    scripts/phase2_evaluate.sh "$TASK" "$AGENT" "--is_mc")
echo "Phase 2 submitted: job array $JID_P2 (depends on $JID_MERGE)"

echo ""
echo "Chain submitted: $JID_P1 → $JID_MERGE → $JID_P2"
echo "Monitor with: squeue -u \$USER"
