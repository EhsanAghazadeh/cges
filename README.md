# CGES — Confidence-Guided Early Stopping

Code for the paper **"CGES: Confidence-Guided Early Stopping for Efficient and Accurate Self-Consistency"**. [[arXiv:2511.02603](https://arxiv.org/pdf/2511.02603)]

CGES replaces fixed-budget Self-Consistency with a Bayesian posterior over candidate answers. After each LLM call it computes a normalised confidence score for every candidate and stops as soon as the leading candidate crosses a threshold γ, allocating compute adaptively per question.

---

## Repository layout

```
cges/
├── src/
│   ├── score.py                    # CGES Bayesian scoring kernel (Algorithm 1)
│   ├── utils.py                    # Math equivalence, answer extraction, I/O
│   ├── generate_responses.py       # Generate responses + logprobs via vLLM
│   ├── sc_baseline.py              # Self-Consistency baseline
│   ├── esc_baseline.py             # Early-Stopping SC baseline
│   ├── asc_baseline.py             # Adaptive SC (Beta / Dirichlet posterior)
│   ├── dsc_baseline.py             # Difficulty-Adaptive SC (vote-count threshold)
│   ├── dsc_difficulty_rank.py      # Pre-compute per-question difficulty scores
│   ├── cges_lns.py                 # CGES with LNS / DeepConf confidence
│   ├── cges_mars.py                # CGES with MARS confidence
│   ├── cges_rm.py                  # CGES with PRM reward-model confidence
│   ├── aggregate_results.py        # Aggregate per-seed results into a table
│   ├── paper_tables.py             # Generate LaTeX tables
│   ├── analysis_calibration.py     # Calibration (ECE, reliability diagrams)
│   ├── analysis_calib_efficacy.py  # ECE / AUC vs efficiency scatter
│   ├── analysis_pareto.py          # Accuracy–efficiency Pareto plots
│   ├── analysis_minority_recovery.py # Minority-correct case study analysis
│   └── analysis_noise_injection.py # Confidence noise injection experiments
└── scripts/
    ├── phase1_generate_parallel.sh # SLURM: generate responses (GPU job array)
    ├── phase1_merge.sh             # Merge chunk CSVs into one pool CSV
    ├── phase2_evaluate.sh          # SLURM: evaluate all methods (CPU job array)
    ├── phase2_rm_pool.sh           # PRM reward computation (GPU)
    ├── phase2_rm_seeds.sh          # PRM evaluation per seed (CPU)
    ├── phase2_mars_only.sh         # MARS confidence evaluation
    ├── phase2_dsc.sh               # DSC baseline evaluation
    ├── phase2_dsc_difficulty.sh    # DSC with difficulty ranking
    └── run_calibration.sh          # End-to-end calibration analysis
```

---

## Method overview

### SCORE (Algorithm 1)

Given *m* samples {(*R*_t, *C*_t)} for a question, the unnormalised posterior for candidate *a*_i is:

```
score(a_i) = ∏_{t: R_t ≅ a_i}  C_t
           × ∏_{t: R_t ≇ a_i}  (1 − C_t) / K
```

where *K* is the number of distinct equivalence classes (including an OTHER/unseen hypothesis) and ≅ denotes mathematical equivalence. Scores are normalised to sum to 1.

### CGES (Algorithm 2)

```
initialise scores with 1 sample per question
while budget B not exhausted:
    D_rem ← questions where max_i score(a_i) < γ
    if D_rem is empty: break
    query LLM for each question in D_rem
    recompute scores for updated questions
return argmax prediction per question, average #calls
```

### Confidence estimation variants

| Variant | Description | Script flag |
|---|---|---|
| LNS-Arith | Arithmetic mean of per-token probabilities | `--aggregation arith` |
| LNS-Geom | Geometric mean of per-token probabilities | `--aggregation geom` |
| DeepConf-B10 | Mean of lowest 10% token-window groups | `--aggregation bottom10` |
| DeepConf-Tail | Mean of last 2048 token probabilities | `--aggregation tail` |
| MARS | Weighted geometric mean across reasoning steps | `cges_mars.py` |
| RM | PRM last-step reward score | `cges_rm.py` |

---

## Installation

```bash
python -m venv venv
source venv/bin/activate
pip install vllm transformers sentence-transformers \
            math-verify scipy scikit-learn pandas numpy torch
```

> **Cluster note:** `vllm` requires CUDA. All scripts except `generate_responses.py` and `cges_mars.py` run on CPU.

---

## Data format

Each benchmark is a JSON file with one object per question:

```json
{"question": "...", "gold_answer": "42"}
```

For multiple-choice tasks the gold answer is a letter (A–J). Place files under `data/`:

```
data/
├── AIME24_test.json
├── MATH500_test.json
├── GSM8K_test.json
├── MMLU_Pro_test.json
└── GPQA_test.json
```

---

## Pipeline

Results are stored under `results/<TASK>/<AGENT>/`. The pipeline has two phases.

### Phase 1 — Generate responses (GPU)

Runs the LLM to produce 100 responses per question, split across parallel SLURM array jobs.

```bash
# AIME24 / GPQA: 4 GPU chunks
sbatch --array=0-3 scripts/phase1_generate_parallel.sh AIME24   QwenR1
sbatch --array=0-3 scripts/phase1_generate_parallel.sh GPQA     QwenR1

# MATH500 / GSM8K / MMLU_Pro: 8 GPU chunks
sbatch --array=0-7 scripts/phase1_generate_parallel.sh MATH500  Qwen
sbatch --array=0-7 scripts/phase1_generate_parallel.sh GSM8K    Qwen
sbatch --array=0-7 scripts/phase1_generate_parallel.sh MMLU_Pro Qwen
```

After all array jobs finish, merge the chunks:

```bash
python src/merge_chunks.py --task AIME24  --agent QwenR1 --n_chunks 4
python src/merge_chunks.py --task MATH500 --agent Qwen   --n_chunks 8
```

### Phase 2 — Evaluate all methods (CPU)

Subsamples 10 random seeds of B=16 responses from the 100-response pool and evaluates SC, ESC, ASC, DSC, and all CGES variants.

```bash
sbatch --array=0-9 scripts/phase2_evaluate.sh MATH500  Qwen
sbatch --array=0-9 scripts/phase2_evaluate.sh GSM8K    Qwen
sbatch --array=0-9 scripts/phase2_evaluate.sh MMLU_Pro Qwen   --is_mc
sbatch --array=0-9 scripts/phase2_evaluate.sh AIME24   QwenR1
sbatch --array=0-9 scripts/phase2_evaluate.sh GPQA     QwenR1 --is_mc
```

Per-seed results are written to `results/<TASK>/<AGENT>/seeds/seed*_<method>.txt`.

### Aggregation

```bash
python src/aggregate_results.py --task MATH500 --agent Qwen \
    --seeds 0 1 2 3 4 5 6 7 8 9 \
    --out_csv results/MATH500/Qwen/aggregate.csv
```

### PRM upper bound

```bash
# Pool-level reward computation (GPU, run once)
sbatch scripts/phase2_rm_pool.sh MATH500 Qwen

# Per-seed evaluation from cached rewards (CPU)
sbatch --array=0-9 scripts/phase2_rm_seeds.sh MATH500 Qwen
```

---

## Models

| Task | Model | Agent key |
|---|---|---|
| AIME24, GPQA | DeepSeek-R1-Distill-Qwen-7B | `QwenR1` |
| MATH500, GSM8K, MMLU\_Pro | Qwen2.5-7B-Instruct | `Qwen` |

Model paths are set in `scripts/phase1_generate_parallel.sh`.

---

## Citation

```bibtex
@misc{aghazadeh2026cgesconfidenceguidedearlystopping,
      title={CGES: Confidence-Guided Early Stopping for Efficient and Accurate Self-Consistency}, 
      author={Ehsan Aghazadeh and Ahmad Ghasemi and Hedyeh Beyhaghi and Hossein Pishro-Nik},
      year={2026},
      eprint={2511.02603},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2511.02603}, 
}
```
