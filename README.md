# CGES — Confidence-Guided Early Stopping

Code for the paper **"Confidence-Based Approach to Test-Time Compute Scaling"**.

CGES replaces fixed-budget majority-vote Self-Consistency with a Bayesian posterior over candidate answers.  After each LLM call it computes a normalised confidence score for every candidate and stops as soon as the leading candidate crosses a threshold γ, allocating compute adaptively per question.

---

## Repository layout

```
cges/
├── src/
│   ├── utils.py               # Shared: math equivalence, answer extraction, I/O
│   ├── score.py               # CGES Bayesian scoring kernel (Algorithm 1)
│   ├── generate_responses.py  # Step 1 — run LLM, save responses + logprobs
│   ├── sc_baseline.py         # Self-Consistency baseline
│   ├── esc_baseline.py        # Early-Stopping Self-Consistency baseline
│   ├── asc_baseline.py        # Adaptive-Consistency baseline (Beta / Dirichlet)
│   ├── cges_lns.py            # CGES with LNS confidence (our method)
│   ├── cges_mars.py           # CGES with MARS confidence (our method)
│   └── cges_rm.py             # CGES with PRM reward-model confidence (upper bound)
└── scripts/
    ├── generate_responses.sh
    ├── sc_baseline.sh
    ├── esc_baseline.sh
    ├── asc_baseline.sh
    ├── cges_lns.sh
    ├── cges_mars.sh
    └── cges_rm.sh
```

---

## Method overview

### SCORE (Algorithm 1)

Given *m* samples {(*R*_t, *C*_t)} for a question, the unnormalised posterior for candidate *a*_i is:

```
score(a_i) = ∏_{t: R_t ≅ a_i}  C_t
           × ∏_{t: R_t ≇ a_i}  (1 − C_t) / K
```

where *K* is the number of distinct equivalence classes and ≅ denotes math equivalence.  Scores are normalised to sum to 1.

### CGES (Algorithm 2)

```
initialise scores with 1 sample per question
while budget not exhausted:
    D_rem ← questions where max_i score(a_i) < γ
    if D_rem is empty: break
    query LLM for each question in D_rem
    recompute scores for updated questions
return argmax prediction per question
```

### Confidence estimation variants

| Variant | C_t | Script |
|---|---|---|
| LNS [Arithmetic mean] | (1/L) Σ p_ℓ | `cges_lns.py --aggregation arith` |
| LNS [Geometric mean]  | exp((1/L) Σ log p_ℓ) | `cges_lns.py --aggregation geom` |
| MARS | weighted geometric mean across steps | `cges_mars.py` |
| RM Confidence | last-step PRM reward (upper bound) | `cges_rm.py` |

---

## Installation

```bash
python -m venv venv
source venv/bin/activate
pip install vllm transformers sentence-transformers \
            math-verify scipy scikit-learn pandas numpy torch
```

> **Cluster note:** `vllm` requires CUDA.  CPU-only evaluation scripts (all except `generate_responses.py` and `cges_mars.py`) can run without a GPU.

---

## Data format

Each benchmark is a JSON file with one object per question:

```json
{
  "question":    "...",
  "gold_answer": "42",               // string; letter (A–J) for MC tasks
  "is_multiple_choice": false        // optional; inferred from task name if absent
}
```

Place files under `data/`:

```
data/
├── AIME24_test.json
├── MATH500_test.json
├── GSM8K_test.json
├── MMLU_Pro_test.json
└── GPQA_test.json
```

---

## Step-by-step pipeline

All scripts are run from the **repo root**.  Each step after Step 1 only needs CPU and runs in minutes.

### Step 1 — Generate responses

Run once per *(task, model, seed)*.  Produces a CSV with columns `all_answers`, `all_predictions`, `logprobs`.

```bash
# Edit scripts/generate_responses.sh to set --task, --agent, --seed
sbatch scripts/generate_responses.sh

# Or run directly:
python src/generate_responses.py \
    --task MATH500 --agent Qwen --gpus 1 --seed 42 --n_sampling 16
```

The output CSV is saved to `results/<TASK>/self_con_seed<S>_budget<B>_acc<ACC>_models[<MODEL>]_with_logprobs.csv`.

### Step 2 — SC baseline

```bash
python src/sc_baseline.py results/MATH500/self_con_seed42_...csv
# For MC tasks: add --is_mc
```

### Step 3 — ESC baseline

```bash
python src/esc_baseline.py results/MATH500/self_con_seed42_...csv \
    --window_size 4 8
```

### Step 4 — ASC baseline

```bash
# Beta variant
python src/asc_baseline.py results/MATH500/self_con_seed42_...csv \
    --method beta --conf_thresh 0.95 --llm_call_limit_list 4 8 16

# Dirichlet variant
python src/asc_baseline.py results/MATH500/self_con_seed42_...csv \
    --method dirichlet --conf_thresh 0.95 --llm_call_limit_list 4 8 16
```

### Step 5 — CGES (LNS)

```bash
python src/cges_lns.py results/MATH500/self_con_seed42_...csv \
    --aggregation arith \
    --thresholds 0.7 0.8 0.9 0.95 0.99 0.999 \
    --llm_call_limit_list 4 8 16
```

### Step 6 — CGES (MARS)

```bash
python src/cges_mars.py results/MATH500/self_con_seed42_...csv \
    --tokenizer_name <path-to-qwen-tokenizer> \
    --thresholds 0.7 0.8 0.9 0.95 0.99 0.999 \
    --llm_call_limit_list 4 8 16
```

### Step 7 — CGES (RM, upper bound)

```bash
# Phase 1: compute PRM rewards (GPU, run once)
python src/cges_rm.py results/MATH500/self_con_seed42_...csv \
    --output_file results/MATH500/prm_rewards_seed42.csv

# Phase 2: evaluate thresholds from cached rewards (CPU)
python src/cges_rm.py results/MATH500/self_con_seed42_...csv \
    --rewards_file results/MATH500/prm_rewards_seed42.csv \
    --thresholds 0.7 0.8 0.9 0.95 0.99 0.999 \
    --llm_call_limit_list 4 8 16
```

---

## Reproducing paper results

Paper results are averaged over three seeds (21, 42, 63).  For each seed:

1. Run Step 1 for all five benchmarks.
2. Run Steps 2–7 on each CSV.
3. Average accuracy and average-calls across the three seeds.

Models used per task (as reported in the paper):

| Task | Model |
|---|---|
| AIME24, GPQA | DeepSeek-R1-Distill-Qwen-7B |
| MATH500, GSM8K, MMLU\_Pro | Qwen2.5-7B-Instruct |

Threshold γ is swept; the paper reports the *Efficient* setting (lowest γ where CGES matches or exceeds SC accuracy) and the *Conservative* setting (highest γ evaluated).

---

## Citation

```bibtex
@article{cges2025,
  title   = {Confidence-Based Approach to Test-Time Compute Scaling},
  author  = {...},
  year    = {2025},
}
```
