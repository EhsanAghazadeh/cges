"""Quick test: verify ThinkPRM-7B returns confidence in [0, 1].

Loads 2 responses from a seed CSV, runs ThinkPRM, prints the confidence scores.

Usage (run via sbatch test_thinkprm.sh):
    python src/test_thinkprm.py \
        results/GSM8K/Qwen/seeds/seed0_budget16.csv \
        --prm_path /datasets/ai/launch/hub/models--launch--ThinkPRM-7B/snapshots/b61c5be0cfaa4b2851590c0e99a514e1f8379312 \
        --n_examples 2
"""

import argparse
import ast
import os
import sys
sys.set_int_max_str_digits(0)
sys.path.insert(0, os.path.dirname(__file__))

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

THINKPRM_PATH = (
    "/datasets/ai/launch/hub/models--launch--ThinkPRM-7B/snapshots/"
    "b61c5be0cfaa4b2851590c0e99a514e1f8379312"
)

# Official ThinkPRM prompt (from github.com/mukhal/thinkprm utils/helper.py)
THINKPRM_INSTRUCTION = (
    "Review and critique each step in the proposed solution to determine "
    "whether each step is correct. If the solution is incomplete, only "
    "verify the provided steps."
)
THINKPRM_USER_TEMPLATE = (
    "You are given a math problem and a proposed step-by-step solution:\n\n"
    "[Math Problem]\n\n{problem}\n\n"
    "[Solution]\n\n{solution}\n\n"
    "{instruction}"
)
THINKPRM_PREDECISION = "\nIs the solution correct? "


def score_response(model, tokenizer, question: str, solution: str,
                   max_new_tokens: int = 2048) -> float:
    """Official ThinkPRM scoring: generate CoT then score yes/no logits."""
    yes_id = tokenizer.encode("yes", add_special_tokens=False)[0]
    no_id  = tokenizer.encode("no",  add_special_tokens=False)[0]

    user_content = THINKPRM_USER_TEMPLATE.format(
        problem=question, solution=solution, instruction=THINKPRM_INSTRUCTION)
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_content}],
        tokenize=False, add_generation_prompt=True)

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        cot_out = model.generate(**inputs, max_new_tokens=max_new_tokens,
                                 do_sample=False)

    cot_text = tokenizer.decode(cot_out[0], skip_special_tokens=False)
    gen_text = tokenizer.decode(cot_out[0][inputs["input_ids"].shape[1]:],
                                skip_special_tokens=False)
    print(f"    CoT ({cot_out[0].shape[0] - inputs['input_ids'].shape[1]} new tokens):\n"
          f"    {gen_text[:300]!r}")

    # Append predecision string and score next-token logits
    verdict_prompt  = cot_text + THINKPRM_PREDECISION
    verdict_inputs  = tokenizer(verdict_prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        logits = model(**verdict_inputs).logits[0, -1]

    conf = torch.softmax(torch.stack([logits[yes_id], logits[no_id]]), dim=0)[0].item()
    print(f"    yes_id={yes_id} no_id={no_id}  P(yes)={conf:.4f}")
    return conf


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_file")
    parser.add_argument("--prm_path", default=THINKPRM_PATH)
    parser.add_argument("--n_examples", type=int, default=2)
    args = parser.parse_args()

    import pandas as pd
    df = pd.read_csv(args.csv_file)

    print(f"Loading ThinkPRM from {args.prm_path} …")
    tokenizer = AutoTokenizer.from_pretrained(
        args.prm_path, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.prm_path, device_map="auto",
        dtype=torch.bfloat16, trust_remote_code=True,
        local_files_only=True,
    ).eval()
    print("Model loaded.\n")

    import ast as _ast
    from utils import is_math_equiv

    # Collect 2 correct and 2 incorrect examples across questions
    correct_cases   = []
    incorrect_cases = []

    for q_idx in range(len(df)):
        if len(correct_cases) >= 2 and len(incorrect_cases) >= 2:
            break
        predictions = _ast.literal_eval(df["all_predictions"].iloc[q_idx])
        answers     = _ast.literal_eval(df["all_answers"].iloc[q_idx])
        gold        = str(df["gold_answer"].iloc[q_idx])
        question    = df["question"].iloc[q_idx]
        for r_idx, (pred, ans) in enumerate(zip(predictions, answers)):
            is_correct = is_math_equiv(str(ans), gold)
            entry = (q_idx, r_idx, question, pred, str(ans), gold, is_correct)
            if is_correct and len(correct_cases) < 2:
                correct_cases.append(entry)
            elif not is_correct and len(incorrect_cases) < 2:
                incorrect_cases.append(entry)

    cases = correct_cases + incorrect_cases
    confs = []
    for q_idx, r_idx, question, solution, answer, gold, is_correct in cases:
        label = "CORRECT" if is_correct else "WRONG"
        print(f"Q{q_idx} R{r_idx} [{label}] | gold={gold!r} | pred={answer!r}")
        conf = score_response(model, tokenizer, question, solution)
        confs.append((conf, is_correct))
        print(f"    → confidence = {conf:.4f}  in_range={0<=conf<=1}\n")

    print("=" * 50)
    correct_confs   = [c for c, ok in confs if ok]
    incorrect_confs = [c for c, ok in confs if not ok]
    all_confs       = [c for c, _ in confs]
    print(f"CORRECT   predictions → confs: {[round(c,4) for c in correct_confs]}")
    print(f"INCORRECT predictions → confs: {[round(c,4) for c in incorrect_confs]}")
    print(f"All in [0,1]: {all(0 <= c <= 1 for c in all_confs)}")
    if correct_confs and incorrect_confs:
        print(f"Mean correct={sum(correct_confs)/len(correct_confs):.4f}  "
              f"Mean incorrect={sum(incorrect_confs)/len(incorrect_confs):.4f}")
        print("Discriminates (correct > incorrect):",
              min(correct_confs) > max(incorrect_confs))


if __name__ == "__main__":
    main()
