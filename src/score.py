"""CGES Bayesian scoring kernel (Algorithm 1 in the paper).

This module is imported by all three CGES confidence-estimation variants
(cges_lns.py, cges_mars.py, cges_rm.py).
"""

from math import prod
from typing import List, Tuple

from utils import is_math_equiv


def compute_answer_scores(answers: List[str], confidences: List[float]) -> dict:
    """Compute normalised posterior scores for each candidate answer.

    Implements the SCORE procedure (Algorithm 1).  For each equivalence class
    of answers the unnormalised score is:

        score(a_i) = prod_{t: R_t ~ a_i} C_t
                   * prod_{t: R_t !~ a_i} (1 - C_t) / K

    where K = number of distinct equivalence classes and C_t is the confidence
    attached to sample t.  Scores are then normalised to sum to 1.

    Args:
        answers:     List of m answer strings (one per LLM sample).
        confidences: Corresponding confidence scores in (0, 1).

    Returns:
        Dict mapping each representative answer string to its normalised
        posterior probability.  The special key ``None`` is not included
        in the returned dict (it is used internally for normalisation but
        excluded from downstream argmax to avoid spurious early stopping).
    """
    if len(answers) != len(confidences):
        raise ValueError("answers and confidences must have the same length")

    # --- group answers by math equivalence ---
    equiv_groups: List[Tuple[str, List[float]]] = []
    for ans, conf in zip(answers, confidences):
        for i, (rep, confs) in enumerate(equiv_groups):
            if is_math_equiv(rep, ans):
                confs.append(conf)
                break
        else:
            equiv_groups.append((ans, [conf]))

    # K is the number of distinct candidate groups (not raw string count)
    K = len(equiv_groups)

    scores = {}
    for rep, confs in equiv_groups:
        prod_correct = prod(confs)
        others = [c for r, cs in equiv_groups for c in cs if r != rep]
        prod_penalty = prod((1 - c) / K for c in others) if others else 1.0
        scores[rep] = prod_correct * prod_penalty

    # Normalise
    total = sum(scores.values())
    if total > 0:
        return {k: v / total for k, v in scores.items()}

    # Degenerate fallback: uniform over candidates
    return {k: 1.0 / K for k in scores}
