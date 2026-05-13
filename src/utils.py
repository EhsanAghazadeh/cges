"""Shared utilities: answer extraction, math equivalence, file I/O."""

import json
import re
import sys
from math_verify import parse, verify


# ---------------------------------------------------------------------------
# Math equivalence
# ---------------------------------------------------------------------------

def is_math_equiv(ref, pred):
    """Return True if ref and pred are mathematically equivalent.

    Handles boxed LaTeX, plain strings, and letter choices such as (A) vs A.
    """
    # Raise Python's integer-string conversion limit while calling sympy so
    # that huge model outputs (e.g. 10^30000 written out) don't trigger the
    # Python 3.12 security cap and flood stderr with sympy warnings.
    old_limit = sys.get_int_max_str_digits()
    sys.set_int_max_str_digits(0)
    try:
        if any([
            verify(parse(f"${ref}$"), parse(f"${pred}$")),
            verify(parse(ref), parse(pred)),
            verify(parse(ref), parse(pred.replace("\\(", "").replace("\\)", ""))),
        ]):
            return True
    except Exception:
        return False
    finally:
        sys.set_int_max_str_digits(old_limit)
    return False


def most_common_math(answers, n=None):
    """Return answers grouped by math equivalence, sorted by count descending.

    Returns a list of (representative_string, count) pairs.
    Ties are broken by first-seen order.
    """
    groups = []
    for ans in answers:
        placed = False
        for j, (rep, cnt) in enumerate(groups):
            if is_math_equiv(rep, ans):
                groups[j] = (rep, cnt + 1)
                placed = True
                break
        if not placed:
            groups.append((ans, 1))
    groups.sort(key=lambda x: x[1], reverse=True)
    return groups if n is None else groups[:n]


# ---------------------------------------------------------------------------
# Answer extraction
# ---------------------------------------------------------------------------

def last_boxed_only_string(string):
    """Return the last \\boxed{...} expression in string, or the full string."""
    if not string:
        return "N/A"
    idx = string.rfind("\\boxed")
    if idx < 0:
        idx = string.rfind("\\fbox")
        if idx < 0:
            return string
    i, right_brace_idx, open_braces = idx, None, 0
    while i < len(string):
        if string[i] == "{":
            open_braces += 1
        if string[i] == "}":
            open_braces -= 1
            if open_braces == 0:
                right_brace_idx = i
                break
        i += 1
    return string[idx: right_brace_idx + 1] if right_brace_idx is not None else string


def remove_boxed(s):
    """Strip the \\boxed{ } wrapper and return the inner expression."""
    left = "\\boxed{"
    try:
        assert s[:len(left)] == left and s[-1] == "}"
        return s[len(left):-1]
    except Exception:
        return s


def get_alphabet_choice(text, num_choice=4):
    """Extract the last letter choice (A–? depending on num_choice) from text.

    Looks first for a letter followed by ')' (e.g. model outputs "(B)"), then
    falls back to any bare letter match.  Returns "N/A" if nothing is found.
    """
    choices = "".join(chr(65 + i) for i in range(num_choice))
    if not text:
        return "N/A"
    match = re.findall(rf"([{choices}])\)", text, re.IGNORECASE)
    if not match:
        match = re.findall(rf"([{choices}])", text, re.IGNORECASE)
    return match[-1] if match else "N/A"


# ---------------------------------------------------------------------------
# File I/O
# ---------------------------------------------------------------------------

def read_json(path):
    with open(path) as f:
        return json.load(f)


def write_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f)
