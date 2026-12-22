"""Deterministic synthetic data for the offline demo and tests.

There is no real LLM in the offline environment, so this module fabricates
``(source, per-line token entropies, label)`` triples that exercise the whole
pipeline. The decomposition mirrors the paper's RQ2 finding: comments and
docstrings sit at a high baseline entropy regardless of correctness (they are
*uninformative*), while a buggy program spikes the entropy on its *executable
decision line* (a conditional / loop header). The structure-aware features can
park the uninformative comment entropy and isolate the executable signal; a
global metric cannot. Labels are synthetic ``bool`` (True = correct/passing).

Agent *patches* are shorter edits generated on a lower, shifted entropy scale to
simulate the function-level → agent-level distribution shift that the alignment
step (Section IV-D) is meant to bridge.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import List, Sequence, Tuple

from .structure import line_infos

# Synthetic baseline uncertainty per statement type (informed by paper RQ2:
# comments/docs high, executable statements low).
BASELINE = {
    "comment": 1.30,
    "documentation": 1.25,
    "import": 0.38,
    "conditional": 0.22,
    "iteration": 0.16,
    "flow_transfer": 0.12,
    "assignment": 0.15,
    "invocation": 0.18,
    "definition": 0.30,
    "exception": 0.20,
    "context_management": 0.20,
    "other": 0.30,
}

RISK_SPIKE = 1.30   # added to a buggy program's decision line
NOISE = 0.10        # per-token jitter


@dataclass
class ScoredProgram:
    """A program with per-line token entropies and an optional correctness label."""

    source: str
    line_entropies: List[List[float]]
    label: bool | None = None
    name: str = ""


@dataclass
class Template:
    name: str
    correct: str
    buggy: str
    risky_lines: Tuple[int, ...]  # 1-based line numbers where the bug spikes entropy


FUNCTION_TEMPLATES: List[Template] = [
    Template(
        "binary_search",
        "def binary_search(arr, target):\n"
        "    lo, hi = 0, len(arr) - 1\n"
        "    while lo <= hi:\n"
        "        mid = (lo + hi) // 2\n"
        "        if arr[mid] == target:\n"
        "            return mid\n"
        "        elif arr[mid] < target:\n"
        "            lo = mid + 1\n"
        "        else:\n"
        "            hi = mid - 1\n"
        "    return -1\n",
        "def binary_search(arr, target):\n"
        "    lo, hi = 0, len(arr) - 1\n"
        "    while lo < hi:\n"
        "        mid = (lo + hi) // 2\n"
        "        if arr[mid] == target:\n"
        "            return mid\n"
        "        elif arr[mid] < target:\n"
        "            lo = mid + 1\n"
        "        else:\n"
        "            hi = mid - 1\n"
        "    return -1\n",
        (3,),
    ),
    Template(
        "max_of_list",
        "def max_of_list(values):\n"
        "    best = values[0]\n"
        "    for v in values:\n"
        "        if v > best:\n"
        "            best = v\n"
        "    return best\n",
        "def max_of_list(values):\n"
        "    best = values[0]\n"
        "    for v in values:\n"
        "        if v < best:\n"
        "            best = v\n"
        "    return best\n",
        (4,),
    ),
    Template(
        "is_palindrome",
        "def is_palindrome(s):\n"
        "    lo = 0\n"
        "    hi = len(s) - 1\n"
        "    while lo < hi:\n"
        "        if s[lo] != s[hi]:\n"
        "            return False\n"
        "        lo += 1\n"
        "        hi -= 1\n"
        "    return True\n",
        "def is_palindrome(s):\n"
        "    lo = 0\n"
        "    hi = len(s) - 1\n"
        "    while lo < hi:\n"
        "        if s[lo] == s[hi]:\n"
        "            return False\n"
        "        lo += 1\n"
        "        hi -= 1\n"
        "    return True\n",
        (6,),
    ),
    Template(
        "factorial",
        "def factorial(n):\n"
        "    result = 1\n"
        "    for i in range(1, n + 1):\n"
        "        result *= i\n"
        "    return result\n",
        "def factorial(n):\n"
        "    result = 1\n"
        "    for i in range(1, n):\n"
        "        result *= i\n"
        "    return result\n",
        (5,),
    ),
    Template(
        "sum_squares",
        "def sum_squares(values):\n"
        "    \"\"\"Sum the squares of every value.\"\"\"\n"
        "    total = 0\n"
        "    # accumulate squares\n"
        "    for v in values:\n"
        "        total += v * v\n"
        "    return total\n",
        "def sum_squares(values):\n"
        "    \"\"\"Sum the squares of every value.\"\"\"\n"
        "    total = 0\n"
        "    # accumulate squares\n"
        "    for v in values:\n"
        "        total += v\n"
        "    return total\n",
        (6,),
    ),
    Template(
        "first_negative",
        "import math\n"
        "\n"
        "def first_negative(values):\n"
        "    for i, v in enumerate(values):\n"
        "        if v < 0:\n"
        "            return i\n"
        "    return -1\n",
        "import math\n"
        "\n"
        "def first_negative(values):\n"
        "    for i, v in enumerate(values):\n"
        "        if v <= 0:\n"
        "            return i\n"
        "    return -1\n",
        (6,),
    ),
]

PATCH_TEMPLATES: List[Template] = [
    Template(
        "guard_delta",
        "if delta > 0:\n"
        "    return update(delta)\n"
        "return keep()\n",
        "if delta < 0:\n"
        "    return update(delta)\n"
        "return keep()\n",
        (1,),
    ),
    Template(
        "guard_idx",
        "if idx == len(items):\n"
        "    return None\n"
        "return items[idx]\n",
        "if idx > len(items):\n"
        "    return None\n"
        "return items[idx]\n",
        (1,),
    ),
    Template(
        "loop_break",
        "for item in pending:\n"
        "    if item.ready:\n"
        "        break\n",
        "for item in pending:\n"
        "    if not item.ready:\n"
        "        break\n",
        (2,),
    ),
    Template(
        "return_flag",
        "flag = value % 2 == 0\n"
        "if flag:\n"
        "    return even()\n"
        "return odd()\n",
        "flag = value % 2 == 1\n"
        "if flag:\n"
        "    return even()\n"
        "return odd()\n",
        (1,),
    ),
]


def _line_entropies(
    source: str,
    label: bool | None,
    risky_lines: Sequence[int],
    rng: random.Random,
    scale: float = 1.0,
    offset: float = 0.0,
) -> List[List[float]]:
    lines = source.splitlines()
    entropies: List[List[float]] = [[] for _ in lines]
    risky = set(risky_lines)
    for ln, _text, typ, _depth in line_infos(source):
        level = (BASELINE.get(typ, 0.30) + offset) * scale
        if label is False and ln in risky:
            level += RISK_SPIKE * scale
        n_tokens = rng.randint(3, 6)
        for _ in range(n_tokens):
            entropies[ln - 1].append(max(0.0, level + rng.uniform(-NOISE, NOISE)))
    return entropies


def _make_samples(
    templates: Sequence[Template],
    variants: int,
    rng: random.Random,
    scale: float,
    offset: float,
    labeled: bool,
    label_noise: float = 0.0,
) -> List[ScoredProgram]:
    samples: List[ScoredProgram] = []
    for t in templates:
        for _ in range(variants):
            for label, src in ((True, t.correct), (False, t.buggy)):
                # With probability ``label_noise`` the entropy is generated as if
                # the program were the opposite class (realistic label noise that
                # keeps the synthetic signal from being perfectly separable).
                effective = label if rng.random() > label_noise else (not label)
                samples.append(
                    ScoredProgram(
                        source=src,
                        line_entropies=_line_entropies(src, effective, t.risky_lines, rng, scale, offset),
                        label=label if labeled else None,
                        name=t.name,
                    )
                )
    rng.shuffle(samples)
    return samples


def make_function_programs(seed: int = 0, variants: int = 10) -> List[ScoredProgram]:
    """Function-level training programs (labeled, with mild label noise)."""
    return _make_samples(
        FUNCTION_TEMPLATES, variants=variants, rng=random.Random(seed),
        scale=1.0, offset=0.0, labeled=True, label_noise=0.10,
    )


def make_agent_patches(seed: int = 100, variants: int = 6) -> List[ScoredProgram]:
    """Short agent edits on a shifted entropy scale (28 per class * etemplates)."""
    return _make_samples(
        PATCH_TEMPLATES, variants=variants, rng=random.Random(seed),
        scale=0.55, offset=-0.12, labeled=False,
    )


def make_eval_patches(seed: int = 200, variants: int = 12) -> List[ScoredProgram]:
    """Labeled evaluation patches (routing targets)."""
    return _make_samples(
        PATCH_TEMPLATES, variants=variants, rng=random.Random(seed),
        scale=0.55, offset=-0.12, labeled=True,
    )