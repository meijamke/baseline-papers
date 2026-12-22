"""Stage 1 — token-level Shannon entropy (paper Eq. 1) and token-to-line alignment.

``H_t = - sum_v p_t(v) * ln p_t(v)`` over the full vocabulary, under the
natural logarithm. The probabilities need not be normalised: the function
re-normalises them so callers may pass relative scores.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Sequence


def shannon_entropy(probs: Sequence[float]) -> float:
    """Natural-log Shannon entropy of a probability vector (Eq. 1).

    Values are re-normalised to sum to 1 first, so un-normalised logprobs /
    relative scores are accepted. Zero / negative entries are ignored.
    """
    total = 0.0
    for p in probs:
        if p > 0:
            total += p
    if total <= 0:
        return 0.0
    h = 0.0
    for p in probs:
        if p > 0:
            q = p / total
            h -= q * math.log(q)
    return h


@dataclass(frozen=True)
class TokenEntropy:
    """One generated subword token and its per-token Shannon entropy."""

    text: str
    entropy: float


def align_tokens_to_lines(
    source: str, tokens: Sequence[TokenEntropy]
) -> List[List[float]]:
    """Distribute a generated token stream into per-line entropy lists.

    The paper (Section II-B) aligns the decoded token stream with the extracted
    source so each non-blank line collects the entropies of the tokens generated
    on it (including the trailing newline). This convenience helper follows a
    documented convention:

    * a token's entropy is assigned to the line on which the token *starts*;
    * the line index advances once per ``\\n`` character inside the token text;
    * blank lines therefore carry no tokens of their own (their ``\\n`` belongs
      to the terminating line).

    The returned list has one entry per ``source.splitlines()`` line, so it
    aligns 1:1 with ``source`` (blank lines get their own newline token(s)).
    For full control, callers may build the per-line lists themselves and
    bypass this helper.
    """
    line_count = len(source.splitlines())
    lines: List[List[float]] = [[] for _ in range(line_count)]
    line_index = 0
    for t in tokens:
        if line_index >= line_count:
            break
        lines[line_index].append(t.entropy)
        for ch in t.text:
            if ch == "\n":
                line_index += 1
                if line_index >= line_count:
                    break
    return lines