"""Feature legality by path.

At a state (a path of models already run), a predictor is allowed to see only:

* each visited model's *own* confidence-family features,
* static question metadata (``qlen``),
* pairwise agreement between two models that are **both** already run.

Nothing downstream of the state is legal.  The same whitelist is used for the
commit-risk predictor (probability the path's last model is wrong) and for the
continuation-value ridge regressors, keeping the continuation value free of any
downstream signal (the paper's legality requirement).
"""

from __future__ import annotations

from itertools import combinations
from typing import List, Sequence, Tuple

MODEL_FEATS = {
    "3B": ["conf_3B", "u_3B", "entropy_3B", "margin_3B"],
    "14B": ["conf_14B", "u_14B", "entropy_14B", "margin_14B"],
    "70B": ["conf_70B", "u_70B", "entropy_70B", "margin_70B"],
    "GPT": ["conf_GPT", "u_GPT", "entropy_GPT", "margin_GPT"],
}

STATIC_FEATS = ["qlen"]

# wrong_<m> are target/label columns and never legal inputs.
FORBIDDEN = {"qkey", "gold"}


def agree_col(a: str, b: str) -> str:
    return f"agree_{a}_{b}"


def all_pairs(models: Sequence[str]):
    """Unordered model pairs in canonical (sorted) order, so agreement columns
    are named identically regardless of the caller's model order."""
    return list(combinations(sorted(list(models)), 2))


def all_feature_columns(models: Sequence[str]) -> List[str]:
    """The ordered raw feature columns a synthetic/real dataset must provide."""
    models = list(models)
    cols = list(STATIC_FEATS)
    for m in models:
        cols += MODEL_FEATS[m]
    for a, b in all_pairs(models):
        cols.append(agree_col(a, b))
    return cols


def label_columns(models: Sequence[str]) -> List[str]:
    return [f"wrong_{m}" for m in models]


def legal_feats(path: Tuple[str, ...]) -> List[str]:
    """Ordered, deduped legal feature columns for a state (visited models)."""
    pset = set(path)
    feats = list(STATIC_FEATS)
    for m in path:
        feats += MODEL_FEATS[m]
    for a, b in all_pairs(pset):
        if a in pset and b in pset:
            feats.append(agree_col(a, b))
    seen: set = set()
    out: List[str] = []
    for f in feats:
        if f not in seen:
            seen.add(f)
            out.append(f)
    # leakage assertion: no target/identity column may ever be legal
    assert not (set(out) & FORBIDDEN), f"leakage: forbidden col in {path}: {set(out) & FORBIDDEN}"
    return out