"""Structural step plans: mode -> per-step shape, sub-query, role and refs.

The Qwen3-4B router *generates* sub-queries, roles and dependencies token by
token.  Offline we do not have that generator, so this module supplies a
deterministic stand-in for the *shape* of a routing decision (how many steps a
mode implies, which agentic role/refs each layer uses, and a coarse sub-query
split), while the policy decides only the mode and the per-step worker.  This
keeps the benchmark-relevant outputs (mode + selected endpoints) faithful to the
paper's action space without fabricating a language model.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .grammar import PARADIGM_SPECS, refs_string
from .types import Mode, Observation, RouteCall, RoutingDecision

MULTI_MIN, MULTI_MAX = 2, 4


@dataclass(frozen=True)
class StepTemplate:
    query: str
    route_id: str | None
    role: str | None
    refs: tuple[str, ...]


def split_question(question: str, n: int) -> tuple[str, ...]:
    """Naive, deterministic sub-query splitter (a generator stand-in).

    Splits top-level clauses on ``;`` / ``?`` / ``.`` first; if that yields too
    few pieces, falls back to equal word chunks padded to ``n``.
    """
    question = question.strip()
    if n <= 1:
        return (question,)

    pieces = [p.strip() for p in re.split(r"[;?\n]", question) if p.strip()]
    if len(pieces) < n:
        pieces = [p.strip() for p in re.split(r"\.\s+", question) if p.strip()]
    if len(pieces) < n:
        words = question.split()
        if len(words) <= n:
            pieces = words
        else:
            step = max(1, len(words) // n)
            pieces = [" ".join(words[i : i + step]) for i in range(0, len(words), step)]

    if len(pieces) < n:
        pieces = pieces + [question] * (n - len(pieces))
    # Merge overflow into the last piece, keep order.
    if len(pieces) >= n:
        head = list(pieces[: n - 1])
        tail = " ".join(pieces[n - 1 :])
        return tuple(head + [tail])
    return tuple(pieces[:n])


def multi_step_count(question: str) -> int:
    """Deterministic 2-4 sequential-call count from the question's clauses."""
    clauses = [p for p in re.split(r"[;?\n]", question) if p.strip()]
    return max(MULTI_MIN, min(MULTI_MAX, len(clauses) + 1))


def choose_paradigm(question: str) -> str:
    """Deterministic agentic-paradigm choice from coarse question keywords."""
    q = question.lower()
    if any(k in q for k in ("math", "code", "program", "deriv", "proof")):
        return "plan"
    if any(k in q for k in ("why", "should", "compare", "debate", "argue")):
        return "debate"
    if any(k in q for k in ("fact", "who", "when", "where", "what year", "define")):
        return "ensemble"
    return "refine"


def plan_steps(mode: Mode, paradigm: str | None, question: str) -> list[StepTemplate]:
    """The structural skeleton for a mode: sub-queries, roles and refs."""
    if mode is Mode.SINGLE:
        return [StepTemplate(question, None, None, ())]
    if mode is Mode.MULTI:
        n = multi_step_count(question)
        return [StepTemplate(sq, None, None, ()) for sq in split_question(question, n)]
    if mode is Mode.AGENTIC:
        if paradigm not in PARADIGM_SPECS:
            raise ValueError(f"unknown paradigm {paradigm!r}")
        templates: list[StepTemplate] = []
        for layer_index, (role, _lo, hi, refs_from) in enumerate(
            PARADIGM_SPECS[paradigm], start=1
        ):
            refs = tuple(refs_string(paradigm, refs_from).split(",")) if refs_from else ()
            for position in range(1, hi + 1):
                templates.append(
                    StepTemplate(
                        query=_agentic_sub_query(role, question, position),
                        route_id=f"{layer_index}-{position}",
                        role=role,
                        refs=refs,
                    )
                )
        return templates
    raise ValueError(f"unknown mode {mode!r}")


def _agentic_sub_query(role: str, question: str, position: int) -> str:
    templates = {
        "planner": f"Outline a step-by-step plan for: {question}",
        "solver": f"Solve: {question}",
        "proposer": f"Propose a candidate answer for: {question}",
        "critic": f"Critique the candidate answer for: {question}",
        "rebutter": f"Challenge the proposed answer for: {question}",
        "judge": f"Choose the best answer for: {question}",
        "refiner": f"Refine the previous answer for: {question}",
        "aggregator": f"Combine the results into one final answer for: {question}",
        "executor": f"Execute plan step {position} for: {question}",
    }
    return templates.get(role, f"Answer: {question}")


def assemble(
    obs: Observation,
    mode: Mode,
    paradigm: str | None,
    worker_ids: tuple[str, ...],
) -> RoutingDecision:
    """Combine a mode + per-step worker selection into a full decision."""
    skeleton = plan_steps(mode, paradigm, obs.question)
    if len(worker_ids) != len(skeleton):
        raise ValueError(
            f"mode {mode.value} implies {len(skeleton)} steps, got {len(worker_ids)} workers"
        )
    steps = tuple(
        RouteCall(
            model=wid,
            query=sk.query,
            route_id=sk.route_id,
            role=sk.role,
            refs=sk.refs,
        )
        for wid, sk in zip(worker_ids, skeleton)
    )
    return RoutingDecision(mode=mode, paradigm=paradigm, steps=steps)