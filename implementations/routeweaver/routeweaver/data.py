"""Synthetic, deterministic offline data for the reference fitter.

The paper trains/evaluates on real benchmark questions scored by real worker
rollouts — unavailable offline.  This module supplies deterministic stand-ins:

* a fixed question bank (``synthetic_questions``),
* the frozen worker pool (``endpoints``),
* a deterministic *task reward* defined as agreement with the reference
  heuristic (a lab stand-in for true correctness, not a real scorer), and
* a deterministic token-usage estimate driving the trajectory cost.

Everything is a pure function of its inputs, so a fixed ``seed`` reproduces the
same data.
"""

from __future__ import annotations

from .policy import ReferenceRouterPolicy
from .reward import TASK_CORRECT, TASK_INCORRECT, TASK_INVALID
from .types import Endpoint, Observation, RoutingDecision
from .workers import WORKER_POOL

SYNTHETIC_QUESTIONS: tuple[str, ...] = (
    "What is the capital of France?",
    "Who wrote the novel 1984?",
    "Solve for x: 2x + 5 = 15.",
    "Write code to compute the Fibonacci sequence.",
    "Prove that there are infinitely many primes.",
    "Compare photosynthesis and cellular respiration.",
    "Summarize the plot of Romeo and Juliet.",
    "Translate 'good morning' into Spanish",
    "Classify this sentence as positive or negative: I loved the film.",
    "Extract all dates mentioned in the following passage.",
    "Plan a two-day trip to Tokyo; then list the top three attractions.",
    "Why should renewable energy replace fossil fuels?; give three reasons.",
    "What year did the Apollo 11 mission land on the Moon?",
    "Derive the formula for the area of a circle.",
)


def endpoints() -> tuple[Endpoint, ...]:
    return WORKER_POOL


def observations() -> tuple[Observation, ...]:
    return tuple(Observation(question=q) for q in SYNTHETIC_QUESTIONS)


def task_reward(obs: Observation, decision: RoutingDecision) -> int:
    """Deterministic agreement of ``decision`` with the reference heuristic.

    This is a training *signal stand-in* — the reference heuristic plays the
    role of the real task scorer so the fitter has something to learn from the
    same features the policy consumes.  It does not measure real correctness.
    """
    oracle = ReferenceRouterPolicy().route(obs, endpoints(), None)
    if decision.mode != oracle.mode:
        return TASK_INVALID
    if len(decision.steps) != len(oracle.steps):
        return TASK_INVALID
    matches = sum(
        1 for a, b in zip(decision.steps, oracle.steps) if a.model == b.model
    )
    if matches == len(oracle.steps):
        return TASK_CORRECT
    if matches >= 1:
        return TASK_INCORRECT
    return TASK_INVALID


def estimate_tokens(text: str) -> int:
    """Deterministic token-length stand-in (no tokenizer offline)."""
    return max(1, round(len(text.split()) * 1.3))


def rollout_cost(obs: Observation, decision: RoutingDecision) -> float:
    """Deterministic trajectory cost at fixed reference prices (router excluded)."""
    from .cost import trajectory_cost

    calls = []
    for step in decision.steps:
        tin = estimate_tokens(obs.question) + estimate_tokens(step.query)
        tout = estimate_tokens("A concise answer to the assigned task.") + 8
        calls.append((step.model, tin, tout))
    total, _ = trajectory_cost(calls)
    return total