"""Task reward and the cost-aware combined reward.

``r_task in {1, 0, -1}`` (valid & correct / valid & incorrect /
terminal-invalid); the paper reports per-dataset accuracy from these binary
outcomes.  A second, separately-normalized efficiency component
``S_cost = 1 / (1 + C / C_ref)`` is mixed with weight ``alpha``, giving one
policy a family of accuracy--cost operating points.
"""

from __future__ import annotations

from .cost import s_cost
from .workers import C_REF

# Terminal-invalid, valid & incorrect, valid & correct.
TASK_INVALID = -1
TASK_INCORRECT = 0
TASK_CORRECT = 1


def combined_reward(task_reward: int, cost_usd: float, alpha: float = 0.0) -> float:
    """``r = r_task + alpha * S_cost``.

    ``alpha = 0`` is the task-reward-only operating point behind the reported
    accuracies; the official repo additionally ships ``alpha`` in
    {0.1, 0.3, 0.5} for the cost-aware variants.
    """
    if task_reward not in (TASK_INVALID, TASK_INCORRECT, TASK_CORRECT):
        raise ValueError(f"r_task must be in {{1,0,-1}}, got {task_reward!r}")
    return float(task_reward) + float(alpha) * s_cost(cost_usd, C_REF)