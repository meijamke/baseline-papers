"""Trajectory cost and the efficiency reward S_cost, per the paper.

``C(tau)`` "sums the inference cost of every Worker call ... at fixed reference
prices of Table 7 (USD per million tokens)" and **excludes the router's own
overhead**.  ``S_cost = 1 / (1 + C / C_ref)`` with a frozen ``C_ref``.
"""

from __future__ import annotations

from collections.abc import Iterable

from .workers import C_REF, worker_by_id


def call_cost(worker_id: str, input_tokens: int, output_tokens: int) -> float:
    """USD cost of a single worker call at fixed reference prices."""
    endpoint = worker_by_id(worker_id)
    if endpoint is None:
        raise ValueError(f"no fixed price for worker {worker_id!r}")
    return (
        int(input_tokens) * endpoint.input_price_per_1m
        + int(output_tokens) * endpoint.output_price_per_1m
    ) / 1_000_000.0


def trajectory_cost(
    calls: Iterable[tuple[str, int, int]],
) -> tuple[float, list[dict]]:
    """``(total_usd, per_call_details)`` for a trajectory's worker calls.

    Each item in ``calls`` is ``(worker_id, input_tokens, output_tokens)``.
    """
    details: list[dict] = []
    total = 0.0
    for worker_id, tin, tout in calls:
        usd = call_cost(worker_id, tin, tout)
        total += usd
        details.append(
            {"worker": worker_id, "in": int(tin), "out": int(tout), "usd": usd}
        )
    return total, details


def s_cost(cost_usd: float, reference: float = C_REF) -> float:
    """``1 / (1 + C / C_ref)``: monotone decreasing, in (0, 1].

    Refuses to invent a reference when none is given, mirroring the official
    guard ("S_cost needs a frozen positive C_ref").
    """
    if reference is None or reference <= 0:
        raise ValueError("S_cost needs a frozen positive C_ref; refusing to invent one")
    return 1.0 / (1.0 + float(cost_usd) / float(reference))