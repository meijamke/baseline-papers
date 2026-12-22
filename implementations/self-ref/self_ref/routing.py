"""Threshold sweep (§4.2 / Figure 2) and abstention ROC (§4.2 / Figure 3)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .confidence import ConfidenceProvider, confidence_score
from .models import Observation


def _confidences(
    observations: Sequence[Observation | str],
    provider: ConfidenceProvider,
) -> list[float]:
    out: list[float] = []
    for o in observations:
        obs = o if isinstance(o, Observation) else Observation(o, "")
        out.append(confidence_score(provider.confidence(obs)))
    return out


@dataclass(frozen=True)
class SweepPoint:
    threshold: float
    routing_rate: float
    n_local: int
    n_cloud: int
    n_total: int
    accuracy: float | None


def sweep_thresholds(
    observations: Sequence[Observation | str],
    candidates: Sequence[object],
    provider: ConfidenceProvider,
    thresholds: Sequence[float],
    *,
    local_correct: Sequence[bool] | None = None,
    cloud_correct: Sequence[bool] | None = None,
) -> list[SweepPoint]:
    """For each threshold, report the routing rate and selected-answer accuracy.

    ``routing_rate`` is the fraction of queries routed to the cloud model (the
    paper's Figure 2 x-axis).  ``accuracy`` is the fraction of *selected* answers
    that are correct and is reported only when ``local_correct``/``cloud_correct``
    are supplied (cloud answers are assumed correct in the synthetic corpus).
    """
    n = len(observations)
    if n == 0:
        raise ValueError("no observations to sweep")
    want_acc = local_correct is not None
    if want_acc:
        if cloud_correct is None or len(local_correct) != n or len(cloud_correct) != n:
            raise ValueError(
                "accuracy sweep requires local_correct and cloud_correct of length n"
            )
    scores = _confidences(observations, provider)
    points: list[SweepPoint] = []
    for t in thresholds:
        to_cloud = [s < t for s in scores]
        n_cloud = int(sum(to_cloud))
        accuracy: float | None = None
        if want_acc:
            correct = 0
            for i, routed_cloud in enumerate(to_cloud):
                correct += 1 if (cloud_correct[i] if routed_cloud else local_correct[i]) else 0
            accuracy = correct / n
        points.append(
            SweepPoint(
                threshold=t,
                routing_rate=n_cloud / n,
                n_local=n - n_cloud,
                n_cloud=n_cloud,
                n_total=n,
                accuracy=accuracy,
            )
        )
    return points


@dataclass(frozen=True)
class RocPoint:
    threshold: float
    tpr: float
    fpr: float
    n_kept: int
    n_abstained: int


def abstention_roc(
    observations: Sequence[Observation | str],
    provider: ConfidenceProvider,
    thresholds: Sequence[float],
    local_correct: Sequence[bool],
) -> list[RocPoint]:
    """TPR/FPR of *abstention* as a confidence threshold grows (Figure 3).

    A query is kept (served by the local model) iff ``confidence >= threshold``.
    ``tpr`` is the fraction of correct local answers kept, ``fpr`` the fraction
    of incorrect local answers kept.
    """
    n = len(observations)
    if n == 0:
        raise ValueError("no observations")
    if len(local_correct) != n:
        raise ValueError("local_correct must match observations")
    scores = _confidences(observations, provider)
    total_correct = int(sum(bool(x) for x in local_correct))
    total_incorrect = n - total_correct
    points: list[RocPoint] = []
    for t in thresholds:
        kept = [s >= t for s in scores]
        n_kept = int(sum(kept))
        kept_correct = sum(1 for i in range(n) if kept[i] and local_correct[i])
        tpr = kept_correct / total_correct if total_correct else 0.0
        fpr = (n_kept - kept_correct) / total_incorrect if total_incorrect else 0.0
        points.append(
            RocPoint(
                threshold=t,
                tpr=tpr,
                fpr=fpr,
                n_kept=n_kept,
                n_abstained=n - n_kept,
            )
        )
    return points