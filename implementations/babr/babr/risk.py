"""Path-specific calibrated commit-risk predictors.

For each reachable state ``s`` (a path ending at model ``m``), ``p_s`` estimates
``P(model m wrong | legal path features F_s)``.  The predictors are a function of
``(D_fit, topology)`` alone, so they are fit once per seed and reused across the
whole ``(alpha, kappa, h)`` grid.
"""

from __future__ import annotations

from typing import Dict, Tuple

from .features import label_columns, legal_feats
from .models import CalLogit
from .topology import reachable_states
from .types import Frame, Topology


def fit_risk_predictors(frame_fit: Frame, topo: Topology) -> Dict[Tuple[str, ...], CalLogit]:
    out = {}
    for s in reachable_states(topo):
        out[s] = CalLogit(legal_feats(s)).fit(frame_fit, f"wrong_{s[-1]}")
    return out


def precompute_p(risk: Dict[Tuple[str, ...], CalLogit], frame: Frame) -> Dict[Tuple[str, ...], "np.ndarray"]:
    return {s: mdl.predict(frame) for s, mdl in risk.items()}


def expected_label_columns(topo: Topology) -> list:
    """Label columns the calibration frame must carry for this topology."""
    return [f"wrong_{m}" for m in sorted({s[-1] for s in reachable_states(topo)})]