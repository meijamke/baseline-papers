"""BABR router: the end-to-end, offline, seeded facade.

``BABRRouter`` ties the pieces together into the two-phase procedure:

1. ``fit(calibration)`` partitions the pool into ``D_fit / D_opt / D_cert /
   D_test`` (seeded), fits the per-path commit-risk predictors, runs the
   boundary-adaptive dual search on a held-out part of ``D_fit`` (phase 1), then
   selects the min-cost admissible policy on ``D_opt`` and applies the
   Clopper–Pearson certificate once on ``D_cert`` (phase 2).
2. ``route(query)`` / ``route_many(queries)`` replay the fitted policy per step,
   returning ``commit`` / ``continue`` / ``defer`` steps and the final selected
   endpoint (or the human deferral).
3. ``evaluate(queries)`` replays the policy on *labeled* rows and reports
   trajectory cost, selective risk and automation coverage.

The policy is deterministic given the calibration frame and the seed; the only
randomness comes from the injected synthetic data / outcome, so the same seed +
same inputs reproduce the same decisions.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import dual as dual_core
from .bellman import simulate, train_dp
from .certify import counts, cp_certificate, tune_delta_split
from .cost import COST, human_deferral_cost
from .features import all_feature_columns
from .risk import fit_risk_predictors, precompute_p
from .rules import admits, opt_stats
from .synthetic import frame_from_queries
from .topology import escalation_costs, nodes_of, TOPOLOGIES
from .types import Frame, Query, RouteDecision, Step, Topology

LAM, RHO = 2.0, 0.2
DELTA = 0.10
RULE = "widthcap:2.0:0.2"

DEFAULT_SPLIT = {"fit": 0.30, "opt": 0.30, "cert": 0.30, "test": 0.10}

CFG = dict(NRUNG=25, MU_START=1.0, EXPAND=8, BISECT=6,
           GUARD_MULTS=[0.9, 0.8, 0.7, 0.6, 0.5], SUB=3)
CFG["NUS"] = [0.0] + list(np.geomspace(0.002, 4.0, CFG["NRUNG"] - 1))


def make_split(qkeys: Sequence[str], seed: int,
               split: Optional[Dict[str, float]] = None) -> Dict[str, List[str]]:
    """Deterministically partition ``qkeys`` into the four roles.  Depends on the
    seed alone, so every ``(alpha, kappa, h)`` cell of a seed shares one split."""
    rng = np.random.default_rng(seed)
    perm = list(qkeys)
    rng.shuffle(perm)
    n = len(perm)
    split = dict(split or DEFAULT_SPLIT)
    frac = sum(split.values())
    out: Dict[str, List[str]] = {}
    i = 0
    roles = list(split.keys())
    for r in roles[:-1]:
        k = min(int(round(split[r] / frac * n)), n - i)
        out[r] = perm[i:i + k]
        i += k
    out[roles[-1]] = perm[i:]
    return out


def _mask_for_qkeys(frame: Frame, qkeys: Sequence[str]) -> np.ndarray:
    sel = set(qkeys)
    qk = frame["qkey"]
    return np.array([q in sel for q in qk])


def subsplit_fit(frame_fit: Frame, seed: int, frac: float = 0.5) -> Tuple[Frame, Frame]:
    """Split ``D_fit`` into (gen_tr, gen_va) with a seed distinct from the pool
    split, so the generator's risk predictor is scored out-of-sample."""
    rng = np.random.default_rng(seed * 1000 + 7)
    idx = np.arange(len(frame_fit))
    rng.shuffle(idx)
    cut = int(frac * len(frame_fit))
    tr_idx = np.sort(idx[:cut])
    va_idx = np.sort(idx[cut:])
    mask_tr = np.zeros(len(frame_fit), dtype=bool)
    mask_va = np.zeros(len(frame_fit), dtype=bool)
    mask_tr[tr_idx] = True
    mask_va[va_idx] = True
    return frame_fit.where(mask_tr), frame_fit.where(mask_va)


class BABRRouter:
    """Boundary-Adaptive Bellman Router.

    ``alpha`` selective-risk target, ``kappa`` minimum automation coverage,
    ``h_ratio`` the human deferral multiplier ``m`` (``h = m * c_GPT``).
    """

    def __init__(self, alpha: float = 0.05, kappa: float = 0.5,
                 h_ratio: float = 1.0, topo: str | Topology = "T3_3B_14B_70B_GPT",
                 rule: str = RULE, delta: float = DELTA, seed: int = 0,
                 genfrac: float = 0.5, split: Optional[Dict[str, float]] = None,
                 dual_cfg: Optional[dict] = None):
        if not (0.0 < alpha < 1.0):
            raise ValueError("alpha must be in (0, 1)")
        if not (0.0 <= kappa <= 1.0):
            raise ValueError("kappa must be in [0, 1]")
        self.alpha = float(alpha)
        self.kappa = float(kappa)
        self.rule = rule
        self.delta = float(delta)
        self.seed = int(seed)
        self.genfrac = float(genfrac)
        self.split = dict(split) if split else DEFAULT_SPLIT
        self.cfg = dict(CFG)
        self.cfg.update(dual_cfg or {})
        self.topo = TOPOLOGIES[topo] if isinstance(topo, str) else topo
        self.models = nodes_of(self.topo)
        self.c_gpt = COST["GPT"]
        self.h = human_deferral_cost(self.c_gpt, h_ratio)
        self.h_ratio = float(h_ratio)
        self.policy_ = None
        self.risk_ = None
        self.result_ = None

    # -- backend namespace for the dual core --------------------------------
    def _backend(self) -> SimpleNamespace:
        return SimpleNamespace(
            fit_risk_predictors=fit_risk_predictors,
            precompute_p=precompute_p,
            train_dp=train_dp,
            simulate=simulate,
            counts=counts,
            opt_stats=opt_stats,
            admits=admits,
            cp_certificate=cp_certificate,
            tune_delta_split=tune_delta_split,
        )

    # -- offline fitting ----------------------------------------------------
    def fit(self, calibration) -> "BABRRouter":
        frame = calibration if isinstance(calibration, Frame) else frame_from_queries(calibration, self.models)
        topo = self.topo
        qkeys = [str(q) for q in frame["qkey"]]
        if len(set(qkeys)) != len(qkeys):
            raise ValueError("calibration query ids must be unique")
        split = make_split(qkeys, self.seed, self.split)
        frames = {r: frame.where(_mask_for_qkeys(frame, split[r])) for r in split}
        for r, fr in frames.items():
            if len(fr) == 0:
                raise ValueError(f"split role {r!r} is empty; increase the calibration size")

        backend = self._backend()
        risk = fit_risk_predictors(frames["fit"], topo)
        P = {r: precompute_p(risk, frames[r]) for r in frames}
        gen_tr, gen_va = subsplit_fit(frames["fit"], self.seed, self.genfrac)

        S = max(escalation_costs(topo) + [self.h])
        lambda_ba, n_gen = dual_core.babr_generate(
            backend, gen_tr, gen_va, topo, self.alpha, self.h, self.kappa, S,
            LAM, RHO, self.rule, self.cfg)
        res = dual_core.babr_select(
            backend, lambda_ba, frames, P, topo, self.alpha, self.h, self.kappa,
            S, self.rule, self.delta)

        self.risk_ = risk
        self.policy_ = res.get("selected_policy")
        self.result_ = res
        self.result_["n_gen_trains"] = n_gen
        self.result_["S"] = S
        return self

    # -- inference ----------------------------------------------------------
    def route(self, query: Query) -> RouteDecision:
        return self.route_many([query])[0]

    def route_many(self, queries: Sequence[Query]) -> List[RouteDecision]:
        if self.policy_ is None:
            raise RuntimeError("call fit() before route()")
        frame = frame_from_queries(list(queries), self.models)
        P = precompute_p(self.risk_, frame)
        sim = simulate(frame, self.policy_, P)
        out = []
        for i in range(len(frame)):
            path = str(sim["path"][i])
            steps, terminal, last_model = self._steps_from_path(path)
            selected = last_model if terminal == "commit" else "human"
            out.append(RouteDecision(
                query_id=str(sim["qkey"][i]),
                steps=tuple(steps),
                final_action=str(sim["final_action"][i]),
                selected_endpoint=selected,
                committed=bool(sim["A"][i]),
                trajectory_cost=float(sim["total_cost"][i]),
                path=path,
            ))
        return out

    @staticmethod
    def _steps_from_path(path: str) -> Tuple[List[Step], str, str]:
        tokens = path.split("->")
        terminal = tokens[-1]
        models = tokens[:-1]
        steps: List[Step] = []
        for m in models[1:]:
            steps.append(Step("continue", m))
        last_model = models[-1]
        if terminal == "commit":
            steps.append(Step("commit", last_model))
        else:
            steps.append(Step("defer", "human"))
        return steps, terminal, last_model

    # -- evaluation ---------------------------------------------------------
    def evaluate(self, rows) -> dict:
        """Replay the fitted policy on *labeled* rows; report cost, selective
        risk and automation coverage.  Accepts a ``Frame`` or a list of labeled
        ``Query`` observations.  Deterministic given the inputs."""
        if self.policy_ is None:
            raise RuntimeError("call fit() before evaluate()")
        frame = rows if isinstance(rows, Frame) else frame_from_queries(list(rows), self.models)
        P = precompute_p(self.risk_, frame)
        sim = simulate(frame, self.policy_, P)
        A, W = sim["A"], sim["W"]
        n = len(A)
        M = int(A.sum())
        K = int(W.sum())
        return {
            "n": n, "M": M, "K": K,
            "selective_risk": (K / M) if M > 0 else float("nan"),
            "coverage": M / n,
            "cost_mean": float(sim["total_cost"].mean()),
            "total_cost": float(sim["total_cost"].sum()),
        }