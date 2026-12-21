"""Continuation-aware dual Bellman DP and the policy simulator.

For a fixed ``(topology, alpha, mu, nu, h)`` and pre-fit risk predictors, the
value recursion at a path-state ``s`` is (cf. the paper's dual Bellman)::

    V_s = min( Q_commit, Q_defer, min_j [ c_j + g_{s->j}(F_s) ] )
    Q_commit = mu * (p_s - alpha) - nu        # risk+coverage dual penalty
    Q_defer  = h                              # human deferral price

where ``g_{s->j}`` is a ridge regressor trained on ``D_fit`` to predict the child
value ``V_{s+j}`` from the **current-path** features ``F_s`` only — this is what
keeps the continuation value free of downstream signal.  Terminal states have no
successor and reduce to ``V_s = min(Q_commit, Q_defer)``.

The action tie-break is commit > cheaper escalation > pricier escalation >
defer, realized by column order plus ``argmin`` first-wins.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from .cost import COST
from .features import legal_feats
from .models import RidgeRegressor
from .topology import nodes_of, reachable_states, succ_by_cost
from .types import Frame, TopoPolicy, Topology


def train_dp(frame_fit: Frame, topo: Topology, Pfit: Dict[Tuple[str, ...], np.ndarray],
             mu: float, nu: float, alpha: float, h: float) -> TopoPolicy:
    """Backward DP on ``D_fit``.  ``Pfit`` = ``{state: p_s array over frame_fit}``."""
    V: Dict[Tuple[str, ...], np.ndarray] = {}
    cont: Dict[Tuple[Tuple[str, ...], str], RidgeRegressor] = {}
    Xcache: Dict[Tuple[str, ...], np.ndarray] = {}
    for s in reachable_states(topo):          # longest-first == reverse topological
        p = Pfit[s]
        q_commit = mu * (p - alpha) - nu
        succ = succ_by_cost(topo, s)
        if not succ:
            V[s] = np.minimum(q_commit, h)
            continue
        if s not in Xcache:
            Xcache[s] = frame_fit.matrix(legal_feats(s))
        Xs = Xcache[s]
        cols = [q_commit]
        for cs in succ:
            j = cs[-1]
            g = RidgeRegressor(alpha=1.0).fit(Xs, V[cs])
            cont[(s, j)] = g
            cols.append(COST[j] + g.predict(Xs))
        cols.append(np.full(len(frame_fit), h))
        V[s] = np.minimum.reduce(cols)
    return TopoPolicy(topo, mu, nu, alpha, h, cont)


def simulate(frame: Frame, policy: TopoPolicy, Psplit: Dict[Tuple[str, ...], np.ndarray]) -> dict:
    """Vectorized forward replay of a fitted policy.

    Cost is post-call: the start model is paid on entry, each escalation pays
    ``COST[j]``, defer pays ``h``, and commit pays nothing extra.  Returns a dict
    of per-row arrays including ``A`` (commit indicator), ``W`` (wrong-commit
    indicator), ``total_cost``, ``path`` and ``final_action``.
    """
    topo = policy.topo
    mu, nu, alpha, h = policy.mu, policy.nu, policy.alpha, policy.h
    start = topo.start
    n = len(frame)

    A = np.zeros(n, bool)
    W = np.zeros(n, bool)
    done = np.zeros(n, bool)
    cost = np.full(n, COST[start], float)
    commit_node = np.full(n, None, object)
    final_action = np.full(n, None, object)
    path_sig = np.full(n, None, object)
    call = {m: np.zeros(n, bool) for m in nodes_of(topo)}
    call[start][:] = True
    defer_human = np.zeros(n, bool)

    wrong = {m: frame[f"wrong_{m}"].astype(bool) for m in nodes_of(topo)}
    Xcache: Dict[Tuple[str, ...], np.ndarray] = {}

    states_forward = sorted(reachable_states(topo), key=lambda s: (len(s), s))
    at = {s: np.zeros(n, bool) for s in states_forward}
    at[(start,)][:] = True

    for s in states_forward:
        rows = at[s] & ~done
        if not rows.any():
            continue
        m = s[-1]
        p = Psplit[s]
        succ = succ_by_cost(topo, s)
        cols = [mu * (p - alpha) - nu]                       # 0 = commit
        labels = [("commit", m)]
        if succ:
            if s not in Xcache:
                Xcache[s] = frame.matrix(legal_feats(s))
            Xs = Xcache[s]
            for cs in succ:
                j = cs[-1]
                cols.append(COST[j] + policy.cont[(s, j)].predict(Xs))
                labels.append(("esc", j, cs))
        cols.append(np.full(n, h))                           # last = defer
        labels.append(("defer", m))
        Q = np.column_stack(cols)
        act = Q.argmin(axis=1)                               # first-wins tie-break

        for i_lab, lab in enumerate(labels):
            sel = rows & (act == i_lab)
            if not sel.any():
                continue
            if lab[0] == "commit":
                A[sel] = True
                W[sel] = wrong[m][sel]
                commit_node[sel] = m
                final_action[sel] = f"commit_{m}"
                path_sig[sel] = "->".join(s) + "->commit"
                done[sel] = True
            elif lab[0] == "defer":
                cost[sel] += h
                defer_human[sel] = True
                final_action[sel] = f"defer_{m}"
                path_sig[sel] = "->".join(s) + "->defer"
                done[sel] = True
            else:                                            # escalate
                _, j, cs = lab
                cost[sel] += COST[j]
                call[j][sel] = True
                at[cs][sel] = True

    assert bool(done.all()), f"{(~done).sum()} rows never terminated in {topo.name}"
    return {
        "qkey": frame["qkey"],
        "A": A, "W": W, "total_cost": cost,
        "commit_node": commit_node, "final_action": final_action,
        "path": path_sig, "defer_human": defer_human,
        **{f"call_{m}": call[m] for m in nodes_of(topo)},
    }


def outcome_metrics(sim: dict) -> dict:
    A, W = sim["A"], sim["W"]
    n = len(A)
    M = int(A.sum())
    K = int(W.sum())
    return {
        "n": n, "M": M, "K": K,
        "selective_risk": (K / M) if M > 0 else float("nan"),
        "coverage": M / n,
        "cost_mean": float(sim["total_cost"].mean()),
    }