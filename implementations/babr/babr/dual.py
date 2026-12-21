"""Dual-guided boundary search: the two-phase BABR procedure as pure functions.

All dataset/topology specifics are injected through ``backend`` (a namespace with
``fit_risk_predictors``, ``precompute_p``, ``train_dp``, ``simulate``, ``counts``,
``opt_stats``, ``admits``, ``cp_certificate``, ``tune_delta_split``).

* **Phase 1 (generate).**  The boundary scan runs on a *held-out part of D_fit*
  (out of fold) so the risk predictor is never scored on its own training rows.
  For a ladder of ``nu`` values, ``mu`` is bisected to the boundary where risk is
  just admissible, plus downward enrichment near the cheapest admitting visited
  point.  The visited dual set ``Lambda_BA`` is **frozen** here, before ``D_opt``
  is read at all.
* **Phase 2 (select).**  The frozen class is evaluated on ``D_opt`` with
  full-``D_fit`` policies, deduped by the hash of the ``D_opt`` action vector,
  admitted under the rule, and the cheapest admissible candidate is selected;
  Clopper–Pearson is then applied *once* on ``D_cert``; ``D_test`` is held for
  reporting only.
"""

from __future__ import annotations

import hashlib
import math
from typing import Callable, Dict, List, Tuple

import numpy as np


def mu_on_boundary(ev: Callable, nb: float, al: float, mb_hint: float,
                   expand: int, bisect: int):
    """Smallest ``mu_bar`` whose risk side is `<= alpha`, by bisection on the
    up-set ``{mu: risk_side <= alpha}``.  Returns ``(result_dict_or_None, flag)``
    with ``flag in {ok, floor, never, none}``."""
    r = ev(mb_hint, nb)
    if r is None:
        return None, "none"
    if r["risk"] <= al:                       # safe at the hint -> walk down
        hi = mb_hint
        lo = mb_hint
        found = False
        for _ in range(expand):
            lo /= 2.0
            rr = ev(lo, nb)
            if rr is None:
                break
            if rr["risk"] > al:
                found = True
                break
            hi = lo
        if not found:
            return ev(hi, nb), "floor"
    else:                                     # unsafe -> walk up until safe
        lo = mb_hint
        hi = None
        for _ in range(expand):
            cand = lo * 2.0
            rr = ev(cand, nb)
            if rr is None:
                break
            if rr["risk"] <= al:
                hi = cand
                break
            lo = cand
        if hi is None:
            return None, "never"
    for _ in range(bisect):
        mid = math.sqrt(lo * hi)
        rr = ev(mid, nb)
        if rr is None:
            break
        if rr["risk"] <= al:
            hi = mid
        else:
            lo = mid
    return ev(hi, nb), "ok"


def babr_generate(backend, frame_gen_tr, frame_gen_va, topo, al, H, KA, S,
                  LAM, RHO, RULE, cfg) -> Tuple[List[Tuple[float, float]], int]:
    """Phase 1 — boundary-adaptive generation on ``D_fit``, OUT-OF-FOLD.

    Returns ``(lambda_ba, n_gen_trains)``: the sorted frozen dual points and the
    number of DP trainings the search performed."""
    risk = backend.fit_risk_predictors(frame_gen_tr, topo)
    P_tr = backend.precompute_p(risk, frame_gen_tr)
    P_va = backend.precompute_p(risk, frame_gen_va)
    memo: Dict[Tuple[float, float], dict] = {}
    n = [0]

    def ev(mb, nb):
        k = (round(mb, 6), round(nb, 6))
        if k in memo:
            return memo[k]
        n[0] += 1
        pol = backend.train_dp(frame_gen_tr, topo, P_tr,
                               round(S * mb / al, 6), round(S * nb, 6), al, H)
        s = backend.simulate(frame_gen_va, pol, P_va)          # out-of-sample eval
        c = backend.counts(s)
        st = backend.opt_stats(c["M"], c["K"], c["n"], al, KA)
        r = None if st is None else {
            "mb": mb, "nb": nb,
            "risk": st["U"] + min(LAM * st["w_r"], RHO * al),
            "cov": st["L"],
            "cost": float(s["total_cost"].mean()),
            "admit": bool(backend.admits(RULE, st, al, KA)),
            "c": c, "pol": pol,
        }
        memo[k] = r
        return r

    hint = cfg["MU_START"]
    for nb in cfg["NUS"]:
        r, _ = mu_on_boundary(ev, nb, al, hint, cfg["EXPAND"], cfg["BISECT"])
        if r is not None:
            hint = r["mb"]
    adm = [r for r in memo.values() if r is not None and r["admit"]]
    if adm:
        best = min(adm, key=lambda r: r["cost"])
        for m in cfg["GUARD_MULTS"]:
            ev(best["mb"] * m, best["nb"])
    lambda_ba = sorted(memo.keys())
    return lambda_ba, n[0]


def babr_select(backend, lambda_ba, frames, P, topo, al, H, KA, S, RULE, DELTA) -> dict:
    """Phase 2 — evaluate the frozen class on ``D_opt``, dedup by action-vector
    hash, select the min-cost admissible policy, certify once on ``D_cert``."""
    cands = {}
    for (mb, nb) in lambda_ba:
        pol = backend.train_dp(frames["fit"], topo, P["fit"],
                               round(S * mb / al, 6), round(S * nb, 6), al, H)
        s = backend.simulate(frames["opt"], pol, P["opt"])
        ph = hashlib.md5("|".join(s["path"]).encode()).hexdigest()[:16]
        if ph in cands:
            continue
        c = backend.counts(s)
        st = backend.opt_stats(c["M"], c["K"], c["n"], al, KA)
        cands[ph] = {"mb": mb, "nb": nb, "pol": pol, "c": c,
                     "cost": float(s["total_cost"].mean()),
                     "admit": (st is not None and bool(backend.admits(RULE, st, al, KA))),
                     "st": st}
    n_distinct = len(cands)
    adm = [c for c in cands.values() if c["admit"]]
    base = {"n_frozen": len(lambda_ba), "n_distinct": n_distinct, "n_admitted": len(adm)}
    if not adm:
        return {**base, "selected": 0, "no_candidate": 1, "cert_pass": False}
    best = min(adm, key=lambda c: c["cost"])
    cc = backend.counts(backend.simulate(frames["cert"], best["pol"], P["cert"]))
    dr, dc = backend.tune_delta_split(best["c"], al, KA, DELTA)
    cp = backend.cp_certificate(cc, al, KA, dr, dc)
    stt = backend.simulate(frames["test"], best["pol"], P["test"])
    st = best["st"]
    return {**base, "selected": 1, "no_candidate": 0,
            "opt_cost": best["cost"], "mb_sel": round(best["mb"], 4),
            "nb_sel": round(best["nb"], 5),
            "opt_M": best["c"]["M"], "opt_K": best["c"]["K"], "opt_n": best["c"]["n"],
            "opt_U": st["U"], "opt_L": st["L"], "delta_r": dr, "delta_c": dc,
            "cert_M": cc["M"], "cert_K": cc["K"], "cert_n": cc["n"],
            "cert_U": round(cp["risk_upper"], 5), "cert_L": round(cp["coverage_lower"], 5),
            "cert_pass": bool(cp["cert_pass"]),
            "test_cost": float(stt["total_cost"].mean()),
            "test_cov": float(stt["A"].mean()),
            "test_risk": float(stt["W"].sum() / max(stt["A"].sum(), 1)),
            "selected_policy": best["pol"]}