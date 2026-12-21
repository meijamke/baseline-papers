"""Certificate-aware admission rules.

Every selection rule reads the same ``D_opt`` candidate statistics
``(M, K, n, cost)`` — properties of the *policy*, not of the rule — and decides
which candidates are admissible.  Definitions (all on ``D_opt``)::

    r_hat = K/M           empirical selective risk
    q_hat = M/n           empirical coverage
    U = cp_upper(K, M, delta_r)   L = cp_lower(M, n, delta_c)
    w_r = U - r_hat >= 0           w_c = q_hat - L >= 0

The default ``widthcap`` rule admits a candidate when
``U + min(lam * w_r, rho * alpha) <= alpha`` and ``L >= kappa`` — a risk buffer
that scales with the uncertainty, capped relative to the target.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

from .certify import cp_lower, cp_upper, tune_delta_split

DELTA = 0.10
TOL = 1e-9

GAMMA_R, GAMMA_C = 0.02, 0.03      # fixed margins of the `empirical` reference rule


def opt_stats(M: int, K: int, n: int, alpha: float, kappa: float,
              delta: float = DELTA) -> Optional[dict]:
    """All ``D_opt`` quantities a rule can see.  ``M == 0`` (commits nowhere) is
    inadmissible and returns ``None``."""
    if M <= 0:
        return None
    dr, dc = tune_delta_split({"M": int(M), "K": int(K), "n": int(n)}, alpha, kappa, delta)
    r_hat = K / M
    q_hat = M / n
    U = cp_upper(int(K), int(M), dr)
    L = cp_lower(int(M), int(n), dc)
    w_r = max(U - r_hat, 0.0)
    w_c = max(q_hat - L, 0.0)
    return {"delta_r": dr, "delta_c": dc, "r_hat": r_hat, "q_hat": q_hat,
            "U": U, "L": L, "w_r": w_r, "w_c": w_c}


def parse(rule: str) -> Tuple[str, tuple]:
    p = rule.split(":")
    fam = p[0]
    if fam == "empirical":
        return ("empirical", ())
    if fam == "eps":
        return ("eps", (float(p[1]),))
    if fam == "epsrel":
        return ("epsrel", (float(p[1]),))
    if fam == "widthrisk":
        return ("widthrisk", (float(p[1]),))
    if fam == "widthboth":
        return ("widthboth", (float(p[1]), float(p[2])))
    if fam == "widthcap":
        return ("widthcap", (float(p[1]), float(p[2])))
    if fam == "tau":
        return ("tau", (float(p[1]),))
    if fam == "epstau":
        return ("epstau", (float(p[1]), float(p[2])))
    raise ValueError(f"unknown rule: {rule!r}")


def admits(rule: str, st: dict, alpha: float, kappa: float) -> bool:
    """Does this rule admit this candidate?  ``st`` is ``opt_stats(...)``."""
    fam, prm = parse(rule)
    if fam == "empirical":
        return st["r_hat"] <= alpha - GAMMA_R and st["q_hat"] >= kappa + GAMMA_C
    if fam in ("eps", "tau", "epstau"):
        e = prm[0] if fam == "eps" else (prm[0] if fam == "epstau" else 0.0)
        return st["U"] <= alpha - e and st["L"] >= kappa
    if fam == "epsrel":
        return st["U"] <= alpha * (1.0 - prm[0]) and st["L"] >= kappa
    if fam == "widthrisk":
        return st["U"] + prm[0] * st["w_r"] <= alpha and st["L"] >= kappa
    if fam == "widthboth":
        lr, lc = prm
        return (st["U"] + lr * st["w_r"] <= alpha) and (st["L"] - lc * st["w_c"] >= kappa)
    if fam == "widthcap":
        lam, rho = prm
        return (st["U"] + min(lam * st["w_r"], rho * alpha) <= alpha) and (st["L"] >= kappa)
    raise ValueError(rule)


def stats_for_all(cands, alpha: float, kappa: float) -> Dict[int, dict]:
    return {i: st for i, c in enumerate(cands)
            if (st := opt_stats(c["opt_M"], c["opt_K"], c["opt_n"], alpha, kappa)) is not None}


def select(rule: str, cands, alpha: float, kappa: float, sts: Optional[Dict[int, dict]] = None):
    """Minimum ``D_opt`` empirical cost among the admitted candidates (except
    ``tau``/``epstau``, which spend <= X extra cost for the largest CP slack).
    Returns ``(index_or_None, fail_reason, chosen_stats)``."""
    if sts is None:
        sts = stats_for_all(cands, alpha, kappa)
    fam, prm = parse(rule)
    ok = [i for i, st in sts.items() if admits(rule, st, alpha, kappa)]
    if not ok:
        return None, "no_candidate", None
    if fam in ("tau", "epstau"):
        t = prm[0] if fam == "tau" else prm[1]
        cmin = min(cands[i]["opt_cost"] for i in ok)
        near = [i for i in ok if cands[i]["opt_cost"] <= cmin * (1.0 + t)]
        best = max(near, key=lambda i: (alpha - sts[i]["U"], -cands[i]["opt_cost"]))
    else:
        best = min(ok, key=lambda i: cands[i]["opt_cost"])
    return best, "", sts[best]