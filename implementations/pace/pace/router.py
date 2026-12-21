"""The PACE router: three-level cascade + joint path-filler control.

This is the deployable heuristic policy of arXiv 2609.10372 (Section III-B/C/D)
assembled from the exact numeric rules in Eq. (1)-(10).  It contains **no
learned parameters** — the paper states "no parameters are fitted offline" —
so the routing logic itself is fully deterministic.  Randomness only enters
through the *inputs* (the score provider and any synthetic signal generator),
which the README documents as the offline fidelity boundary.
"""

from __future__ import annotations

from .filler import FillerController
from .latency import path_latency, perceived_latency, ptfr
from .load import LoadMonitor
from .thresholds import ThresholdController
from .types import Endpoint, Level, RequestSignal, RoutingDecision, Thresholds


class PaceRouter:
    """Stateful per-deployment router; one instance serves one request stream."""

    def __init__(
        self,
        *,
        load: LoadMonitor | None = None,
        thresholds: ThresholdController | None = None,
        filler: FillerController | None = None,
    ) -> None:
        self.load = load or LoadMonitor()
        self.thresholds = thresholds or ThresholdController()
        self.filler = filler or FillerController()

    def route(
        self,
        request: RequestSignal,
        endpoints: tuple[Endpoint, ...] | list[Endpoint],
        *,
        now: float | None = None,
    ) -> RoutingDecision:
        if not endpoints:
            raise ValueError("at least one candidate endpoint is required")

        # 1. observe the arrival and derive the load index lambda (Eq. (6)).
        if now is not None:
            self.load.observe_arrival(now)
        lam = self.load.load_index(now)

        # 2. thresholds from lambda (Eq. (7)/(8)), gated adaptive/static.
        decision_time = now if now is not None else self.load.last_now
        th = self.thresholds.current(decision_time, lam)

        # 3. three-level cascade decision.
        level = self._cascade(request, th)
        endpoint = self._select(endpoints, level)

        ttft_hat = self.load.ttft_hat
        elapsed = request.elapsed_s

        # 4. filler: the launch flag (Eq. (9)) is decided *before* the path
        #    is known, from the P(inst) prior over past decisions.
        s = self.filler.launch()
        budget = self.filler.budget(ttft_hat, elapsed) if s else 0.0
        instant = level in (Level.CACHE, Level.RETRIEVAL)
        shown = s and (level is Level.LLM)
        self.filler.record_path(instant)

        # 5. latency (Eq. (1)/(2)) with the L2 path using the online TTFT-hat.
        t_path = path_latency(level, endpoint.latency_s if endpoint else 0.0, ttft_hat)
        t_i = ptfr(elapsed, t_path)
        if shown:
            t_f = self.filler.model.first_frame_time(budget)
            if t_f is None:
                t_f = elapsed  # canned placeholder emitted instantly
            pl = perceived_latency(True, t_f, t_i)
        else:
            pl = perceived_latency(False, 0.0, t_i)

        return RoutingDecision(
            level=level,
            endpoint=endpoint.name if endpoint else None,
            filler_launched=s,
            filler_shown=shown,
            waiting_budget_s=budget,
            ptfr_s=t_i,
            perceived_latency_s=pl,
            load_index=lam,
            inst_prob=self.filler.inst_prob,
            thresholds=th,
        )

    @staticmethod
    def _cascade(request: RequestSignal, th: Thresholds) -> Level:
        if request.cache_score >= th.cache:
            return Level.CACHE
        if request.retrieval_score >= th.direct:
            return Level.RETRIEVAL
        return Level.LLM

    @staticmethod
    def _select(endpoints, level: Level) -> Endpoint | None:
        for endpoint in endpoints:
            if endpoint.level is level:
                return endpoint
        return None
