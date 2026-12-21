"""Offline command-line demo of the PACE router (arXiv 2609.10372).

Run from ``implementations/pace`` with ``python -m pace.cli``.  It wires the
router to the synthetic endpoints and score provider, feeds a small stream of
requests under a drifting load, and prints one decision per request.  No
network, model or GPU is used.
"""

from __future__ import annotations

import random

from .cache import LexicalVolatilityClassifier, SemanticCache
from .data import default_endpoints, make_synthetic_request
from .filler import ConstantFiller, FillerController
from .load import LoadMonitor
from .router import PaceRouter
from .thresholds import ThresholdController


def main() -> None:
    endpoints = default_endpoints()
    load = LoadMonitor()
    thresholds = ThresholdController()
    filler = FillerController(model=ConstantFiller(t_f=0.4))
    router = PaceRouter(load=load, thresholds=thresholds, filler=filler)

    cache = SemanticCache(classifier=LexicalVolatilityClassifier())

    rng = random.Random(0)
    print(f"{'query score':>12} {'cache':>7} {'retr':>6} {'lambda':>6} "
          f"{'gate':>8} {'level':>9} {'endpoint':>14} {'filler':>6} {'B(s)':>5} {'PTFR':>6} {'PL':>6}")
    for step in range(12):
        request = make_synthetic_request(rng, elapsed_s=0.05)
        now = float(step * 30.0)
        if step >= 2 and step % 3 == 0:
            load.observe_ttft(3.5)  # a slow L2 completion raises the load index
        decision = router.route(request, endpoints, now=now)
        print(
            f"{request.query[:30]:>12} {request.cache_score:>7.3f} {request.retrieval_score:>6.3f} "
            f"{decision.load_index:>6.3f} {decision.thresholds.mode:>8} "
            f"{str(decision.level.value):>9} {str(decision.endpoint):>14} "
            f"{'yes' if decision.filler_shown else 'no':>6} {decision.waiting_budget_s:>5.2f} "
            f"{decision.ptfr_s:>6.2f} {decision.perceived_latency_s:>6.2f}"
        )

    # volatility-aware admission demo
    cache.store("current prices of the sedan", "the sedan is 21,000 USD", now=0.0)
    print("\ncache store/lookup (Eq. (11)):")
    print("  volatile classify:", cache.classifier.classify("current prices of the sedan"))
    entry, score = cache.lookup("what are today's prices", now=60.0)
    print("  hit:", entry is not None, "score:", round(score, 3))


if __name__ == "__main__":
    main()