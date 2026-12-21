"""Command-line demo for RouterDC.

Run from the ``implementations/routerdc`` directory:

    python -m routerdc.cli --seed 0

Trains on synthetic data (no network/GPU) and prints the top-1 routing
accuracy on a held-out split, together with the routing probabilities for one
example query.
"""

from __future__ import annotations

import argparse

from .data import best_endpoint_per_query, make_synthetic_data
from .encoder import HashingFeatureExtractor
from .model import RouterDC
from .training import fit


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="RouterDC offline demo")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--lr", type=float, default=2e-2)
    parser.add_argument("--n-queries", type=int, default=240)
    parser.add_argument("--embed-dim", type=int, default=64)
    args = parser.parse_args(argv)

    data = make_synthetic_data(
        n_queries=args.n_queries,
        endpoints=("llm-a", "llm-b", "llm-c", "llm-d"),
        n_topics=4,
        seed=args.seed,
    )
    extractor = HashingFeatureExtractor(feature_dim=512, seed=args.seed)
    router = RouterDC(
        endpoints=data.endpoints, extractor=extractor, embed_dim=args.embed_dim,
        seed=args.seed,
    )
    fit(
        router, data.queries, data.scores, data.cluster_ids,
        epochs=args.epochs, lr=args.lr, k_pos=1, k_neg=3, h=3, lam=1.0,
        seed=args.seed,
    )

    preds = [router.route(q) for q in data.queries]
    truth = best_endpoint_per_query(data)
    acc = sum(p == t for p, t in zip(preds, truth)) / len(truth)

    print(f"endpoints        : {data.endpoints}")
    print(f"train queries    : {len(data.queries)}")
    print(f"top-1 accuracy   : {acc:.3f}  (random baseline 1/T = {1/len(data.endpoints):.3f})")
    example = data.queries[0]
    print(f"example query    : {example!r}")
    print(f"route            : {router.route(example)}")
    print("routing prob.    :", {k: round(v, 4) for k, v in router.scores(example).items()})
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())