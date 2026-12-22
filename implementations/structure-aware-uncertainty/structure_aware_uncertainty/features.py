"""29 structure-aware features (paper Section IV-C / Figure 6 / Table VIII).

Three feature blocks, in the paper's order:

1. **Global metrics — 8** (over the whole generated token stream, RQ1):
   mean, std, min, median, fraction of tokens with ``H > 1``, fraction with
   ``H > 2``, token count, log token count.

2. **Cell percentile summaries — 9** (RQ2): each *type-and-depth cell*
   (lines sharing the same statement type, depth bin, and reverse-depth bin)
   contributes the mean of its ``Line P90`` values; that mean is mapped to a
   percentile via the training-data CDF of the same cell. Across all cells of
   the program: top-1/3/5/10 means, overall mean, P75, P90, share of cells at
   or above the 90th percentile, and log cell count.

3. **Axis-wise summaries — 12** (RQ2): ``Line P50`` and ``Line P90`` are each
   normalised by the cell-specific CDF (line → percentile), averaged within
   each cell, grouped along each of the three axes (statement type, depth,
   reverse depth), and each group is reduced to a mean and a maximum
   (2 quantiles × 3 axes × 2 summaries).
"""

from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

from .structure import LineRecord
from .util import frac_above, log1p_nonneg, mean, median, pstdev, quantile, top_k_mean

CellKey = Tuple[str, int, int]


def global_features(all_tokens: Sequence[float]) -> List[float]:
    """The 8 program-wide global metrics (block 1)."""
    t = list(all_tokens)
    n = len(t)
    if n == 0:
        return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    return [
        mean(t),
        pstdev(t),
        min(t),
        median(t),
        frac_above(t, 1.0),
        frac_above(t, 2.0),
        float(n),
        log1p_nonneg(float(n)),
    ]


@dataclass
class CellStats:
    """Training-data CDF reference per type-and-depth cell.

    Built once per model from the training programs, then frozen for scoring
    (the Leave-One-Benchmark-Out protocol fits these on the source benchmarks).
    """

    # cell -> sorted list of per-program cell-mean Line P90 (for block 2).
    cell_p90_means: Dict[CellKey, List[float]] = field(default_factory=dict)
    # cell -> sorted list of per-line P50 values (for block 3, P50).
    cell_line_p50: Dict[CellKey, List[float]] = field(default_factory=dict)
    # cell -> sorted list of per-line P90 values (for block 3, P90).
    cell_line_p90: Dict[CellKey, List[float]] = field(default_factory=dict)

    def cdf(self, which: str, key: CellKey, value: float) -> float:
        """Empirical CDF ``P(X <= value)`` over the stored reference for ``key``."""
        refs = getattr(self, which).get(key, ())
        if not refs:
            return 0.0
        return bisect_right(refs, value) / len(refs)


def build_cell_stats(analyses: Sequence[Sequence[LineRecord]]) -> CellStats:
    """Build the per-cell CDF reference from a set of program analyses."""
    p90_means: Dict[CellKey, List[float]] = defaultdict(list)
    line_p50: Dict[CellKey, List[float]] = defaultdict(list)
    line_p90: Dict[CellKey, List[float]] = defaultdict(list)

    for records in analyses:
        by_cell: Dict[CellKey, List[LineRecord]] = defaultdict(list)
        for r in records:
            by_cell[r.cell_key].append(r)
        for key, rs in by_cell.items():
            p90_means[key].append(mean([r.p90 for r in rs]))
            for r in rs:
                line_p50[key].append(r.median)
                line_p90[key].append(r.p90)

    return CellStats(
        cell_p90_means={k: sorted(v) for k, v in p90_means.items()},
        cell_line_p50={k: sorted(v) for k, v in line_p50.items()},
        cell_line_p90={k: sorted(v) for k, v in line_p90.items()},
    )


def _group_by_cell(records: Sequence[LineRecord]) -> Dict[CellKey, List[LineRecord]]:
    groups: Dict[CellKey, List[LineRecord]] = defaultdict(list)
    for r in records:
        groups[r.cell_key].append(r)
    return groups


def cell_features(records: Sequence[LineRecord], stats: CellStats) -> List[float]:
    """The 9 cell percentile summaries (block 2)."""
    groups = _group_by_cell(records)
    percents: List[float] = []
    for key, rs in groups.items():
        cell_p90 = mean([r.p90 for r in rs])
        percents.append(stats.cdf("cell_p90_means", key, cell_p90))
    n = len(percents)
    share_ge_p90 = (sum(1 for p in percents if p >= 0.90) / n) if n else 0.0
    return [
        top_k_mean(percents, 1),
        top_k_mean(percents, 3),
        top_k_mean(percents, 5),
        top_k_mean(percents, 10),
        mean(percents),
        quantile(percents, 0.75),
        quantile(percents, 0.90),
        share_ge_p90,
        log1p_nonneg(float(n)),
    ]


def axis_features(records: Sequence[LineRecord], stats: CellStats) -> List[float]:
    """The 12 axis-wise summaries (block 3): 2 quantiles × 3 axes × 2 summaries."""
    groups = _group_by_cell(records)

    # (cell_key, p50_normalised_cell_mean, p90_normalised_cell_mean)
    cell_norms: List[Tuple[CellKey, float, float]] = []
    for key, rs in groups.items():
        p50_norm = mean([stats.cdf("cell_line_p50", key, r.median) for r in rs])
        p90_norm = mean([stats.cdf("cell_line_p90", key, r.p90) for r in rs])
        cell_norms.append((key, p50_norm, p90_norm))

    axis_index = {0: lambda k: k[0], 1: lambda k: k[1], 2: lambda k: k[2]}
    out: List[float] = []
    for q_idx in (1, 2):  # 1 -> P50, 2 -> P90
        for axis in (0, 1, 2):
            by_cat: Dict[object, List[float]] = defaultdict(list)
            for key, p50_norm, p90_norm in cell_norms:
                cat = axis_index[axis](key)
                by_cat[cat].append(p50_norm if q_idx == 1 else p90_norm)
            cat_means = [mean(v) for v in by_cat.values()]
            if not cat_means:
                out.append(0.0)
                out.append(0.0)
                continue
            out.append(mean(cat_means))   # mean over categories of within-category mean
            out.append(max(cat_means))    # max over categories of within-category mean
    return out


FEATURE_NAMES: List[str] = (
    [  # 8 global
        "global_mean", "global_std", "global_min", "global_median",
        "frac_entropy_gt_1", "frac_entropy_gt_2", "token_count", "log_token_count",
    ]
    + [  # 9 cell percentile
        "cell_top1_pct", "cell_top3_pct", "cell_top5_pct", "cell_top10_pct",
        "cell_mean_pct", "cell_p75_pct", "cell_p90_pct", "cell_share_ge_p90",
        "log_cell_count",
    ]
    + [  # 12 axis-wise
        f"{q}_{axis}_{summary}"
        for q in ("p50", "p90")
        for axis in ("type", "depth", "rdepth")
        for summary in ("mean", "max")
    ]
)


def compute(
    records: Sequence[LineRecord],
    all_tokens: Sequence[float],
    stats: CellStats,
) -> List[float]:
    """Compute the full 29-feature vector for one program."""
    return global_features(all_tokens) + cell_features(records, stats) + axis_features(records, stats)