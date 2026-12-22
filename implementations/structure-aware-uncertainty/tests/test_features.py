"""Tests for features.py (the 29 structure-aware features)."""

import math

from structure_aware_uncertainty import (
    FEATURE_NAMES,
    analyze,
    axis_features,
    build_cell_stats,
    cell_features,
    compute,
    global_features,
)


def test_feature_vector_has_29_entries():
    assert len(FEATURE_NAMES) == 29
    assert FEATURE_NAMES[:8][0] == "global_mean"
    assert "log_cell_count" in FEATURE_NAMES
    assert "p90_rdepth_max" == FEATURE_NAMES[-1]


def test_global_features_known_values():
    tokens = [1.0, 2.0, 3.0, 4.0]
    f = global_features(tokens)
    assert f[0] == 2.5  # mean
    assert abs(f[3] - 2.5) < 1e-12  # median
    assert f[1] > 0  # std
    assert f[7] == math.log1p(4)  # log token count
    assert f[5] == 0.5  # two of four tokens > 2


def test_global_features_empty_is_all_zero():
    assert global_features([]) == [0.0] * 8


def test_compute_returns_29_with_valid_ranges():
    src = "def f(x):\n    if x > 0:\n        return x\n    return -x\n"
    line_ent = [[0.1, 0.2], [0.9, 1.3], [0.3], [0.4]]
    records = analyze(src, line_ent)
    stats = build_cell_stats([records])
    tokens = [e for row in line_ent for e in row]
    f = compute(records, tokens, stats)
    assert len(f) == 29
    assert all(isinstance(v, float) for v in f)
    # the eight cell *percentile* features are in [0, 1]; log_cell_count >= 0
    assert all(0.0 <= v <= 1.0 for v in f[8:16])
    assert f[16] >= 0.0


def test_cell_features_top1_is_max_of_percentiles():
    # Two cells; one should dominate the top-1 percentile summary.
    src = "def g():\n    return 1\n"
    records = analyze(src, [[0.1], [3.0]])
    stats = build_cell_stats([records])
    cell = cell_features(records, stats)
    assert len(cell) == 9
    assert cell[0] >= cell[4]  # top-1 mean >= overall mean


def test_axis_features_have_12_entries():
    src = "def g(x):\n    if x:\n        return 1\n    return 0\n"
    records = analyze(src, [[0.1], [2.0], [0.2], [0.3]])
    stats = build_cell_stats([records])
    ax = axis_features(records, stats)
    assert len(ax) == 12


def test_features_are_deterministic_and_repeatable():
    programs = [
        "def f(x):\n    if x > 0:\n        return x\n    return -x\n",
        "def g(v):\n    total = 0\n    for i in v:\n        total += i\n    return total\n",
    ]
    entropies = [
        [[0.1], [1.3], [0.2], [0.3]],
        [[0.1], [0.2], [0.3], [0.4], [0.5]],
    ]
    recs = [analyze(s, e) for s, e in zip(programs, entropies)]
    stats = build_cell_stats(recs)
    toks = [[e for row in e_row for e in row] for e_row in entropies]
    f1 = [compute(r, t, stats) for r, t in zip(recs, toks)]
    f2 = [compute(r, t, stats) for r, t in zip(recs, toks)]
    assert f1 == f2