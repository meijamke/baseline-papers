"""Tests for predict.py (LogisticRisk / RandomForestRisk / CombinedRisk)."""

from structure_aware_uncertainty import (
    CombinedRisk,
    LogisticRisk,
    RandomForestRisk,
    analyze,
    all_tokens,
    build_cell_stats,
    compute,
    make_function_programs,
    roc_auc,
)


def _features(programs, stats):
    return [
        compute(analyze(p.source, p.line_entropies), all_tokens(p.line_entropies), stats)
        for p in programs
    ]


def _split_fit_held(seed=0, variants=12):
    programs = make_function_programs(seed=seed, variants=variants)
    split = (2 * len(programs)) // 3
    fit, held = programs[:split], programs[split:]
    stats = build_cell_stats([analyze(p.source, p.line_entropies) for p in fit])
    X = _features(fit, stats)
    y = [0 if p.label else 1 for p in fit]
    Xh = _features(held, stats)
    yh = [0 if p.label else 1 for p in held]
    return X, y, Xh, yh


def test_roc_auc_perfect_and_random():
    assert roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert roc_auc([0, 1], [0.5, 0.5]) == 0.5


def test_logistic_learns_synthetic_signal():
    X, y, Xh, yh = _split_fit_held()
    m = LogisticRisk().fit(X, y)
    risks = m.predict_risk(Xh)
    assert all(0.0 <= r <= 1.0 for r in risks)
    assert roc_auc(yh, risks) > 0.6


def test_random_forest_learns_synthetic_signal():
    X, y, Xh, yh = _split_fit_held()
    m = RandomForestRisk(seed=1).fit(X, y)
    risks = m.predict_risk(Xh)
    assert all(0.0 <= r <= 1.0 for r in risks)
    assert roc_auc(yh, risks) > 0.6


def test_combined_beats_individual_or_is_strong():
    X, y, Xh, yh = _split_fit_held()
    combined = CombinedRisk().fit(X, y)
    auc = roc_auc(yh, combined.predict_risk(Xh))
    assert auc > 0.7


def test_random_forest_is_reproducible_with_seed():
    X, y, Xh, _yh = _split_fit_held()
    a = RandomForestRisk(seed=7).fit(X, y).predict_risk(Xh)
    b = RandomForestRisk(seed=7).fit(X, y).predict_risk(Xh)
    assert a == b
    c = RandomForestRisk(seed=8).fit(X, y).predict_risk(Xh)
    assert a != c


def test_combined_averages_components():
    X, y, Xh, _yh = _split_fit_held()
    lr = LogisticRisk().fit(X, y).predict_risk(Xh)
    rf = RandomForestRisk(seed=1).fit(X, y).predict_risk(Xh)
    combined = CombinedRisk(models=[LogisticRisk(), RandomForestRisk(seed=1)]).fit(X, y)
    cr = combined.predict_risk(Xh)
    for i in range(len(Xh)):
        assert abs(cr[i] - (lr[i] + rf[i]) / 2) < 1e-12