"""Tests for synthetic.py (deterministic synthetic data) and offline.py (demo)."""

from structure_aware_uncertainty import (
    make_agent_patches,
    make_eval_patches,
    make_function_programs,
    run_demo,
)


def test_function_programs_deterministic_and_balanced():
    a = make_function_programs(seed=0)
    b = make_function_programs(seed=0)
    assert [p.source for p in a] == [p.source for p in b]

    bugs = sum(1 for p in a if p.label is False)
    oks = sum(1 for p in a if p.label is True)
    assert bugs == oks  # each template yields equal correct/buggy variants


def test_line_entropies_align_with_source():
    for p in make_function_programs(seed=1):
        assert len(p.line_entropies) == len(p.source.splitlines())
        assert all(isinstance(e, float) for row in p.line_entropies for e in row)


def test_patches_are_unlabelled_and_programs_labelled():
    assert all(p.label is None for p in make_agent_patches(seed=2))
    assert all(p.label is not None for p in make_eval_patches(seed=3))


def test_demo_runs_and_is_deterministic():
    r1 = run_demo(seed=0)
    r2 = run_demo(seed=0)
    assert r1.n_features == 29
    assert r1.train_auc == r2.train_auc
    assert r1.thresholds == r2.thresholds
    assert r1.precision == r2.precision
    # sensible diagnostic ranges
    assert 0.0 <= r1.train_auc <= 1.0
    assert 0.0 < r1.cloud_share < 1.0
    assert 0.0 <= r1.precision <= 1.0
    assert 0.0 <= r1.recall <= 1.0
    assert len(r1.decisions) == r1.n_eval


def test_demo_different_seed_differs():
    a = run_demo(seed=0)
    b = run_demo(seed=42)
    assert (a.train_auc, a.cloud_share) != (b.train_auc, b.cloud_share)