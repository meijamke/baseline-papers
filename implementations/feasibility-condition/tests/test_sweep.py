"""参数扫描（sweep.py）的单测。"""

import pytest

from feasibility_condition import (
    Workload,
    kappa_floor,
    kappa_ceil,
    feasible_under_signal,
    sweep_kappa,
    boundary_curve,
    feasible_grid,
)


@pytest.fixture
def worked() -> Workload:
    return Workload(q=0.6, u=0.05, delta=0.02)


def test_sweep_kappa_regimes(worked):
    kappas = [0.01, 0.03, 0.057, 0.15, 0.4, 0.65, 0.8]
    rows = sweep_kappa(worked, kappas)
    assert [r.kappa for r in rows] == kappas
    labels = [r.regime for r in rows]
    assert labels == [
        "unconditional",
        "unconditional",
        "unconditional",
        "conditional",
        "conditional",
        "conditional",
        "impossible",
    ]
    for r in rows:
        assert r.floor == pytest.approx(kappa_floor(worked))
        assert r.ceil == pytest.approx(kappa_ceil(worked))


def test_sweep_kappa_flag_consistency(worked):
    for r in sweep_kappa(worked, [0.01, 0.3, 0.9]):
        assert r.feasible_floor == (r.kappa < r.floor)
        assert r.feasible_perfect == (r.kappa < r.ceil)


def test_boundary_curve_monotone_and_endpoints(worked):
    signal_scan = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]
    curve = boundary_curve(worked, signal_scan)
    kb = [p.kappa_boundary for p in curve]
    assert all(a < b for a, b in zip(kb, kb[1:]))  # 严格递增（信号越强 → 边界越高）
    assert kb[0] == pytest.approx(kappa_floor(worked), abs=2e-3)  # a=0 → 对角 → floor
    assert kb[-1] < kappa_ceil(worked)  # 有限 a 尚未到完美上界


def test_feasible_grid_shape_and_consistency(worked):
    kappas = [0.05, 0.2, 0.4, 0.6]
    a_scan = [0.0, 1.0, 2.0]
    grid = feasible_grid(worked, kappas, a_scan)
    assert grid.signal_qualities == tuple(a_scan)
    assert grid.kappas == tuple(kappas)
    assert len(grid.mask) == len(a_scan)
    for j, a in enumerate(a_scan):
        for i, k in enumerate(kappas):
            assert grid.mask[j][i] == feasible_under_signal(worked, k, a)


def test_feasible_grid_monotone(worked):
    kappas = [0.05, 0.2, 0.4, 0.6, 0.8]
    a_scan = [0.0, 1.0, 2.0, 3.0]
    grid = feasible_grid(worked, kappas, a_scan)
    # 固定信号，κ 越大越不可行：每行从左到右非增（True→False 只可能单调变 False）
    for row in grid.mask:
        assert all(row[i] >= row[i + 1] for i in range(len(row) - 1))
    # 固定 κ，信号越强越可行：每列从上到下非减
    for i in range(len(kappas)):
        col = [grid.mask[j][i] for j in range(len(a_scan))]
        assert all(col[j] <= col[j + 1] for j in range(len(col) - 1))