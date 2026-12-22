"""三层拓扑（topology.py）的单测。"""

import pytest

from feasibility_condition import (
    Workload,
    ForwardTier,
    TierTopology,
    make_default_topology,
    DiagonalROC,
    PerfectROC,
    BinormalROC,
    kappa_floor,
    kappa_ceil,
)


@pytest.fixture
def topo() -> TierTopology:
    return make_default_topology()


def test_default_topology_structure(topo):
    names = [t.name for t in topo.forward_tiers]
    assert names == ["local", "edge", "regional"]
    # 前向层准确率递增（论文：越靠近数据中台越强）
    accs = [t.accuracy for t in topo.forward_tiers]
    assert accs == sorted(accs)
    assert topo.backstop_error == 0.05
    assert topo.escalation_cost == 1.0
    assert topo.delta == 0.02


def test_seam_kappa(topo):
    # κ_i = c_L_i / c_D
    for t in topo.forward_tiers:
        assert topo.kappa(t) == pytest.approx(t.local_cost / topo.escalation_cost)


def test_seam_workload_valid(topo):
    for t in topo.forward_tiers:
        w = topo.workload(t)
        assert isinstance(w, Workload)
        # 非退化区：δ < (1-q)-u
        assert w.delta < w.gap


def test_seam_thresholds_match_condition(topo):
    for t in topo.forward_tiers:
        w = topo.workload(t)
        floor, ceil = topo.seam_thresholds(t)
        assert floor == pytest.approx(kappa_floor(w))
        assert ceil == pytest.approx(kappa_ceil(w))


def test_chain_feasibility_diagonal(topo):
    # 对角（最弱）信号：只有 local（κ 低于其 floor）可行，edge/regional 不可行
    verdicts = topo.chain_feasibility(DiagonalROC())
    by_name = {v.tier.name: v.feasible for v in verdicts}
    assert by_name["local"] is True
    assert by_name["edge"] is False
    assert by_name["regional"] is False
    assert topo.chain_feasible(DiagonalROC()) is False


def test_chain_feasibility_strong_signal(topo):
    # 强信号下三层都应可行（各 seam 的 κ 均低于其 ceil）
    verdicts = topo.chain_feasibility(BinormalROC(a=4.0))
    for v in verdicts:
        assert v.feasible is True, v.tier.name
    assert topo.chain_feasible(BinormalROC(a=4.0)) is True


def test_chain_boundary_binding_is_local(topo):
    rows = topo.chain_boundary([0.0, 1.0, 2.0, 3.0])
    # 绑定 seam 是准确率最低（可行区最小）的 local
    assert all(r[2] == "local" for r in rows)
    # 边界随信号质量单调递增
    kb = [r[1] for r in rows]
    assert all(a < b for a, b in zip(kb, kb[1:]))


def test_chain_boundary_within_seam_ceil(topo):
    # 链边界不能超过绑定 seam（local）的完美信号上界
    local = topo.forward_tiers[0]
    ceil_local = kappa_ceil(topo.workload(local))
    for _, kb, _ in topo.chain_boundary([0.0, 1.0, 2.0, 3.0, 5.0]):
        assert kb <= ceil_local + 1e-6


def test_threshold_routing_accepts():
    assert TierTopology.accepts(0.7, 0.5) is True
    assert TierTopology.accepts(0.4, 0.5) is False
    assert TierTopology.accepts(0.5, 0.5) is True  # 边界：≥ 接受


def test_topology_validation_rejects_duplicate_names():
    with pytest.raises(ValueError):
        TierTopology(
            forward_tiers=(
                ForwardTier(name="local", accuracy=0.6, local_cost=0.05),
                ForwardTier(name="local", accuracy=0.7, local_cost=0.2),
            ),
            backstop_error=0.05,
            escalation_cost=1.0,
            delta=0.02,
        )