import numpy as np

from babr import COST, make_calibration, make_chain_topology, simulate, train_dp


def _frame(n=3):
    # full synthetic frame (all DEFAULT_MODELS columns); extra columns are ignored
    return make_calibration(n, seed=0)


def test_terminal_commit_vs_defer():
    topo = make_chain_topology(["3B"])
    frame = _frame(3)
    Pfit = {("3B",): np.array([0.9, 0.1, 0.5])}
    pol = train_dp(frame, topo, Pfit, mu=10.0, nu=0.0, alpha=0.5, h=2.0)
    sim = simulate(frame, pol, Pfit)
    assert list(sim["final_action"]) == ["defer_3B", "commit_3B", "commit_3B"]


def test_commit_at_start_when_cheap():
    topo = make_chain_topology(["3B", "14B"])
    frame = _frame(3)
    Pfit = {("3B",): np.zeros(3), ("3B", "14B"): np.zeros(3)}
    pol = train_dp(frame, topo, Pfit, mu=0.0, nu=0.0, alpha=0.5, h=100.0)
    sim = simulate(frame, pol, Pfit)
    assert list(sim["final_action"]) == ["commit_3B"] * 3
    assert list(sim["path"]) == ["3B->commit"] * 3
    assert np.allclose(sim["total_cost"], COST["3B"])


def test_continue_then_commit():
    topo = make_chain_topology(["3B", "14B"])
    frame = _frame(3)
    Pfit = {("3B",): np.full(3, 0.9), ("3B", "14B"): np.full(3, 0.1)}
    pol = train_dp(frame, topo, Pfit, mu=100.0, nu=0.0, alpha=0.5, h=1000.0)
    sim = simulate(frame, pol, Pfit)
    assert list(sim["final_action"]) == ["commit_14B"] * 3
    assert list(sim["path"]) == ["3B->14B->commit"] * 3
    assert np.allclose(sim["total_cost"], COST["3B"] + COST["14B"])


def test_defer_at_start_when_h_cheap():
    topo = make_chain_topology(["3B", "14B"])
    frame = _frame(3)
    Pfit = {("3B",): np.full(3, 0.9), ("3B", "14B"): np.full(3, 0.9)}
    pol = train_dp(frame, topo, Pfit, mu=100.0, nu=0.0, alpha=0.5, h=1.0)
    sim = simulate(frame, pol, Pfit)
    assert list(sim["final_action"]) == ["defer_3B"] * 3
    assert list(sim["path"]) == ["3B->defer"] * 3
    assert np.allclose(sim["total_cost"], COST["3B"] + 1.0)


def test_commit_wins_tie_over_defer():
    topo = make_chain_topology(["3B"])
    frame = _frame(3)
    Pfit = {("3B",): np.zeros(3)}
    pol = train_dp(frame, topo, Pfit, mu=0.0, nu=0.0, alpha=0.5, h=0.0)
    sim = simulate(frame, pol, Pfit)
    # Q_commit == Q_defer == 0 at the terminal state -> commit wins (first column)
    assert list(sim["final_action"]) == ["commit_3B"] * 3


def test_simulate_terminates_every_row():
    from babr.topology import TOPOLOGIES

    topo = TOPOLOGIES["T3_3B_14B_70B_GPT"]
    frame = make_calibration(20, seed=1)
    risk = {s: np.full(len(frame), 0.5) for s in
            [("3B",), ("3B", "14B"), ("3B", "14B", "70B"), ("3B", "14B", "70B", "GPT")]}
    pol = train_dp(frame, topo, risk, mu=5.0, nu=0.1, alpha=0.3, h=36.0)
    sim = simulate(frame, pol, risk)
    assert sim["A"].shape[0] == 20
    assert set(sim["final_action"]) <= {"commit_3B", "commit_14B", "commit_70B",
                                        "commit_GPT", "defer_3B", "defer_14B",
                                        "defer_70B", "defer_GPT"}
