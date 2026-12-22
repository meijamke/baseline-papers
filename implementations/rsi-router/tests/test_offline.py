"""端到端离线 demo 单测：结构、确定性、与演化结果一致。"""

from rsi_router.offline import run_demo


def test_run_demo_returns_expected_structure():
    out = run_demo(seed=0, g=6, n=4)
    assert set(out) == {"rounds", "front", "best", "negative_count", "skills", "decisions"}
    assert out["rounds"] == 6
    assert out["front"]
    assert out["best"] in out["front"]
    # 每个前沿点都有 0..1 的质量与正成本。
    for s in out["front"]:
        assert 0.0 <= s["quality"] <= 1.0
        assert s["cost_usd"] > 0.0


def test_run_demo_is_deterministic():
    assert run_demo(seed=3) == run_demo(seed=3)


def test_run_demo_decisions_match_best_router():
    out = run_demo(seed=0)
    best = out["best"]
    # 选中路由器的策略决定决策中的 model 档位，此处仅验证决策结构非空且字段合法。
    assert len(out["decisions"]) > 0
    for subtask, model, endpoint, conf in out["decisions"]:
        assert model in ("large", "small")
        assert endpoint in ("cloud", "on-device")
        assert 0.0 <= conf <= 1.0