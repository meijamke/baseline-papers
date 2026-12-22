"""离线 demo 单测：内置 stand-in 后端 + 官方 verifier（无 GPU / 无网络 / 无真实 LLM）。"""

import pytest

prorouter = pytest.importorskip("prorouter", exc_type=ImportError)

from pro_router.offline import _DEMO, run_demo  # noqa: E402


def test_demo_table_has_eight_questions():
    assert len(_DEMO) == 8
    # 每题四元组：(question, small answer, large answer, confidence)
    assert all(len(row) == 4 for row in _DEMO)
    assert all(0.0 < row[3] <= 1.0 for row in _DEMO)


def test_run_demo_returns_results_and_stats():
    out = run_demo()
    assert set(out) == {"results", "stats", "ship_rate"}
    assert len(out["results"]) == 8
    assert out["stats"]["requests"] == 8
    # ship + escalate 与官方 demo 一致：5 ship / 3 escalate
    assert out["stats"]["shipped"] == 5
    assert out["stats"]["escalated"] == 3
    assert out["ship_rate"] == pytest.approx(0.625)