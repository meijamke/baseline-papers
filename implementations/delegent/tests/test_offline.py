"""离线 demo 单测：内置 scripted 前端/SLM + 官方 search 循环（无 GPU / 无网络 / 无真实 LLM）。"""

import pytest

delegent = pytest.importorskip("delegent")

from delegent_harness.offline import SEED_DOCS, QUESTION, _ScriptedFrontier, _ScriptedSLM, run_demo  # noqa: E402


def test_demo_runs_and_reports_harness_outcome():
    out = run_demo()
    assert set(out) == {"question", "raw", "bench", "ledger", "ledger_summary"}
    bench = out["bench"]
    assert bench["answer"] == "Exact Answer: Phobos and Deimos"
    assert bench["quality_label"] is None
    assert bench["n_delegations"] == 1
    assert bench["slm_calls"] == 2 and bench["frontier_calls"] == 2
    assert bench["wall_clock_seconds"] >= 0.0


def test_demo_frontier_cost_and_tiers():
    out = run_demo()
    assert out["ledger_summary"]["frontier_cost_usd"] == pytest.approx(0.00088)
    assert out["ledger_summary"]["roles"] == ["frontier", "slm", "frontier"]
    assert out["ledger_summary"]["tiers"] == ["cloud", "edge", "cloud"]


def test_scripted_models_are_deterministic():
    f, s = _ScriptedFrontier(), _ScriptedSLM()
    assert f.model == "gpt-x" and s.model == "Qwen3.8-27B-FP8"
    assert s.calls == 0 and f.turns == 0


def test_seed_corpus_has_two_docs():
    assert set(SEED_DOCS) == {"mars.txt", "venus.txt"}
    assert "Phobos and Deimos" in SEED_DOCS["mars.txt"]
    assert "How many moons" in QUESTION