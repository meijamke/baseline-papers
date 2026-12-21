"""Grammar round-trip and validation tests."""

import pytest

from routeweaver.grammar import (
    GrammarError,
    PARADIGM_SPECS,
    parse_decision,
    serialize_decision,
)
from routeweaver.structure import assemble, plan_steps
from routeweaver.types import Mode, Observation, RouteCall, RoutingDecision


def _simple(mode, workers):
    return RoutingDecision(
        mode=mode,
        paradigm=None,
        steps=tuple(RouteCall(model=w, query=f"task for {w}") for w in workers),
    )


def _agentic(paradigm, question="Plan a trip"):
    skeleton = plan_steps(Mode.AGENTIC, paradigm, question)
    workers = tuple(f"worker_{i % 6 + 1}" for i in range(len(skeleton)))
    return assemble(Observation(question), Mode.AGENTIC, paradigm, workers)


def test_single_round_trip():
    d = _simple(Mode.SINGLE, ("worker_1",))
    assert parse_decision(serialize_decision(d)) == d


def test_multi_round_trip():
    d = _simple(Mode.MULTI, ("worker_1", "worker_2", "worker_3"))
    assert parse_decision(serialize_decision(d)) == d


@pytest.mark.parametrize("paradigm", sorted(PARADIGM_SPECS))
def test_agentic_round_trip(paradigm):
    d = _agentic(paradigm)
    text = serialize_decision(d)
    assert parse_decision(text) == d


def test_agentic_step_bounds():
    # Every paradigm stays within the paper's agentic <= 8 worker calls.
    for paradigm in PARADIGM_SPECS:
        d = _agentic(paradigm)
        assert 1 <= len(d.steps) <= 8


def test_reject_unknown_mode():
    with pytest.raises(GrammarError):
        parse_decision("<mode>teleport</mode>\n<route model='worker_1'>x</route>")


def test_reject_missing_mode():
    with pytest.raises(GrammarError):
        parse_decision("<route model='worker_1'>x</route>")


def test_reject_agentic_without_paradigm():
    with pytest.raises(GrammarError):
        parse_decision("<mode>agentic</mode>\n<route model='worker_1'>x</route>")


def test_reject_wrong_role():
    text = serialize_decision(_agentic("plan")).replace(
        'role="planner"', 'role="wizard"'
    )
    with pytest.raises(GrammarError):
        parse_decision(text)


def test_reject_incomplete_refs():
    text = serialize_decision(_agentic("plan")).replace('refs="1-1,2-1,2-2,2-3"', 'refs="1-1"')
    with pytest.raises(GrammarError):
        parse_decision(text)