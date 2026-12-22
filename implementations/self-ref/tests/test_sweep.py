from self_ref.models import Observation
from self_ref.routing import abstention_roc, sweep_thresholds
from self_ref.synthetic import make_default_candidates, make_synthetic_data
from self_ref.train import SelfRefModel


def _setup(n=400, seed=11, epochs=200):
    data = make_synthetic_data(n, seed=seed)
    obs = [Observation(e.query, e.answer) for e in data]
    model = SelfRefModel(seed=0).fit(obs, [e.is_correct for e in data], epochs=epochs)
    return data, obs, model


def test_routing_rate_non_decreasing_in_threshold():
    data, obs, model = _setup()
    cands = make_default_candidates()
    points = sweep_thresholds(
        obs,
        cands,
        model,
        [0.1, 0.3, 0.5, 0.7, 0.9],
        local_correct=[e.is_correct for e in data],
        cloud_correct=[True] * len(data),
    )
    rates = [p.routing_rate for p in points]
    assert rates == sorted(rates)


def test_routing_never_reduces_accuracy_when_cloud_correct():
    data, obs, model = _setup()
    cands = make_default_candidates()
    local_correct = [e.is_correct for e in data]
    local_acc = sum(local_correct) / len(local_correct)
    points = sweep_thresholds(
        obs,
        cands,
        model,
        [0.5],
        local_correct=local_correct,
        cloud_correct=[True] * len(data),
    )
    assert points[0].accuracy >= local_acc


def test_abstention_roc_monotonic():
    data, obs, model = _setup()
    local_correct = [e.is_correct for e in data]
    roc = abstention_roc(obs, model, [0.2, 0.4, 0.6, 0.8], local_correct)
    tprs = [p.tpr for p in roc]
    fprs = [p.fpr for p in roc]
    assert tprs == sorted(tprs, reverse=True)
    assert fprs == sorted(fprs, reverse=True)
    for p in roc:
        assert 0.0 <= p.tpr <= 1.0 and 0.0 <= p.fpr <= 1.0


def test_sweep_is_reproducible():
    data = make_synthetic_data(100, seed=5)
    obs = [Observation(e.query, e.answer) for e in data]
    cands = make_default_candidates()
    m1 = SelfRefModel(seed=0).fit(obs, [e.is_correct for e in data], epochs=50)
    m2 = SelfRefModel(seed=0).fit(obs, [e.is_correct for e in data], epochs=50)
    r1 = sweep_thresholds(obs, cands, m1, [0.3, 0.6])
    r2 = sweep_thresholds(obs, cands, m2, [0.3, 0.6])
    assert [p.routing_rate for p in r1] == [p.routing_rate for p in r2]