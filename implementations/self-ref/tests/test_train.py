import pytest

from self_ref.models import Observation
from self_ref.synthetic import make_synthetic_data
from self_ref.train import SelfRefModel


def _train(n=300, seed=7, epochs=200):
    data = make_synthetic_data(n, seed=seed)
    obs = [Observation(e.query, e.answer) for e in data]
    labels = [e.is_correct for e in data]
    return SelfRefModel(seed=0).fit(obs, labels, epochs=epochs)


def test_score_requires_fit():
    with pytest.raises(RuntimeError):
        SelfRefModel().score(Observation("hi", "the answer is paris"))


def test_fit_is_reproducible_with_fixed_seed():
    data = make_synthetic_data(120, seed=7)
    obs = [Observation(e.query, e.answer) for e in data]
    labels = [e.is_correct for e in data]
    m1 = SelfRefModel(seed=0).fit(obs, labels, epochs=100)
    m2 = SelfRefModel(seed=0).fit(obs, labels, epochs=100)
    for o in obs[:20]:
        assert m1.score(o) == m2.score(o)


def test_confidence_interval_after_fit():
    m = _train()
    data = make_synthetic_data(30, seed=1)
    for e in data:
        c = m.score(Observation(e.query, e.answer))
        assert 0.0 < c < 1.0


def test_trained_model_prefers_easy_queries():
    m = _train(n=400, seed=3, epochs=300)
    easy = Observation("summarize list copy repeat", "the answer is paris")
    hard = Observation("prove debug refactor reconcile", "i am not sure")
    assert m.score(easy) > m.score(hard)


def test_masked_gradient_freezes_incorrect_answer_weights():
    model = SelfRefModel(answer_vocab=["correct_answer", "wrong_answer"], seed=0)
    wr = model.answer_index("wrong_answer")
    obs = [Observation("easy question", "correct_answer")] * 5 + [
        Observation("hard question", "wrong_answer")
    ] * 5
    labels = [True] * 5 + [False] * 5
    model.fit(obs, labels, lr=0.1, epochs=30, mask_incorrect=True)
    assert model.a_cn[wr] == 0.0
    assert model.a_un[wr] == 0.0

    model2 = SelfRefModel(answer_vocab=["correct_answer", "wrong_answer"], seed=0)
    model2.fit(obs, labels, lr=0.1, epochs=30, mask_incorrect=False)
    assert model2.a_cn[wr] != 0.0 or model2.a_un[wr] != 0.0