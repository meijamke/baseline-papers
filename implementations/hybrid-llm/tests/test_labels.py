import pytest

from hybrid_llm.labels import (
    deterministic_labels,
    probabilistic_labels,
    select_transform_threshold,
    transformed_labels,
)


def test_deterministic_label_matches_eq1():
    small = [0.8, 0.5, 0.2]
    large = [0.6, 0.5, 0.9]
    assert deterministic_labels(small, large) == [1.0, 1.0, 0.0]


def test_deterministic_requires_equal_length():
    with pytest.raises(ValueError):
        deterministic_labels([1.0], [1.0, 2.0])


def test_probabilistic_label_is_sample_mean():
    small = [[0.9, 0.1], [0.2, 0.2]]
    large = [[0.5, 0.5], [0.3, 0.3]]
    # query 0: indicators [1, 0] -> 0.5 ; query 1: [0, 0] -> 0.0
    assert probabilistic_labels(small, large) == [0.5, 0.0]


def test_probabilistic_accepts_flat_as_single_sample():
    assert probabilistic_labels([0.8, 0.2], [0.5, 0.3]) == [1.0, 0.0]


def test_transformed_label_uses_strict_gt_with_shift():
    small = [[0.5], [0.5], [0.5]]
    large = [[0.5], [0.55], [0.4]]
    # qS > qL - 0.05  =>  0.5>0.45 (T), 0.5>0.50 (F), 0.5>0.35 (T)
    assert transformed_labels(small, large, 0.05) == [1.0, 0.0, 1.0]


def test_transformed_requires_positive_t():
    with pytest.raises(ValueError):
        transformed_labels([[0.5]], [[0.5]], 0.0)


def test_select_transform_threshold_is_argmax_of_objective():
    small = [[0.9], [0.1]]
    large = [[0.5], [0.5]]
    candidates = [0.1, 0.4, 0.8]
    result = select_transform_threshold(small, large, candidates)
    assert result.t_star in candidates

    def objective(t):
        y = transformed_labels(small, large, t)
        n = len(y)
        return sum(abs(y[i] - y[j]) for i in range(n) for j in range(n)) / (n * n)

    best_t = max(candidates, key=objective)
    assert result.t_star == best_t