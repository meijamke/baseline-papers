"""状态空间单测：15 状态、复杂度阈值 30/70、热裕量夹取、下标双向映射。"""

from hybridinfer import (
    N_HEADROOM_BINS,
    N_STATES,
    clamp_headroom,
    complexity_bin,
    complexity_score,
    state_components,
    state_index,
)


def test_state_count_is_15():
    assert N_HEADROOM_BINS == 5
    assert N_STATES == 15


def test_complexity_score_formula():
    # complexity = word_count + 20·multiStepFlag
    assert complexity_score(10, False) == 10
    assert complexity_score(10, True) == 30
    assert complexity_score(45, True) == 65


def test_complexity_thresholds():
    # 阈值 30/70，左闭右开：<30 简单，[30,70) 中等，>=70 复杂
    assert complexity_bin(29, False) == 0
    assert complexity_bin(30, False) == 1
    assert complexity_bin(69, False) == 1
    assert complexity_bin(70, False) == 2
    # multiStepFlag 只算一份 +20
    assert complexity_bin(29, True) == 1  # 29+20=49 ∈ [30,70)


def test_headroom_clamp():
    assert clamp_headroom(-3) == 0
    assert clamp_headroom(0) == 0
    assert clamp_headroom(4) == 4
    assert clamp_headroom(99) == 4


def test_state_index_bijection():
    seen = set()
    for h in range(5):
        for c in range(3):
            idx = state_index(h, c)
            assert 0 <= idx < 15
            seen.add(idx)
    assert seen == set(range(15))
    for idx in range(15):
        h, c = state_components(idx)
        assert state_index(h, c) == idx


def test_state_index_row_major():
    assert state_index(0, 0) == 0
    assert state_index(0, 2) == 2
    assert state_index(1, 0) == 3  # 行主序：headroom_bin * 3 + complexity_bin
    assert state_index(4, 2) == 14