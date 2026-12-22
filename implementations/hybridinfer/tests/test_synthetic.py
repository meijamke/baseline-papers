"""合成转移单测：128 条、种子可复现、状态/动作取值合法。"""

import pytest

from hybridinfer import N_TRANSITIONS, make_synthetic_transitions


def test_default_128_transitions():
    trs = make_synthetic_transitions()
    assert len(trs) == N_TRANSITIONS == 128


def test_reproducible_with_seed():
    assert make_synthetic_transitions(seed=3) == make_synthetic_transitions(seed=3)
    assert make_synthetic_transitions(seed=3) != make_synthetic_transitions(seed=4)


def test_state_action_ranges_valid():
    for tr in make_synthetic_transitions(seed=1):
        assert 0 <= tr.state < 15
        assert 0 <= tr.action < 3
        assert 0 <= tr.next_state < 15


def test_on_device_action_drops_headroom():
    # on-device (action 0) 产热 → 下一状态热裕量档位下降（除非已到 0）
    from hybridinfer import state_components

    for tr in make_synthetic_transitions(seed=2):
        if tr.action == 0:
            h, c = state_components(tr.state)
            nh, nc = state_components(tr.next_state)
            assert nh == max(0, h - 1)
            assert nc == c  # 复杂度在一次转移内不变


def test_offload_action_raises_headroom():
    from hybridinfer import state_components

    for tr in make_synthetic_transitions(seed=2):
        if tr.action != 0:
            h, c = state_components(tr.state)
            nh, nc = state_components(tr.next_state)
            assert nh == min(4, h + 1)
            assert nc == c


def test_custom_n():
    assert len(make_synthetic_transitions(n=10, seed=0)) == 10


def test_rejects_unknown_behavior():
    with pytest.raises(ValueError):
        make_synthetic_transitions(behavior="epsilon-greedy")