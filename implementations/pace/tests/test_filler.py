"""Tests for the joint path-filler controller (Eq. (9)/(10))."""

from pytest import approx

from pace import FillerController, FillerParams, clip


def test_eq9_cold_start_launches():
    fc = FillerController()
    assert fc.inst_prob == approx(0.3)
    assert fc.launch() is True


def test_eq9_skips_when_instant_likely():
    fc = FillerController()
    for _ in range(32):
        fc.record_path(True)
    assert fc.inst_prob == approx(1.0)
    assert fc.launch() is False


def test_eq9_boundary():
    # P(inst) == 0.7 -> launch (Eq. (9) uses <= 0.7)
    fc = FillerController(params=FillerParams(window_n=10))
    for _ in range(3):
        fc.record_path(False)
    for _ in range(7):
        fc.record_path(True)
    assert fc.inst_prob == approx(0.7)
    assert fc.launch() is True
    fc.record_path(True)  # 8/10 = 0.8
    assert fc.launch() is False


def test_eq10_budget():
    fc = FillerController()
    assert fc.budget(2.0, 0.05) == approx(clip(0.8 * 2.0 - 0.05, 0.2, 1.2))
    assert fc.budget(10.0, 0.0) == approx(1.2)  # clipped to B_max
    assert fc.budget(0.0, 0.0) == approx(0.2)   # clipped to B_min


def test_window_n_trimming():
    fc = FillerController(params=FillerParams(window_n=5))
    for i in range(8):
        fc.record_path(i % 2 == 0)
    recent = [i % 2 == 0 for i in range(8)][-5:]
    assert fc.inst_prob == approx(sum(recent) / 5)
