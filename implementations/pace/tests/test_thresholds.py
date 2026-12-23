"""Tests for load index (Eq. (6)), threshold modulation (Eq. (7)/(8)) and gating."""

from pytest import approx

from pace import (
    LoadMonitor,
    SteadyStateGate,
    ThresholdController,
    ThresholdParams,
    adaptive_thresholds,
    affine_normalize,
)
from pace.thresholds import _Window


def _fill_window(gate: SteadyStateGate, idx: int, n: int = 60, lam: float = 0.5) -> None:
    """Feed ``n`` evenly-spaced arrivals (1 per second) into window ``idx``.

    Evenly-spaced arrivals keep every 10 s rate bin equal, so the constant-load
    CV trigger is exactly 0 (the corrected ``F_w`` statistic).
    """
    for k in range(n):
        gate.observe(idx * gate.window_s + k, lam)


def test_affine_normalize():
    assert affine_normalize(1.0, 1.0, 4.0) == approx(0.0)
    assert affine_normalize(4.0, 1.0, 4.0) == approx(1.0)
    assert affine_normalize(2.5, 1.0, 4.0) == approx(0.5)
    assert affine_normalize(0.0, 1.0, 4.0) == approx(0.0)  # clipped low
    assert affine_normalize(9.0, 1.0, 4.0) == approx(1.0)  # clipped high


def test_load_index_formula():
    # Eq. (6): lambda = clip(0.7 z(TTFT_hat) + 0.3 z(r)).
    m = LoadMonitor()
    m.ttft_hat = 2.5            # z_ttft = (2.5 - 1) / 3 = 0.5
    m._arrivals = [0.0] * 300   # 300 arrivals in window -> rate 5 -> z_r = 5/8
    m._last_now = 59.0
    assert m.load_index(59.0) == approx(0.7 * 0.5 + 0.3 * (5.0 / 8.0))


def test_load_index_bounds():
    m = LoadMonitor()
    m.ttft_hat = 1.0
    assert m.load_index() == approx(0.0)          # idle floor
    m.ttft_hat = 4.0
    m._arrivals = [0.0] * 480
    m._last_now = 59.0
    assert m.load_index(59.0) == approx(1.0)      # saturated ceiling


def test_ewma_eq5():
    m = LoadMonitor(ttft_init=1.5, alpha=0.3)
    assert m.ttft_hat == approx(1.5)
    m.observe_ttft(3.0)
    assert m.ttft_hat == approx(1.5 + 0.3 * (3.0 - 1.5))


def test_adaptive_thresholds_bounds():
    p = ThresholdParams()
    c0, d0 = adaptive_thresholds(0.0, p)
    assert c0 == approx(0.98) and d0 == approx(0.85)
    c1, d1 = adaptive_thresholds(1.0, p)
    assert c1 == approx(0.90) and d1 == approx(0.70)
    cm, dm = adaptive_thresholds(0.5, p)
    assert cm == approx(0.94) and dm == approx(0.775)


def test_adaptive_thresholds_monotonic():
    p = ThresholdParams()
    caches = [adaptive_thresholds(lam, p)[0] for lam in (0.0, 0.25, 0.5, 0.75, 1.0)]
    directs = [adaptive_thresholds(lam, p)[1] for lam in (0.0, 0.25, 0.5, 0.75, 1.0)]
    assert caches == sorted(caches, reverse=True)
    assert directs == sorted(directs, reverse=True)


def test_gate_cold_start_adaptive():
    assert SteadyStateGate().mode == "adaptive"


def test_cv_rate_constant_is_zero():
    # Constant arrival rate -> every bin has the same rate -> CV == 0.
    w = _Window(0, 60.0)
    w.arrivals = [float(i) for i in range(60)]  # 1 req/s over the window
    assert w.cv_rate(10.0) == approx(0.0)


def test_cv_rate_burst_exceeds_threshold():
    # Same total count, but arrivals cluster (rate change within the window).
    w = _Window(0, 60.0)
    w.arrivals = [float(i) for i in range(0, 30, 2)] + [30.0 + float(i) for i in range(30)]
    assert w.cv_rate(10.0) > 0.25


def test_gate_pins_static_after_hold():
    gate = SteadyStateGate(hold=3)
    _fill_window(gate, 0)
    _fill_window(gate, 1)  # finalize w0
    _fill_window(gate, 2)  # finalize w1
    _fill_window(gate, 3)  # finalize w2 -> hold exhausted
    assert gate.mode == "static"


def test_gate_rate_jump_reenters_adaptive():
    gate = SteadyStateGate(hold=2)
    _fill_window(gate, 0)
    _fill_window(gate, 1)  # finalize w0
    _fill_window(gate, 2)  # finalize w1 -> static
    assert gate.mode == "static"
    for j in range(600):
        gate.observe(180.0 + j * 0.1, 0.5)  # burst in window 3
    gate.observe(240.0, 0.5)  # finalize w3 -> rate jump
    assert gate.mode == "adaptive"


def test_gate_cv_rate_trigger_reenters_adaptive():
    # Window-level rate and load are unchanged, but the arrivals inside window 2
    # cluster, so only the trailing-window rate CV trigger fires.
    gate = SteadyStateGate(hold=1)
    _fill_window(gate, 0)
    _fill_window(gate, 1)  # finalize w0 -> static
    assert gate.mode == "static"
    for k in range(60):
        gate.observe(120.0 + k * 0.2, 0.5)  # 60 arrivals packed into 12 s
    gate.observe(180.0, 0.5)  # finalize w2 -> rate CV fires
    assert gate.mode == "adaptive"


def test_controller_pins_static_point():
    tc = ThresholdController(gate=SteadyStateGate(hold=1))
    tc.current(0.0, 0.5)
    tc.current(20.0, 0.5)
    th = tc.current(60.0, 0.5)  # finalize w0 -> static
    assert th.mode == "static"
    assert th.cache == approx(0.95)
    assert th.direct == approx(0.75)
