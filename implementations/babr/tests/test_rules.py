from babr.rules import admits, opt_stats, parse, select


def _st(M=1000, K=30, n=3000, alpha=0.10, kappa=0.5):
    return opt_stats(M, K, n, alpha, kappa)


def test_opt_stats_none_when_no_commits():
    assert opt_stats(0, 0, 100, 0.10, 0.5) is None


def test_zero_buffer_families_agree():
    st = _st()
    alpha = 0.10
    assert admits("eps:0.0", st, alpha, 0.5) == admits("epsrel:0.0", st, alpha, 0.5)
    assert admits("eps:0.0", st, alpha, 0.5) == admits("widthrisk:0.0", st, alpha, 0.5)
    assert admits("eps:0.0", st, alpha, 0.5) == admits("widthboth:0.0:0.0", st, alpha, 0.5)


def test_widthcap_default_rule_string():
    assert parse("widthcap:2.0:0.2") == ("widthcap", (2.0, 0.2))


def test_select_min_cost_among_admitted():
    # three candidates with known costs/stats; cheapest admissible must win
    cands = [
        {"mu": 1.0, "nu": 0.0, "opt_cost": 100.0, "opt_M": 900, "opt_K": 20, "opt_n": 1000},
        {"mu": 2.0, "nu": 0.0, "opt_cost": 40.0, "opt_M": 900, "opt_K": 20, "opt_n": 1000},
        {"mu": 3.0, "nu": 0.0, "opt_cost": 10.0, "opt_M": 900, "opt_K": 20, "opt_n": 1000},
    ]
    idx, fail, st = select("widthcap:2.0:0.2", cands, 0.10, 0.5)
    assert fail == ""
    assert idx == 2  # cost 10.0
    assert st is not None


def test_no_candidate_when_all_inadmissible():
    cands = [
        {"mu": 1.0, "nu": 0.0, "opt_cost": 10.0, "opt_M": 900, "opt_K": 200, "opt_n": 1000},
    ]
    idx, fail, st = select("widthcap:2.0:0.2", cands, 0.05, 0.5)
    assert idx is None
    assert fail == "no_candidate"


def test_unknown_rule_raises():
    try:
        parse("nonsense:1.0")
        assert False
    except ValueError:
        pass