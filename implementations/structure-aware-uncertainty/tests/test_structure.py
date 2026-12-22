"""Tests for structure.py (Stage 2 line metrics + Stage 3 AST mapping, Eq. 2/3)."""

from structure_aware_uncertainty import analyze, line_infos

SRC = (
    "def f(x):\n"          # line 1: definition, depth 0
    "    if x > 0:\n"      # line 2: conditional, depth 1
    "        return x\n"   # line 3: flow_transfer, depth 2
    "    return -x\n"      # line 4: flow_transfer, depth 1
)


def test_line_infos_types_and_depths():
    infos = line_infos(SRC)
    got = {ln: (typ, depth) for ln, _text, typ, depth in infos}
    assert got[1] == ("definition", 0)
    assert got[2] == ("conditional", 1)
    assert got[3] == ("flow_transfer", 2)
    assert got[4] == ("flow_transfer", 1)


def test_reverse_depth_is_depth_max_minus_depth():
    records = analyze(
        SRC,
        [[0.1], [0.2], [0.3], [0.4]],  # one token per line
    )
    by_line = {r.line_no: r for r in records}
    assert by_line[1].reverse_depth == 2  # 2 - 0
    assert by_line[2].reverse_depth == 1  # 2 - 1
    assert by_line[3].reverse_depth == 0  # 2 - 2
    assert by_line[4].reverse_depth == 1  # 2 - 1


def test_line_metrics_quantiles():
    # entropies {0.05, 0.12, 0.30, 1.05, 1.80} (paper Fig. 2 example)
    ents = [0.05, 0.12, 0.30, 1.05, 1.80]
    records = analyze("x = 1\n", [ents])
    r = records[0]
    assert abs(r.mean - (0.05 + 0.12 + 0.30 + 1.05 + 1.80) / 5) < 1e-12
    assert r.median == 0.30
    assert abs(r.p75 - 1.05) < 1e-12
    assert abs(r.max - 1.80) < 1e-12
    # P95 (type-7): h = 4*0.95 = 3.8 -> v[3] + 0.8*(v[4]-v[3]) = 1.05 + 0.8*0.75
    assert abs(r.p95 - (1.05 + 0.8 * 0.75)) < 1e-12


def test_blank_lines_are_dropped():
    src = "def f():\n\n    return 1\n"
    records = analyze(src, [[0.1], [], [0.2]])
    assert [r.line_no for r in records] == [1, 3]


def test_comment_only_line_typed_as_comment():
    src = "def f():\n    # note\n    return 1\n"
    infos = line_infos(src)
    got = {ln: typ for ln, _t, typ, _d in infos}
    assert got[2] == "comment"


def test_docstring_is_documentation():
    src = 'def f():\n    """Docstring."""\n    return 1\n'
    infos = line_infos(src)
    got = {ln: typ for ln, _t, typ, _d in infos}
    assert got[2] == "documentation"


def test_mismatched_line_entropies_raise():
    import pytest

    with pytest.raises(ValueError):
        analyze("x = 1\ny = 2\n", [[0.1]])  # only one line of entropies
