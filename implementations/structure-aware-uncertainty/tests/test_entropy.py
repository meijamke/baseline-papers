"""Tests for entropy.py (paper Eq. 1) and token-to-line alignment."""

import math

from structure_aware_uncertainty import TokenEntropy, align_tokens_to_lines, shannon_entropy


def test_uniform_entropy_is_log2():
    # two equally likely tokens -> ln(2)
    assert abs(shannon_entropy([0.5, 0.5]) - math.log(2)) < 1e-12


def test_certain_token_has_zero_entropy():
    assert shannon_entropy([1.0, 0.0, 0.0]) == 0.0
    assert shannon_entropy([0.0, 0.0, 1.0]) == 0.0


def test_unnormalised_probs_are_renormalised():
    # [1, 1] normalises to [0.5, 0.5] -> ln(2)
    assert abs(shannon_entropy([1.0, 1.0]) - math.log(2)) < 1e-12


def test_empty_or_zero_returns_zero():
    assert shannon_entropy([]) == 0.0
    assert shannon_entropy([0.0, 0.0]) == 0.0


def test_align_tokens_to_lines_basic():
    tokens = [
        TokenEntropy("a", 1.0),
        TokenEntropy("\n", 0.5),
        TokenEntropy("b", 2.0),
    ]
    lines = align_tokens_to_lines("a\nb", tokens)
    assert lines == [[1.0, 0.5], [2.0]]


def test_align_newline_token_attaches_to_its_line():
    # Each line's trailing newline token belongs to that line; a blank line
    # therefore carries its own newline token(s) (excluded from structural
    # analysis, but still counted in the global token stream).
    tokens = [
        TokenEntropy("a", 1.0),
        TokenEntropy("\n", 0.1),
        TokenEntropy("\n", 0.2),
        TokenEntropy("b", 2.0),
    ]
    lines = align_tokens_to_lines("a\n\nb", tokens)
    assert len(lines) == 3
    assert lines[0] == [1.0, 0.1]  # "a" + its trailing newline
    assert lines[1] == [0.2]       # blank line's own newline token
    assert lines[2] == [2.0]
