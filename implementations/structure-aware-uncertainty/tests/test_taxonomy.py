"""Tests for taxonomy.py (Table I types + depth binning)."""

import ast

from structure_aware_uncertainty import MAX_DEPTH_BIN, depth_bin, statement_type_of


def test_depth_bin():
    assert depth_bin(0) == 0
    assert depth_bin(3) == 3
    assert depth_bin(4) == 4  # "4 or more"
    assert depth_bin(100) == 4
    assert depth_bin(MAX_DEPTH_BIN) == MAX_DEPTH_BIN


def _type(src: str) -> str:
    node = ast.parse(src).body[0]
    return statement_type_of(node)


def test_statement_type_mapping():
    assert _type("x = 1") == "assignment"
    assert _type("x: int = 1") == "assignment"
    assert _type("x += 1") == "assignment"
    assert _type("del x") == "assignment"
    assert _type("if x:\n    pass") == "conditional"
    assert _type("for x in y:\n    pass") == "iteration"
    assert _type("while x:\n    pass") == "iteration"
    assert _type("return 1") == "flow_transfer"
    assert _type("break") == "flow_transfer"
    assert _type("continue") == "flow_transfer"
    assert _type("import os") == "import"
    assert _type("from os import path") == "import"
    assert _type("def f():\n    pass") == "definition"
    assert _type("class C:\n    pass") == "definition"
    assert _type("try:\n    pass\nexcept:\n    pass") == "exception"
    assert _type("raise ValueError()") == "exception"
    assert _type("assert x") == "exception"
    assert _type("with x:\n    pass") == "context_management"
    assert _type("pass") == "other"
    assert _type("foo()") == "invocation"


def test_bare_yield_is_flow_transfer():
    assert _type("yield 1") == "flow_transfer"


def test_bare_non_call_expr_is_other():
    assert _type("x") == "other"  # bare name expression statement