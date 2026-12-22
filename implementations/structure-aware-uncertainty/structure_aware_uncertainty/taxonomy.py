"""Statement-type taxonomy (paper Table I) and depth / reverse-depth binning.

This module is a faithful transcription of Section II-C of the paper:

- 11 specific statement types plus ``other`` (lines without a single clear
  type); ``blank`` lines are excluded from structural analysis.
- ``depth`` is grouped into bins ``0, 1, 2, 3, 4+`` (``4`` means "four or more").
- ``reverse_depth = depth_max - depth`` (Eq. 3), binned the same way.
"""

from __future__ import annotations

import ast

# The 12 statement types used by the pipeline (11 specific + "other").
# "blank" is intentionally absent: blank lines are dropped before structural
# analysis (they still contribute to global token-level statistics).
STATEMENT_TYPES: tuple[str, ...] = (
    "comment",            # tokenize-identified comment-only lines
    "documentation",      # module / class / function docstrings
    "assignment",         # Assign, AnnAssign, AugAssign, Delete
    "conditional",        # If, Match
    "invocation",         # standalone Expr(Call), Expr(Await(Call))
    "iteration",          # For, AsyncFor, While
    "flow_transfer",      # Return, Break, Continue, standalone Yield, YieldFrom
    "import",             # Import, ImportFrom
    "definition",         # FunctionDef, AsyncFunctionDef, ClassDef, TypeAlias, Global, Nonlocal
    "exception",          # Try, TryStar, Raise, Assert, ExceptHandler
    "context_management",  # With, AsyncWith
    "other",              # Pass, other Expr, lines with multiple differing statements
)

# Depth / reverse depth are binned into 0,1,2,3,4+ ; "4" represents "4 or more".
MAX_DEPTH_BIN = 4


def depth_bin(depth: int) -> int:
    """Bin an integer depth into ``0..4`` (``4`` == "4 or more")."""
    d = int(depth)
    return d if d < MAX_DEPTH_BIN else MAX_DEPTH_BIN


def _is_docstring_expr(node: ast.stmt) -> bool:
    return (
        isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
    )


def statement_type_of(node: ast.stmt) -> str:
    """Map an AST statement node to one of the taxonomy's statement types.

    ``ast.Expr`` is refined: bare calls become ``invocation``, bare
    yields become ``flow_transfer``, and everything else falls to ``other``.
    Docstrings are *not* handled here (the walker special-cases them because
    whether an ``Expr(str)`` is a docstring depends on its position).
    """
    t = type(node)
    if t in (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Delete):
        return "assignment"
    if t in (ast.If, ast.Match):
        return "conditional"
    if t in (ast.For, ast.AsyncFor, ast.While):
        return "iteration"
    if t in (ast.Return, ast.Break, ast.Continue):
        return "flow_transfer"
    if t in (ast.Import, ast.ImportFrom):
        return "import"
    if t in (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.TypeAlias, ast.Global, ast.Nonlocal):
        return "definition"
    if t in (ast.Try, ast.TryStar, ast.Raise, ast.Assert, ast.ExceptHandler):
        return "exception"
    if t in (ast.With, ast.AsyncWith):
        return "context_management"
    if t is ast.Expr:
        value = node.value
        if isinstance(value, ast.Call) or (isinstance(value, ast.Await) and isinstance(value.value, ast.Call)):
            return "invocation"
        if isinstance(value, (ast.Yield, ast.YieldFrom)):
            return "flow_transfer"
        return "other"
    if t is ast.Pass:
        return "other"
    return "other"