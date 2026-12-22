"""Stage 2 + Stage 3 — line-level aggregation (Eq. 2) and AST structural mapping (Eq. 3).

``analyze`` is the heart of the offline pipeline: it takes a program's source
and a parallel list of per-line token entropies and produces one
:class:`LineRecord` per non-blank line, carrying:

* the six line-level metrics (Line Mean / Median(P50) / P75 / P90 / P95 / Max),
* the line's AST ``statement_type`` (Table I),
* its nesting ``depth`` (bins 0..4+),
* its ``reverse_depth`` = ``depth_max - depth`` (Eq. 3, binned the same way).

Comment-only lines are identified with the stdlib ``tokenize`` module (they are
absent from the AST), matching the paper. Line numbering follows
``source.splitlines()``, which is consistent with ``ast`` line numbers.
"""

from __future__ import annotations

import ast
import io
import tokenize
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from .taxonomy import depth_bin, statement_type_of, _is_docstring_expr
from .util import mean, median, quantile


@dataclass
class LineRecord:
    """Per-line uncertainty summary + AST structure for one non-blank line."""

    line_no: int
    text: str
    statement_type: str
    depth: int          # raw nesting depth (unbinned)
    reverse_depth: int  # raw reverse depth = depth_max - depth (unbinned)
    entropies: List[float]
    mean: float
    median: float
    p75: float
    p90: float
    p95: float
    max: float

    @property
    def depth_bin(self) -> int:
        return depth_bin(self.depth)

    @property
    def reverse_depth_bin(self) -> int:
        return depth_bin(self.reverse_depth)

    @property
    def cell_key(self) -> Tuple[str, int, int]:
        """The type-and-depth cell (statement type, depth bin, reverse-depth bin)."""
        return (self.statement_type, self.depth_bin, self.reverse_depth_bin)


# (type, depth, lineno, end_lineno)
_Record = Tuple[str, int, int, int]


def _end_lineno(node: ast.AST) -> int:
    end = getattr(node, "end_lineno", None)
    return int(end) if end is not None else int(node.lineno)


def _walk_block(stmts: List[ast.stmt], depth: int, out: List[_Record], first_is_docstring: bool) -> None:
    for i, s in enumerate(stmts):
        if i == 0 and first_is_docstring and _is_docstring_expr(s):
            out.append(("documentation", depth, int(s.lineno), _end_lineno(s)))
            continue
        _walk_stmt(s, depth, out)


def _walk_stmt(s: ast.stmt, depth: int, out: List[_Record]) -> None:
    if isinstance(s, ast.ExceptHandler):
        out.append(("exception", depth, int(s.lineno), _end_lineno(s)))
        _walk_block(s.body, depth + 1, out, False)
        return

    out.append((statement_type_of(s), depth, int(s.lineno), _end_lineno(s)))

    if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        _walk_block(s.body, depth + 1, out, True)
    elif isinstance(s, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith)):
        _walk_block(s.body, depth + 1, out, False)
        _walk_block(s.orelse, depth + 1, out, False)
    elif isinstance(s, (ast.Try, ast.TryStar)):
        _walk_block(s.body, depth + 1, out, False)
        for h in s.handlers:
            _walk_stmt(h, depth, out)  # except clause header is at the try's own depth
        _walk_block(s.orelse, depth + 1, out, False)
        _walk_block(s.finalbody, depth + 1, out, False)
    elif isinstance(s, ast.Match):
        for case in s.cases:
            _walk_block(case.body, depth + 1, out, False)
    # all other statements are leaves (their children are expressions, not statements)


def _collect_records(source: str) -> List[_Record]:
    tree = ast.parse(source)
    out: List[_Record] = []
    _walk_block(tree.body, 0, out, True)
    return out


def _comment_line_numbers(source: str) -> "set[int]":
    """1-based line numbers of comment-only lines, via the stdlib ``tokenize``.

    Using ``tokenize`` (rather than a ``#`` prefix check) correctly excludes
    ``#`` characters that appear inside string literals / docstrings.
    """
    out: set[int] = set()
    try:
        for tok in tokenize.generate_tokens(io.StringIO(source).readline):
            if tok.type == tokenize.COMMENT:
                out.add(tok.start[0])
    except (tokenize.TokenError, IndentationError, SyntaxError):
        pass
    return out


def line_infos(source: str) -> List[Tuple[int, str, str, int]]:
    """Structural-only view of the source: (line_no, text, statement_type, depth).

    Blank lines are dropped. Comment-only lines are reported as ``comment``
    (with the depth of the nearest preceding statement — a documented heuristic,
    since comments are absent from the AST).
    """
    lines = source.splitlines()
    records = _collect_records(source)
    comment_lines = _comment_line_numbers(source)

    # ownership: for each non-comment line, pick the statement with the greatest
    # depth, breaking ties by the smallest span (most specific node).
    depth_of: List[Optional[int]] = [None] * (len(lines) + 1)
    type_of: List[Optional[str]] = [None] * (len(lines) + 1)
    span_of: List[Optional[int]] = [None] * (len(lines) + 1)
    for typ, depth, lo, hi in records:
        for ln in range(lo, hi + 1):
            if ln > len(lines):
                break
            if ln in comment_lines:
                continue
            cur_d = depth_of[ln]
            span = hi - lo
            if cur_d is None or depth > cur_d or (depth == cur_d and span < span_of[ln]):
                depth_of[ln] = depth
                type_of[ln] = typ
                span_of[ln] = span

    result: List[Tuple[int, str, str, int]] = []
    last_code_depth = 0
    for ln in range(1, len(lines) + 1):
        text = lines[ln - 1]
        if text.strip() == "":
            continue  # blank
        if ln in comment_lines:
            typ = "comment"
            depth = last_code_depth
        elif type_of[ln] is not None:
            typ = type_of[ln]
            depth = depth_of[ln]
            last_code_depth = depth
        else:
            typ = "other"
            depth = last_code_depth
        result.append((ln, text, typ, depth))
    return result


def _line_metrics(entropies: Sequence[float]) -> Tuple[float, float, float, float, float, float]:
    e = list(entropies)
    return (
        mean(e),
        median(e),
        quantile(e, 0.75),
        quantile(e, 0.90),
        quantile(e, 0.95),
        max(e) if e else 0.0,
    )


def analyze(source: str, line_entropies: Sequence[Sequence[float]]) -> List[LineRecord]:
    """Run the full three-stage pipeline for one program.

    ``line_entropies`` must align 1:1 with ``source.splitlines()`` (blank lines
    carry ``[]``). Lines with no entropy are excluded from the structural
    records (they cannot produce line metrics) but still count toward the
    global token statistics.
    """
    lines = source.splitlines()
    if len(line_entropies) != len(lines):
        raise ValueError(
            f"line_entropies length {len(line_entropies)} != source line count {len(lines)}"
        )

    infos = line_infos(source)  # non-blank lines only
    depth_max = max((d for _, _, _, d in infos), default=0)

    records: List[LineRecord] = []
    for ln, text, typ, depth in infos:
        ent = list(line_entropies[ln - 1])
        if not ent:
            continue  # cannot compute line metrics for a token-less line
        m, md, p75, p90, p95, mx = _line_metrics(ent)
        records.append(
            LineRecord(
                line_no=ln,
                text=text,
                statement_type=typ,
                depth=depth,
                reverse_depth=depth_max - depth,
                entropies=ent,
                mean=m,
                median=md,
                p75=p75,
                p90=p90,
                p95=p95,
                max=mx,
            )
        )
    return records


def all_tokens(line_entropies: Sequence[Sequence[float]]) -> List[float]:
    """Flatten per-line entropies into the full generated-token entropy stream."""
    return [e for line in line_entropies for e in line]