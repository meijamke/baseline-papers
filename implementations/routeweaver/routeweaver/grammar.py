"""The unified trajectory grammar: serialize and parse routing decisions.

RouteWeaver uses a single action grammar that covers all three modes
(arXiv 2610.19705, official ``routing/route_grammar.py``)::

    <mode>single|multi|agentic</mode>
    # single / multi: exactly one, or 2-4, worker calls
    <route model="worker_1">sub-query</route>
    # agentic adds a paradigm and role/reference-structured layers (<= 8 calls):
    <paradigm>refine|ensemble|debate|plan</paradigm>
    <layer index="1">
      <route id="1-1" model="worker_3" role="planner">task</route>
      ...
    </layer>
    ...
    <answer>...</answer>

This module is a pure-Python, self-contained re-implementation of the grammar
surface (structure + validation).  It does not touch the Qwen3-4B tokenizer or
token-level spans.
"""

from __future__ import annotations

import re

from .types import Mode, RouteCall, RoutingDecision

MODES = ("single", "multi", "agentic")

# Agentic paradigms and their layer shapes (official PARADIGM_SPECS):
# (role, min_routes, max_routes, 1-based layers every route must reference).
# Empty refs tuple = first layer, where refs are forbidden.
PARADIGM_SPECS: dict[str, tuple[tuple[str, int, int, tuple[int, ...]], ...]] = {
    "refine": (
        ("solver", 1, 1, ()),
        ("critic", 1, 1, (1,)),
        ("refiner", 1, 1, (1, 2)),
    ),
    "ensemble": (
        ("solver", 2, 3, ()),
        ("aggregator", 1, 1, (1,)),
    ),
    "debate": (
        ("proposer", 2, 2, ()),
        ("rebutter", 2, 2, (1,)),
        ("judge", 1, 1, (1, 2)),
    ),
    "plan": (
        ("planner", 1, 1, ()),
        ("executor", 1, 3, (1,)),
        ("aggregator", 1, 1, (1, 2)),
    ),
}

PARADIGMS = tuple(PARADIGM_SPECS)


class GrammarError(ValueError):
    """Raised when a trajectory does not conform to the unified grammar."""


# --------------------------------------------------------------------------
# Serialization
# --------------------------------------------------------------------------

def serialize_decision(decision: RoutingDecision) -> str:
    """Render a :class:`RoutingDecision` as the router's trajectory text."""
    if not isinstance(decision.mode, Mode):
        raise GrammarError(f"mode must be a Mode, got {decision.mode!r}")
    parts = [f"<mode>{decision.mode.value}</mode>"]
    if decision.mode is Mode.AGENTIC:
        if decision.paradigm not in PARADIGM_SPECS:
            raise GrammarError(
                f"agentic decision needs a valid paradigm, got {decision.paradigm!r}"
            )
        parts.append(f"<paradigm>{decision.paradigm}</paradigm>")
        parts.extend(_serialize_agentic_layers(decision.paradigm, decision.steps))
    else:
        if decision.paradigm is not None:
            raise GrammarError("single/multi decisions must not declare a paradigm")
        for step in decision.steps:
            if step.route_id is not None or step.role is not None or step.refs:
                raise GrammarError("single/multi routes must not carry id/role/refs")
            parts.append(f'<route model="{step.model}">{step.query}</route>')
    return "\n".join(parts)


def _serialize_agentic_layers(
    paradigm: str, steps: tuple[RouteCall, ...]
) -> list[str]:
    specs = PARADIGM_SPECS[paradigm]
    layers: list[str] = []
    idx = 0
    for layer_index, (role, lo, hi, refs_from) in enumerate(specs, start=1):
        refs_str = refs_string(paradigm, refs_from)
        layer_steps: list[str] = []
        for _ in range(hi):
            if idx >= len(steps):
                break
            step = steps[idx]
            idx += 1
            rid = f"{layer_index}-{len(layer_steps) + 1}"
            attrs = f'id="{rid}" model="{step.model}" role="{role}"'
            if refs_str:
                attrs += f' refs="{refs_str}"'
            layer_steps.append(f"<route {attrs}>{step.query}</route>")
        if len(layer_steps) < lo:
            raise GrammarError(
                f"paradigm {paradigm!r} layer {layer_index} needs {lo}-{hi} routes, "
                f"got {len(layer_steps)}"
            )
        layers.append(
            f'<layer index="{layer_index}">\n' + "\n".join(layer_steps) + "\n</layer>"
        )
    max_routes = sum(spec[2] for spec in specs)
    if idx != len(steps):
        raise GrammarError(
            f"paradigm {paradigm!r} takes at most {max_routes} routes, got {len(steps)}"
        )
    return layers


def refs_string(paradigm: str, refs_from: tuple[int, ...]) -> str:
    """The id list every route of this layer must reference, joined by commas."""
    refs: list[str] = []
    for layer_index in refs_from:
        _, _, hi, _ = PARADIGM_SPECS[paradigm][layer_index - 1]
        refs.extend(f"{layer_index}-{k}" for k in range(1, hi + 1))
    return ",".join(refs)


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------

_MODE_RE = re.compile(r"<mode\s*>(.*?)</mode\s*>", re.IGNORECASE | re.DOTALL)
_PARADIGM_RE = re.compile(r"<paradigm\s*>(.*?)</paradigm\s*>", re.IGNORECASE | re.DOTALL)
_ROUTE_RE = re.compile(r"<route\b([^>]*)>(.*?)</route\s*>", re.IGNORECASE | re.DOTALL)
_LAYER_RE = re.compile(r"<layer\b([^>]*)>(.*?)</layer\s*>", re.IGNORECASE | re.DOTALL)
_ATTR_RE = re.compile(r"""\s*(\w+)\s*=\s*(?:"([^"]*)"|'([^']*)')""")
_ROUTE_ID_RE = re.compile(r"\d+-\d+")


def parse_decision(text: str) -> RoutingDecision:
    """Parse and validate a router trajectory back into a decision."""
    mode = _parse_mode(text)
    if mode is Mode.AGENTIC:
        paradigm = _parse_paradigm(text)
        steps = _parse_agentic_steps(paradigm, text)
        return RoutingDecision(mode=mode, paradigm=paradigm, steps=steps)
    paradigm = _optional_paradigm(text)
    if paradigm is not None:
        raise GrammarError("single/multi trajectories must not declare a <paradigm>")
    steps = _parse_simple_steps(text)
    return RoutingDecision(mode=mode, paradigm=None, steps=steps)


def _parse_mode(text: str) -> Mode:
    matches = _MODE_RE.findall(text)
    if not matches:
        raise GrammarError("no <mode> tag found")
    if len(matches) > 1:
        raise GrammarError(f"found {len(matches)} <mode> tags, expected exactly one")
    value = matches[0].strip().lower()
    if value not in MODES:
        raise GrammarError(f"mode must be one of {MODES}, got {matches[0].strip()!r}")
    return Mode(value)


def _optional_paradigm(text: str) -> str | None:
    matches = _PARADIGM_RE.findall(text)
    if not matches:
        return None
    if len(matches) > 1:
        raise GrammarError("expected at most one <paradigm> tag")
    value = matches[0].strip().lower()
    if value not in PARADIGMS:
        raise GrammarError(f"paradigm must be one of {PARADIGMS}, got {value!r}")
    return value


def _parse_paradigm(text: str) -> str:
    paradigm = _optional_paradigm(text)
    if paradigm is None:
        raise GrammarError("agentic trajectory needs a <paradigm> tag")
    return paradigm


def _parse_attrs(attr_str: str, allowed: tuple[str, ...]) -> dict[str, str]:
    attrs: dict[str, str] = {}
    pos = 0
    for match in _ATTR_RE.finditer(attr_str):
        if attr_str[pos : match.start()].strip():
            raise GrammarError(
                f"unparseable content in attributes: {attr_str[pos:match.start()].strip()!r}"
            )
        name = match.group(1).lower()
        if name in attrs:
            raise GrammarError(f"duplicate attribute {name!r}")
        if name not in allowed:
            raise GrammarError(f"unknown attribute {name!r}")
        attrs[name] = next(g for g in match.groups()[1:] if g is not None)
        pos = match.end()
    if attr_str[pos:].strip():
        raise GrammarError(f"unparseable content in attributes: {attr_str[pos:].strip()!r}")
    return attrs


def _parse_simple_steps(text: str) -> tuple[RouteCall, ...]:
    steps: list[RouteCall] = []
    for match in _ROUTE_RE.finditer(text):
        attrs = _parse_attrs(match.group(1), ("model",))
        if not attrs.get("model", "").strip():
            raise GrammarError("route is missing the required 'model' attribute")
        query = match.group(2).strip()
        if not query:
            raise GrammarError("route query is empty")
        steps.append(RouteCall(model=attrs["model"].strip().lower(), query=query))
    if not steps:
        raise GrammarError("no <route> tag found")
    return tuple(steps)


def _parse_agentic_steps(paradigm: str, text: str) -> tuple[RouteCall, ...]:
    specs = PARADIGM_SPECS[paradigm]
    layer_matches = list(_LAYER_RE.finditer(text))
    if len(layer_matches) != len(specs):
        raise GrammarError(
            f"paradigm {paradigm!r} has {len(specs)} layers, "
            f"found {len(layer_matches)} <layer> blocks"
        )

    layer_ids: dict[int, tuple[str, ...]] = {}
    completed_ids: set[str] = set()
    all_steps: list[RouteCall] = []
    for expected_index, (match, (role, lo, hi, refs_from)) in enumerate(
        zip(layer_matches, specs), start=1
    ):
        attrs = _parse_attrs(match.group(1), ("index",))
        if not attrs.get("index", "").strip().isdigit():
            raise GrammarError("layer is missing a valid 'index' attribute")
        if int(attrs["index"]) != expected_index:
            raise GrammarError(
                f"expected layer index {expected_index}, got {attrs['index']!r}"
            )

        routes = _ROUTE_RE.findall(match.group(2))
        if not lo <= len(routes) <= hi:
            raise GrammarError(
                f"layer {expected_index} of {paradigm!r} takes {lo}-{hi} routes, "
                f"got {len(routes)}"
            )
        required_refs = {
            rid for i in refs_from for rid in layer_ids.get(i, ())
        }

        for position, (attr_str, body) in enumerate(routes, start=1):
            rattrs = _parse_attrs(attr_str, ("id", "model", "role", "refs"))
            for required in ("id", "model", "role"):
                if not rattrs.get(required, "").strip():
                    raise GrammarError(f"route is missing required attribute {required!r}")
            rid = rattrs["id"].strip()
            if not _ROUTE_ID_RE.fullmatch(rid):
                raise GrammarError(f"route id must be '<layer>-<index>', got {rid!r}")
            if rid != f"{expected_index}-{position}":
                raise GrammarError(f"expected route id {expected_index}-{position}, got {rid!r}")
            if rid in completed_ids:
                raise GrammarError(f"duplicate route id {rid!r}")
            if rattrs["role"].strip().lower() != role:
                raise GrammarError(
                    f"layer {expected_index} of {paradigm!r} requires role {role!r}, "
                    f"got {rattrs['role'].strip()!r}"
                )
            refs = tuple(p for p in re.split(r"[,\s]+", rattrs.get("refs", "").strip()) if p)
            if not refs_from:
                if refs:
                    raise GrammarError(f"route {rid} is in the first layer and must not carry refs")
            else:
                unknown = [r for r in refs if r not in completed_ids]
                if unknown:
                    raise GrammarError(f"route {rid} references unavailable ids {unknown}")
                if set(refs) != required_refs:
                    raise GrammarError(
                        f"route {rid} must reference exactly {sorted(required_refs)}, "
                        f"got {sorted(refs)}"
                    )
            query = body.strip()
            if not query:
                raise GrammarError(f"route {rid} has an empty task")
            completed_ids.add(rid)
            all_steps.append(
                RouteCall(
                    model=rattrs["model"].strip().lower(),
                    query=query,
                    route_id=rid,
                    role=rattrs["role"].strip().lower(),
                    refs=refs,
                )
            )
        layer_ids[expected_index] = tuple(
            rid for rid in completed_ids if rid.startswith(f"{expected_index}-")
        )
    return tuple(all_steps)