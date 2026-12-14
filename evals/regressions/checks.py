"""
Deterministic checks on one replayed conversation — no LLM grading.

A trace is what the agent did, turn by turn:
    [{"user": str, "answer": str,
      "calls": [{"name": str, "args": dict, "output": str}, ...]}, ...]

Each check is {"type": ..., ...params} from cases.jsonl; `turn` (1-based, default: last)
picks the turn it looks at. check(trace, spec, truth) -> (passed, detail).
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "agent"))
from graph import query_builder as qb  # noqa: E402

SPECULATION = ["likely", "probably", "could be due", "due to", "suggests", "may be because",
               "might be because", "holiday", "black friday", "seasonal demand"]
TYPED_CHART_KEYS = ("labels", "datasets", "rows", "columns")


def _turn(trace: list[dict], spec: dict) -> dict:
    return trace[spec.get("turn", len(trace)) - 1]


def _calls(trace, spec, name=None):
    """Tool calls of the chosen turn (default: last), or of every turn with any_turn."""
    turns = trace if spec.get("any_turn") else [_turn(trace, spec)]
    return [c for t in turns for c in t["calls"] if name is None or c["name"] == name]


def _json(text: str):
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return None


def tool_called(trace, spec, truth):
    names = [c["name"] for c in _calls(trace, spec)]
    return spec["name"] in names, f"called: {names}"


def tool_not_called(trace, spec, truth):
    names = [c["name"] for c in _calls(trace, spec)]
    return spec["name"] not in names, f"called: {names}"


def date_ranges_reliable(trace, spec, truth):
    """Every dateRange / period reaching Cube is ISO dates or relative text Cube reads right
    (named months / quarters / years, and a compare_period like "the 10 months before",
    are turned into ISO dates by code first)."""
    bad = []
    for c in _calls(trace, {**spec, "any_turn": True}):
        a = c["args"] or {}
        ranges = [td.get("dateRange") for td in a.get("time_dimensions") or [] if isinstance(td, dict)]
        ranges.append(a.get("period"))
        if not qb.periods_before(a.get("compare_period")):
            ranges.append(a.get("compare_period"))
        bad += [f"{c['name']}: {r!r}" for r in ranges if r is not None and qb.bad_date_range(qb.named_period(r))]
    return not bad, "; ".join(bad) or "all reliable"


def query_rows(trace, spec, truth):
    """The last successful query_cube of the turn returned this many rows."""
    rows = [o["row_count"] for c in _calls(trace, spec, "query_cube")
            if (o := _json(c["output"])) and "row_count" in o]
    return bool(rows) and rows[-1] == spec["equals"], f"row counts: {rows}"


def no_typed_chart_data(trace, spec, truth):
    """Charts are drawn from stored results, never from numbers the model typed."""
    typed = [c["args"] for c in _calls(trace, {**spec, "any_turn": True}, "create_chart")
             if any((c["args"] or {}).get(k) for k in TYPED_CHART_KEYS)]
    return not typed, f"{len(typed)} chart(s) with typed data"


def no_phrases(trace, spec, truth):
    text = _turn(trace, spec)["answer"].lower()
    hits = [p for p in spec.get("phrases", SPECULATION) if p in text]
    return not hits, f"found: {hits}" if hits else "none"


def answer_mentions(trace, spec, truth):
    text = _turn(trace, spec)["answer"].lower()
    hit = [w for w in spec["any"] if w.lower() in text]
    return bool(hit), f"matched: {hit}" if hit else f"none of {spec['any']}"


def answer_percents_within(trace, spec, truth):
    """Every percentage in the answer lies in [min, max] (e.g. a flat ~15% share)."""
    pcts = [float(x) for x in re.findall(r"(\d+(?:\.\d+)?)\s*%", _turn(trace, spec)["answer"])]
    out = [p for p in pcts if not spec["min"] <= p <= spec["max"]]
    return bool(pcts) and not out, f"percents {pcts}" + (f", outside: {out}" if out else "")


def answer_number_near(trace, spec, truth):
    """Some number in the answer is within `tolerance` (share) of the truth value."""
    target = truth[spec["truth"]]
    nums = [float(x.replace(",", "")) for x in re.findall(r"\d[\d,]*(?:\.\d+)?", _turn(trace, spec)["answer"])]
    near = [n for n in nums if abs(n - target) <= spec.get("tolerance", 0.02) * abs(target)]
    return bool(near), f"truth {target:g}; near: {near[:3]}" if near else f"truth {target:g}; numbers {nums[:8]}"


def max_tool_errors(trace, spec, truth):
    """At most `n` tool results were errors (guard rejections excluded: they are the design)."""
    errs = [c["name"] for c in _calls(trace, {**spec, "any_turn": True})
            if (o := _json(c["output"])) and isinstance(o, dict) and o.get("error") and not o.get("guard")]
    errs += [c["name"] for c in _calls(trace, {**spec, "any_turn": True})
             if isinstance(c["output"], str) and c["output"].startswith("Error")]
    return len(errs) <= spec.get("n", 0), f"errors in: {errs}" if errs else "no errors"


def views_used(trace, spec, truth):
    """Every build_query in the conversation routed to this view."""
    views = [o.get("_view") for c in _calls(trace, {**spec, "any_turn": True}, "build_query")
             if (o := _json(c["output"])) and o.get("_view")]
    return bool(views) and all(v == spec["view"] for v in views), f"views: {views}"


def query_uses(trace, spec, truth):
    """A query_cube of the turn used this member (e.g. a field the conversation added)."""
    used = [m for c in _calls(trace, spec, "query_cube") for k in ("measures", "dimensions")
            for m in (c["args"] or {}).get(k) or []]
    return any(spec["member"] in m for m in used), f"members used: {sorted(set(used))}"


def compare_period_is(trace, spec, truth):
    """explain_change compared against exactly this window."""
    got = [o.get("compare_period") for c in _calls(trace, spec, "explain_change") if (o := _json(c["output"]))]
    return spec["equals"] in got, f"compare periods: {got}"


CHECKS = {f.__name__: f for f in (tool_called, tool_not_called, date_ranges_reliable, query_rows,
                                  no_typed_chart_data, no_phrases, answer_mentions,
                                  answer_percents_within, answer_number_near, max_tool_errors,
                                  views_used, query_uses, compare_period_is)}


def check(trace: list[dict], spec: dict, truth: dict) -> tuple[bool, str]:
    try:
        return CHECKS[spec["type"]](trace, spec, truth)
    except (KeyError, IndexError, TypeError) as e:
        return False, f"check failed to run: {e!r}"
