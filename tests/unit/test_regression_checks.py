"""The regression suite's checks (evals/regressions/checks.py) on hand-made traces."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "evals" / "regressions"))
import checks  # noqa: E402


def call(name, args=None, output=None):
    return {"name": name, "args": args or {}, "output": json.dumps(output) if isinstance(output, dict) else (output or "")}


def turn(answer, *calls, user="q"):
    return {"user": user, "answer": answer, "calls": list(calls)}


def ok(trace, spec, truth=None):
    return checks.check(trace, spec, truth or {})[0]


def test_tool_called_looks_at_the_last_turn_unless_asked():
    trace = [turn("a", call("explain_change")), turn("b", call("query_cube"))]
    assert not ok(trace, {"type": "tool_called", "name": "explain_change"})
    assert ok(trace, {"type": "tool_called", "name": "explain_change", "turn": 1})


def test_date_ranges_must_be_reliable_everywhere():
    good = [turn("x", call("build_query", {"time_dimensions": [{"dimension": "t", "dateRange": "last 2 years"}]}),
                 call("explain_change", {"period": ["2025-11-01", "2025-11-30"]}))]
    bad = [turn("x", call("explain_change", {"period": "November to December"}))]
    assert ok(good, {"type": "date_ranges_reliable"}) and not ok(bad, {"type": "date_ranges_reliable"})


def test_typed_chart_numbers_are_caught():
    typed = [turn("x", call("create_chart", {"chart_type": "line", "labels": ["Jan"], "datasets": [{"data": [1]}]}))]
    stored = [turn("x", call("create_chart", {"chart_type": "line", "result_id": "r_1"}))]
    assert not ok(typed, {"type": "no_typed_chart_data"}) and ok(stored, {"type": "no_typed_chart_data"})


def test_speculation_phrases():
    assert not ok([turn("Freight rose, likely due to holiday demand.")], {"type": "no_phrases"})
    assert ok([turn("Electronics accounts for 71% of the increase.")], {"type": "no_phrases"})


def test_percents_must_all_be_in_range():
    spec = {"type": "answer_percents_within", "min": 13.5, "max": 17.5}
    assert ok([turn("Split payments are 15.0% in Jan and 14.8% in Dec.")], spec)
    assert not ok([turn("15.0% in Jan, rising to 19.5% in Dec.")], spec)
    assert not ok([turn("no numbers here")], spec)


def test_number_near_the_database_truth():
    spec = {"type": "answer_number_near", "truth": "n", "tolerance": 0.01}
    assert ok([turn("9,131 orders had a second payment.")], spec, {"n": 9131})
    assert not ok([turn("About 10,000 orders.")], spec, {"n": 9131})


def test_tool_errors_but_not_guard_rejections():
    trace = [turn("x", call("query_cube", output={"error": "Rejected: …", "guard": "build_query_required"}),
                  call("query_cube", output={"error": "invalid input syntax for type bigint"}))]
    assert ok(trace, {"type": "max_tool_errors", "n": 1}) and not ok(trace, {"type": "max_tool_errors", "n": 0})


def test_views_and_rows_and_compare_period():
    trace = [turn("x", call("build_query", output={"_view": "regress_view"}),
                  call("query_cube", output={"row_count": 24}),
                  call("explain_change", output={"compare_period": ["2025-10-01", "2025-10-31"]}))]
    assert ok(trace, {"type": "views_used", "view": "regress_view"})
    assert not ok(trace, {"type": "views_used", "view": "other_view"})
    assert ok(trace, {"type": "query_rows", "equals": 24})
    assert ok(trace, {"type": "compare_period_is", "equals": ["2025-10-01", "2025-10-31"]})


def test_every_case_uses_known_checks():
    cases = [json.loads(l) for l in open(Path(checks.__file__).parent / "cases.jsonl") if l.strip()]
    assert len(cases) >= 12
    assert all(s["type"] in checks.CHECKS for c in cases for s in c["checks"])


def test_query_uses_a_member():
    t = [turn("x", call("query_cube", {"measures": ["v.items_avg_freight_per_item"]}))]
    assert ok(t, {"type": "query_uses", "member": "avg_freight_per_item"})
    assert not ok(t, {"type": "query_uses", "member": "total_freight"})
