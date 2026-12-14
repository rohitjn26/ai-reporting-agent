"""explain_change as the agent sees it: run through LangGraph's ToolNode, with
Cube faked by the in-memory grouping from test_drill."""
import json

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.prebuilt import ToolNode

from graph import agent
from graph import query_builder as qb
from test_drill import FACTS, META, fake_cube

BUILT = {"measures": ["sales.revenue"],
         "time_dimensions": [{"dimension": "sales.created_at", "dateRange": "last month"}]}
ARGS = {"measure": "sales.revenue", "time_dimension": "sales.created_at", "period": "last month"}


def _patch_cube(monkeypatch, facts=FACTS, meta=META):
    cube = fake_cube(facts)

    async def fetch_meta():
        return meta, []

    async def load(client, q):
        q = {**q, "time_dimensions": q.pop("timeDimensions", [])}
        for td in q["time_dimensions"]:      # Cube resolves "last month" (today: April 2026)
            if td.get("dateRange") == "last month":
                td["dateRange"] = ["2026-03-01", "2026-03-31"]
        rows = await cube(q)
        return {"data": rows, "query": {"timeDimensions": [
            {**td, "dateRange": [f"{d}T00:00:00.000" for d in td["dateRange"]]}
            for td in q["time_dimensions"] if td.get("dateRange")]}}

    async def no_joins():            # one cube: every dimension is on it
        return []

    async def plans(q):
        return None

    monkeypatch.setattr(agent, "_library_configs", no_joins)
    monkeypatch.setattr(agent, "_plan_error", plans)
    monkeypatch.setattr(agent, "_fetch_cube_metadata", fetch_meta)
    monkeypatch.setattr(agent, "_cube_load", load)
    return cube


async def _call(history, args=ARGS):
    call = AIMessage(content="", tool_calls=[{"id": "x1", "name": "explain_change", "args": args}])
    out = await ToolNode([agent.explain_change]).ainvoke({"messages": history + [call]})
    return json.loads(out["messages"][-1].content)


def _history(*builds, ask="why is revenue down last month?"):
    return [HumanMessage(content=ask),
            *(ToolMessage(content=json.dumps(b), name="build_query", tool_call_id=f"b{i}")
              for i, b in enumerate(builds))]


async def test_explains_the_drop_against_the_previous_month(monkeypatch):
    _patch_cube(monkeypatch)
    out = await _call(_history(BUILT))
    assert out["period"] == ["2026-03-01", "2026-03-31"]
    # March (31 days) vs the same 31 days of the week, 5 weeks earlier — not February
    assert out["compare_period"] == ["2026-01-25", "2026-02-24"]
    assert out["compare_basis"] == "same days of the week, 5 weeks earlier"
    assert "compare_adjusted" not in out
    assert (out["before"], out["after"], out["change"], out["pct_change"]) == (1000, 900, -100, -10)
    top = out["drivers"][0]
    assert top["dimension"] == "sales.region"
    assert top["members"][0] == {"value": "West", "before": 300, "after": 210, "change": -90,
                                 "after_vs_before": 0.7, "share_of_change": 0.9}
    assert out["after_vs_before"] == 0.9
    assert out["inside_top"]["segment"] == {"sales.region": "West"}
    assert out["chart_query"]["dimensions"] == ["sales.region"]
    assert "note" not in out
    assert "where, not why" in out["instruction"]       # no invented reasons in the answer


async def test_needs_build_query_first(monkeypatch):
    cube = _patch_cube(monkeypatch)
    out = await _call(_history())
    assert out["guard"] == "build_query_required" and cube.queries == []


async def test_refuses_a_ratio_measure(monkeypatch):
    # a hand-written ratio (type number) has no row count to weight it — averages do
    ratio = {"name": "sales.revenue_per_order", "aggType": "number"}
    _patch_cube(monkeypatch, meta=[{**META[0], "measures": META[0]["measures"] + [ratio]}])
    built = {**BUILT, "measures": ["sales.revenue_per_order"]}
    out = await _call(_history(built), {**ARGS, "measure": "sales.revenue_per_order"})
    assert "can't be split" in out["error"] and "numerator" in out["instruction"]


async def test_a_compare_period_with_the_same_weekdays_is_used_as_asked(monkeypatch):
    _patch_cube(monkeypatch)
    out = await _call(_history(BUILT), {**ARGS, "compare_period": ["2026-01-25", "2026-02-24"]})
    assert out["compare_period"] == ["2026-01-25", "2026-02-24"] and "compare_adjusted" not in out


async def test_the_users_compare_period_is_kept_even_with_other_weekdays(monkeypatch):
    _patch_cube(monkeypatch)
    out = await _call(_history(BUILT, ask="why is revenue down vs February?"),
                      {**ARGS, "compare_period": ["2026-02-01", "2026-02-28"]})
    assert out["compare_period"] == ["2026-02-01", "2026-02-28"] and "compare_adjusted" not in out
    assert out["compare_basis"] == "the period you asked for"
    assert "31 vs 28 days" in out["length_note"]


async def test_an_overlapping_compare_period_falls_back_to_the_default(monkeypatch):
    _patch_cube(monkeypatch)
    out = await _call(_history(BUILT, ask="revenue compared to mid-March"),
                      {**ARGS, "compare_period": ["2026-03-15", "2026-04-15"]})
    assert out["compare_period"] == ["2026-01-25", "2026-02-24"]
    assert out["compare_adjusted"]["asked"] == ["2026-03-15", "2026-04-15"]


async def test_no_driver_is_said_plainly_not_left_for_the_model_to_fill(monkeypatch):
    flat = [{**f, "region": "West", "channel": "Web"} for f in FACTS]   # nothing to split by
    _patch_cube(monkeypatch, facts=flat)
    out = await _call(_history(BUILT))
    assert "drivers" not in out and "skipped" not in out
    nd = out["no_driver"]
    assert nd["dimensions_checked"] >= 2 and "sales.region" not in nd["examples"]
    assert "region" in nd["examples"]
    assert "Do NOT" in nd["instruction"]



async def test_a_comparison_the_user_did_not_ask_for_is_ignored(monkeypatch):
    _patch_cube(monkeypatch)
    out = await _call(_history(BUILT), {**ARGS, "compare_period": ["2026-02-01", "2026-02-28"]})
    assert out["compare_period"] == ["2026-01-25", "2026-02-24"]        # the default window
    assert "didn't name a comparison" in out["compare_note"]


async def test_a_period_written_as_text_is_sent_back(monkeypatch):
    cube = _patch_cube(monkeypatch)
    out = await _call(_history(BUILT), {**ARGS, "period": "November to December"})
    assert "explicit dates" in out["error"] and cube.queries == []


async def test_an_empty_period_says_where_the_data_is(monkeypatch):
    _patch_cube(monkeypatch)

    async def span(measure, td, filters):
        return ("2026-02", "2026-03")
    monkeypatch.setattr(agent, "_data_span", span)
    out = await _call(_history(BUILT), {**ARGS, "period": ["2025-01-01", "2025-01-31"]})
    assert "No data between" in out["error"] and "2026-02 to 2026-03" in out["error"]


async def test_the_n_months_before_is_placed_next_to_the_period(monkeypatch):
    _patch_cube(monkeypatch)
    out = await _call(_history(BUILT, ask="why is revenue down compared to the 2 months before?"),
                      {**ARGS, "compare_period": "the 2 months before"})
    assert out["compare_period"] == qb.window_before(out["period"][0], 2, "month")
    assert out["compare_basis"] == "the period you asked for"
