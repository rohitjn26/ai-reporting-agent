"""Keeping big query results out of the agent's context:
compact query_cube results, create_chart from a result_id, the slim
get_cube_metadata catalog, and the build_query prompt-cache breakpoint."""
import json

import pytest

from graph import agent
from graph import query_builder as qb

Q = {"measures": ["s.revenue"], "dimensions": ["s.country"], "filters": [],
     "time_dimensions": [], "limit": 1000, "order": {}}


def _raw(rows, sql="SELECT 1"):
    return json.dumps({"data": rows, "annotation": {"measures": {"s.revenue": {"title": "Revenue"}}},
                       "sql": sql})


def _rows(n):
    return [{"s.country": f"C{i}", "s.revenue": str(i * 10)} for i in range(n)]


# ── compact_result ────────────────────────────────────────────────────────────

def test_small_result_shows_every_row_and_keeps_sql():
    out = json.loads(agent.compact_result(Q, _raw(_rows(3))))
    assert out["row_count"] == 3 and len(out["rows"]) == 3
    assert out["columns"] == ["s.country", "s.revenue"]
    assert out["sql"] == "SELECT 1"          # the UI reads sql from this output
    assert "note" not in out
    assert agent._results[out["result_id"]]["rows"] == _rows(3)


def test_big_result_shows_a_preview_but_stores_everything():
    out = json.loads(agent.compact_result(Q, _raw(_rows(500))))
    assert out["row_count"] == 500
    assert len(out["rows"]) == agent.PREVIEW_ROWS
    assert "result_id" in out["note"]
    assert len(agent._results[out["result_id"]]["rows"]) == 500


def test_few_but_wide_rows_are_previewed_too():
    rows = [{"s.country": "x" * 2000, "s.revenue": "1"} for _ in range(50)]
    out = json.loads(agent.compact_result(Q, _raw(rows)))
    assert len(out["rows"]) == agent.PREVIEW_ROWS


@pytest.mark.parametrize("raw", ['{"error": "bad member"}', "not json", '{"guard": "x"}'])
def test_errors_and_odd_output_pass_through(raw):
    assert agent.compact_result(Q, raw) == raw


def test_old_results_are_evicted(monkeypatch):
    monkeypatch.setattr(agent, "_RESULTS_KEPT", 2)
    ids = [json.loads(agent.compact_result(Q, _raw(_rows(1))))["result_id"] for _ in range(3)]
    assert ids[0] not in agent._results and ids[2] in agent._results


# ── create_chart from a result_id ─────────────────────────────────────────────

@pytest.fixture
def rendered(monkeypatch):
    calls = []
    monkeypatch.setattr(agent, "render_chart", lambda *a: calls.append(a) or "<html>")
    monkeypatch.setattr(agent, "serve_chart", lambda *a, **k: None)
    return calls


def test_chart_from_result_id_uses_all_rows(rendered):
    rid = json.loads(agent.compact_result(Q, _raw(_rows(500))))["result_id"]
    msg = agent.create_chart.invoke({"chart_type": "bar", "result_id": rid,
                                     "mapping": {"label_dimension": "s.country",
                                                 "series_measures": ["s.revenue"]}})
    assert "Chart rendered" in msg
    chart_type, labels, datasets, *_ = rendered[0]
    assert chart_type == "bar" and len(labels) == 500
    assert datasets[0]["label"] == "Revenue" and datasets[0]["data"][3] == 30


def test_table_from_result_id_needs_no_mapping(rendered):
    rid = json.loads(agent.compact_result(Q, _raw(_rows(4))))["result_id"]
    agent.create_chart.invoke({"chart_type": "table", "result_id": rid})
    _, _, _, _, columns, rows = rendered[0]
    assert columns == ["s.country", "Revenue"] and len(rows) == 4


def test_bad_mapping_is_reported_not_rendered(rendered):
    rid = json.loads(agent.compact_result(Q, _raw(_rows(4))))["result_id"]
    out = json.loads(agent.create_chart.invoke({"chart_type": "bar", "result_id": rid,
                                                "mapping": {"label_dimension": "s.city",
                                                            "series_measures": ["s.revenue"]}}))
    assert "s.city" in out["details"][0] and not rendered


def test_time_dimension_accepted_under_its_row_name(rendered):
    # The model read "s.created.week" off the rows and passed that; it used to be
    # rejected as "not one of the query's dimensions ['s.created']".
    q = {"measures": ["s.revenue"], "dimensions": [], "filters": [], "limit": 1000, "order": {},
         "time_dimensions": [{"dimension": "s.created", "granularity": "week"}]}
    rows = [{"s.created.week": "2026-05-04T00:00:00.000", "s.revenue": "166"}]
    rid = json.loads(agent.compact_result(q, _raw(rows)))["result_id"]
    msg = agent.create_chart.invoke({"chart_type": "bar", "result_id": rid,
                                     "mapping": {"label_dimension": "s.created.week",
                                                 "series_measures": ["s.revenue"]}})
    assert "Chart rendered" in msg
    assert rendered[0][2][0]["data"] == [166]


def test_wrong_granularity_suffix_is_still_rejected(rendered):
    q = {"measures": ["s.revenue"], "dimensions": [], "filters": [], "limit": 1000, "order": {},
         "time_dimensions": [{"dimension": "s.created", "granularity": "week"}]}
    rid = json.loads(agent.compact_result(q, _raw([])))["result_id"]
    out = json.loads(agent.create_chart.invoke({"chart_type": "bar", "result_id": rid,
                                                "mapping": {"label_dimension": "s.created.month",
                                                            "series_measures": ["s.revenue"]}}))
    assert "s.created.month" in out["details"][0] and not rendered


def test_unknown_result_id_asks_for_a_rerun(rendered):
    out = json.loads(agent.create_chart.invoke({"chart_type": "bar", "result_id": "r_gone"}))
    assert "query_cube again" in out["error"] and not rendered


def test_numbers_cannot_be_typed_into_a_chart():
    assert not {"labels", "datasets", "columns", "rows"} & set(agent.create_chart.args)


def _bar(**kw):
    return json.loads(agent.create_chart.invoke({"chart_type": "bar", **kw,
                                                 "mapping": {"label_dimension": "s.country",
                                                             "series_measures": ["s.revenue"]}}))


def test_share_of_two_results_is_computed_per_label(rendered):
    part = json.loads(agent.compact_result(Q, _raw([{"s.country": "DE", "s.revenue": "15"},
                                                    {"s.country": "FR", "s.revenue": "3"}])))["result_id"]
    # the total lists the labels in another order and has one the part lacks
    whole = json.loads(agent.compact_result(Q, _raw([{"s.country": "FR", "s.revenue": "0"},
                                                     {"s.country": "DE", "s.revenue": "100"},
                                                     {"s.country": "IT", "s.revenue": "9"}])))["result_id"]
    out = _bar(result_id=part, op="share", other_result_id=whole)
    _, labels, datasets, *_ = rendered[0]
    assert labels == ["DE", "FR"] and datasets[0]["data"] == [15.0, None]   # ÷0 -> gap, not a number
    assert datasets[0]["label"] == "Revenue as % of Revenue"
    assert out["summary"][0]["max"] == {"label": "DE", "value": 15.0} and out["summary"][0]["points"] == 1


def test_ratio_of_two_measures_in_one_result(rendered):
    q = {**Q, "measures": ["s.revenue", "s.orders"]}
    rid = json.loads(agent.compact_result(q, _raw([{"s.country": "DE", "s.revenue": "50", "s.orders": "4"}])))["result_id"]
    agent.create_chart.invoke({"chart_type": "bar", "result_id": rid, "op": "ratio",
                               "mapping": {"label_dimension": "s.country",
                                           "series_measures": ["s.revenue", "s.orders"]}})
    assert rendered[0][2][0]["data"] == [12.5]


def test_op_refuses_a_result_cut_off_at_its_limit(rendered):
    part = json.loads(agent.compact_result({**Q, "limit": 3}, _raw(_rows(3))))["result_id"]
    whole = json.loads(agent.compact_result(Q, _raw(_rows(3))))["result_id"]
    assert "cut off" in _bar(result_id=part, op="share", other_result_id=whole)["error"] and not rendered


def test_op_errors_are_explained(rendered):
    rid = json.loads(agent.compact_result(Q, _raw(_rows(3))))["result_id"]
    assert "op must be" in _bar(result_id=rid, op="sum")["error"]
    assert "two series_measures" in _bar(result_id=rid, op="ratio")["error"]
    assert "query_cube again" in _bar(result_id=rid, op="share", other_result_id="r_gone")["error"]
    assert not rendered


def test_time_series_summary_has_ends_and_biggest_moves():
    d = agent.describe_series(["Jan", "Feb", "Mar", "Apr"], {"label": "x", "data": [100, None, 50, 150]},
                              is_time=True, additive=True)
    assert d["min"] == {"label": "Mar", "value": 50.0} and d["total"] == 300.0
    assert d["first"]["label"] == "Jan" and d["change_first_to_last_pct"] == 50.0
    assert d["biggest_moves"][0] == {"label": "Apr", "from": "Mar", "change_pct": 200.0}


def test_moves_of_a_share_are_in_points():
    d = agent.describe_series(["Jul", "Aug"], {"label": "share", "data": [14.7, 16.9]},
                              is_time=True, additive=False, in_points=True)
    assert d["biggest_moves"] == [{"label": "Aug", "from": "Jul", "change_pts": 2.2}]
    assert d["change_first_to_last_pts"] == 2.2 and "change_first_to_last_pct" not in d


def test_category_summary_shares_only_for_additive_measures():
    labels, data = [f"C{i}" for i in range(7)], [70, 10, 5, 5, 4, 3, 3]
    d = agent.describe_series(labels, {"label": "rev", "data": data}, is_time=False, additive=True)
    assert d["top"][0] == {"label": "C0", "value": 70.0, "share_pct": 70.0}
    assert d["top_share_pct"] == 94.0 and len(d["bottom"]) == 5
    avg = agent.describe_series(labels, {"label": "avg", "data": data}, is_time=False, additive=False)
    assert "total" not in avg and "share_pct" not in avg["top"][0] and "top_share_pct" not in avg


def test_big_results_carry_a_summary_of_all_rows():
    out = json.loads(agent.compact_result(Q, _raw(_rows(500)), additive={"s.revenue"}))
    s = out["summary"][0]
    assert s["points"] == 500 and s["max"] == {"label": "C499", "value": 4990.0}
    assert s["total"] == sum(i * 10 for i in range(500))
    assert "summary" not in json.loads(agent.compact_result(Q, _raw(_rows(3))))   # small: rows are shown


def test_a_result_cut_at_its_limit_has_no_total():
    out = json.loads(agent.compact_result({**Q, "limit": 500}, _raw(_rows(500)), additive={"s.revenue"}))
    assert "limit of 500" in out["truncated"]
    assert "total" not in out["summary"][0] and "share_pct" not in out["summary"][0]["top"][0]


def test_monthly_result_is_summarised_as_a_time_series():
    q = {"measures": ["s.revenue"], "dimensions": [], "filters": [], "limit": 1000, "order": {},
         "time_dimensions": [{"dimension": "s.created", "granularity": "month"}]}
    rows = [{"s.created.month": f"{2000 + i // 12}-{i % 12 + 1:02d}-01T00:00:00.000",
             "s.revenue": str(i)} for i in range(1, 150)]
    s = json.loads(agent.compact_result(q, _raw(rows)))["summary"][0]
    assert s["first"]["label"] == "Feb 2000" and "biggest_moves" in s and "total" not in s


# ── get_cube_metadata: catalog first, one view on request ─────────────────────

META = [
    {"name": "sales", "description": "Orders", "measures": [{"name": "sales.revenue", "type": "number"}],
     "dimensions": [{"name": "sales.country", "type": "string", "description": "ship-to country"}]},
    {"name": "raw_orders", "public": False, "measures": [], "dimensions": []},
]


def test_metadata_catalog_lists_views_without_members(cube_server_mod):
    out = cube_server_mod.format_metadata(META)
    assert "sales" in out and "1 measures, 1 dimensions" in out
    assert "sales.revenue" not in out and "raw_orders" not in out


def test_metadata_for_one_view_lists_members(cube_server_mod):
    out = cube_server_mod.format_metadata(META, "sales")
    assert "sales.revenue" in out and "ship-to country" in out


def test_metadata_unknown_view_names_the_real_ones(cube_server_mod):
    assert "Available: sales" in cube_server_mod.format_metadata(META, "nope")


class _FakeMetaTool:
    def __init__(self):
        self.calls = []

    async def ainvoke(self, args):
        self.calls.append(args)
        return f"schema for {args.get('view') or 'all'}"


def test_agent_metadata_tool_requires_a_non_data_purpose():
    gated = agent.gated_cube_metadata(_FakeMetaTool())
    props = gated.tool_call_schema.model_json_schema()
    assert "purpose" in props["required"]
    assert set(props["properties"]["purpose"]["enum"]) == {"schema_question", "config_edit"}
    with pytest.raises(Exception):          # no purpose -> the call never reaches Cube
        gated.invoke({"view": "sales"})


async def test_agent_metadata_tool_passes_the_view_through():
    fake = _FakeMetaTool()
    gated = agent.gated_cube_metadata(fake)
    out = await gated.ainvoke({"purpose": "schema_question", "view": "sales"})
    assert out == "schema for sales" and fake.calls == [{"view": "sales"}]


# ── build_query caches the schema ─────────────────────────────────────────────

def test_build_query_marks_the_schema_for_caching():
    seen = []

    class LLM:
        def invoke(self, msgs):
            seen.append(msgs)
            return qb.CubeQuery(measures=["sales.revenue"])

    view = [{"name": "sales", "measures": [{"name": "sales.revenue", "type": "number"}], "dimensions": []}]
    qb.build_query("revenue", view, llm=LLM())
    schema_msg = seen[0][1][1]
    assert schema_msg[0]["text"].startswith("Schema:")
    assert schema_msg[0]["cache_control"] == {"type": "ephemeral"}


async def test_an_empty_ranged_result_says_what_period_the_data_covers(monkeypatch):
    import json
    from graph import agent

    async def rows(client, q):
        assert q["time_dimensions"][0]["granularity"] == "month"
        return [{"v.created_at.month": "2019-01-01T00:00:00.000"}, {"v.created_at.month": "2025-12-01T00:00:00.000"}]
    monkeypatch.setattr(agent, "_load_rows", rows)
    q = {"measures": ["v.freight"], "time_dimensions": [{"dimension": "v.created_at", "dateRange": "last 2 months"}]}
    out = json.loads(await agent._with_data_span(q, json.dumps({"row_count": 0, "rows": []})))
    assert "from 2019-01 to 2025-12" in out["note"] and "last 2 months" in out["note"]
    full = json.dumps({"row_count": 3, "rows": [1, 2, 3]})
    assert await agent._with_data_span(q, full) == full                  # only empty results


def test_inline_leaves_dollar_signs_inside_labels_alone():
    from graph import agent
    sql = "SELECT CASE WHEN v < $1 THEN '1: under $250' ELSE '$2,500+' END FROM t WHERE d >= $2"
    assert agent._inline(sql, [250, "2024-01-01"]) == \
        "SELECT CASE WHEN v < '250' THEN '1: under $250' ELSE '$2,500+' END FROM t WHERE d >= '2024-01-01'"
