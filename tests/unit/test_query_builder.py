"""Offline tests for the build_query component (no network — fake LLM)."""
import pytest

from graph import query_builder as qb


META = [{
    "name": "orders",
    "description": "Customer orders",
    "measures": [
        {"name": "orders.count", "type": "number", "shortTitle": "Order Count",
         "description": "Synonyms: order count, how many orders"},
        {"name": "orders.total_revenue", "type": "number", "shortTitle": "Total Revenue",
         "description": "Synonyms: revenue, sales, earnings"},
    ],
    "dimensions": [
        {"name": "orders.status", "type": "string", "shortTitle": "Status"},
        {"name": "orders.country", "type": "string", "shortTitle": "Country"},
        {"name": "orders.created_at", "type": "time", "shortTitle": "Order Date"},
    ],
}]


class FakeLLM:
    """Returns queued CubeQuery objects, one per .invoke call."""
    def __init__(self, *queries):
        self.queue = list(queries)
        self.calls = 0

    def invoke(self, msgs):
        self.calls += 1
        return self.queue.pop(0) if self.queue else self.queue and None


# A second view, so routing has something to choose between.
INVENTORY = {
    "name": "inventory",
    "description": "Warehouse stock levels",
    "measures": [
        {"name": "inventory.units_on_hand", "type": "number", "shortTitle": "Units On Hand"},
    ],
    "dimensions": [
        {"name": "inventory.warehouse", "type": "string", "shortTitle": "Warehouse"},
    ],
}
MULTI = META + [INVENTORY]


# ── to_query / render_schema ──────────────────────────────────────────────────

def test_to_query_drops_empties_and_serializes_time():
    q = qb.CubeQuery(
        measures=["orders.count"],
        time_dimensions=[qb.TimeDimension(dimension="orders.created_at", granularity="month")],
    ).to_query()
    assert q == {"measures": ["orders.count"],
                 "time_dimensions": [{"dimension": "orders.created_at", "granularity": "month"}]}
    assert "dimensions" not in q and "order" not in q and "limit" not in q


def test_render_schema_includes_names_and_descriptions():
    text = qb.render_schema(META)
    assert "orders.total_revenue" in text
    assert "revenue, sales, earnings" in text        # synonyms reach the prompt
    assert "Measures:" in text and "Dimensions:" in text


# ── validate_query ────────────────────────────────────────────────────────────

def test_validate_clean_query():
    assert qb.validate_query({"measures": ["orders.count"], "dimensions": ["orders.status"]}, META) == []


def test_validate_catches_hallucinated_measure():
    problems = qb.validate_query({"measures": ["orders.profit"]}, META)
    assert any("orders.profit" in p for p in problems)


def test_validate_catches_wrong_kind():
    # using a dimension as a measure
    problems = qb.validate_query({"measures": ["orders.status"]}, META)
    assert any("orders.status" in p and "measure" in p for p in problems)


def test_validate_requires_measures():
    assert any("no measures" in p for p in qb.validate_query({"dimensions": ["orders.status"]}, META))


def test_validate_checks_order_and_filter_members():
    p1 = qb.validate_query({"measures": ["orders.count"], "order": {"orders.nope": "desc"}}, META)
    assert any("orders.nope" in p for p in p1)
    p2 = qb.validate_query(
        {"measures": ["orders.count"], "filters": [{"member": "orders.ghost", "operator": "equals", "values": ["x"]}]},
        META,
    )
    assert any("orders.ghost" in p for p in p2)


def test_validate_time_dimension_must_be_a_dimension():
    p = qb.validate_query(
        {"measures": ["orders.count"], "time_dimensions": [{"dimension": "orders.count", "granularity": "month"}]},
        META,
    )
    assert any("orders.count" in x for x in p)


def test_validate_catches_cross_view_mixing():
    # revenue lives in orders, units in inventory — a single query can't span both.
    p = qb.validate_query(
        {"measures": ["orders.total_revenue", "inventory.units_on_hand"]}, MULTI
    )
    assert any("multiple views" in x for x in p)


# ── select_view / routing ─────────────────────────────────────────────────────

class FakeSelector:
    """Returns a queued ViewSelection per .invoke call."""
    def __init__(self, *selections):
        self.queue = list(selections)
        self.calls = 0

    def invoke(self, msgs):
        self.calls += 1
        return self.queue.pop(0)


def _plain(q: dict) -> dict:
    """The query without the router's _view/_view_reason annotations."""
    return {k: v for k, v in q.items() if not k.startswith("_view")}


def test_build_query_routes_to_chosen_view():
    selector = FakeSelector(qb.ViewSelection(view="orders", reason="revenue is in orders"))
    llm = FakeLLM(qb.CubeQuery(measures=["orders.total_revenue"], dimensions=["orders.country"]))
    q = qb.build_query("revenue by country", MULTI, llm=llm, view_llm=selector)
    assert selector.calls == 1
    assert _plain(q) == {"measures": ["orders.total_revenue"], "dimensions": ["orders.country"]}
    # the pick and the router's reason ride along for the query plan card
    assert q["_view"] == "orders" and q["_view_reason"] == "revenue is in orders"


def test_build_query_surfaces_view_boundary():
    # request spans views -> selector returns no view -> honest error, no query built.
    selector = FakeSelector(qb.ViewSelection(view=None, reason="needs orders and inventory"))
    llm = FakeLLM()  # must never be called
    q = qb.build_query("revenue vs stock levels", MULTI, llm=llm, view_llm=selector)
    assert q == {"_view_error": "needs orders and inventory"}
    assert llm.calls == 0


def test_single_view_skips_routing():
    # only one view -> no selector needed at all.
    llm = FakeLLM(qb.CubeQuery(measures=["orders.count"]))
    q = qb.build_query("how many orders", META, llm=llm)
    assert _plain(q) == {"measures": ["orders.count"]}
    assert q["_view_reason"] == "the only view available"


# ── build_query (with repair) ─────────────────────────────────────────────────

def test_build_query_clean_no_repair():
    llm = FakeLLM(qb.CubeQuery(measures=["orders.total_revenue"], dimensions=["orders.country"]))
    q = qb.build_query("revenue by country", META, llm=llm)
    assert llm.calls == 1
    assert _plain(q) == {"measures": ["orders.total_revenue"], "dimensions": ["orders.country"]}
    assert "_validation_problems" not in q


def test_build_query_repairs_once():
    llm = FakeLLM(
        qb.CubeQuery(measures=["orders.revenue"], dimensions=["orders.country"]),         # bad
        qb.CubeQuery(measures=["orders.total_revenue"], dimensions=["orders.country"]),   # fixed
    )
    q = qb.build_query("which countries make the most money?", META, llm=llm)
    assert llm.calls == 2
    assert q["measures"] == ["orders.total_revenue"]
    assert "_validation_problems" not in q


def test_build_query_surfaces_problems_if_still_bad():
    llm = FakeLLM(
        qb.CubeQuery(measures=["orders.revenue"]),   # bad
        qb.CubeQuery(measures=["orders.sales"]),     # still bad
    )
    q = qb.build_query("profit please", META, llm=llm, max_repairs=1)
    assert llm.calls == 2
    assert "_validation_problems" in q               # not silently shipped


def test_reads_as_is_passed_on_for_the_plan_card():
    llm = FakeLLM(qb.CubeQuery(measures=["orders.total_revenue"], dimensions=["orders.country"],
                               reads_as="Total revenue for each country"))
    q = qb.build_query("revenue by country", META, llm=llm)
    assert q["_reads_as"] == "Total revenue for each country"
    assert "reads_as" not in q          # never reaches query_cube as a field


def test_missing_part_is_reported_not_substituted():
    # "days between order and delivery" has no member: the builder names it, the
    # query is flagged (so query_cube is blocked and the agent offers to add it),
    # and no repair is attempted — a retry can't produce a member that doesn't exist
    llm = FakeLLM(qb.CubeQuery(measures=["orders.count"],
                               missing=["days between order and delivery"]))
    q = qb.build_query("distribution of days between order and delivery", META, llm=llm)
    assert llm.calls == 1
    assert q["_validation_problems"] == ["no field in the schema for: days between order and delivery"]
    assert "missing" not in q


# ── build_and_run (runtime-error repair) ──────────────────────────────────────

def test_build_and_run_success_first_try():
    llm = FakeLLM(qb.CubeQuery(measures=["orders.count"], dimensions=["orders.status"]))
    runs = {"n": 0}
    def run_fn(query):
        runs["n"] += 1
        return {"data": [{"orders.status": "done"}]}
    q, res = qb.build_and_run("orders by status", META, run_fn, llm=llm)
    assert runs["n"] == 1 and "data" in res


def test_build_and_run_repairs_on_cube_error():
    llm = FakeLLM(
        qb.CubeQuery(measures=["orders.count"], dimensions=["orders.status"]),   # build
        qb.CubeQuery(measures=["orders.count"], dimensions=["orders.country"]),  # repair after error
    )
    runs = {"n": 0}
    def run_fn(query):
        runs["n"] += 1
        return {"error": "some cube error"} if runs["n"] == 1 else {"data": [1]}
    q, res = qb.build_and_run("orders by status", META, run_fn, llm=llm)
    assert runs["n"] == 2 and "data" in res
    assert q["dimensions"] == ["orders.country"]     # the repaired query was used


def test_view_catalog_lists_every_cube_with_its_description_not_members():
    # a big view: 40 members from three cubes — the router sees all three, no member names
    view = {"name": "study", "description": "Flu study data.",
            "measures": [{"name": "study.participant_count", "aliasMember": "participant.count"}],
            "dimensions": [{"name": f"study.x{i}", "aliasMember": f"{c}.x{i}"}
                           for i, c in enumerate(["org"] * 13 + ["participant"] * 13 + ["site"] * 13)]}
    cubes = [{"name": "participant", "title": "Participants",
              "description": "Study participants (subjects, patients)."},
             {"name": "site", "description": "Clinical sites."}]
    cat = qb.render_view_catalog([view], cubes)
    assert "View: study — Flu study data." in cat
    assert "  - org" in cat                                  # no metadata -> name only
    assert "  - participant (Participants): Study participants (subjects, patients)." in cat
    assert "  - site: Clinical sites." in cat
    assert "x12" not in cat and "…" not in cat                # members never listed, no cap


def test_view_catalog_prefers_cubes_carried_in_view_meta():
    # outside dev mode private cubes aren't in /meta; the view's meta still describes them
    view = {"name": "study", "description": "Flu study.",
            "meta": {"cubes": [{"name": "participant", "title": "Participants",
                                "description": "People enrolled."}]},
            "dimensions": [{"name": "study.x", "aliasMember": "participant.x"}]}
    assert "  - participant (Participants): People enrolled." in qb.render_view_catalog([view])


def test_filters_have_one_shape_with_two_tolerated_spellings():
    f = qb.Filter.model_validate({"dimension": "orders.total", "operator": "gt", "value": 1})
    assert f.model_dump() == {"member": "orders.total", "operator": "gt", "values": ["1"]}
    assert qb.Filter.model_validate({"member": "orders.status", "operator": "notSet"}).values == []


@pytest.mark.parametrize("bad", [
    {"orders.country": "DE"},                                                   # shorthand
    {"orders.payment_sequential": {"gt": 1}},                                    # shorthand + operator
    {"member": "orders.created_at", "operator": "inDateRange", "values": ["2024-01-01", "2024-12-31"]},
    {"member": "orders.country", "operator": "equals"},                         # no values
])
def test_filters_that_dont_fit_are_rejected(bad):
    with pytest.raises(qb.ValidationError):
        qb.Filter.model_validate(bad)


def test_and_or_groups_and_named_periods():
    g = qb.FilterGroup.model_validate({"or": [{"member": "o.c", "operator": "equals", "values": ["FR"]},
                                              {"member": "o.c", "operator": "notSet"}]})
    assert g.model_dump(by_alias=True, exclude_none=True)["or"][1] == {"member": "o.c", "operator": "notSet", "values": []}
    with pytest.raises(qb.ValidationError):
        qb.TimeDimension.model_validate({"dimension": "o.created_at", "dateRange": "November to December"})
    assert qb.TimeDimension.model_validate({"dimension": "o.created_at", "dateRange": "last 2 years"})


def test_missing_written_as_one_string_is_accepted():
    assert qb.CubeQuery(measures=["o.count"], missing='["days between a and b"]').missing == ["days between a and b"]
    assert qb.CubeQuery(measures=["o.count"], missing="ratio of a to b").missing == ["ratio of a to b"]


def test_spec_problems_for_queries_passed_by_hand():
    assert qb.spec_problems({"filters": [{"member": "o.c", "operator": "equals", "values": ["DE"]}]}) == []
    probs = qb.spec_problems({"filters": [{"o.c": "DE"}],
                              "time_dimensions": [{"dimension": "o.t", "dateRange": "the 10 months before"}]})
    assert len(probs) == 2 and "explicit dates" in probs[1]


def test_a_reply_that_doesnt_fit_is_repaired_once():
    from langchain_core.messages import AIMessage
    try:
        qb.CubeQuery.model_validate({"measures": ["orders.count"], "filters": [{"orders.country": "DE"}]})
    except qb.ValidationError as e:
        err = e
    bad = {"raw": AIMessage(content="", tool_calls=[{"id": "1", "name": "CubeQuery",
                                                     "args": {"measures": ["orders.count"], "filters": [{"orders.country": "DE"}]}}]),
           "parsed": None, "parsing_error": err}
    good = qb.CubeQuery(measures=["orders.count"],
                        filters=[qb.Filter(member="orders.country", operator="equals", values=["DE"])])
    llm = FakeLLM(bad, good)
    q = qb.build_query("orders in Germany", META, llm=llm)
    assert llm.calls == 2 and "_validation_problems" not in q
    assert q["filters"] == [{"member": "orders.country", "operator": "equals", "values": ["DE"]}]


def test_router_is_told_which_view_the_conversation_uses():
    seen = []

    class Spy:
        def invoke(self, msgs):
            seen.extend(m[1] for m in msgs if isinstance(m[1], str))
            return qb.ViewSelection(view="orders", reason="r")
    qb.select_view("and by country?", MULTI, llm=Spy(), previous_view="orders")
    assert any("has been using the view orders" in t for t in seen)
    seen.clear()
    qb.select_view("and by country?", MULTI, llm=Spy(), previous_view="gone_view")   # not in schema
    assert not any("has been using" in t for t in seen)


# ── time windows ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("request_text,named", [
    ("freight charges for last 2 years", True), ("revenue in 2024", True), ("orders this month", True),
    ("sales since March", True), ("Q3 revenue", True), ("revenue year to date", True),
    ("revenue for the last two years", True), ("orders in the past few months", True),
    ("recent orders by status", True), ("sales lately", True),
    ("revenue by country", False), ("top 10 customers", False), ("orders per day of week", False)])
def test_a_named_time_window_needs_a_date_range(request_text, named):
    q = {"measures": ["orders.count"], "time_dimensions": [{"dimension": "orders.created_at", "granularity": "month"}]}
    assert (qb.period_problem(request_text, q) is not None) == named
    q["time_dimensions"][0]["dateRange"] = "last 2 years"
    assert qb.period_problem(request_text, q) is None


def test_a_filter_on_a_time_dimension_is_a_problem():
    q = {"measures": ["orders.count"], "filters": [
        {"member": "orders.created_at", "operator": "equals",
         "values": ["{'operator': 'inDateRange', 'values': ['2023-11-01', '2025-12-31']}"]}]}
    assert any("dateRange" in p for p in qb.validate_query(q, META))


def test_build_query_repairs_a_missing_date_range():
    llm = FakeLLM(
        qb.CubeQuery(measures=["orders.total_revenue"],
                     time_dimensions=[qb.TimeDimension(dimension="orders.created_at", granularity="year")]),
        qb.CubeQuery(measures=["orders.total_revenue"],
                     time_dimensions=[qb.TimeDimension(dimension="orders.created_at", granularity="year",
                                                       dateRange="last 2 years")]))
    q = qb.build_query("revenue for the last 2 years", META, llm=llm)
    assert llm.calls == 2 and q["time_dimensions"][0]["dateRange"] == "last 2 years"
    assert "_validation_problems" not in q


def test_a_window_carried_over_in_context_counts_too():
    q = {"measures": ["orders.count"], "time_dimensions": [{"dimension": "orders.created_at", "granularity": "month"}]}
    assert qb.period_problem("freight by month", q) is None
    assert qb.period_problem("freight by month", q, context="user asked for the last 2 years") is not None


def test_years_in_context_are_commentary_and_all_data_turns_the_check_off():
    q = {"measures": ["orders.count"], "time_dimensions": [{"dimension": "orders.created_at", "granularity": "month"}]}
    assert qb.period_problem("freight by month", q, context="Oct-Nov 2026 returned nothing") is None
    assert qb.period_problem("freight by month for all data available", q) is None
    assert qb.period_problem("show the whole history of 2024 freight", q) is None


@pytest.mark.parametrize("date_range,ok", [
    ("last 2 years", True), ("last 6 months", True), ("this year", True), ("today", True),
    (["2024-11-01", "2024-12-31"], True),
    ("November to December", False), ("last two years", False), ("3 months ago", False),
    ("2024", False), (["2024-11-01"], False)])
def test_only_reliable_date_ranges_pass(date_range, ok):
    assert (qb.bad_date_range(date_range) is None) == ok


def test_a_named_period_written_as_text_is_a_problem():
    q = {"measures": ["orders.count"], "time_dimensions": [
        {"dimension": "orders.created_at", "dateRange": "November to December"}]}
    assert any("explicit dates" in p for p in qb.validate_query(q, META))


@pytest.mark.parametrize("text,expected", [
    ("November 2025", ["2025-11-01", "2025-11-30"]),
    ("Feb 2024", ["2024-02-01", "2024-02-29"]),
    ("2025-11", ["2025-11-01", "2025-11-30"]),
    ("Q3 2025", ["2025-07-01", "2025-09-30"]),
    ("2025 q4", ["2025-10-01", "2025-12-31"]),
    ("2025", ["2025-01-01", "2025-12-31"]),
    ("last 2 years", "last 2 years"),
    ("Smarch 2025", "Smarch 2025"),
    ("November 2024 to December 2024", ["2024-11-01", "2024-12-31"]),
    ("August to October 2024", ["2024-08-01", "2024-10-31"]),
    ("from Nov to Feb 2025", ["2024-11-01", "2025-02-28"]),
    ("Q4 2024 - Q1 2025", ["2024-10-01", "2025-03-31"]),
    ("2025 to 2024", "2025 to 2024"),
    ("November to December", "November to December"),   # no year: still rejected
    (["2025-01-01", "2025-01-31"], ["2025-01-01", "2025-01-31"]),
])
def test_named_periods_become_iso_dates(text, expected):
    assert qb.named_period(text) == expected
    if isinstance(expected, list):
        td = qb.TimeDimension(dimension="v.d", dateRange=text)
        assert td.dateRange == expected


@pytest.mark.parametrize("text,start,expected", [
    ("the 10 months before", "2024-11-01", ["2024-01-01", "2024-10-31"]),
    ("the quarter before", "2025-01-01", ["2024-10-01", "2024-12-31"]),
    ("2 years prior", "2024-03-01", ["2022-03-01", "2024-02-29"]),
    ("the 4 weeks before", "2024-11-29", ["2024-11-01", "2024-11-28"]),
])
def test_a_window_before_the_period_is_placed_by_code(text, start, expected):
    assert qb.window_before(start, *qb.periods_before(text)) == expected


def test_periods_before_only_reads_that_shape():
    assert qb.periods_before("last 10 months") is None and qb.periods_before(["2024-01-01"]) is None


def test_a_share_returns_the_part_and_names_the_whole():
    llm = FakeLLM(qb.CubeQuery(measures=["orders.count"], filters=[
        {"member": "orders.status", "operator": "equals", "values": ["late"]}],
        share_of="all orders by country", dimensions=["orders.country"]))
    q = qb.build_query("share of late orders by country", META, llm=llm)
    assert q["_share_of"] == "all orders by country" and "_validation_problems" not in q
