"""The drill engine: candidates from /meta, the drill transform, and ranking —
run against a tiny in-memory fake of Cube so the scores come from real grouping."""
from datetime import date

import pytest

from graph.drill import (OTHER, Candidate, NotAdditive, bucket_range, candidates, change_note, records_query, same_weekdays_before, weekday_mix, default_compare,
                         drill, rank_breakdown, rank_change)

META = [{
    "name": "sales",
    "measures": [
        {"name": "sales.revenue", "aggType": "sum"},
        {"name": "sales.count", "aggType": "count"},
        {"name": "sales.avg_price", "aggType": "avg"},
    ],
    "dimensions": [
        {"name": "sales.order_id", "type": "number", "primaryKey": True},
        {"name": "sales.customer_id", "type": "string"},
        {"name": "sales.region", "type": "string"},
        {"name": "sales.channel", "type": "string"},
        {"name": "sales.is_gift", "type": "boolean"},
        {"name": "sales.amount", "type": "number"},
        {"name": "sales.created_at", "type": "time"},
    ],
}]

SCOPE = {"measures": ["sales.revenue"], "time_dimensions": [{"dimension": "sales.created_at"}]}
FEB, MAR = ["2026-02-01", "2026-02-28"], ["2026-03-01", "2026-03-31"]


def _row(day, region, channel, revenue, gift=False, customer="c1"):
    return {"created_at": date.fromisoformat(day), "region": region, "channel": channel,
            "is_gift": gift, "customer_id": customer, "revenue": revenue}


# Feb → Mar: total 1000 → 900. Region: West carries the drop (300 → 210 is
# -90 of the -100 although West is 30% of the base). Channel: both halves dip ~evenly.
FACTS = [
    _row("2026-02-10", "West", "Web", 150), _row("2026-02-11", "West", "Store", 150),
    _row("2026-02-12", "East", "Web", 350), _row("2026-02-13", "East", "Store", 350),
    _row("2026-03-10", "West", "Web", 105), _row("2026-03-11", "West", "Store", 105),
    _row("2026-03-12", "East", "Web", 343), _row("2026-03-13", "East", "Store", 347),
]


def fake_cube(facts):
    """Group `facts` the way Cube would for the query shapes the engine sends."""
    queries = []

    async def run(q):
        queries.append(q)
        rows = list(facts)
        for f in q.get("filters", []):
            col = f["member"].split(".")[1]
            rows = [r for r in rows if str(r[col]) in f["values"]]
        keys = [d.split(".")[1] for d in q.get("dimensions", [])]
        for td in q.get("time_dimensions", []):
            if td.get("dateRange"):
                lo, hi = (date.fromisoformat(x) for x in td["dateRange"])
                rows = [r for r in rows if lo <= r["created_at"] <= hi]
            if td.get("granularity"):
                keys.append(("created_at", td["granularity"]))
        groups = {}
        for r in rows:
            k = tuple(r[c] if isinstance(c, str) else _trunc(r["created_at"], c[1]) for c in keys)
            groups[k] = groups.get(k, 0) + (1 if q["measures"][0] == "sales.count" else r["revenue"])
        out = []
        for k, v in groups.items():
            row = {q["measures"][0]: str(v)}
            for c, val in zip(keys, k):
                row["sales." + c if isinstance(c, str) else f"sales.created_at.{c[1]}"] = val
            out.append(row)
        return out[: q.get("limit", 10_000)]

    run.queries = queries
    return run


def _trunc(d, gran):
    if gran == "month":
        return f"{d:%Y-%m}-01T00:00:00.000"
    return f"{d.isoformat()}T00:00:00.000"


# ── candidates ────────────────────────────────────────────────────────────────

def test_candidates_come_from_meta_and_skip_ids_numbers_and_used_members():
    q = {"measures": ["sales.revenue"], "dimensions": ["sales.region"],
         "filters": [{"member": "sales.channel", "operator": "equals", "values": ["Web"]}],
         "time_dimensions": [{"dimension": "sales.created_at", "granularity": "month"}]}
    assert candidates(q, META) == [Candidate("sales.created_at", "week"), Candidate("sales.is_gift")]


def test_no_time_candidate_below_day():
    q = {"measures": ["sales.revenue"],
         "time_dimensions": [{"dimension": "sales.created_at", "granularity": "day"}]}
    assert all(not c.is_time for c in candidates(q, META))


# ── drill ─────────────────────────────────────────────────────────────────────

def test_drill_filters_the_clicked_member_and_groups_by_the_next():
    q = {"measures": ["sales.revenue"], "dimensions": ["sales.region"],
         "order": {"sales.region": "asc", "sales.revenue": "desc"}, "limit": 5}
    out = drill(q, {"sales.region": "West"}, Candidate("sales.channel"))
    assert out == {"measures": ["sales.revenue"], "dimensions": ["sales.channel"],
                   "filters": [{"member": "sales.region", "operator": "equals", "values": ["West"]}],
                   "order": {"sales.revenue": "desc"}}


def test_drill_into_a_null_member_uses_notset():
    out = drill({"measures": ["sales.revenue"], "dimensions": ["sales.region"]},
                {"sales.region": None}, Candidate("sales.channel"))
    assert out["filters"] == [{"member": "sales.region", "operator": "notSet"}]


def test_drill_into_a_time_bucket_narrows_the_range_and_steps_finer():
    q = {"measures": ["sales.revenue"],
         "time_dimensions": [{"dimension": "sales.created_at", "granularity": "month",
                              "dateRange": "this year"}]}
    out = drill(q, {"sales.created_at.month": "2026-02-01T00:00:00.000"},
                Candidate("sales.created_at", "week"))
    assert out["time_dimensions"] == [{"dimension": "sales.created_at", "granularity": "week",
                                       "dateRange": ["2026-02-01", "2026-02-28"]}]


def test_drill_from_a_time_bucket_into_a_dimension_drops_the_time_axis():
    q = {"measures": ["sales.revenue"],
         "time_dimensions": [{"dimension": "sales.created_at", "granularity": "month"}]}
    out = drill(q, {"sales.created_at.month": "2026-03-01T00:00:00.000"}, Candidate("sales.region"))
    assert out["dimensions"] == ["sales.region"]
    assert out["time_dimensions"] == [{"dimension": "sales.created_at",
                                       "dateRange": ["2026-03-01", "2026-03-31"]}]


@pytest.mark.parametrize("value,gran,expected", [
    ("2024-02-01T00:00:00.000", "month", ["2024-02-01", "2024-02-29"]),
    ("2026-10-01T00:00:00.000", "quarter", ["2026-10-01", "2026-12-31"]),
    ("2026-01-01T00:00:00.000", "year", ["2026-01-01", "2026-12-31"]),
    ("2026-03-02T00:00:00.000", "week", ["2026-03-02", "2026-03-08"]),
    ("2026-03-02", "day", ["2026-03-02", "2026-03-02"]),
])
def test_bucket_range(value, gran, expected):
    assert bucket_range(value, gran) == expected


# ── rank_change ───────────────────────────────────────────────────────────────

async def test_region_outranks_channel_and_west_leads():
    report = await rank_change(SCOPE, META, fake_cube(FACTS),
                               time_dimension="sales.created_at", period=MAR, compare_period=FEB)
    assert (report.base, report.current, report.delta) == (1000, 900, -100)
    top, second = report.rankings[:2]
    assert top.candidate.member == "sales.region"
    assert top.score == pytest.approx(1.2)                     # |−90 − (−30)| + |−10 − (−70)|
    assert second.candidate.member == "sales.channel"
    assert second.score == pytest.approx(0.04)
    west = top.members[0]
    assert (west.value, west.delta, west.contribution) == ("West", -90, pytest.approx(0.9))
    assert west.surprise == pytest.approx(-60)


async def test_skips_members_with_too_many_values_and_single_member_dims():
    facts = [_row("2026-02-01", "West", "Web", 10, customer=f"x{i}") for i in range(5)] + \
            [_row("2026-03-01", "West", "Web", 5, customer=f"y{i}") for i in range(5)]
    meta = [{**META[0], "dimensions": META[0]["dimensions"] + [
        {"name": "sales.customer", "type": "string"}]}]
    report = await rank_change(SCOPE, meta, fake_cube([{**f, "customer": f["customer_id"]} for f in facts]),
                               time_dimension="sales.created_at", period=MAR, compare_period=FEB,
                               max_members=3)
    assert report.skipped["sales.customer"] == "more than 3 members"
    assert report.skipped["sales.region"] == "only one member"


async def test_new_member_carries_its_whole_delta_as_surprise():
    facts = FACTS + [_row("2026-03-20", "North", "Web", 200)]
    report = await rank_change(SCOPE, META, fake_cube(facts),
                               time_dimension="sales.created_at", period=MAR, compare_period=FEB)
    region = next(r for r in report.rankings if r.candidate.member == "sales.region")
    north = next(m for m in region.members if m.value == "North")
    assert (north.base, north.delta, north.surprise) == (0, 200, 200)


async def test_tiny_members_fold_into_other():
    facts = FACTS + [_row("2026-02-14", f"Tiny{i}", "Web", 1) for i in range(3)]
    report = await rank_change(SCOPE, META, fake_cube(facts),
                               time_dimension="sales.created_at", period=MAR, compare_period=FEB)
    region = next(r for r in report.rankings if r.candidate.member == "sales.region")
    assert {m.value for m in region.members} == {"West", "East", OTHER}


async def test_a_nested_finer_split_does_not_beat_its_parent():
    # customers sit inside regions; West's drop is spread over many West customers
    facts = [_row("2026-02-01", "West", "Web", 100, customer=f"w{i}") for i in range(6)] + \
            [_row("2026-02-01", "East", "Web", 100, customer=f"e{i}") for i in range(6)] + \
            [_row("2026-03-01", "West", "Web", 50, customer=f"w{i}") for i in range(6)] + \
            [_row("2026-03-01", "East", "Web", 100, customer=f"e{i}") for i in range(6)]
    meta = [{**META[0], "dimensions": META[0]["dimensions"] + [
        {"name": "sales.customer", "type": "string"}]}]
    report = await rank_change(SCOPE, meta, fake_cube([{**f, "customer": f["customer_id"]} for f in facts]),
                               time_dimension="sales.created_at", period=MAR, compare_period=FEB)
    assert report.rankings[0].candidate.member == "sales.region"


async def test_a_failing_probe_is_reported_not_mistaken_for_empty():
    cube = fake_cube(FACTS)

    async def run(q):
        if "sales.channel" in q.get("dimensions", []):
            raise RuntimeError('column "day_count" does not exist')
        return await cube(q)

    report = await rank_change(SCOPE, META, run,
                               time_dimension="sales.created_at", period=MAR, compare_period=FEB)
    assert report.skipped["sales.channel"].startswith("query failed: column")
    breakdown = await rank_breakdown({"measures": ["sales.revenue"]}, META, run)
    assert breakdown.skipped["sales.channel"].startswith("query failed")


async def test_ratio_measures_are_refused():
    with pytest.raises(NotAdditive):
        await rank_change({**SCOPE, "measures": ["sales.avg_price"]}, META, fake_cube(FACTS),
                          time_dimension="sales.created_at", period=MAR, compare_period=FEB)


async def test_flat_total_with_offsetting_moves_still_scores():
    facts = [_row("2026-02-01", "West", "Web", 100), _row("2026-02-01", "East", "Web", 100),
             _row("2026-03-01", "West", "Web", 50), _row("2026-03-01", "East", "Web", 150)]
    report = await rank_change(SCOPE, META, fake_cube(facts),
                               time_dimension="sales.created_at", period=MAR, compare_period=FEB)
    assert report.delta == 0
    region = report.rankings[0]
    assert region.candidate.member == "sales.region" and region.score == pytest.approx(0.5)
    assert all(m.contribution is None for m in region.members)


# ── rank_breakdown ────────────────────────────────────────────────────────────

async def test_breakdown_prefers_the_concentrated_dimension():
    # region: West 900 / East 100 (concentrated); channel: Web 500 / Store 500 (even)
    facts = [_row("2026-03-01", "West", "Web", 450), _row("2026-03-01", "West", "Store", 450),
             _row("2026-03-02", "East", "Web", 50), _row("2026-03-02", "East", "Store", 50)]
    report = await rank_breakdown({"measures": ["sales.revenue"]}, META, fake_cube(facts))
    assert [r.candidate.member for r in report.rankings][:2] == ["sales.region", "sales.channel"]
    assert report.rankings[1].score == pytest.approx(0)       # 50/50 split says nothing
    assert report.rankings[0].members[0].value == "West"


async def test_breakdown_of_a_ratio_lists_candidates_unscored():
    report = await rank_breakdown({"measures": ["sales.avg_price"]}, META, fake_cube(FACTS))
    assert report.rankings and all(r.score is None for r in report.rankings)
    assert [r.candidate.member for r in report.rankings] == ["sales.region", "sales.channel"]


async def test_breakdown_time_candidate_keeps_buckets_in_order():
    q = {"measures": ["sales.revenue"],
         "time_dimensions": [{"dimension": "sales.created_at", "granularity": "month"}]}
    report = await rank_breakdown(q, META, fake_cube(FACTS))
    week = next(r for r in report.rankings if r.candidate.is_time)
    assert week.candidate == Candidate("sales.created_at", "week")
    values = [m.value for m in week.members]
    assert values == sorted(values)


# ── periods, noise, duplicates ────────────────────────────────────────────────

@pytest.mark.parametrize("period,expected", [
    (["2026-05-29", "2026-06-08"], ["2026-05-15", "2026-05-25"]),          # 11 days → 2 weeks back
    (["2026-10-12", "2026-10-18"], ["2026-10-05", "2026-10-11"]),          # a week → 1 week back
    (["2026-03-01T00:00:00.000", "2026-03-31T23:59:59.999"], ["2026-01-25", "2026-02-24"]),  # 31 days → 5 weeks
    (["2026-06-03", "2026-06-03"], ["2026-05-27", "2026-05-27"]),          # one day → same weekday last week
])
def test_comparison_has_the_same_length_and_weekdays(period, expected):
    got = same_weekdays_before(period)
    assert got == expected
    assert weekday_mix(got) == weekday_mix(period)
    assert got[1] < period[0][:10]                                         # never overlaps


def test_weekday_mix_counts_each_day():
    # Fri May 29 .. Mon Jun 8: two Fridays..Mondays, one Tuesday..Thursday
    assert weekday_mix(["2026-05-29", "2026-06-08"]) == [2, 1, 1, 1, 2, 2, 2]


def test_change_note():
    assert "noise" in change_note(8, 6, "count")              # 2 < 2·√14
    assert change_note(800, 600, "count") is None
    assert "under 2%" in change_note(1000, 990, "sum")
    assert change_note(1000, 900, "sum") is None


async def test_identical_dimensions_are_reported_once():
    meta = [{**META[0], "dimensions": META[0]["dimensions"] + [
        {"name": "sales.customer_region", "type": "string"}]}]
    facts = [{**f, "customer_region": f["region"]} for f in FACTS]
    report = await rank_change(SCOPE, meta, fake_cube(facts),
                               time_dimension="sales.created_at", period=MAR, compare_period=FEB)
    assert [r.candidate.member for r in report.rankings] == ["sales.region", "sales.channel"]
    assert report.skipped["sales.customer_region"] == "same values as sales.region"


# ── drill_members and records ─────────────────────────────────────────────────

def _with_drill_members(*names):
    m = META[0]
    measures = [{**x, "drillMembers": list(names)} if x["name"] == "sales.revenue" else x
                for x in m["measures"]]
    dims = [{**d, "aliasMember": "orders." + d["name"].split(".")[1]} for d in m["dimensions"]]
    return [{**m, "measures": measures, "dimensions": dims}]


def test_drill_members_come_first_by_view_or_cube_name():
    meta = _with_drill_members("orders.channel", "sales.is_gift", "orders.nope")
    cands = candidates({"measures": ["sales.revenue"]}, meta)
    assert [c.member for c in cands] == ["sales.channel", "sales.is_gift", "sales.region"]


def test_records_use_generic_columns_without_drill_members():
    q = {"measures": ["sales.revenue", "sales.count"], "dimensions": ["sales.region"],
         "time_dimensions": [{"dimension": "sales.created_at", "granularity": "month",
                              "dateRange": "this year"}]}
    out = records_query(q, {"sales.region": "West", "sales.created_at.month": "2026-03-01T00:00:00.000"}, META)
    assert out == {
        "measures": ["sales.revenue"],                       # a count per record is just 1
        "dimensions": ["sales.created_at", "sales.region", "sales.channel", "sales.is_gift"],
        "filters": [{"member": "sales.region", "operator": "equals", "values": ["West"]}],
        "time_dimensions": [{"dimension": "sales.created_at", "dateRange": ["2026-03-01", "2026-03-31"]}],
        "ungrouped": True, "limit": 100}


def test_records_use_drill_members_when_listed():
    out = records_query({"measures": ["sales.revenue"], "dimensions": ["sales.region"]},
                        {"sales.region": "West"}, _with_drill_members("orders.customer_id", "sales.channel"))
    assert out["dimensions"] == ["sales.customer_id", "sales.channel"]


# ── ordering by join distance; refusing splits that double-count or can't be read ──

from graph.drill import cube_distances, join_edges  # noqa: E402

CUBE_SQL = '''SELECT count("resp".id) FROM app.org AS "org"
LEFT JOIN app.site AS "site" ON "org".id = "site".org
LEFT JOIN app.participant AS "part" ON "part".site = "site".id
LEFT JOIN app.response AS "resp" ON "part".id = "resp".participant
LEFT JOIN app.event AS "event" ON "part".id = "event".participant  GROUP BY 1 LIMIT 1'''


def test_join_edges_read_parent_and_child_whichever_side_of_on_they_are():
    assert join_edges(CUBE_SQL) == [("org", "site"), ("site", "part"), ("part", "resp"), ("part", "event")]


def test_cube_distances_put_the_path_to_the_root_before_side_branches():
    d = cube_distances(join_edges(CUBE_SQL), "resp")
    assert d["resp"] == (0, 0) and d["part"] == (1, 0) and d["site"] == (2, 0) and d["org"] == (3, 0)
    assert d["event"] == (2, 1)          # as far as site, but a side branch


WIDE = [{"name": "v", "measures": [{"name": "v.count", "aggType": "count", "aliasMember": "resp.count"}],
         "dimensions": [
             {"name": f"v.{cube}_{col}", "type": "string", "aliasMember": f"{cube}.{col}"}
             for cube, cols in {
                 "org":   ["type", "data_source", "plan", "name"],
                 "site":  ["type", "data_source", "address", "country", "name"],
                 "part":  ["type", "data_source", "status", "email"],
                 "resp":  ["type", "data_source", "answer"],
                 "event": ["type", "data_source", "title"],
             }.items() for col in cols]}]


def test_with_distances_near_cubes_and_label_columns_come_first():
    order = [c.member for c in candidates({"measures": ["v.count"]}, WIDE,
                                          cube_distances(join_edges(CUBE_SQL), "resp"))]
    # nearest cube first, then up the path; the side branch after site (same distance), root last
    cubes = list(dict.fromkeys(m.split(".")[1].split("_")[0] for m in order[:15]))
    assert cubes == ["resp", "part", "site", "event", "org"]
    site = [m for m in order if m.startswith("v.site_")]
    assert site[:2] == ["v.site_name", "v.site_country"]      # label, then category
    assert site.index("v.site_type") > site.index("v.site_country")   # boilerplate after own columns


def test_without_distances_model_order_is_kept():
    order = [c.member for c in candidates({"measures": ["v.count"]}, WIDE)]
    assert order[0] == "v.org_type"


async def test_a_split_that_double_counts_is_refused():
    cube = fake_cube(FACTS)

    async def run(q):
        rows = await cube(q)
        if "sales.channel" in q.get("dimensions", []):   # channel reached through a fan-out join
            rows = [{**r, "sales.revenue": str(float(r["sales.revenue"]) * 2)} for r in rows]
        return rows

    report = await rank_change(SCOPE, META, run, time_dimension="sales.created_at",
                               period=MAR, compare_period=FEB)
    assert "add up to" in report.skipped["sales.channel"]
    assert "sales.channel" not in [r.candidate.member for r in report.rankings]
    breakdown = await rank_breakdown({"measures": ["sales.revenue"]}, META, run)
    assert "add up to" in breakdown.skipped["sales.channel"]


async def test_ids_and_json_values_are_skipped_as_unreadable():
    facts = [{**f, "region": {"West": "69e6a5eda8281e62845ad69d", "East": "69e6a5eea8281e62845ad6d1"}[f["region"]]}
             for f in FACTS]
    report = await rank_change(SCOPE, META, fake_cube(facts), time_dimension="sales.created_at",
                               period=MAR, compare_period=FEB)
    assert report.skipped["sales.region"] == "its values are ids or JSON, not readable labels"


async def test_a_breakdown_where_one_value_is_almost_everything_goes_last():
    # channel: Web holds 99% of revenue; region splits it in a way worth seeing
    facts = [_row("2026-03-01", "West", "Web", 400), _row("2026-03-02", "East", "Web", 590),
             _row("2026-03-03", "East", "Store", 10)]
    report = await rank_breakdown({"measures": ["sales.revenue"]}, META, fake_cube(facts))
    order = [r.candidate.member for r in report.rankings]
    assert order.index("sales.region") < order.index("sales.channel")
    assert "sales.channel" in order          # moved to the end, not dropped


# ── a selected range of points / rows ─────────────────────────────────────────

from graph.drill import narrow, segment_filter  # noqa: E402
from graph import query_builder as qb  # noqa: E402

DAILY = {"measures": ["sales.revenue"],
         "time_dimensions": [{"dimension": "sales.created_at", "granularity": "day", "dateRange": "this year"}]}


def test_a_range_of_days_becomes_one_date_range_with_the_gaps_inside():
    q = narrow(DAILY, {"sales.created_at.day": ["2026-02-10T00:00:00.000", "2026-02-13T00:00:00.000",
                                                "2026-02-11T00:00:00.000"]})
    assert q["time_dimensions"][0]["dateRange"] == ["2026-02-10", "2026-02-13"]


def test_a_range_of_months_spans_whole_months():
    monthly = {**DAILY, "time_dimensions": [{"dimension": "sales.created_at", "granularity": "month"}]}
    q = narrow(monthly, {"sales.created_at.month": ["2026-02-01T00:00:00.000", "2026-03-01T00:00:00.000"]})
    assert q["time_dimensions"][0]["dateRange"] == ["2026-02-01", "2026-03-31"]


def test_drilling_a_range_into_a_dimension_keeps_the_range_and_drops_the_axis():
    out = drill(DAILY, {"sales.created_at.day": ["2026-02-10T00:00:00.000", "2026-02-12T00:00:00.000"]},
                Candidate("sales.region"))
    assert out["dimensions"] == ["sales.region"]
    assert out["time_dimensions"] == [{"dimension": "sales.created_at", "dateRange": ["2026-02-10", "2026-02-12"]}]


@pytest.mark.parametrize("value,expected", [
    (["West", "East"], {"member": "sales.region", "operator": "equals", "values": ["West", "East"]}),
    (["West", "West"], {"member": "sales.region", "operator": "equals", "values": ["West"]}),
    (["West", None], {"or": [{"member": "sales.region", "operator": "equals", "values": ["West"]},
                             {"member": "sales.region", "operator": "notSet"}]}),
    ([None], {"member": "sales.region", "operator": "notSet"}),
])
def test_several_selected_values_become_an_any_of_filter(value, expected):
    assert segment_filter("sales.region", value) == expected


def test_validation_looks_inside_and_or_filters():
    bad = {"measures": ["sales.revenue"],
           "filters": [{"or": [{"member": "sales.region", "operator": "set"},
                               {"member": "sales.nope", "operator": "set"}]}]}
    assert any("sales.nope" in p for p in qb.validate_query(bad, META))


def test_default_compare_matches_weekdays_for_short_periods_only():
    assert default_compare(["2026-03-01", "2026-03-31"]) == (
        ["2026-01-25", "2026-02-24"], "same days of the week, 5 weeks earlier")
    # 22 months: the equally long window just before, not an odd whole-week shift
    assert default_compare(["2020-01-01", "2021-10-31"]) == (
        ["2018-03-02", "2019-12-31"], "the 670 days just before")


async def test_change_from_cells_matches_rank_change():
    """One cells query per period gives the same ranking as one query per dimension."""
    from graph.drill import change_from_cells
    dims = ["sales.region", "sales.channel", "sales.is_gift"]
    rows = fake_cube(FACTS)

    async def cells(period):
        got = await rows({"measures": ["sales.revenue"], "dimensions": dims,
                          "time_dimensions": [{"dimension": "sales.created_at", "dateRange": period}]})
        return {tuple(r[d] for d in dims): float(r["sales.revenue"]) for r in got}

    flat = await rank_change(SCOPE, META, fake_cube(FACTS), time_dimension="sales.created_at",
                             period=MAR, compare_period=FEB)
    viac = change_from_cells("sales.revenue", dims, await cells(FEB), await cells(MAR), "sum")
    assert (viac.base, viac.current, viac.delta) == (flat.base, flat.current, flat.delta)
    top_flat, top_cells = flat.rankings[0], viac.rankings[0]
    assert top_cells.candidate.member == top_flat.candidate.member == "sales.region"
    assert top_cells.score == pytest.approx(top_flat.score)
    assert [(m.value, m.delta) for m in top_cells.members] == [(m.value, m.delta) for m in top_flat.members]
