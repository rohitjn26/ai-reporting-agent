"""
edit_cube_config — interactive cube config editor.

Fetches the current cube's fields, then does a single interrupt()
so the UI can render a form card. The user fills in all details
(field type, add/replace, key, SQL, aggregation/dim type, title)
and submits a JSON object. The tool parses that and returns just that
one field as a change for preview_cube_config_update, which merges it into
the existing config — so nothing else can be dropped along the way.
"""
import json, os, re
from typing import Annotated
import httpx
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState
from langgraph.types import interrupt

from graph.skills import with_skill

LIBRARY_API = os.environ.get("LIBRARY_API_URL", "http://localhost:3001")

# The agent's preview tool (checked_preview), set by build_agent: the change is staged as
# soon as the form is answered, so the model can't skip the preview and go to commit.
_preview = None


def use_preview(tool) -> None:
    global _preview
    _preview = tool


async def _lib_get(path: str) -> dict:
    async with httpx.AsyncClient(timeout=10) as c:
        r = await c.get(f"{LIBRARY_API}{path}")
        r.raise_for_status()
        return r.json()


# shortcut: word match on the user's latest message; fails open ("how did X change?"
# passes) — upgrade to a classifier if traces show forms opened unasked.
_ASKS_FOR_CHANGE = re.compile(
    r"\b(?:add|create|edit|change|modify|rename|update|remove|delete|fix|correct|save|"
    r"yes|yeah|yep|sure|ok|okay|go\s+ahead|do\s+it)\b", re.I)


def unasked_edit(messages: list) -> str | None:
    """Why the form must not open yet: the user's latest message neither asks for a schema
    change nor agrees to one (e.g. it's the data question whose field is missing)."""
    latest = next((m.content for m in reversed(messages or []) if isinstance(m, HumanMessage)
                   and isinstance(m.content, str)), None)
    if latest is None or _ASKS_FOR_CHANGE.search(latest):
        return None
    return ("Not opened: the user hasn't asked to change the schema. Tell them what's "
            "missing and ask whether to add it; call edit_cube_config only after they say yes.")


def rate_sql(condition: str) -> str:
    """A rate as an avg measure: 100 for a row where the condition holds, else 0 — so the
    average is the % of rows, and it filters, breaks down and explains like any average."""
    return f"CASE WHEN ({condition.strip()}) THEN 100.0 ELSE 0 END"


@tool
@with_skill("config-edit")
async def edit_cube_config(
    cube_name: str,
    intent: str,
    state: Annotated[dict, InjectedState],
    suggested_field_type: str = "",
    suggested_key: str = "",
    suggested_sql: str = "",
    suggested_type: str = "",
    suggested_title: str = "",
    suggested_running_total: bool = False,
    suggested_rate_condition: str = "",
) -> str:
    """
    Interactively gather everything needed to edit a cube config.
    Shows the user a form card to specify field type (measure/dimension),
    add-or-replace, key name, SQL expression, aggregation/dim type, and title.
    Returns the one changed field as `measures` or `dimensions` (a change, not
    the full list) for the main agent to pass to preview_cube_config_update
    as is.

    Args:
        cube_name:            name of the cube to edit (e.g. "orders")
        intent:               what the user wants to change, in plain English
        suggested_field_type: pre-fill form — "measure" or "dimension"
        suggested_key:        pre-fill form — snake_case name from the user's request
        suggested_sql:        pre-fill form — a SQL expression over the cube's base table
                              columns, e.g. for "bi-month": CASE WHEN EXTRACT(MONTH FROM
                              created_at) IN (1,2) THEN 'Jan-Feb' ... A measure's sql is a
                              column or row expression — never COUNT() / SUM().
        suggested_type:       pre-fill form — "string" for a grouping dimension, "sum" for
                              revenue-like measures, etc.
        suggested_title:      pre-fill form — human-readable display title
        suggested_running_total: pre-fill form — true for "cumulative" / "running total" /
                              "so far": there is no cumulative type, so use type count (sql:
                              the primary key) or sum with this flag
        suggested_rate_condition: pre-fill a RATE — the % of this cube's rows where a SQL
                              condition holds ("share of orders with a split payment").
                              Give just the condition on one row, e.g.
                              "{CUBE}.status = 'late'", or EXISTS (...) when it depends on
                              another table; the measure SQL is written for you. Offer
                              it after answering a share with create_chart's op: a saved
                              rate can be filtered, broken down and explained.
    """
    if (problem := unasked_edit(state.get("messages", []))):
        return json.dumps({"error": problem, "guard": "user_confirmation_required"})
    if suggested_rate_condition:
        suggested_field_type, suggested_type = "measure", "avg"
        suggested_sql = rate_sql(suggested_rate_condition)
    # ── fetch current config ──────────────────────────────────────────────────
    all_configs = await _lib_get("/v1/CUBE_CONFIG")
    config = next(
        (c for c in all_configs.get("data", []) if c["name"] == cube_name), None
    )
    if not config:
        names = [c["name"] for c in all_configs.get("data", [])]
        return json.dumps({"error": f"No cube named '{cube_name}'. Available: {names}"})

    config_id  = config["id"]
    data       = config.get("data", {})
    measures   = dict(data.get("measures",   {}))
    dimensions = dict(data.get("dimensions", {}))

    # ── single interrupt — present form card to user ─────────────────────────
    interrupt_payload = {
        "form_type":           "config_edit",
        "cube_name":           cube_name,
        "existing_measures":   list(measures.keys()),
        "existing_dimensions": list(dimensions.keys()),
    }
    # Pass any agent-supplied suggestions so the form can pre-populate.
    if suggested_field_type: interrupt_payload["suggested_field_type"] = suggested_field_type
    if suggested_key:        interrupt_payload["suggested_key"]        = suggested_key
    if suggested_sql:        interrupt_payload["suggested_sql"]        = suggested_sql
    if suggested_type:       interrupt_payload["suggested_type"]       = suggested_type
    if suggested_title:      interrupt_payload["suggested_title"]      = suggested_title
    if suggested_running_total: interrupt_payload["suggested_running_total"] = True

    raw_answer = interrupt(interrupt_payload)

    # ── parse answer ──────────────────────────────────────────────────────────
    try:
        ans = json.loads(raw_answer) if isinstance(raw_answer, str) else raw_answer
    except (json.JSONDecodeError, TypeError):
        return json.dumps({"error": f"Could not parse form answer: {raw_answer!r}"})

    if ans.get("rejected"):
        return json.dumps({
            "rejected": True, "feedback": ans.get("feedback") or "",
            "instruction": ("The user rejected this suggestion: do not preview or commit it. If "
                            "they said what to change, call edit_cube_config again with a "
                            "suggestion that follows their words exactly; otherwise ask what "
                            "they want instead."),
        })

    field_type = ans.get("field_type", "measure").strip().lower()
    action     = ans.get("action",     "add").strip().lower()
    key        = ans.get("key",        "").strip()
    sql_expr   = ans.get("sql",        "").strip()
    ftype      = ans.get("type",       "").strip().lower()
    title      = ans.get("title",      "").strip()

    if not key:
        return json.dumps({"error": "No field key provided."})

    spec = {"sql": sql_expr, "type": ftype, "title": title}
    if field_type == "measure" and ans.get("running_total"):
        # Cube has no "cumulative" type: a running total is the measure summed
        # over everything up to each time bucket
        spec["rolling_window"] = {"trailing": "unbounded"}

    group = "measures" if field_type == "measure" else "dimensions"
    change = {
        "config_id":   config_id,
        "cube_name":   cube_name,
        "field_type":  field_type,
        "field_key":   key,
        "action":      action,
        # a change, not the full list — preview merges it into the existing fields
        group: {key: spec},
    }
    if _preview is None:
        return json.dumps(change, indent=2)
    staged = await _preview.ainvoke({"config_id": config_id, group: {key: spec}})
    try:
        staged = json.loads(staged)
    except (TypeError, ValueError):
        pass
    if isinstance(staged, dict) and staged.get("error"):
        # e.g. the SQL doesn't run against the table: the model fixes it and previews again
        return json.dumps({**change, "preview_error": staged}, indent=2)
    return json.dumps({**change, "staged": True, "preview": staged,
                       "instruction": "Staged, not saved. Tell the user in a line what changes "
                                      "(and anything in also_added), then ask whether to commit it."},
                      indent=2, default=str)
