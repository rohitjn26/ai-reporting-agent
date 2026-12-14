"""
Unit tests for agent/graph/config_editor.py::edit_cube_config.

The tool does one network fetch (`_lib_get`) and one `interrupt()` that pauses for
the UI form answer. Both are monkeypatched so we can drive the parsing logic in
isolation, without a running library API or a LangGraph runtime.
"""
import json

import pytest
from langchain_core.messages import HumanMessage

from graph import config_editor


@pytest.fixture
def patch_lib(monkeypatch):
    """Make `_lib_get` return a canned single-cube config listing."""
    config = {
        "id": "cfg-123",
        "name": "orders",
        "data": {
            "measures": {"count": {"sql": "id", "type": "count", "title": "Count"}},
            "dimensions": {"status": {"sql": "status", "type": "string", "title": "Status"}},
        },
    }

    async def fake_lib_get(path):
        return {"data": [config]}

    monkeypatch.setattr(config_editor, "_lib_get", fake_lib_get)
    return config


def _patch_form_answer(monkeypatch, answer):
    """Make the interrupt() return `answer` as if the user submitted the form."""
    monkeypatch.setattr(config_editor, "interrupt", lambda payload: answer)


async def _run(asked="yes please add it", **kwargs):
    return await config_editor.edit_cube_config.ainvoke(
        {"state": {"messages": [HumanMessage(asked)]}, **kwargs})


async def test_unknown_cube_returns_error_with_available_names(monkeypatch, patch_lib):
    _patch_form_answer(monkeypatch, {})  # never reached
    out = json.loads(await _run(cube_name="widgets", intent="add something"))
    assert "No cube named 'widgets'" in out["error"]
    assert "orders" in out["error"]


async def test_add_measure_returns_only_the_change(monkeypatch, patch_lib):
    _patch_form_answer(monkeypatch, json.dumps({
        "field_type": "measure", "action": "add", "key": "aov",
        "sql": "SUM(amount)/COUNT(id)", "type": "number", "title": "Avg Order Value",
    }))
    out = json.loads(await _run(cube_name="orders", intent="add average order value"))

    assert out["config_id"] == "cfg-123"
    assert out["field_type"] == "measure"
    assert out["field_key"] == "aov"
    assert out["action"] == "add"
    # just the new field — preview merges it, so existing ones can't be dropped
    assert out["measures"] == {"aov": {
        "sql": "SUM(amount)/COUNT(id)", "type": "number", "title": "Avg Order Value"
    }}
    assert "dimensions" not in out


async def test_add_dimension_returns_only_the_change(monkeypatch, patch_lib):
    _patch_form_answer(monkeypatch, json.dumps({
        "field_type": "dimension", "action": "add", "key": "bi_month",
        "sql": "CASE WHEN ... END", "type": "string", "title": "Bi-Month",
    }))
    out = json.loads(await _run(cube_name="orders", intent="add a bi-month bucket"))
    assert set(out["dimensions"]) == {"bi_month"}
    assert "measures" not in out


async def test_accepts_dict_answer_not_just_json_string(monkeypatch, patch_lib):
    # The UI may hand back a parsed dict rather than a JSON string.
    _patch_form_answer(monkeypatch, {
        "field_type": "measure", "action": "replace", "key": "count",
        "sql": "COUNT(DISTINCT id)", "type": "count_distinct", "title": "Unique",
    })
    out = json.loads(await _run(cube_name="orders", intent="make count distinct"))
    assert out["action"] == "replace"
    assert out["measures"]["count"]["type"] == "count_distinct"


async def test_missing_key_is_rejected(monkeypatch, patch_lib):
    _patch_form_answer(monkeypatch, json.dumps({"field_type": "measure", "key": ""}))
    out = json.loads(await _run(cube_name="orders", intent="add nameless field"))
    assert out["error"] == "No field key provided."


async def test_unparseable_answer_is_reported(monkeypatch, patch_lib):
    _patch_form_answer(monkeypatch, "this is not json")
    out = json.loads(await _run(cube_name="orders", intent="add field"))
    assert "Could not parse form answer" in out["error"]


async def test_running_total_becomes_an_unbounded_rolling_window(monkeypatch, patch_lib):
    _patch_form_answer(monkeypatch, json.dumps({
        "field_type": "measure", "action": "add", "key": "cumulative_count",
        "sql": "id", "type": "count", "title": "Participants so far", "running_total": True,
    }))
    out = json.loads(await _run(cube_name="orders", intent="cumulative count"))
    assert out["measures"]["cumulative_count"] == {
        "sql": "id", "type": "count", "title": "Participants so far",
        "rolling_window": {"trailing": "unbounded"}}


async def test_rejecting_the_suggestion_returns_the_feedback_not_a_change(monkeypatch, patch_lib):
    _patch_form_answer(monkeypatch, json.dumps(
        {"rejected": True, "feedback": "subtract the two timestamps, they are dates"}))
    out = json.loads(await _run(cube_name="orders", intent="add response time",
                                suggested_sql="response_time_days * 24"))
    assert out["rejected"] is True and out["feedback"].startswith("subtract")
    assert "do not preview or commit" in out["instruction"]
    assert "measures" not in out and "dimensions" not in out


async def test_a_rate_condition_prefills_an_avg_measure(monkeypatch, patch_lib):
    seen = {}
    monkeypatch.setattr(config_editor, "interrupt", lambda p: seen.update(p) or {"rejected": True})
    await _run(cube_name="orders", intent="share of late orders",
               suggested_rate_condition=" {CUBE}.status = 'late' ")
    assert seen["suggested_field_type"] == "measure" and seen["suggested_type"] == "avg"
    assert seen["suggested_sql"] == "CASE WHEN ({CUBE}.status = 'late') THEN 100.0 ELSE 0 END"


async def test_the_form_waits_until_the_user_asks(monkeypatch, patch_lib):
    opened = []
    monkeypatch.setattr(config_editor, "interrupt", lambda p: opened.append(p) or {"rejected": True})
    out = json.loads(await _run(asked="What is the average number of days between an order and its review?",
                                cube_name="orders", intent="add days to review"))
    assert out["guard"] == "user_confirmation_required" and not opened
    await _run(asked="ok, go ahead", cube_name="orders", intent="add days to review")
    assert opened


class _FakePreview:
    def __init__(self, reply):
        self.reply, self.calls = reply, []

    async def ainvoke(self, args):
        self.calls.append(args)
        return self.reply


_FORM = {"field_type": "measure", "action": "add", "key": "avg_freight",
         "sql": "freight", "type": "avg", "title": "Average Freight"}


async def test_the_change_is_staged_as_soon_as_the_form_is_answered(monkeypatch, patch_lib):
    _patch_form_answer(monkeypatch, _FORM)
    preview = _FakePreview(json.dumps({"status": "staged", "diff": "+ avg_freight"}))
    monkeypatch.setattr(config_editor, "_preview", preview)
    out = json.loads(await _run(cube_name="orders", intent="add avg freight"))
    assert preview.calls == [{"config_id": "cfg-123", "measures": {"avg_freight": {
        "sql": "freight", "type": "avg", "title": "Average Freight"}}}]
    assert out["staged"] and out["preview"]["diff"] == "+ avg_freight" and "ask" in out["instruction"]


async def test_a_preview_that_fails_is_returned_to_fix(monkeypatch, patch_lib):
    _patch_form_answer(monkeypatch, _FORM)
    monkeypatch.setattr(config_editor, "_preview", _FakePreview(json.dumps({"error": "Not staged", "columns": ["price"]})))
    out = json.loads(await _run(cube_name="orders", intent="add avg freight"))
    assert out["preview_error"]["columns"] == ["price"] and "staged" not in out


def test_commit_waits_for_a_yes_after_the_staged_edit():
    from langchain_core.messages import AIMessage, ToolMessage
    from graph import agent
    staged = ToolMessage(content='{"staged": true}', tool_call_id="t", name="edit_cube_config")
    assert agent.unconfirmed_commit([HumanMessage("add it"), AIMessage(""), staged])
    assert agent.unconfirmed_commit([HumanMessage("add it"), AIMessage(""), staged, HumanMessage("yes")]) is None
