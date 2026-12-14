"""Skills the harness adds to tool results (agent/graph/skills.py)."""
import json

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from graph import agent, skills


def _result(content):
    return ToolMessage(content=content, tool_call_id="t1")


def test_added_once_per_turn_and_again_next_turn():
    first = skills.attach("explain-why", json.dumps({"ok": 1}), [HumanMessage("why?")])
    assert json.loads(first)["how_to_report"] == skills.text("explain-why")
    same_turn = [HumanMessage("why?"), AIMessage(""), _result(first)]
    assert "how_to_report" not in json.loads(skills.attach("explain-why", '{"ok": 2}', same_turn))
    next_turn = same_turn + [HumanMessage("and in March?")]
    assert "how_to_report" in json.loads(skills.attach("explain-why", '{"ok": 3}', next_turn))


def test_not_added_to_errors_or_plain_text():
    assert skills.attach("explain-why", '{"error": "Not run"}', []) == '{"error": "Not run"}'
    assert skills.attach("explain-why", "plain text", []) == "plain text"


def test_decorated_tools_keep_their_schema():
    from graph import config_editor
    for t in (agent.explain_change, agent.explain_average, agent.create_chart, config_editor.edit_cube_config):
        seen = t.tool_call_schema.model_json_schema()["properties"]   # what the model sees
        assert "state" not in seen
        assert {"measure", "result_id", "cube_name"} & set(seen)


def test_the_prompt_no_longer_carries_the_why_narration():
    assert "secondary impact" not in agent.SYSTEM_PROMPT
    assert "secondary impact" in skills.text("explain-why")


def test_a_chart_result_carries_the_charts_skill_once_per_turn(monkeypatch):
    monkeypatch.setattr(agent, "render_chart", lambda *a: "<html>")
    monkeypatch.setattr(agent, "serve_chart", lambda *a, **k: None)
    q = {"measures": ["s.revenue"], "dimensions": ["s.country"], "filters": [],
         "time_dimensions": [], "limit": 1000, "order": {}}
    raw = json.dumps({"data": [{"s.country": "DE", "s.revenue": "5"}], "annotation": {}})
    rid = json.loads(agent.compact_result(q, raw))["result_id"]
    args = {"chart_type": "bar", "result_id": rid,
            "mapping": {"label_dimension": "s.country", "series_measures": ["s.revenue"]}}
    first = agent.create_chart.invoke({**args, "state": {"messages": [HumanMessage("chart it")]}})
    assert json.loads(first)["how_to_report"] == skills.text("charts")
    again = agent.create_chart.invoke({**args, "state": {"messages": [
        HumanMessage("chart it"), AIMessage(""), _result(first)]}})
    assert "how_to_report" not in json.loads(again)
    assert "holiday shopping" not in agent.SYSTEM_PROMPT


def test_the_config_steps_live_in_the_skill():
    assert "Should I commit this to the database?" in skills.text("config-edit")
    assert "Should I commit this" not in agent.SYSTEM_PROMPT
    assert "%%SAVE_OFFER%%" in agent.SYSTEM_PROMPT   # the offer comes before any tool call
