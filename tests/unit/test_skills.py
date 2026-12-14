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
    for t in (agent.explain_change, agent.explain_average):
        seen = t.tool_call_schema.model_json_schema()["properties"]   # what the model sees
        assert "measure" in seen and "state" not in seen
        assert "AVERAGE" in t.description or "change" in t.description


def test_the_prompt_no_longer_carries_the_why_narration():
    assert "secondary impact" not in agent.SYSTEM_PROMPT
    assert "secondary impact" in skills.text("explain-why")
