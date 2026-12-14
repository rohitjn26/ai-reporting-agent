"""
Skills: short instruction files (agent/skills/*.md) the harness adds to a tool's JSON
result (as `how_to_report`), so situational guidance sits where the model is working instead of in an
always-on system prompt. Attached once per user turn — earlier turns' tool results are
trimmed before sending (see agent._trim_old_tool_results), so a skill from an earlier
turn is gone by the next one.
"""
from __future__ import annotations

import functools
import inspect
import json
from pathlib import Path

from langchain_core.messages import HumanMessage, ToolMessage

SKILLS_DIR = Path(__file__).resolve().parents[1] / "skills"


@functools.lru_cache(maxsize=None)
def text(name: str) -> str:
    return (SKILLS_DIR / f"{name}.md").read_text().strip()


def _tag(name: str) -> str:
    return json.dumps({"_skill": name})[1:-1]   # '"_skill": "<name>"' as json.dumps writes it


def _attached_this_turn(name: str, messages: list) -> bool:
    for m in reversed(messages or []):
        if isinstance(m, HumanMessage):
            return False
        if isinstance(m, ToolMessage) and isinstance(m.content, str) and _tag(name) in m.content:
            return True
    return False


def attach(name: str, out: str, messages: list) -> str:
    """The tool's JSON result with the skill added as `how_to_report` — unless it's an
    error (the model will retry first), not a JSON object, or the skill already came with
    a result this turn."""
    try:
        o = json.loads(out)
    except (TypeError, ValueError):
        return out
    if not isinstance(o, dict) or o.get("error") or _attached_this_turn(name, messages):
        return out
    return json.dumps({**o, "_skill": name, "how_to_report": text(name)}, default=str)


def with_skill(name: str):
    """Decorate a tool function (below @tool) that takes `state`: its results carry the skill."""
    def deco(fn):
        def messages(kwargs):
            return (kwargs.get("state") or {}).get("messages", [])

        if inspect.iscoroutinefunction(fn):
            @functools.wraps(fn)
            async def wrapper(*args, **kwargs):
                return attach(name, await fn(*args, **kwargs), messages(kwargs))
        else:
            @functools.wraps(fn)
            def wrapper(*args, **kwargs):
                return attach(name, fn(*args, **kwargs), messages(kwargs))
        return wrapper
    return deco
