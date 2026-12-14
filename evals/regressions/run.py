"""
Regression suite: replay conversations that once went wrong through the real agent and
check what it did — deterministic checks (checks.py), no LLM grader.

Costs real model calls (well under $1 for a run of all cases), so it runs on demand and
on merges to main, not with the unit tests.

    python evals/regressions/run.py                    # every case once
    python evals/regressions/run.py --repeat 3         # each case 3x (CI)
    python evals/regressions/run.py --case split_payment_share --verbose
    python evals/regressions/run.py --threshold 0.9    # exit 1 below 90% checks passed

Prereqs: the stack up, the test dataset loaded (dataset.py --load), ANTHROPIC_API_KEY.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "agent"))
sys.path.insert(0, str(HERE))
os.environ.setdefault("CHART_OPEN_BROWSER", "false")
os.environ.setdefault("AGENT_VIEW_SCOPE", "regress_view")   # only the test dataset, whatever else is loaded

import checks  # noqa: E402


def load_cases(only: list[str] | None) -> list[dict]:
    cases = [json.loads(l) for l in open(HERE / "cases.jsonl") if l.strip()]
    return [c for c in cases if not only or c["id"] in only]


def truths(cases: list[dict]) -> dict:
    """Known answers computed straight from the database (not through the agent)."""
    import psycopg
    sqls = {k: v for c in cases for k, v in (c.get("truth") or {}).items()}
    if not sqls:
        return {}
    from dataset import PG_URL
    with psycopg.connect(PG_URL) as con:
        return {k: float(con.execute(q).fetchone()[0]) for k, q in sqls.items()}


def _text(content) -> str:
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") for b in content if isinstance(b, dict))


async def replay(agent, case: dict) -> tuple[list[dict], float, float]:
    """Run the case's turns in one fresh thread -> (trace, dollars, seconds). A turn is a
    user message, or {"form": {...}}: the answer to the form the agent paused on."""
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
    from langgraph.types import Command
    from graph import pricing
    config = {"configurable": {"thread_id": f"regress-{uuid.uuid4().hex}"}, "recursion_limit": 40}
    cost, start, trace = pricing.RequestCost(), time.time(), []
    for user in case["turns"]:
        before = len((await agent.aget_state(config)).values.get("messages", []))
        inp = (Command(resume=json.dumps(user["form"])) if isinstance(user, dict)
               else {"messages": [HumanMessage(content=user)]})
        async for ev in agent.astream_events(inp, config=config, version="v2"):
            if ev["event"] == "on_chat_model_end":
                out = ev["data"].get("output")
                meta = getattr(out, "response_metadata", None) or {}
                cost.add(meta.get("model") or meta.get("model_name")
                         or (ev.get("metadata") or {}).get("ls_model_name", ""),
                         getattr(out, "usage_metadata", None))
        new = (await agent.aget_state(config)).values.get("messages", [])[before:]
        outputs = {m.tool_call_id: _text(m.content) for m in new if isinstance(m, ToolMessage)}
        calls = [{"name": tc["name"], "args": tc.get("args") or {}, "output": outputs.get(tc["id"], "")}
                 for m in new if isinstance(m, AIMessage) for tc in (m.tool_calls or [])]
        answer = next((_text(m.content) for m in reversed(new) if isinstance(m, AIMessage)
                       and not m.tool_calls and _text(m.content).strip()), "")
        trace.append({"user": user if isinstance(user, str) else "[form] " + json.dumps(user["form"]),
                      "answer": answer, "calls": calls})
    return trace, cost.dollars, time.time() - start


async def run(cases: list[dict], repeat: int, concurrency: int) -> list[dict]:
    from graph import agent as agent_mod
    agent = await agent_mod.build_agent()
    truth = truths(cases)
    sem = asyncio.Semaphore(concurrency)

    async def one(case, i):
        async with sem:
            try:
                trace, dollars, secs = await replay(agent, case)
                err = None
            except Exception as e:   # a crash is a result too
                trace, dollars, secs, err = [], 0.0, 0.0, repr(e)
            results = [{"check": s["type"], "spec": s,
                        **dict(zip(("passed", "detail"), checks.check(trace, s, truth) if trace else (False, err)))}
                       for s in case["checks"]]
            return {"case": case["id"], "run": i, "dollars": dollars, "seconds": round(secs, 1),
                    "error": err, "checks": results, "trace": trace}

    # cases that change the schema run alone, after the rest, and the dataset's configs are
    # restored after each — other cases must not see (or race with) a half-made change
    shared = [c for c in cases if not c.get("changes_schema")]
    results = list(await asyncio.gather(*(one(c, i) for c in shared for i in range(repeat))))
    for c in (c for c in cases if c.get("changes_schema")):
        for i in range(repeat):
            try:
                results.append(await one(c, i))
            finally:
                await restore_dataset()
    return results


async def restore_dataset() -> None:
    """Put the test dataset's cube and view configs back as dataset.py defines them."""
    import dataset
    await asyncio.to_thread(dataset.publish_library, dataset.cube_configs())
    await dataset.reload_cube()


def report(results: list[dict], verbose: bool) -> float:
    by_case: dict[str, list[dict]] = {}
    for r in results:
        by_case.setdefault(r["case"], []).append(r)
    total = passed = 0
    print(f"\n{'case':26} {'checks passed':>14}  {'s':>5}  failing")
    for case, runs in by_case.items():
        n = sum(len(r["checks"]) for r in runs)
        ok = sum(c["passed"] for r in runs for c in r["checks"])
        total, passed = total + n, passed + ok
        failing = sorted({c["check"] for r in runs for c in r["checks"] if not c["passed"]})
        secs = sum(r["seconds"] for r in runs) / len(runs)
        print(f"{case:26} {ok:>6}/{n:<7} {secs:>5.0f}  {', '.join(failing)}")
        if verbose:
            for r in runs:
                for c in r["checks"]:
                    if not c["passed"]:
                        print(f"    ✗ {c['check']}: {c['detail'][:160]}")
                if r["error"]:
                    print(f"    ✗ crashed: {r['error'][:160]}")
    dollars = sum(r["dollars"] for r in results)
    rate = passed / total if total else 0.0
    print(f"\n{passed}/{total} checks passed ({rate:.0%}) · {len(results)} conversations · ${dollars:.2f}")
    return rate


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case", nargs="*", help="only these case ids")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--concurrency", type=int, default=3)
    ap.add_argument("--threshold", type=float, default=0.0, help="exit 1 below this share of checks passed")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--out", default=None, help="write full results (with traces) to this JSON file")
    a = ap.parse_args()
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    load_dotenv(ROOT / "agent" / ".env")
    results = asyncio.run(run(load_cases(a.case), a.repeat, a.concurrency))
    rate = report(results, a.verbose)
    out = a.out or str(HERE / "results" / f"{datetime.now():%Y%m%d-%H%M%S}.json")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(results, indent=1, default=str))
    print(f"results: {out}")
    sys.exit(1 if rate < a.threshold else 0)


if __name__ == "__main__":
    main()
