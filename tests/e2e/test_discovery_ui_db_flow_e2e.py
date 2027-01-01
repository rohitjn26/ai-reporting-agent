"""Drives agent/ui.py's discovery endpoints in the exact sequence the Schema
tab's new Folder/Database toggle (Phase 3) uses, against a real disposable
Postgres standing in for a live source and the real live_library_server
fixture — the backend-side proof that connecting a database through the UI
actually works end to end, not a browser test (this repo has no browser
automation; see this plan's Task 5 header note). Skips if Docker is
unavailable.
"""
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

pytestmark = pytest.mark.e2e


@pytest.fixture
def ui_client(monkeypatch, tmp_path, live_library_server):
    """ui.app, pointed at the real disposable library server instead of
    localhost:3001, with Cube-reload skipped (no live Cube in this test —
    Phase 2's own e2e test already proves the Cube side; this test is about
    discovery's and library's side of the UI flow).

    `library_entries`/`upsert_library`/`register_connection` all default
    their `base`/`library_url` parameter to the module-level `LIBRARY_URL`
    constant — but a Python default value is captured once, at function
    definition time (when `discovery/publish.py` is first imported), so
    monkeypatching that module constant afterwards does NOT change what
    these functions actually use when called with no explicit URL (verified
    by hand: patching a module global never changes a function's already-
    bound default). The fix is to wrap each ORIGINAL function with the test's
    URL passed explicitly, not to patch the constant.

    `publish.DATASETS_DIR` defaults to a real, persistent folder on disk
    (`<repo>/datasets`) — unlike the Postgres/library fixtures, nothing tears
    that down. Found by running this test twice: the second run saw last
    run's `shop_live_ui.json` manifest still there and `plan_publish` reported
    `first_publish: False`. Point it at a per-test tmp dir so the dataset
    manifest side of the chain is disposable too, matching the rest of the
    fixtures (unlike LIBRARY_URL, `DATASETS_DIR` is looked up fresh from the
    module namespace on every call, not captured as a default, so patching
    the module attribute is enough here)."""
    sys.path.insert(0, str(REPO_ROOT / "agent"))
    import ui
    from discovery import publish

    async def _no_reload():
        return "skipped for this test"
    monkeypatch.setattr(ui, "_reload_cube", _no_reload)
    monkeypatch.setattr(publish, "DATASETS_DIR", tmp_path)

    base = live_library_server.LIBRARY_URL
    orig_entries, orig_upsert, orig_register = (
        publish.library_entries, publish.upsert_library, publish.register_connection)
    monkeypatch.setattr(publish, "library_entries", lambda: orig_entries(base))
    monkeypatch.setattr(publish, "upsert_library", lambda draft, library: orig_upsert(draft, library, base))
    monkeypatch.setattr(publish, "register_connection", lambda draft, conn: orig_register(draft, conn, base))
    return TestClient(ui.app)


def test_connect_discover_review_publish_a_live_dataset(ui_client, live_postgres_source):
    db = {k: v for k, v in live_postgres_source.items()}

    tables_resp = ui_client.post("/discovery/db/tables", json={"db": db})
    assert tables_resp.status_code == 200
    tables = tables_resp.json()["tables"]
    assert set(tables) == {"customers", "orders"}

    run_resp = ui_client.post("/discovery/run", json={"db": db, "tables": tables})
    assert run_resp.status_code == 200
    discovery_result = run_resp.json()
    assert "error" not in discovery_result
    accepted = discovery_result["joins"]["accepted"]
    assert any(j["fk"]["table"] == "orders" and j["fk"]["column"] == "customer_id" for j in accepted)

    semantic_resp = ui_client.post("/discovery/semantic", json={
        "discovery": discovery_result, "dataset": "shop_live_ui", "db": db})
    assert semantic_resp.status_code == 200
    draft = semantic_resp.json()
    assert draft["live"] == {"db_type": "postgres", "schema": "public"}
    orders_cube = next(c for c in draft["cubes"] if c["name"].endswith("_orders"))
    assert orders_cube["data"]["sql"] == 'SELECT * FROM "public"."orders"'
    assert orders_cube["data"]["dataSource"] == draft["dataset"]

    publish_resp = ui_client.post("/discovery/publish", json={"draft": draft, "dry_run": True})
    assert publish_resp.status_code == 200
    plan = publish_resp.json()
    assert plan["first_publish"] is True

    final_resp = ui_client.post("/discovery/publish", json={"draft": draft, "conn": db})
    assert final_resp.status_code == 200
    result = final_resp.json()
    assert result.get("error") is None, result
    assert result["registered"] == draft["dataset"]
    assert result["loaded"] == {}   # nothing copied — the whole point of a live dataset
