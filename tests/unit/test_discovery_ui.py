"""Unit tests for agent/ui.py's live-DB-source endpoints (Phase 3 of
generic-data-sources). Uses fastapi.testclient.TestClient against the real
ui.app, the same pattern tests/unit/test_explore.py already uses — discovery
functions are monkeypatched so no real Docker/network call happens here.
Real-container coverage is in tests/e2e/test_discovery_ui_db_flow_e2e.py.
"""
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import ui  # noqa: E402 — agent/ is on pythonpath (pytest.ini), matches test_explore.py
from discovery import sources as discovery_sources  # noqa: E402


@pytest.fixture
def client():
    return TestClient(ui.app)


class _FakeConnector:
    @staticmethod
    def list_tables(conn):
        assert conn["db_type"] == "postgres" and conn["host"] == "h"
        return ["customers", "orders"]

    @staticmethod
    def schema(conn):
        return conn.get("schema") or "public"


def _fake_connector_for(db_type):
    assert db_type == "postgres"
    return _FakeConnector


_DB = {"db_type": "postgres", "host": "h", "port": 5432, "database": "d",
       "user": "u", "password": "p"}


def test_discovery_db_tables_lists_via_the_connector(client, monkeypatch):
    monkeypatch.setattr(discovery_sources, "connector_for", _fake_connector_for)
    r = client.post("/discovery/db/tables", json={"db": _DB})
    assert r.json() == {"tables": ["customers", "orders"]}


def test_discovery_db_tables_requires_host_database_user_password(client):
    r = client.post("/discovery/db/tables", json={"db": {"db_type": "postgres"}})
    assert "required" in r.json()["error"]
    r2 = client.post("/discovery/db/tables", json={
        "db": {"db_type": "postgres", "host": "h", "database": "d", "user": "u"}})
    assert "required" in r2.json()["error"]


def test_discovery_db_tables_surfaces_connector_errors(client, monkeypatch):
    def boom(db_type):
        raise ValueError(f"Unknown db_type '{db_type}'. Supported: ['mysql', 'postgres']")
    monkeypatch.setattr(discovery_sources, "connector_for", boom)
    r = client.post("/discovery/db/tables", json={"db": {**_DB, "db_type": "mssql"}})
    assert "Unknown db_type" in r.json()["error"]


def test_discovery_run_with_db_calls_run_discovery_db(client, monkeypatch):
    calls = []

    class _FakeResult:
        def to_dict(self):
            return {"tables": {}, "fake": True}

    def fake_run_discovery_db(db, tables, con=None):
        calls.append((db, tables))
        return _FakeResult()

    import discovery
    monkeypatch.setattr(discovery, "run_discovery_db", fake_run_discovery_db)
    r = client.post("/discovery/run", json={"db": _DB, "tables": ["customers", "orders"]})
    assert r.json() == {"tables": {}, "fake": True}
    assert calls == [(_DB, ["customers", "orders"])]


def test_discovery_run_with_db_requires_two_tables(client):
    r = client.post("/discovery/run", json={"db": _DB, "tables": ["customers"]})
    assert "at least two" in r.json()["error"]


def test_discovery_run_without_db_still_uses_files(client, monkeypatch):
    """The pre-existing CSV path must still work exactly as it did before this task."""
    import discovery

    class _FakeResult:
        def to_dict(self):
            return {"tables": {}, "csv": True}

    monkeypatch.setattr(discovery, "run_discovery", lambda files: _FakeResult())
    r = client.post("/discovery/run", json={"files": ["/a.csv", "/b.csv"]})
    assert r.json() == {"tables": {}, "csv": True}


def test_discovery_semantic_resolves_live_schema_from_the_connector(client, monkeypatch):
    monkeypatch.setattr(discovery_sources, "connector_for", _fake_connector_for)
    captured = {}

    def fake_draft(discovery, joins, dataset, root=None, descriptions=None, live=None):
        captured["live"] = live
        return {"ok": True}

    import discovery as discovery_pkg
    monkeypatch.setattr(discovery_pkg, "draft_semantic_layer", fake_draft)
    r = client.post("/discovery/semantic", json={
        "discovery": {"tables": {}}, "dataset": "shop", "db": _DB})
    assert r.json() == {"ok": True}
    assert captured["live"] == {"db_type": "postgres", "schema": "public"}


def test_discovery_semantic_without_db_passes_live_none(client, monkeypatch):
    captured = {}

    def fake_draft(discovery, joins, dataset, root=None, descriptions=None, live=None):
        captured["live"] = live
        return {"ok": True}

    import discovery as discovery_pkg
    monkeypatch.setattr(discovery_pkg, "draft_semantic_layer", fake_draft)
    r = client.post("/discovery/semantic", json={"discovery": {"tables": {}}, "dataset": "shop"})
    assert r.json() == {"ok": True}
    assert captured["live"] is None


def test_discovery_publish_calls_register_connection_for_a_live_draft(client, monkeypatch):
    from discovery import publish
    calls = []
    monkeypatch.setattr(publish, "library_entries", lambda: {})
    monkeypatch.setattr(publish, "plan_publish", lambda draft, library: {
        "dataset": "shop", "load_tables": ["customers"], "dropped_tables": [], "clashes": []})
    monkeypatch.setattr(publish, "check_publishable", lambda plan, force=False: None)
    monkeypatch.setattr(publish, "register_connection",
                        lambda draft, conn: calls.append((draft, conn)) or {"dataset": "shop"})
    monkeypatch.setattr(publish, "upsert_library", lambda draft, library: [])
    monkeypatch.setattr(publish, "record_publish", lambda draft, state: None)
    draft = {"dataset": "shop", "live": {"db_type": "postgres", "schema": "public"}}
    r = client.post("/discovery/publish", json={"draft": draft, "conn": _DB})
    assert r.json()["registered"] == "shop"
    assert calls == [(draft, _DB)]


def test_discovery_publish_still_copies_csvs_for_a_non_live_draft(client, monkeypatch):
    from discovery import publish
    calls = []
    monkeypatch.setattr(publish, "library_entries", lambda: {})
    monkeypatch.setattr(publish, "plan_publish", lambda draft, library: {
        "dataset": "shop", "load_tables": ["orders"], "dropped_tables": [], "clashes": []})
    monkeypatch.setattr(publish, "check_publishable", lambda plan, force=False: None)
    monkeypatch.setattr(publish, "load_data", lambda draft, pg_url, tables: calls.append(tables) or {"orders": 5})
    monkeypatch.setattr(publish, "compute_parent_sizes", lambda draft, pg_url: {})
    monkeypatch.setattr(publish, "add_size_dimensions", lambda draft, sizes: [])
    monkeypatch.setattr(publish, "upsert_library", lambda draft, library: [])
    monkeypatch.setattr(publish, "record_publish", lambda draft, state: None)
    draft = {"dataset": "shop"}
    r = client.post("/discovery/publish", json={"draft": draft})
    assert r.json()["loaded"] == {"orders": 5}
    assert calls == [["orders"]]
