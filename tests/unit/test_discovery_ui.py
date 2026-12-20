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
