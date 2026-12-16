"""Unit test for discovery.pipeline.run_discovery_db — wiring only. A fake
connector (same shape as discovery/sources/postgres.py) proves run_discovery_db
calls attach() and feeds the result through profile/grain/joins correctly,
without needing a real Postgres or MySQL. Real connectors are proven end to
end in tests/e2e/test_db_sources_e2e.py.
"""
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

duckdb = pytest.importorskip("duckdb")
from discovery import run_discovery_db  # noqa: E402
from discovery.sources import CONNECTORS  # noqa: E402


class _FakeConnector:
    """Mimics a real connector: builds a con+tables from an in-memory 'src'
    catalog instead of a real network attach."""
    calls = []

    @staticmethod
    def attach(conn, tables, con=None):
        _FakeConnector.calls.append((conn, tables))
        con = con or duckdb.connect()
        con.execute("ATTACH ':memory:' AS src")
        con.execute("CREATE SCHEMA src.app")
        con.execute("CREATE TABLE src.app.customers (id INTEGER, name VARCHAR)")
        con.execute("INSERT INTO src.app.customers VALUES (1, 'Ada'), (2, 'Lin')")
        con.execute("CREATE TABLE src.app.orders (id INTEGER, customer_id INTEGER, amount DOUBLE)")
        con.execute("INSERT INTO src.app.orders VALUES "
                     "(1, 1, 10.5), (2, 1, 20.0), (3, 2, 5.0)")
        from discovery.sources import _duckdb_source as ds
        ds.attach_views(con, "app", tables)
        return con, tables

    @staticmethod
    def schema(conn):
        return conn.get("schema") or "fake_default_schema"


@pytest.fixture(autouse=True)
def fake_connector(monkeypatch):
    _FakeConnector.calls = []
    monkeypatch.setitem(CONNECTORS, "fake", _FakeConnector)
    yield


def test_run_discovery_db_calls_the_right_connector():
    conn = {"db_type": "fake", "host": "h", "database": "app", "user": "u", "password": "p"}
    run_discovery_db(conn, ["customers", "orders"])
    assert _FakeConnector.calls == [(conn, ["customers", "orders"])]


def test_run_discovery_db_profiles_and_finds_the_join():
    conn = {"db_type": "fake", "host": "h", "database": "app", "user": "u", "password": "p"}
    r = run_discovery_db(conn, ["customers", "orders"])
    assert {(j.fk_table, j.fk_column, j.pk_table, j.pk_column) for j in r.accepted} == {
        ("orders", "customer_id", "customers", "id")}


def test_run_discovery_db_records_source_descriptors():
    conn = {"db_type": "fake", "host": "h", "database": "app", "user": "u", "password": "p"}
    r = run_discovery_db(conn, ["customers", "orders"])
    assert r.sources["orders"] == "fake://h/app/fake_default_schema.orders"


def test_run_discovery_db_sources_schema_comes_from_the_connector():
    conn = {"db_type": "fake", "host": "h", "database": "app", "user": "u", "password": "p"}
    r = run_discovery_db(conn, ["customers"])
    assert r.sources["customers"] == "fake://h/app/fake_default_schema.customers"
