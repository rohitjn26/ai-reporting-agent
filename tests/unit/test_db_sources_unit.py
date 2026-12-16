"""Unit tests for discovery/sources/ — the shared DuckDB-attach helper and
the connector registry. No Docker needed: the shared helper only cares that
something is attached under the alias `src`, so a second in-memory DuckDB
catalog stands in for a real Postgres/MySQL attachment. Real-engine coverage
is in tests/e2e/test_db_sources_e2e.py.
"""
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

duckdb = pytest.importorskip("duckdb")
from discovery.sources import _duckdb_source as ds  # noqa: E402


@pytest.fixture
def attached():
    """A DuckDB connection with a second in-memory catalog attached as `src`,
    schema `app`, tables `foo` (2 rows) and `bar` (0 rows)."""
    con = duckdb.connect()
    con.execute("ATTACH ':memory:' AS src")
    con.execute("CREATE SCHEMA src.app")
    con.execute("CREATE TABLE src.app.foo (id INTEGER, name VARCHAR)")
    con.execute("INSERT INTO src.app.foo VALUES (1, 'a'), (2, 'b')")
    con.execute("CREATE TABLE src.app.bar (id INTEGER)")
    return con


def test_list_tables_scopes_to_one_schema(attached):
    assert ds.list_tables(attached, "app") == ["bar", "foo"]


def test_list_tables_on_empty_schema_is_empty(attached):
    assert ds.list_tables(attached, "nope") == []


def test_use_schema_makes_its_tables_queryable_by_bare_name(attached):
    ds.use_schema(attached, "app")
    assert attached.execute("SELECT COUNT(*) FROM foo").fetchone()[0] == 2


def test_use_schema_exposes_every_table_in_the_schema(attached):
    """Unlike the earlier per-table-view design, `USE` doesn't restrict
    visibility to a chosen subset — every table in the schema becomes
    queryable. Scoping which tables discovery actually touches is the
    caller's job (it only ever queries its own chosen `tables` list), not
    something enforced at the SQL level here — see use_schema's docstring
    for why a per-table view isn't used instead."""
    ds.use_schema(attached, "app")
    assert attached.execute("SELECT COUNT(*) FROM bar").fetchone()[0] == 0


from discovery.sources import postgres  # noqa: E402


def test_postgres_url_defaults_schema_and_port():
    conn = {"host": "db.example.com", "database": "shop", "user": "ro", "password": "p@ss/w:ord"}
    assert postgres._url(conn) == "postgresql://ro:p%40ss%2Fw%3Aord@db.example.com:5432/shop"
    assert postgres.schema(conn) == "public"


def test_postgres_url_and_schema_can_be_overridden():
    conn = {"host": "h", "port": 5555, "database": "d", "user": "u", "password": "p", "schema": "sales"}
    assert postgres._url(conn) == "postgresql://u:p@h:5555/d"
    assert postgres.schema(conn) == "sales"


def test_postgres_url_quotes_host_and_database_against_quote_injection():
    conn = {"host": "evil.com'); attach", "port": 5432, "database": "a'b", "user": "u", "password": "p"}
    url = postgres._url(conn)
    assert "'" not in url
    assert url == "postgresql://u:p@evil.com%27%29%3B%20attach:5432/a%27b"


from discovery.sources import mysql  # noqa: E402


def test_mysql_schema_is_the_database_name():
    conn = {"host": "h", "database": "shop", "user": "u", "password": "p"}
    assert mysql.schema(conn) == "shop"
    assert mysql._conn_string(conn) == "host=h port=3306 user=u password=p database=shop"


def test_mysql_port_can_be_overridden():
    conn = {"host": "h", "port": 3307, "database": "d", "user": "u", "password": "p"}
    assert mysql._conn_string(conn) == "host=h port=3307 user=u password=p database=d"


def test_mysql_conn_string_escapes_quotes_against_injection():
    conn = {"host": "h", "database": "a'; attach stuff; --", "user": "u", "password": "p"}
    assert "''" in mysql._conn_string(conn)
    assert mysql._conn_string(conn) == "host=h port=3306 user=u password=p database=a''; attach stuff; --"


def test_mysql_port_must_be_numeric():
    conn = {"host": "h", "port": "3306' ) ; SELECT 'pwned", "database": "d", "user": "u", "password": "p"}
    with pytest.raises(ValueError):
        mysql._conn_string(conn)


from discovery.sources import connector_for  # noqa: E402


def test_connector_for_known_types():
    assert connector_for("postgres") is postgres
    assert connector_for("mysql") is mysql


def test_connector_for_unknown_type_raises():
    with pytest.raises(ValueError, match="Unknown db_type 'snowflake'"):
        connector_for("snowflake")
