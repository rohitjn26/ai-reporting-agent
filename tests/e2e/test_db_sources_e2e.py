"""End-to-end tests for discovery/sources/ against real disposable Postgres
and MySQL containers — proves list_tables/attach/run_discovery_db work
against a live engine, not just the in-memory stand-in used by
tests/unit/test_db_sources_unit.py and test_run_discovery_db.py. Skips if
Docker is unavailable.
"""
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from discovery import run_discovery_db  # noqa: E402
from discovery.sources import mysql, postgres  # noqa: E402

pytestmark = pytest.mark.e2e


def test_postgres_list_tables(live_postgres_source):
    assert postgres.list_tables(live_postgres_source) == ["customers", "orders"]


def test_postgres_run_discovery_db_finds_the_fk(live_postgres_source):
    r = run_discovery_db(live_postgres_source, ["customers", "orders"])
    assert {(j.fk_table, j.fk_column, j.pk_table, j.pk_column) for j in r.accepted} == {
        ("orders", "customer_id", "customers", "id")}
    assert r.sources["orders"].startswith("postgres://")


def test_mysql_list_tables(live_mysql_source):
    assert mysql.list_tables(live_mysql_source) == ["customers", "orders"]


def test_mysql_run_discovery_db_finds_the_fk(live_mysql_source):
    r = run_discovery_db(live_mysql_source, ["customers", "orders"])
    assert {(j.fk_table, j.fk_column, j.pk_table, j.pk_column) for j in r.accepted} == {
        ("orders", "customer_id", "customers", "id")}
    assert r.sources["orders"].startswith("mysql://")
