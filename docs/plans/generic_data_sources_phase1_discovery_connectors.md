# Generic Data Sources — Phase 1: Discovery Connectors Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add Postgres and MySQL as live, non-copy data sources to the discovery pipeline, so profiling and join detection can run against a real database, not just CSVs.

**Architecture:** Two new connector modules (`discovery/sources/postgres.py`, `discovery/sources/mysql.py`) each expose `list_tables(conn)` / `attach(conn, tables, con)` behind a small registry (`discovery/sources/__init__.py`). `attach()` creates DuckDB views over a read-only `ATTACH`ed source instead of copying rows, so the existing profile/grain/joins code — which only ever sees a DuckDB connection and unqualified table names — works completely unchanged. `discovery/pipeline.py` gains `run_discovery_db()`, which shares its profile→grain→joins tail with the existing CSV-based `run_discovery()` via a new `_from_con()` helper.

This is Phase 1 of 3 (see `docs/plans/generic_data_sources.md` for the full design). It does not touch Cube, `library`, or any UI — it's complete, independently testable discovery-layer work. The CLI (`discovery/__main__.py`) is intentionally left CSV-only here; the agreed primary way to use these connectors is the Schema tab UI, built in Phase 3.

**Tech Stack:** Python, DuckDB (`postgres_scanner`/`mysql_scanner` extensions, installed automatically by `INSTALL postgres`/`INSTALL mysql` the first time they run — needs outbound network once), pytest + `testcontainers` for disposable Postgres/MySQL in end-to-end tests (already a dev dependency, already used the same way in `tests/e2e/`).

> **Status: all 6 tasks done.** Tasks 1–5 below describe `attach_views` — a DuckDB view
> per chosen table. Task 6's real-engine e2e tests found that this crashes DuckDB's
> mysql extension when profiling aggregates through the view, so it was replaced with
> `use_schema` (switches the connection's default schema instead of creating views) —
> see **"Amendment: use_schema replaces attach_views"** right before the Self-review
> section for the full story. Tasks 1–5's code blocks below are kept as originally
> written and reviewed — read `attach_views(con, schema, tables)` as `use_schema(con,
> schema)` wherever it appears from here on; the actual code in the repo already reflects
> the amendment.

---

## File structure

| File | Responsibility |
|---|---|
| `discovery/sources/_duckdb_source.py` | Shared, attach-independent helpers: list tables already attached as `src`, switch the connection into one of its schemas so tables resolve by bare name (`use_schema` — see the amendment near the end of this doc; originally a per-table view, replaced after Task 6 found it crashes DuckDB's mysql extension). |
| `discovery/sources/postgres.py` | Postgres-specific: build the attach URL, `list_tables(conn)`, `attach(conn, tables, con)`. |
| `discovery/sources/mysql.py` | Same shape, MySQL-specific. |
| `discovery/sources/__init__.py` | `CONNECTORS` registry + `connector_for(db_type)`. |
| `discovery/pipeline.py` (modify) | Extract `_from_con()`; add `run_discovery_db()`. |
| `discovery/__init__.py` (modify) | Export `run_discovery_db`. |
| `tests/conftest.py` (modify) | Add `live_postgres_source` / `live_mysql_source` fixtures (disposable containers, skip if Docker unavailable — same pattern as the existing `live_library_server` fixture). |
| `tests/unit/test_db_sources_unit.py` | Docker-free tests of the shared helper (via a second in-memory DuckDB catalog standing in for a real attachment) and the registry. |
| `tests/e2e/test_db_sources_e2e.py` | Real Postgres/MySQL containers, proving `list_tables`/`run_discovery_db` work end to end. |

---

### Task 1: Shared DuckDB-attach helper

**Files:**
- Create: `discovery/sources/__init__.py` (empty for now — filled in Task 4)
- Create: `discovery/sources/_duckdb_source.py`
- Test: `tests/unit/test_db_sources_unit.py`

- [ ] **Step 1: Create the empty package**

```bash
mkdir -p discovery/sources
touch discovery/sources/__init__.py
```

- [ ] **Step 2: Write the failing tests**

Create `tests/unit/test_db_sources_unit.py`:

```python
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


def test_attach_views_creates_a_passthrough_view(attached):
    ds.attach_views(attached, "app", ["foo"])
    assert attached.execute("SELECT COUNT(*) FROM foo").fetchone()[0] == 2


def test_attach_views_only_attaches_the_requested_tables(attached):
    ds.attach_views(attached, "app", ["foo"])
    with pytest.raises(duckdb.CatalogException):
        attached.execute("SELECT * FROM bar")
```

- [ ] **Step 3: Run the tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/unit/test_db_sources_unit.py -v`
Expected: `ModuleNotFoundError: No module named 'discovery.sources._duckdb_source'` (or a collection error) — the module doesn't exist yet.

- [ ] **Step 4: Write the implementation**

Create `discovery/sources/_duckdb_source.py`:

```python
"""Shared DuckDB-attach mechanics for live DB connectors.

Each connector (postgres.py, mysql.py) attaches its source read-only under
the alias `src`, then exposes chosen tables as DuckDB views over that
attachment — never copying rows locally, so discovery profiles the live
source directly. This module holds the attach-independent half: listing
tables already attached as `src`, and turning a table list into views.
"""
from __future__ import annotations

import duckdb


def _quote(ident: str) -> str:
    return '"' + ident.replace('"', '""') + '"'


def list_tables(con: duckdb.DuckDBPyConnection, schema: str) -> list[str]:
    """Tables DuckDB sees in `schema` of the attachment aliased `src`."""
    rows = con.execute(
        "SELECT table_name FROM duckdb_tables() "
        "WHERE database_name = 'src' AND schema_name = ? ORDER BY table_name",
        [schema],
    ).fetchall()
    return [r[0] for r in rows]


def attach_views(con: duckdb.DuckDBPyConnection, schema: str, tables: list[str]) -> None:
    """One DuckDB view per table, each a passthrough to `src.<schema>.<table>`."""
    for t in tables:
        con.execute(
            f"CREATE OR REPLACE VIEW {_quote(t)} AS "
            f"SELECT * FROM src.{_quote(schema)}.{_quote(t)}"
        )
```

- [ ] **Step 5: Run the tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/unit/test_db_sources_unit.py -v`
Expected: 4 passed.

- [ ] **Step 6: Commit**

```bash
git add discovery/sources/__init__.py discovery/sources/_duckdb_source.py tests/unit/test_db_sources_unit.py
git commit -m "feat: shared DuckDB-attach helper for live DB source connectors"
```

---

### Task 2: Postgres connector

**Files:**
- Create: `discovery/sources/postgres.py`
- Test: append to `tests/unit/test_db_sources_unit.py`

- [ ] **Step 1: Write the failing test (URL-building only — no Docker here, that's Task 6's e2e test)**

Append to `tests/unit/test_db_sources_unit.py`:

```python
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
```

> **Note (added after code review, before this task was built — already reflected in the code below):**
> `_url()` must quote every field that lands in the DSN, not just `user`/`password`. `_url(conn)`'s
> result is itself interpolated unquoted into `f"ATTACH '{_url(conn)}' ..."` — a `host` or
> `database` value containing a `'` would otherwise break out of that SQL string literal and run
> arbitrary SQL in the DuckDB session. Since this repo's own design lets end users type
> host/database values into a browser form in a later phase, `conn` can't be assumed trusted.
> `host` and `database` get the same `quote(..., safe="")` treatment as `user`/`password`, and
> `port` is coerced with `int()` (which both normalizes it and fails loudly on anything
> non-numeric, instead of silently splicing it in).

- [ ] **Step 2: Run to verify it fails**

Run: `.venv/bin/python -m pytest tests/unit/test_db_sources_unit.py -k postgres -v`
Expected: `ModuleNotFoundError: No module named 'discovery.sources.postgres'`

- [ ] **Step 3: Write the implementation**

Create `discovery/sources/postgres.py`:

```python
"""Postgres connector: list tables / expose them as live views, no copy.

`attach()` ATTACHes the source read-only as `src` and creates one DuckDB
view per chosen table; discovery then profiles those views directly against
Postgres. See _duckdb_source.py for the shared mechanics.
"""
from __future__ import annotations

from urllib.parse import quote

import duckdb

from . import _duckdb_source as _ds


def _url(conn: dict) -> str:
    user = quote(conn["user"], safe="")
    password = quote(conn["password"], safe="")
    host = quote(conn["host"], safe="")
    database = quote(conn["database"], safe="")
    port = int(conn.get("port", 5432))
    return f"postgresql://{user}:{password}@{host}:{port}/{database}"


def schema(conn: dict) -> str:
    return conn.get("schema") or "public"


def list_tables(conn: dict) -> list[str]:
    con = duckdb.connect()
    try:
        con.execute("INSTALL postgres; LOAD postgres;")
        con.execute(f"ATTACH '{_url(conn)}' AS src (TYPE postgres, READ_ONLY)")
        return _ds.list_tables(con, schema(conn))
    finally:
        con.close()


def attach(conn: dict, tables: list[str],
           con: duckdb.DuckDBPyConnection | None = None
           ) -> tuple[duckdb.DuckDBPyConnection, list[str]]:
    con = con or duckdb.connect()
    con.execute("INSTALL postgres; LOAD postgres;")
    con.execute(f"ATTACH '{_url(conn)}' AS src (TYPE postgres, READ_ONLY)")
    _ds.attach_views(con, schema(conn), tables)
    return con, tables
```

- [ ] **Step 4: Run to verify it passes**

Run: `.venv/bin/python -m pytest tests/unit/test_db_sources_unit.py -k postgres -v`
Expected: 3 passed.

- [ ] **Step 5: Commit**

```bash
git add discovery/sources/postgres.py tests/unit/test_db_sources_unit.py
git commit -m "feat: Postgres connector (list_tables/attach, no-copy live views)"
```

---

### Task 3: MySQL connector

**Files:**
- Create: `discovery/sources/mysql.py`
- Test: append to `tests/unit/test_db_sources_unit.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/unit/test_db_sources_unit.py`:

```python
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
```

> **Note (learned from Task 2's code review, applied here from the start):** `_conn_string()`'s
> result is interpolated unquoted into `f"ATTACH '{_conn_string(conn)}' ..."` — exactly the same
> shape of risk as Postgres's `_url()` had before its fix. A `'` in any field would otherwise
> break out of that SQL string literal. The fix here isn't `urllib.parse.quote` (this isn't a
> URL) — it's doubling any embedded `'` per standard SQL string-literal escaping, confirmed by
> hand against a real disposable MySQL container: a doubled quote survives SQL parsing intact,
> and DuckDB's own mysql DSN parser then rejects a tampered value as an invalid connection
> string (`InvalidInputException`), not a SQL syntax break-out.
>
> **Second note (this one caught by code review *during* this task, not anticipated going in):**
> `_sql_escape` only covers the string fields (host/user/password/database) — `port` was still
> being interpolated raw. A crafted `port` value (e.g. `"3306' ) ; SELECT 'pwned"`) is a real,
> reproduced stacked-statement SQL injection via `con.execute()`, the one field this task
> initially left uncovered. The fix is the same one Postgres already uses for its own port:
> `int()` coercion (below), which fails closed on anything non-numeric instead of relying on
> escaping. `test_mysql_port_must_be_numeric` above proves it.

- [ ] **Step 2: Run to verify it fails**

Run: `.venv/bin/python -m pytest tests/unit/test_db_sources_unit.py -k mysql -v`
Expected: `ModuleNotFoundError: No module named 'discovery.sources.mysql'`

- [ ] **Step 3: Write the implementation**

Create `discovery/sources/mysql.py`:

```python
"""MySQL connector: list tables / expose them as live views, no copy.

MySQL has no separate schema concept — DuckDB's catalog reports a MySQL
attachment's `schema_name` as the database name itself, so a connector's
"schema" here is always its `database`. See _duckdb_source.py for the shared
mechanics.
"""
from __future__ import annotations

import duckdb

from . import _duckdb_source as _ds


def _sql_escape(v) -> str:
    """Double any embedded single quote — this string is interpolated into an
    outer `ATTACH '...'` SQL string literal, so it must survive that layer's
    own escaping rules, not just the key=value mini-language's."""
    return str(v).replace("'", "''")


def _conn_string(conn: dict) -> str:
    # shortcut: values aren't quoted for spaces (DuckDB's mysql DSN mini-language
    # is whitespace-separated key=value, with no value-level quoting applied
    # here); fine for typical generated DB passwords — a value with a space would
    # misparse as an extra key, a functional bug, not a security issue, since
    # _sql_escape already closes the actual injection risk.
    port = int(conn.get("port", 3306))
    return (f"host={_sql_escape(conn['host'])} port={port} "
            f"user={_sql_escape(conn['user'])} password={_sql_escape(conn['password'])} "
            f"database={_sql_escape(conn['database'])}")


def schema(conn: dict) -> str:
    return conn["database"]


def list_tables(conn: dict) -> list[str]:
    con = duckdb.connect()
    try:
        con.execute("INSTALL mysql; LOAD mysql;")
        con.execute(f"ATTACH '{_conn_string(conn)}' AS src (TYPE mysql, READ_ONLY)")
        return _ds.list_tables(con, schema(conn))
    finally:
        con.close()


def attach(conn: dict, tables: list[str],
           con: duckdb.DuckDBPyConnection | None = None
           ) -> tuple[duckdb.DuckDBPyConnection, list[str]]:
    con = con or duckdb.connect()
    con.execute("INSTALL mysql; LOAD mysql;")
    con.execute(f"ATTACH '{_conn_string(conn)}' AS src (TYPE mysql, READ_ONLY)")
    _ds.attach_views(con, schema(conn), tables)
    return con, tables
```

- [ ] **Step 4: Run to verify it passes**

Run: `.venv/bin/python -m pytest tests/unit/test_db_sources_unit.py -k mysql -v`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add discovery/sources/mysql.py tests/unit/test_db_sources_unit.py
git commit -m "feat: MySQL connector (list_tables/attach, no-copy live views)"
```

---

### Task 4: Connector registry

**Files:**
- Modify: `discovery/sources/__init__.py`
- Test: append to `tests/unit/test_db_sources_unit.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/unit/test_db_sources_unit.py`:

```python
from discovery.sources import connector_for  # noqa: E402


def test_connector_for_known_types():
    assert connector_for("postgres") is postgres
    assert connector_for("mysql") is mysql


def test_connector_for_unknown_type_raises():
    with pytest.raises(ValueError, match="Unknown db_type 'snowflake'"):
        connector_for("snowflake")
```

- [ ] **Step 2: Run to verify it fails**

Run: `.venv/bin/python -m pytest tests/unit/test_db_sources_unit.py -k connector_for -v`
Expected: `ImportError: cannot import name 'connector_for' from 'discovery.sources'`

- [ ] **Step 3: Write the implementation**

Replace the contents of `discovery/sources/__init__.py`:

```python
"""Live DB source connectors: list_tables(conn) / attach(conn, tables, con).

Each connector exposes chosen tables as DuckDB views over an attached,
read-only source — no row is ever copied locally, so discovery profiles the
live source directly (see _duckdb_source.py). Add a new db_type by adding a
module here with the same two functions and registering it in CONNECTORS.
"""
from __future__ import annotations

from . import mysql, postgres

CONNECTORS = {"postgres": postgres, "mysql": mysql}


def connector_for(db_type: str):
    try:
        return CONNECTORS[db_type]
    except KeyError:
        raise ValueError(f"Unknown db_type '{db_type}'. Supported: {sorted(CONNECTORS)}")
```

- [ ] **Step 4: Run to verify it passes**

Run: `.venv/bin/python -m pytest tests/unit/test_db_sources_unit.py -v`
Expected: all passed (13 tests total from Tasks 1–4: 4 + 3 + 4 + 2 — Task 2 gained one
injection-regression test and Task 3 gained two (quote-escaping and port-numeric-coercion),
each beyond their original count, added during code review; see the notes under each).

- [ ] **Step 5: Commit**

```bash
git add discovery/sources/__init__.py tests/unit/test_db_sources_unit.py
git commit -m "feat: connector registry (connector_for by db_type)"
```

---

### Task 5: Wire into discovery.pipeline

**Files:**
- Modify: `discovery/pipeline.py`
- Modify: `discovery/__init__.py`
- Test: new file `tests/unit/test_run_discovery_db.py`

- [ ] **Step 1: Write the failing test (a fake connector — no Docker needed)**

Create `tests/unit/test_run_discovery_db.py`:

```python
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
    catalog instead of a real network attach. `schema()` deliberately returns
    a value different from the fixture's database name, so a test asserting
    on it can tell "used the connector's schema()" apart from "guessed from
    the database name" — see the note below Step 1."""
    calls = []

    @staticmethod
    def schema(conn):
        return conn.get("schema") or "fake_default_schema"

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
```

> **Note (added after code review, before this task was built — already reflected above):**
> An earlier version of this step had `_FakeConnector` with no `schema()` at all, and the
> expected descriptor was `"fake://h/app/app.orders"` — using the fixture's `database` ("app")
> as a stand-in for schema. That's exactly the bug this task's own pipeline code had: computing
> the descriptor's schema from `database` instead of asking the connector. Because the fake's
> database and its real schema happened to coincide, that version of the test could never catch
> the bug. `_FakeConnector.schema()` now deliberately returns a *different* value
> (`"fake_default_schema"`) than the database name, so these two tests only pass if
> `run_discovery_db` truly delegates to `connector.schema(conn)` — see Step 3's `schema()`
> rename and the fixed `run_discovery_db` body below.

- [ ] **Step 2: Run to verify it fails**

Run: `.venv/bin/python -m pytest tests/unit/test_run_discovery_db.py -v`
Expected: `ImportError: cannot import name 'run_discovery_db' from 'discovery'`

- [ ] **Step 3: Modify `discovery/pipeline.py`**

Add this import near the top, alongside the existing ones:

```python
from .sources import connector_for
```

Replace the field comment on `DiscoveryResult.sources`:

```python
    sources: dict[str, str] = field(default_factory=dict)  # table -> CSV path
```

with:

```python
    sources: dict[str, str] = field(default_factory=dict)  # table -> source descriptor
    # (a CSV path, or a "<db_type>://<host>/<database>/<schema>.<table>" string)
```

Replace `run_discovery` (the whole function) with:

```python
def _from_con(con: duckdb.DuckDBPyConnection, tables: list[str],
               sources: dict[str, str]) -> DiscoveryResult:
    """profile -> grain -> joins, once (con, tables) already exist — shared by
    run_discovery (CSV) and run_discovery_db (live Postgres/MySQL)."""
    profiles = profile_all(con, tables)
    grains = detect_all(con, profiles)
    candidates = discover_joins(con, profiles, grains)
    accepted, uncertain = classify_joins(candidates)
    return DiscoveryResult(profiles, grains, accepted, uncertain, sources)


def run_discovery(files: list[str | Path],
                  con: duckdb.DuckDBPyConnection | None = None) -> DiscoveryResult:
    con, tables = load_folder(files, con)
    sources = {Path(f).stem: str(Path(f).resolve()) for f in files}
    return _from_con(con, tables, sources)


def run_discovery_db(conn: dict, tables: list[str],
                     con: duckdb.DuckDBPyConnection | None = None) -> DiscoveryResult:
    """Same as run_discovery, but `tables` come live from a Postgres/MySQL
    connection instead of CSV files — no data is copied. See discovery/sources/
    for how each db_type exposes its tables as DuckDB views over an attached,
    read-only connection, so profiling queries run directly against the source.

    conn: {"db_type": "postgres"|"mysql", "host", "port"?, "database", "user",
    "password", "schema"?}. `schema` defaults to "public" for postgres and to
    `database` for mysql (mysql has no separate schema concept) — ask the
    connector that was just used, via its own `schema()`, rather than
    re-deriving a guess here (see the note below).
    """
    connector = connector_for(conn["db_type"])
    con, tables = connector.attach(conn, tables, con)
    schema = connector.schema(conn)
    sources = {t: f"{conn['db_type']}://{conn['host']}/{conn['database']}/{schema}.{t}"
              for t in tables}
    return _from_con(con, tables, sources)
```

> **Note (learned from this task's own code review):** the first version of this function
> computed `schema = conn.get("schema") or conn["database"]` itself, instead of asking the
> connector it had just called. That's wrong for Postgres with no `"schema"` key — the
> connector actually profiles against `"public"` (its own default, from `postgres.schema()`),
> but this line would have claimed `conn["database"]` instead, a silently incorrect provenance
> string. The fix: each connector's `_schema()` (Tasks 2/3) is promoted to a public `schema()`,
> and this function delegates to it (`connector.schema(conn)`) instead of guessing — the exact
> same "ask the thing that did the work, don't re-derive" principle Tasks 2/3's own fixes
> already established for connection-string escaping. `discovery/sources/postgres.py` and
> `discovery/sources/mysql.py`'s `_schema()` (shown earlier in Tasks 2 and 3) should be read as
> `schema()` (no leading underscore) from this task onward — it's part of the public connector
> interface now, alongside `list_tables`/`attach`.

- [ ] **Step 4: Modify `discovery/__init__.py`**

Replace its contents with:

```python
"""Schema discovery: profile CSVs and live Postgres/MySQL sources in DuckDB,
detect grain, discover joins.

Deterministic first pass over raw data; optional LLM passes (describe.py,
judge.py) run on top. See docs/SCHEMA_DISCOVERY.md.
"""

from .pipeline import run_discovery, run_discovery_db, DiscoveryResult
from .semantic import draft_semantic_layer

__all__ = ["run_discovery", "run_discovery_db", "DiscoveryResult", "draft_semantic_layer"]
```

- [ ] **Step 5: Run to verify the new tests pass, and the old discovery tests still pass**

Run: `.venv/bin/python -m pytest tests/unit/test_run_discovery_db.py tests/unit/test_discovery.py -v`
Expected: all passed (the `test_discovery.py` run proves the CSV path — `run_discovery`/`load_folder` — still behaves exactly as before the refactor).

- [ ] **Step 6: Commit**

```bash
git add discovery/pipeline.py discovery/__init__.py tests/unit/test_run_discovery_db.py
git commit -m "feat: run_discovery_db — live Postgres/MySQL path through discovery's pipeline"
```

---

### Task 6: End-to-end proof against real Postgres and MySQL

**Files:**
- Modify: `tests/conftest.py`
- Create: `tests/e2e/test_db_sources_e2e.py`

- [ ] **Step 1: Add fixtures to `tests/conftest.py`**

Add these two fixtures (e.g. after the existing `live_library_server` fixture):

```python
@pytest.fixture(scope="session")
def live_postgres_source():
    """A disposable Postgres seeded with customers/orders (one FK), as a
    connector-ready conn dict. Skips if Docker is unavailable."""
    try:
        from testcontainers.community.postgres import PostgresContainer
    except Exception as exc:
        pytest.skip(f"testcontainers not available: {exc}")
    try:
        pg = PostgresContainer("postgres:16-alpine")
        pg.start()
    except Exception as exc:
        pytest.skip(f"could not start Postgres container (is Docker running?): {exc}")
    try:
        import pg8000.dbapi

        conn = {"db_type": "postgres", "host": pg.get_container_host_ip(),
                "port": pg.get_exposed_port(5432), "database": pg.dbname,
                "user": pg.username, "password": pg.password, "schema": "public"}
        db = pg8000.dbapi.connect(user=conn["user"], password=conn["password"],
                                  host=conn["host"], port=int(conn["port"]),
                                  database=conn["database"])
        cur = db.cursor()
        cur.execute("CREATE TABLE customers (id INT PRIMARY KEY, name VARCHAR(50))")
        cur.execute("INSERT INTO customers VALUES (1, 'Ada'), (2, 'Lin')")
        cur.execute("CREATE TABLE orders (id INT PRIMARY KEY, customer_id INT, amount NUMERIC)")
        cur.execute("INSERT INTO orders VALUES (1, 1, 10.5), (2, 1, 20.0), (3, 2, 5.0)")
        db.commit()
        db.close()
        yield conn
    finally:
        pg.stop()


@pytest.fixture(scope="session")
def live_mysql_source():
    """A disposable MySQL seeded with customers/orders (one FK), as a
    connector-ready conn dict. Skips if Docker is unavailable. Seeded through
    DuckDB's own mysql extension, so no extra MySQL driver dependency is needed."""
    try:
        from testcontainers.community.mysql import MySqlContainer
    except Exception as exc:
        pytest.skip(f"testcontainers not available: {exc}")
    try:
        mysql_c = MySqlContainer("mysql:8.0")
        mysql_c.start()
    except Exception as exc:
        pytest.skip(f"could not start MySQL container (is Docker running?): {exc}")
    try:
        import duckdb

        conn = {"db_type": "mysql", "host": mysql_c.get_container_host_ip(),
                "port": mysql_c.get_exposed_port(3306), "database": mysql_c.dbname,
                "user": mysql_c.username, "password": mysql_c.password}
        seed = duckdb.connect()
        seed.execute("INSTALL mysql; LOAD mysql;")
        seed.execute(
            f"ATTACH 'host={conn['host']} port={conn['port']} user={conn['user']} "
            f"password={conn['password']} database={conn['database']}' AS seed (TYPE mysql)"
        )
        seed.execute("CREATE TABLE seed.customers (id INT PRIMARY KEY, name VARCHAR(50))")
        seed.execute("INSERT INTO seed.customers VALUES (1, 'Ada'), (2, 'Lin')")
        seed.execute("CREATE TABLE seed.orders "
                     "(id INT PRIMARY KEY, customer_id INT, amount DECIMAL(10,2))")
        seed.execute("INSERT INTO seed.orders VALUES (1, 1, 10.5), (2, 1, 20.0), (3, 2, 5.0)")
        seed.close()
        yield conn
    finally:
        mysql_c.stop()
```

- [ ] **Step 2: Write the e2e tests**

Create `tests/e2e/test_db_sources_e2e.py`:

```python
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
```

- [ ] **Step 3: Run to verify they pass**

Run: `.venv/bin/python -m pytest -m e2e tests/e2e/test_db_sources_e2e.py -v`
Expected: 4 passed (takes longer than unit tests — pulls `postgres:16-alpine` and `mysql:8.0` images and, the first time, downloads DuckDB's `postgres`/`mysql` extensions, so it needs outbound network as well as Docker). If Docker isn't running, all 4 report `SKIPPED` instead of failing.

- [ ] **Step 4: Run the full suite to confirm nothing else broke**

Run: `.venv/bin/python -m pytest`
Expected: all passed (unit tests + both new and pre-existing e2e tests).

- [ ] **Step 5: Commit**

```bash
git add tests/conftest.py tests/e2e/test_db_sources_e2e.py
git commit -m "test: e2e coverage for Postgres/MySQL connectors against real containers"
```

---

## Amendment: use_schema replaces attach_views (found during Task 6)

Running Task 6's e2e tests against a real MySQL 8 container surfaced a genuine DuckDB
limitation: `discovery/sources/_duckdb_source.py`'s `attach_views()` (Task 1) creates one
DuckDB view per chosen table (`CREATE VIEW t AS SELECT * FROM src.<schema>.<table>`), and
DuckDB 1.5.5's mysql extension crashes with an internal binder error
(`Failed to bind column reference "count_star()"`) whenever an aggregate — `COUNT(*)`,
`COUNT(1)`, even `COUNT(<column>)` — runs through that view (exactly what
`discovery/profile.py:profile_table()` does for every table it profiles). Confirmed by hand
against a real container: querying the mysql-attached table *directly*, with no view, works
fine; `USE src.<schema>` then querying by bare name, also with no view, works fine; only the
extra view layer breaks. Aliasing the view, wrapping it in a subquery, using an explicit
column list, and disabling several query optimizers were all tried and none fixed it — this
is an upstream DuckDB/mysql-extension interaction, not something fixable by changing the
query shape.

**The fix:** `attach_views(con, schema, tables)` was replaced with `use_schema(con, schema)`
— `con.execute(f"USE src.{schema}")` — switching the connection's default catalog/schema so
tables resolve by bare name directly against the live source, no view at all. Both
connectors' `attach()` (Tasks 2 and 3) now call `use_schema` instead of `attach_views`; it
was applied to Postgres too, even though Postgres's view-based approach never hit this bug,
because having one connector SQL-scoped and the other not would be a worse guarantee than
having neither — a caller can't rely on per-table enforcement for "some" db_types anyway.

**The real trade-off, not a side effect to gloss over:** `attach_views` restricted SQL-level
access to exactly the chosen `tables` (querying anything else raised `CatalogException`, per
a Task 1 test that existed for this reason). `use_schema` has no such restriction — *every*
table in the attached schema becomes bare-name-queryable, not just the requested subset.
This is safe today because nothing downstream exploits it: `_from_con()` and everything it
calls (`profile_all`, `detect_all`, `discover_joins`) only ever iterate the exact `tables`
list a caller passed in, never DuckDB's own catalog listing. It is *not* a new confidentiality
hole — per `docs/plans/generic_data_sources.md`'s own "Dataset access — decision", this
feature was never going to SQL-scope access by credential anyway (the attached DB credential
already has real grants over the whole schema; the per-table view was a fail-loud safety net
against *our own* bugs, not a security boundary against an untrusted caller). But it does mean
**any future code that enumerates `list_tables()`'s full result and queries it must not assume
`attach()` already restricted access to a chosen subset** — `discovery/pipeline.py`'s
`run_discovery_db()` docstring says this explicitly now; keep saying it explicitly in whatever
calls `attach()` next (the Phase 3 UI's publish step, most likely).

A narrower fix — `USE`-ing a dedicated schema containing only the chosen tables — isn't
available: DuckDB's postgres/mysql `ATTACH` exposes the whole remote schema as-is, there's no
table-filtered attach, and any view-based subsetting hits the exact crash this fix avoids.
Materializing a real subset would mean copying, which the whole point of this phase forbids.
Full-schema `use_schema` is the only option that is both no-copy and crash-free.

Everywhere above (Tasks 1, 2, 3, and 5) that reads `attach_views(con, schema, tables)` or
`_ds.attach_views(con, schema(conn), tables)`, the actual code now reads `use_schema(con,
schema)` / `_ds.use_schema(con, schema(conn))` — same call sites, same callers, one function
renamed and its signature narrowed (it no longer takes `tables`). The two Task 1 tests that
asserted the old restriction (`test_attach_views_creates_a_passthrough_view`,
`test_attach_views_only_attaches_the_requested_tables`) were replaced with
`test_use_schema_makes_its_tables_queryable_by_bare_name` and
`test_use_schema_exposes_every_table_in_the_schema` — the second one asserts the *opposite*
of the old guarantee, on purpose, to document the change.

---

## Self-review

- **Spec coverage:** Phase 1 of `docs/plans/generic_data_sources.md` §"Discovery-side connector interface" is fully covered — `list_tables`/`attach` per connector (Tasks 2–3), behind a registry (Task 4), tables exposed live with no copy (Task 1, revised per the amendment above), wired into `run_discovery_db` (Task 5), proven against real engines (Task 6) — which is exactly what caught the amendment. The credential-storage, Cube-wiring, and UI pieces of the design are explicitly Phases 2 and 3, not here.
- **Placeholder scan:** none — every step has complete code. An earlier draft of this plan had
  left connection-string quoting against SQL-literal injection as a documented shortcut for
  Postgres and MySQL; a code-quality review during Task 2's execution treated that as a real
  issue rather than an acceptable shortcut (this repo's design lets end users type host/database
  values into a form in a later phase, so `conn` can't be assumed trusted), so both connectors
  now escape every field that lands in their ATTACH string, not just user/password. Task 3's own
  first pass still missed `port` (covered by neither `_sql_escape` nor coercion); a second
  review round caught and fixed it the same way Postgres already guards its port, via `int()`.
  The one shortcut that remains (MySQL values with embedded spaces misparsing in the key=value
  DSN mini-language) is a functional limitation, not a security one, and is still called out
  with a `shortcut:` comment.
- **Type consistency:** `conn: dict` and `(con, tables)` tuple shapes match across `_duckdb_source.py`, `postgres.py`, `mysql.py`, `pipeline.py`, and both test files. `connector_for`/`CONNECTORS` names match between `discovery/sources/__init__.py` and its tests.
