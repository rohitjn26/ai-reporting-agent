# Generic Data Sources — Phase 2: Credentials & Cube Wiring Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make a live (non-copy) Postgres/MySQL dataset actually queryable end to end: `library` stores its connection encrypted, Cube queries that source directly for that dataset's cubes, and discovery's draft generator + publish path produce and register that wiring — all without touching the UI.

**Architecture:** `library` gets a new, dedicated `dataset_connections` table (not the existing SCD2 `cube_configs` table — connections don't need version history, and mixing a secret into that generic resource model is the wrong shape) with a Fernet-encrypted password column, behind `PUT`/`GET`/`DELETE /v1/CONNECTION/{dataset}`. `discovery/semantic.py`'s draft generator gains a `live` parameter so a DB-origin dataset's cubes get `dataSource: '<dataset>'` and `sql` pointing at the *source's own* schema, instead of the warehouse's. `discovery/publish.py` gains `register_connection()` — calls `library`'s new endpoint instead of copying data. `cube/cube-conf/cube.js`'s `driverFactory`/`dbType` become dataSource-aware: no dataSource (or `'default'`) keeps today's static warehouse Postgres; a named one fetches and caches the connection from `library` and returns the matching Postgres/MySQL driver. `cube/data-models/dynamic/model/cubes/builder.js` passes a cube's `dataSource` straight through to Cube's dynamic `cube()` call.

This is Phase 2 of 3 (see `docs/plans/generic_data_sources.md` for the full design, and `docs/plans/generic_data_sources_phase1_discovery_connectors.md` for Phase 1, already merged — Postgres/MySQL discovery connectors, no copy). It does not touch the Schema tab UI or `agent/ui.py`'s `/discovery/publish` endpoint at all — every piece here is independently callable and tested without a browser. Phase 3 wires this into the UI.

**Everything below that depends on an external behavior (DuckDB SQL in Phase 1; here, Cube's own dataSource/driverFactory mechanics, Pydantic v2's field-naming rules, and `cryptography`'s install story on this repo's Python version) was hand-verified against the real thing before being written down — see the inline notes marking what was checked and how.**

**Tech Stack:** Python (FastAPI, SQLAlchemy, `cryptography` — new dependency), JavaScript (Cube.js dynamic schema, `node-fetch` — already a dependency, `@cubejs-backend/mysql-driver` — new dependency), pytest + `testcontainers` (Postgres already used elsewhere in this repo; its generic `DockerContainer` — not used elsewhere yet, but confirmed working — runs the real `cubejs/cube:v1.6.40` image for Task 5's integration proof).

---

## File structure

| File | Responsibility |
|---|---|
| `library/app.py` (modify) | New `dataset_connections` table, Fernet encrypt/decrypt helpers, `PUT`/`GET`/`DELETE /v1/CONNECTION/{dataset}`. |
| `library/requirements.txt` (modify) | Add `cryptography`. |
| `discovery/semantic.py` (modify) | `draft_semantic_layer()`/`_build_cube()` take a `live` param; live cubes get `dataSource` + a quoted, real-schema `sql`. |
| `discovery/publish.py` (modify) | New `register_connection()` — the no-copy publish path for a live-origin draft; `record_publish()` carries `live` into the manifest. |
| `cube/cube-conf/cube.js` (modify) | dataSource-aware, async `dbType` + `driverFactory`, fetching and caching a dataset's connection from `library`. |
| `cube/package.json` (modify) | Add `@cubejs-backend/mysql-driver`. |
| `cube/data-models/dynamic/model/cubes/builder.js` (modify) | Pass `dataSource` from `cubeData.dataSource` into the dynamic `cube()` call. |
| `tests/conftest.py` (modify) | Add `library_app_mod` (loads `library/app.py` standalone, no DB needed — pure helpers only) alongside the existing `cube_server_mod`/`library_server_mod` pattern. |
| `tests/unit/test_library_connections_unit.py` | Docker-free Fernet encrypt/decrypt round-trip tests. |
| `tests/e2e/test_library_connections_e2e.py` | Real Postgres, full CRUD HTTP flow for `/v1/CONNECTION`. |
| `tests/unit/test_discovery.py` (modify, append) | `draft_semantic_layer`'s `live` parameter: dataSource tagging, quoted real-schema SQL, the `dataset`-required invariant. |
| `tests/unit/test_discovery_why_publish.py` (modify, append) | `register_connection()`'s validation and its one HTTP call (mocked, no Docker). |
| `tests/e2e/test_cube_datasource_e2e.py` | Full integration: `library` (real Postgres) + a real `cubejs/cube:v1.6.40` container + a "customer's" live Postgres, proving a dynamically-built, dataSource-tagged cube actually queries the live source, not the warehouse. |

---

### Task 1: Library's encrypted connection store

**Files:**
- Modify: `library/app.py`
- Modify: `library/requirements.txt`
- Modify: `tests/conftest.py`
- Create: `tests/unit/test_library_connections_unit.py`
- Create: `tests/e2e/test_library_connections_e2e.py`

> **Verified before writing this task:** `cryptography==51.0.1` installs cleanly on this repo's Python 3.14 venv (prebuilt wheel, no compiler needed) and a Fernet encrypt/decrypt round-trip works exactly as expected. A Pydantic v2 `BaseModel` field literally named `schema` **works but raises `UserWarning: Field name "schema" shadows a BaseModel attribute`** on every request — confirmed by hand. The clean fix, also confirmed by hand: name the field `db_schema` with `Field(alias="schema")` and `model_config = ConfigDict(populate_by_name=True)` — no warning, and `model_dump(by_alias=True)` still produces `"schema"` as the JSON key, so the HTTP contract matches the `conn` dict shape Phase 1's connectors already use (`db_type`, `host`, `port`, `database`, `user`, `password`, `schema`).

- [ ] **Step 1: Write the failing tests**

Create `tests/unit/test_library_connections_unit.py`:

```python
"""Unit tests for library/app.py's password encryption — pure functions, no DB,
no live server. Loaded standalone via the library_app_mod fixture (tests/conftest.py).
"""


def test_encrypt_then_decrypt_round_trips(library_app_mod):
    token = library_app_mod._encrypt_password("super-secret-password")
    assert library_app_mod._decrypt_password(token) == "super-secret-password"


def test_encrypted_token_is_not_the_plaintext(library_app_mod):
    token = library_app_mod._encrypt_password("super-secret-password")
    assert b"super-secret-password" not in token


def test_different_passwords_encrypt_differently(library_app_mod):
    a = library_app_mod._encrypt_password("password-one")
    b = library_app_mod._encrypt_password("password-two")
    assert a != b
```

Add this fixture to `tests/conftest.py`, next to the existing `cube_server_mod`/`library_server_mod` fixtures:

```python
@pytest.fixture(scope="session")
def library_app_mod():
    """The `library/app.py` module (pure helpers only — password encryption
    doesn't touch the DB, so this is safe to load without a live Postgres;
    `create_engine` itself doesn't connect, only queries do)."""
    return _load_by_path("library_app_pure_under_test", "library/app.py")
```

- [ ] **Step 2: Run to verify they fail**

Run: `.venv/bin/python -m pytest tests/unit/test_library_connections_unit.py -v`
Expected: `AttributeError: module 'library_app_pure_under_test' has no attribute '_encrypt_password'` (or an import error if `cryptography` isn't installed yet — install it first: `.venv/bin/pip install cryptography==51.0.1`).

- [ ] **Step 3: Modify `library/requirements.txt`**

Add one line (keep everything else in the file exactly as it is):

```
cryptography==51.0.1
```

- [ ] **Step 4: Modify `library/app.py`**

Add these imports near the top, alongside the existing ones:

```python
from cryptography.fernet import Fernet, InvalidToken
from pydantic import BaseModel, ConfigDict, Field
```

(`ConfigDict`/`Field` join the existing `from pydantic import BaseModel` — replace that line with the combined import above, don't duplicate it.)

Add this near the top, after the `DATABASE_URL`/`engine` lines:

```python
# shortcut: a committed dev-only key, matching this repo's other dev secrets
# (e.g. CUBEJS_API_SECRET's "local-dev-secret" in docker-compose.yml) — generate
# a real one (`Fernet.generate_key()`) and set it via LIBRARY_SECRET_KEY for
# anything beyond a local, single-user install.
LIBRARY_SECRET_KEY = os.environ.get(
    "LIBRARY_SECRET_KEY", "0BJ1gClgRdRla2ApZ667SuR5ZYLLGWu4HuOailevIiY=")
_fernet = Fernet(LIBRARY_SECRET_KEY.encode())


def _encrypt_password(password: str) -> bytes:
    return _fernet.encrypt(password.encode())


def _decrypt_password(token: bytes) -> str:
    return _fernet.decrypt(bytes(token)).decode()
```

In `_bootstrap()`, add a second `CREATE TABLE IF NOT EXISTS` right after the existing `cube_configs` one (inside the same `with engine.begin() as conn:` block — don't open a second connection, just add another `conn.execute(...)` call before the function returns):

```python
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS dataset_connections (
                dataset            VARCHAR(255) PRIMARY KEY,
                db_type            VARCHAR(50)  NOT NULL,
                host               VARCHAR(255) NOT NULL,
                port               INTEGER      NOT NULL,
                db_name            VARCHAR(255) NOT NULL,
                db_user            VARCHAR(255) NOT NULL,
                db_schema          VARCHAR(255),
                password_encrypted BYTEA        NOT NULL,
                created_at         TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
                updated_at         TIMESTAMPTZ  NOT NULL DEFAULT NOW()
            )
        """))
```

Add this new section **right after the existing `CUBE_CONFIG`-specific routes
(`@app.delete("/v1/CUBE_CONFIG/{config_id}", ...)`) and before the generic
`@app.get("/v1/{resource_type}")` section** — not at the end of the file.
FastAPI/Starlette matches routes in registration order, not by specificity:
the generic `/v1/{resource_type}/{config_id}` routes would otherwise match
`/v1/CONNECTION/{dataset}` first and shadow it with a silent
`404 Unknown resource type 'CONNECTION'` on every request (confirmed by hand
— placing it at the file's end, as an earlier draft of this plan said to,
genuinely breaks this). This is exactly why the file's own `CUBE_CONFIG`
routes already sit before that same generic section; this new section joins
them there for the same reason, not a new one:

```python
# ── Connections (dataset_connections) ────────────────────────────────────────
# Placed here, before the generic /v1/{resource_type} routes below, for the
# same reason the CUBE_CONFIG-specific routes above are: FastAPI matches by
# registration order, not specificity, so a literal path like
# /v1/CONNECTION/{dataset} must be declared before the generic
# /v1/{resource_type}/{config_id} catch-all or that shadows it (and 404s with
# "Unknown resource type 'CONNECTION'").
# A dedicated table, not the cube_configs SCD2 resource model above: a
# connection has no version history to roll back to (if it changes, it's
# overwritten — keeping old rows around would mean keeping old passwords
# around), and it carries a secret the generic CRUD helpers were never built
# to handle. Fetched only by Cube's driverFactory, over the private docker
# network — see cube/cube-conf/cube.js.

class ConnectionUpsert(BaseModel):
    model_config = ConfigDict(populate_by_name=True)
    db_type: str
    host: str
    port: int
    database: str
    user: str
    password: str
    db_schema: Optional[str] = Field(default=None, alias="schema")


def _connection_to_dict(row) -> dict:
    return {
        "dataset": row.dataset, "db_type": row.db_type, "host": row.host,
        "port": row.port, "database": row.db_name, "user": row.db_user,
        "schema": row.db_schema,
    }


@app.put("/v1/CONNECTION/{dataset}")
def put_connection(dataset: str, body: ConnectionUpsert):
    encrypted = _encrypt_password(body.password)
    with Session(engine) as session:
        session.execute(
            text("""
                INSERT INTO dataset_connections
                    (dataset, db_type, host, port, db_name, db_user, db_schema,
                     password_encrypted, updated_at)
                VALUES (:dataset, :db_type, :host, :port, :db_name, :db_user, :db_schema,
                        :password_encrypted, NOW())
                ON CONFLICT (dataset) DO UPDATE SET
                    db_type = EXCLUDED.db_type, host = EXCLUDED.host, port = EXCLUDED.port,
                    db_name = EXCLUDED.db_name, db_user = EXCLUDED.db_user,
                    db_schema = EXCLUDED.db_schema,
                    password_encrypted = EXCLUDED.password_encrypted, updated_at = NOW()
            """),
            {"dataset": dataset, "db_type": body.db_type, "host": body.host, "port": body.port,
             "db_name": body.database, "db_user": body.user, "db_schema": body.db_schema,
             "password_encrypted": encrypted},
        )
        session.commit()
        row = session.execute(
            text("SELECT * FROM dataset_connections WHERE dataset = :d"), {"d": dataset}
        ).fetchone()
    return _connection_to_dict(row)


@app.get("/v1/CONNECTION/{dataset}")
def get_connection(dataset: str):
    with Session(engine) as session:
        row = session.execute(
            text("SELECT * FROM dataset_connections WHERE dataset = :d"), {"d": dataset}
        ).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Not found")
    try:
        password = _decrypt_password(row.password_encrypted)
    except InvalidToken:
        raise HTTPException(status_code=500, detail="Stored password could not be decrypted "
                            "— LIBRARY_SECRET_KEY may have changed since it was saved.")
    return {**_connection_to_dict(row), "password": password}


@app.delete("/v1/CONNECTION/{dataset}", status_code=204)
def delete_connection(dataset: str):
    with Session(engine) as session:
        result = session.execute(
            text("DELETE FROM dataset_connections WHERE dataset = :d"), {"d": dataset})
        session.commit()
    if result.rowcount == 0:
        raise HTTPException(status_code=404, detail="Not found")
```

`Optional` is already imported at the top of the file (`from typing import Any, Dict, List, Optional`) — no new typing import needed.

- [ ] **Step 5: Run to verify the unit tests pass**

Run: `.venv/bin/python -m pytest tests/unit/test_library_connections_unit.py -v`
Expected: 3 passed.

- [ ] **Step 6: Write the e2e test**

Create `tests/e2e/test_library_connections_e2e.py`:

```python
"""End-to-end tests for library's /v1/CONNECTION endpoints — real disposable
Postgres, real FastAPI app (same live_library_server fixture the existing
library e2e tests use), real HTTP calls. Skips if Docker is unavailable.
"""
import httpx
import pytest

pytestmark = pytest.mark.e2e

_CONN = {"db_type": "postgres", "host": "customer-db.example.com", "port": 5432,
         "database": "shop", "user": "ro_user", "password": "p@ss/w:ord!", "schema": "public"}


def test_put_then_get_round_trips_without_echoing_password_on_write(live_library_server):
    base = live_library_server.LIBRARY_URL
    put_resp = httpx.put(f"{base}/v1/CONNECTION/shop_live", json=_CONN, timeout=10)
    assert put_resp.status_code == 200
    written = put_resp.json()
    assert "password" not in written
    assert written == {"dataset": "shop_live", "db_type": "postgres",
                       "host": "customer-db.example.com", "port": 5432,
                       "database": "shop", "user": "ro_user", "schema": "public"}

    get_resp = httpx.get(f"{base}/v1/CONNECTION/shop_live", timeout=10)
    assert get_resp.status_code == 200
    assert get_resp.json() == {**written, "password": "p@ss/w:ord!"}


def test_get_unknown_dataset_is_404(live_library_server):
    resp = httpx.get(f"{live_library_server.LIBRARY_URL}/v1/CONNECTION/nope", timeout=10)
    assert resp.status_code == 404


def test_put_again_overwrites_in_place(live_library_server):
    base = live_library_server.LIBRARY_URL
    httpx.put(f"{base}/v1/CONNECTION/shop_live2", json=_CONN, timeout=10)
    updated = {**_CONN, "host": "new-host.example.com", "password": "new-password"}
    httpx.put(f"{base}/v1/CONNECTION/shop_live2", json=updated, timeout=10)
    got = httpx.get(f"{base}/v1/CONNECTION/shop_live2", timeout=10).json()
    assert got["host"] == "new-host.example.com"
    assert got["password"] == "new-password"


def test_delete_then_get_is_404(live_library_server):
    base = live_library_server.LIBRARY_URL
    httpx.put(f"{base}/v1/CONNECTION/to_delete", json=_CONN, timeout=10)
    del_resp = httpx.delete(f"{base}/v1/CONNECTION/to_delete", timeout=10)
    assert del_resp.status_code == 204
    assert httpx.get(f"{base}/v1/CONNECTION/to_delete", timeout=10).status_code == 404


def test_delete_unknown_dataset_is_404(live_library_server):
    resp = httpx.delete(f"{live_library_server.LIBRARY_URL}/v1/CONNECTION/nope", timeout=10)
    assert resp.status_code == 404
```

- [ ] **Step 7: Run to verify it passes**

Run: `.venv/bin/python -m pytest -m e2e tests/e2e/test_library_connections_e2e.py -v`
Expected: 5 passed (needs Docker; reports SKIPPED instead if Docker is unavailable — `live_library_server` already handles that).

- [ ] **Step 8: Run the full suite to confirm nothing else broke**

Run: `.venv/bin/python -m pytest`
Expected: all passed.

- [ ] **Step 9: Commit**

```bash
git add library/app.py library/requirements.txt tests/conftest.py tests/unit/test_library_connections_unit.py tests/e2e/test_library_connections_e2e.py
git commit -m "feat: library stores dataset connections encrypted (PUT/GET/DELETE /v1/CONNECTION)"
```

---

### Task 2: discovery/semantic.py — live-source cube generation

**Files:**
- Modify: `discovery/semantic.py`
- Modify: `tests/unit/test_discovery.py`

> **Design note, not something to re-derive:** a live dataset's generated cube SQL references the *source's own* schema (e.g. the customer's Postgres `public` schema), which — unlike `dataset_name()`-sanitized dataset namespaces or CSV-derived table names — can be arbitrary, externally-supplied text in a later phase (the Phase 3 UI lets a user type a schema name into a form). The existing unqualified `f"SELECT * FROM {ds}.{table}"` (today's CSV/copy path) stays exactly as it is — this task does not touch it or its risk profile. The *new* live-schema SQL this task adds gets double-quote identifier escaping from the start, the same pattern already used throughout `discovery/sources/`, `discovery/profile.py`, and `discovery/joins.py` — not because anything has gone wrong yet, but because this is new, externally-influenced input going into generated SQL, and Phase 1's own history (two real injection bugs, found only because they were looked for) is the reason to get it right the first time here instead of waiting for a review round to catch it.

- [ ] **Step 1: Write the failing tests**

Append to `tests/unit/test_discovery.py` (near the other `draft_semantic_layer` tests — `test_semantic_dataset_namespaces_everything` is a good neighbor):

```python
def test_semantic_live_cube_gets_datasource_and_real_schema_sql(ecommerce):
    disc = run_discovery(ecommerce).to_dict()
    d = draft_semantic_layer(disc, dataset="shop", live={"db_type": "postgres", "schema": "public"})
    orders = _cube(d, "shop_orders")
    assert orders["sql"] == '''SELECT * FROM "public"."orders"'''
    assert orders["dataSource"] == "shop"
    assert d["live"] == {"db_type": "postgres", "schema": "public"}


def test_semantic_live_schema_is_quoted_against_injection(ecommerce):
    disc = run_discovery(ecommerce).to_dict()
    d = draft_semantic_layer(disc, dataset="shop",
                             live={"db_type": "postgres", "schema": 'bad"; drop table x; --'})
    orders = _cube(d, "shop_orders")
    assert orders["sql"] == '''SELECT * FROM "bad""; drop table x; --"."orders"'''


def test_semantic_non_live_draft_has_no_datasource(ecommerce):
    disc = run_discovery(ecommerce).to_dict()
    d = draft_semantic_layer(disc, dataset="shop")
    orders = _cube(d, "shop_orders")
    assert orders["sql"] == "SELECT * FROM shop.orders"
    assert "dataSource" not in orders
    assert d["live"] is None


def test_semantic_live_requires_a_dataset_name(ecommerce):
    disc = run_discovery(ecommerce).to_dict()
    with pytest.raises(ValueError, match="live requires a dataset"):
        draft_semantic_layer(disc, live={"db_type": "postgres", "schema": "public"})
```

- [ ] **Step 2: Run to verify they fail**

Run: `.venv/bin/python -m pytest tests/unit/test_discovery.py -k live -v`
Expected: `TypeError: draft_semantic_layer() got an unexpected keyword argument 'live'`.

- [ ] **Step 3: Modify `discovery/semantic.py`**

Add this helper near the top, alongside the module's other small helpers (e.g. right after `_tokens`/`_has_hint`):

```python
def _quote(ident: str) -> str:
    return '"' + ident.replace('"', '""') + '"'
```

Change `_build_cube`'s signature (add `live` as a new trailing parameter):

```python
def _build_cube(table: str, prof: dict, grain: dict, role: str,
                joins: list[dict], notes: list[str], ds: str | None = None,
                live: dict | None = None) -> dict:
```

Replace the `data = {...}` block inside `_build_cube` (currently right after the measures/dimensions loop, before `cube_joins = {...}`):

```python
    if live:
        data = {
            "sql": f'SELECT * FROM {_quote(live["schema"])}.{_quote(table)}',
            "dataSource": ds,
            "name": _cn(ds, table),
            "public": False,
            "description": _cube_description(table, key, role),
        }
    else:
        data = {
            "sql": f"SELECT * FROM {ds}.{table}" if ds else f"SELECT * FROM {table}",
            "name": _cn(ds, table),
            "public": False,
            "description": _cube_description(table, key, role),
        }
```

In `draft_semantic_layer`, add `live: dict | None = None` to the signature (after `descriptions`), add the validation and docstring addition, thread `live` into the `_build_cube` call, and add `"live": live` to the returned dict:

```python
def draft_semantic_layer(discovery: dict, joins: list[dict] | None = None,
                         dataset: str | None = None, root: str | None = None,
                         descriptions: dict | None = None, live: dict | None = None) -> dict:
    """Discovery dict (+ optional approved joins) -> draft cubes, views, roles, notes.

    `joins` uses the discovery join shape ({fk:{table,column}, pk:{...},
    relationship}); omit it to take discovery's accepted joins as-is.
    `dataset` namespaces everything: tables load into Postgres schema
    `<dataset>` and cubes/views are named `<dataset>_<table>`, so a draft can
    never overwrite the live model. Roles are keyed by cube name.
    `root` picks the view root for the group of tables it belongs to; the
    other groups (and a missing/unknown root) get the recommended one.
    `descriptions` ({"tables": {...}, "views": {root: {title, description}}},
    see describe.py) replaces the placeholder names and descriptions.
    `live` ({"db_type": "postgres"|"mysql", "schema": <the source's own schema>}),
    when given, means this dataset's tables are never copied: every cube gets
    `dataSource` set to the dataset namespace (Cube looks it up via
    cube/cube-conf/cube.js's driverFactory) and `sql` pointing at the source's
    own schema, quoted against injection — not `<dataset>.<table>` in the
    warehouse. Requires `dataset` (there has to be a namespace to key the
    dataSource/credential by).
    """
    if live and not dataset:
        raise ValueError("live requires a dataset name — it's the dataSource/credential key.")
    descriptions = descriptions or {}
    ds = dataset_name(dataset) if dataset else None
    notes: list[str] = []
    approved, role_joins = _one_join_per_target(_approved_joins(discovery, joins), notes)
    for j in approved:
        if j["relationship"] not in GRAIN_PRESERVING:
            notes.append(f"{j['fk_table']}.{j['fk_column']} -> {j['pk_table']}: "
                         f"{j['relationship']} fans out; kept on the cube, left out of views.")
    roles = classify_tables(discovery, approved)
    cubes = {t: _build_cube(t, discovery["tables"][t], discovery["grains"][t],
                            roles[t], approved, notes, ds, live)
             for t in discovery["tables"]}
    _apply_descriptions(cubes, descriptions.get("tables") or {})
    comps = _components(list(discovery["tables"]), approved)
    plans = [_plan_view(c, approved, discovery, root if root in c else None, notes)
             for c in comps]
    for plan in plans:
        _add_down_joins(plan, cubes, notes, ds)
        _add_role_entries(plan, role_joins, discovery["tables"])
        _add_copy_cubes(plan, cubes, ds)
        if plan["hubs"]:
            notes.append(f"view {plan['root']}: {', '.join(plan['hubs'])} referenced by most "
                         f"tables — attached as a lookup, not a parent.")
    views = [_build_view(plan, cubes, ds, (descriptions.get("views") or {}).get(plan["root"]))
             for plan in plans]
    sources = discovery.get("sources", {})
    return {
        "dataset": ds,
        "live": live,
        # table -> CSV, for loading the data (only tables that made it into cubes)
        "sources": {t: sources[t] for t in discovery["tables"] if t in sources},
        "roles": {_cn(ds, t): r for t, r in roles.items()},
        "cubes": list(cubes.values()),
        "views": views,
        # the largest group's root — what the UI's root picker shows
        "root": max(plans, key=lambda p: len(p["entries"]))["root"] if plans else None,
        "notes": notes,
    }
```

(This replaces the whole function — only the signature line, the new validation at the top, the `_build_cube` call's extra `live` argument, and the `"live": live` line in the returned dict actually change; everything else in the function body is unchanged from what's already there.)

- [ ] **Step 4: Run to verify they pass**

Run: `.venv/bin/python -m pytest tests/unit/test_discovery.py -k live -v`
Expected: 4 passed.

- [ ] **Step 5: Run the full discovery test file to confirm nothing regressed**

Run: `.venv/bin/python -m pytest tests/unit/test_discovery.py -v`
Expected: all passed (every pre-existing test calls `draft_semantic_layer` without `live`, which defaults to `None` — identical behavior to before this task).

- [ ] **Step 6: Commit**

```bash
git add discovery/semantic.py tests/unit/test_discovery.py
git commit -m "feat: draft_semantic_layer tags live-sourced cubes with dataSource + real schema"
```

---

### Task 3: discovery/publish.py — register_connection (no-copy path)

**Files:**
- Modify: `discovery/publish.py`
- Modify: `tests/unit/test_discovery_why_publish.py`

- [ ] **Step 1: Write the failing tests**

First, check the top of `tests/unit/test_discovery_why_publish.py` to see how it already imports `discovery.publish` and mocks `_request`/HTTP calls (it already tests `upsert_library`/`undo_library`, which go through the same `_request` helper this task reuses) — match that file's existing mocking style exactly rather than inventing a new one.

Append:

```python
def test_register_connection_requires_a_dataset():
    from discovery.publish import register_connection
    with pytest.raises(ValueError, match="dataset"):
        register_connection({"live": {"db_type": "postgres", "schema": "public"}}, {})


def test_register_connection_requires_a_live_draft():
    from discovery.publish import register_connection
    with pytest.raises(ValueError, match="not live-sourced"):
        register_connection({"dataset": "shop"}, {})


def test_register_connection_puts_to_library(monkeypatch):
    from discovery import publish
    calls = []
    monkeypatch.setattr(publish, "_request",
                        lambda url, payload=None, method="GET": calls.append((url, payload, method)) or {"dataset": "shop"})
    draft = {"dataset": "shop", "live": {"db_type": "postgres", "schema": "public"}}
    conn = {"db_type": "postgres", "host": "h", "port": 5432, "database": "d",
            "user": "u", "password": "p", "schema": "public"}
    result = publish.register_connection(draft, conn, library_url="http://lib")
    assert calls == [("http://lib/v1/CONNECTION/shop", conn, "PUT")]
    assert result == {"dataset": "shop"}
```

Check what test/mocking utilities (`pytest`, `monkeypatch`) are already imported at the top of `tests/unit/test_discovery_why_publish.py` — if `pytest` isn't already imported there, add `import pytest` at the top (next to whatever's already there).

- [ ] **Step 2: Run to verify they fail**

Run: `.venv/bin/python -m pytest tests/unit/test_discovery_why_publish.py -k register_connection -v`
Expected: `ImportError: cannot import name 'register_connection' from 'discovery.publish'`.

- [ ] **Step 3: Modify `discovery/publish.py`**

Add this function right after `load_data` (before the `# ── manifests ──` divider):

```python
def register_connection(draft: dict, conn: dict, library_url: str = LIBRARY_URL) -> dict:
    """Register a live dataset's connection with library instead of copying its
    data — the no-copy publish path for a live-origin draft (see load_data for
    the CSV/copy path). `conn` is the same shape discovery/sources connectors
    use: {"db_type", "host", "port"?, "database", "user", "password", "schema"?}.
    Returns the connection as library stored it (no password echoed back)."""
    ds = draft.get("dataset")
    if not ds:
        raise ValueError("draft has no dataset — export it with a dataset name.")
    if not draft.get("live"):
        raise ValueError("draft is not live-sourced — use load_data for a CSV draft.")
    return _request(f"{library_url}/v1/CONNECTION/{ds}", conn, "PUT")
```

In `record_publish`, add one line to the `manifest` dict (right after `"sources": draft.get("sources") or {},`):

```python
        "live": draft.get("live"),
```

- [ ] **Step 4: Run to verify they pass**

Run: `.venv/bin/python -m pytest tests/unit/test_discovery_why_publish.py -k register_connection -v`
Expected: 3 passed.

- [ ] **Step 5: Run the full discovery-publish test file to confirm nothing regressed**

Run: `.venv/bin/python -m pytest tests/unit/test_discovery_why_publish.py tests/unit/test_discovery.py -v`
Expected: all passed.

- [ ] **Step 6: Commit**

```bash
git add discovery/publish.py tests/unit/test_discovery_why_publish.py
git commit -m "feat: register_connection — no-copy publish path for live-sourced datasets"
```

---

### Task 4: Cube-side wiring (driverFactory, dbType, dataSource pass-through)

**Files:**
- Modify: `cube/cube-conf/cube.js`
- Modify: `cube/package.json`
- Modify: `cube/package-lock.json` (regenerated via `npm install` after the `package.json` change — `cube/Dockerfile`'s `RUN npm ci` requires the lockfile to match `package.json` exactly, so this isn't optional; expect a large, purely-additive diff, not something to hand-edit)
- Modify: `cube/data-models/dynamic/model/cubes/builder.js`

> **Verified before writing this task, against the real `cubejs/cube:v1.6.40` image (this repo has no JS test framework at all, so this was checked by hand with throwaway Docker containers, the same way Phase 1 hand-verified DuckDB SQL):**
> - An async `driverFactory` (`async ({ dataSource } = {}) => {...}`, doing a real `await`) works — confirmed by running it against two real disposable Postgres containers and confirming each dataSource routed to the right one.
> - **A dataSource-aware `dbType` function is also required, not just `driverFactory`** — without it, Cube fails every query with `"Unsupported db type: undefined"`. This wasn't in the original design doc; it's a real gap this task closes. An async `dbType` (doing the same kind of `await` a real HTTP lookup needs) also works — confirmed the same way.
> - `@cubejs-backend/mysql-driver@1.6.40` exists on the npm registry, matching the exact version already pinned for `@cubejs-backend/postgres-driver`.

- [ ] **Step 1: Modify `cube/package.json`**

Add one line to `dependencies` (keep `@cubejs-backend/postgres-driver` and `node-fetch` exactly as they are):

```json
    "@cubejs-backend/mysql-driver": "^1.6.40",
```

- [ ] **Step 2: Replace `cube/cube-conf/cube.js`**

```javascript
const { FileRepository } = require('@cubejs-backend/server-core');
const PostgresDriver = require('@cubejs-backend/postgres-driver');
const MySqlDriver = require('@cubejs-backend/mysql-driver');
const fetch = require('node-fetch');

// `data-models/library.js` already reads this same env var expecting the full
// CUBE_CONFIG path (docker-compose sets LIBRARY_URL=http://library:3001/v1/CUBE_CONFIG
// for this exact reason) and derives the VIEW endpoint by replacing the last
// path segment — reuse that derivation here instead of a second env var or a
// different assumed shape for the same name.
const connectionUrl = (dataSource) =>
  (process.env.LIBRARY_URL || 'http://library:3001/v1/CUBE_CONFIG')
    .replace(/\/[^/]+$/, '/CONNECTION') + `/${dataSource}`;

const isDefaultDataSource = (ds) => !ds || ds === 'default';

// Live datasets' connections are fetched from library once per dataSource and
// cached for this process's lifetime — a connection doesn't change while Cube
// is running (publishing a new one restarts the stack today; see the Phase 1
// design doc's "Deferred" list for a live-refresh story, which is out of scope
// here same as it was there).
const _connectionCache = new Map();

async function fetchConnection(dataSource) {
  if (_connectionCache.has(dataSource)) return _connectionCache.get(dataSource);
  const resp = await fetch(connectionUrl(dataSource));
  if (!resp.ok) {
    throw new Error(`library has no connection for dataSource '${dataSource}' (HTTP ${resp.status})`);
  }
  const conn = await resp.json();
  _connectionCache.set(dataSource, conn);
  return conn;
}

function driverFor(conn) {
  const opts = {
    host: conn.host, port: conn.port, database: conn.database,
    user: conn.user, password: conn.password,
  };
  if (conn.db_type === 'mysql') return new MySqlDriver(opts);
  if (conn.db_type === 'postgres') return new PostgresDriver(opts);
  throw new Error(`unsupported db_type '${conn.db_type}' for dataSource connection`);
}

module.exports = {
  dbType: async ({ dataSource } = {}) => {
    if (isDefaultDataSource(dataSource)) return 'postgres';
    return (await fetchConnection(dataSource)).db_type;
  },

  driverFactory: async ({ dataSource } = {}) => {
    if (isDefaultDataSource(dataSource)) {
      return new PostgresDriver({
        host:     process.env.CUBEJS_DB_HOST     || 'postgres',
        port:     parseInt(process.env.CUBEJS_DB_PORT || '5432'),
        database: process.env.CUBEJS_DB_NAME     || 'reporting',
        user:     process.env.CUBEJS_DB_USER     || 'postgres',
        password: process.env.CUBEJS_DB_PASS     || 'postgres',
      });
    }
    return driverFor(await fetchConnection(dataSource));
  },

  checkAuth: () => {},

  queryRewrite: (query) => query,

  repositoryFactory: () =>
    new FileRepository('data-models/dynamic'),

  http: {
    cors: {
      origin: '*',
      credentials: true,
      methods: 'GET,HEAD,PUT,PATCH,POST,DELETE',
      allowedHeaders: ['Content-Type', 'Authorization', 'x-request-id'],
      optionsSuccessStatus: 204,
    },
  },

  logger: (msg, params) => {
    const safe = { ...params };
    delete safe.securityContext;
    console.log(`[cube] ${msg}:`, JSON.stringify(safe));
  },
};
```

> **Note (added after this task's own code review):** `driverFor` originally defaulted to
> `PostgresDriver` for anything that wasn't exactly `'mysql'`, while `dbType` passed the raw
> `db_type` string through unfiltered — the two could disagree (Cube believing one dialect,
> the actual driver being Postgres) for a typo'd or miscased `db_type` (Task 1's
> `ConnectionUpsert.db_type` has no enum constraint). Fixed to throw on anything outside
> `{'postgres', 'mysql'}` instead of defaulting, shown above. The duplicated
> `!dataSource || dataSource === 'default'` check (both `dbType` and `driverFactory` had their
> own copy) is now the shared `isDefaultDataSource` helper, also shown above — one place to
> change if a third "this means the warehouse" value is ever needed.

- [ ] **Step 3: Modify `cube/data-models/dynamic/model/cubes/builder.js`**

In the `cube(cubeName, {...})` call (step 1's base-cube registration), add one line right after the existing `...(cubeData.description ? { description: cubeData.description } : {}),` line:

```javascript
          ...(cubeData.dataSource ? { dataSource: cubeData.dataSource } : {}),
```

- [ ] **Step 4: Manually verify the JS is syntactically correct and the dataSource mechanics still work**

This repo has no JS test framework (confirmed: no `package.json` test script, no `.test.js` files anywhere under `cube/`), so this step is a direct, hands-on check — the same kind of verification this plan's design notes above were built from, not a new kind of task.

```bash
cd cube
node -e "require('./cube-conf/cube.js'); console.log('cube.js loads without a syntax error')"
```
Expected: prints the message, no error (this only checks the file parses and its top-level `require`s resolve — it does not run `driverFactory`/`dbType`, which need a live Cube process to call them). If `node_modules` doesn't exist yet, run `npm install` first (this is also what regenerates `package-lock.json` for Step 1's dependency addition — see the Files list above). A bare `node --check cube-conf/cube.js` also works and needs no `node_modules` at all, if you just want the syntax check.

Then attempt to rebuild and smoke-test the real stack against the unmodified warehouse (proving the `dataSource` default-path — no `dataSource`/`'default'` — still behaves exactly as before this task, since every existing CSV-origin dataset relies on that path):

```bash
cd ..
docker ps   # check first: if ports 4000/3001/5432 are already bound by another
            # project's containers (e.g. a different checkout of this repo
            # already running), `make up` will fail to bind them — a real,
            # expected outcome in a dev environment, not a bug. Don't stop
            # someone else's containers to free the ports; skip straight to
            # the syntax check above as sufficient verification for this step,
            # and let Task 5 (its own isolated, ephemeral containers) be the
            # thing that actually proves the dataSource-aware path works.
make up
curl -sf -H "Authorization: $(grep CUBEJS_API_SECRET docker-compose.yml | head -1 | awk '{print $2}')" \
  http://localhost:4000/cubejs-api/v1/meta | head -c 200
```
Expected, if `make up` succeeds: a JSON response starting with `{"cubes":[...` (not an error) — confirms the default (no-dataSource) path through the new async `dbType`/`driverFactory` still compiles and serves the existing warehouse-backed cubes correctly. `make down` afterward to leave the stack as you found it (only affects this worktree's own isolated docker-compose project, scoped by its directory name — confirm no name collision with any other running checkout before assuming this).

(Task 5 is the real proof that the *dataSource-aware* path — the actual point of this task — works end to end against a live, non-default source; this step only guards against a syntax error or an accidental regression on the path every existing dataset already depends on.)

- [ ] **Step 5: Commit**

```bash
git add cube/cube-conf/cube.js cube/package.json cube/package-lock.json cube/data-models/dynamic/model/cubes/builder.js
git commit -m "feat: Cube's driverFactory/dbType fetch a live dataset's connection from library"
```

---

### Task 5: Full integration proof — library + real Cube + a live external Postgres

**Files:**
- Create: `tests/e2e/test_cube_datasource_e2e.py`

> **Verified before writing this task:** `testcontainers.core.container.DockerContainer` (the generic container class, not the Postgres-specific one already used elsewhere in this repo) can run the real `cubejs/cube:v1.6.40` image — `.with_env(...)`, `.with_volume_mapping(...)`, `.with_exposed_ports(...)` cover everything needed; `--workdir /cube/conf` is required (passed via Docker's default working directory inside this image — confirmed the config file must be mounted at `/cube/conf/cube.js`, not `/cube.js`, for Cube to find it when run standalone from the base image rather than through this repo's own Dockerfile, which sets `WORKDIR /` and copies `cube.js` there instead). **One real gotcha, confirmed by hand:** a config string built for the *Cube container* must reach other containers' host-mapped ports via `host.docker.internal`, not `get_container_host_ip()` — the latter is correct only from the *test process's* own perspective, not from inside another container on the same Docker daemon. The whole mechanism (library's real HTTP endpoint from Task 1, a dynamically-registered dataSource-tagged cube via `library_entries`, the real async `driverFactory`/`dbType` from Task 4) was run exactly this way end to end before being written into this test — library → Cube → the "customer's" live Postgres, not the warehouse.

- [ ] **Step 1: Write the test**

Create `tests/e2e/test_cube_datasource_e2e.py`:

```python
"""Full integration proof: library stores an encrypted connection, a real Cube
container (cubejs/cube:v1.6.40) fetches it through this repo's actual
cube.js/builder.js, and a dataSource-tagged cube queries that live source —
not the warehouse. Skips if Docker is unavailable. The warehouse Postgres
itself isn't used here (nothing in this test is CSV/copy-origin); a second,
throwaway Postgres container stands in for "the customer's live database".
"""
import json
import os
import time

import httpx
import pytest

pytestmark = pytest.mark.e2e

REPO_ROOT = __import__("pathlib").Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def live_source_db():
    """A disposable Postgres standing in for a customer's live database,
    seeded with one table. Skips if Docker is unavailable."""
    try:
        from testcontainers.community.postgres import PostgresContainer
    except Exception as exc:
        pytest.skip(f"testcontainers not available: {exc}")
    try:
        pg = PostgresContainer("postgres:16-alpine", dbname="shop", username="ro", password="ro-pass")
        pg.start()
    except Exception as exc:
        pytest.skip(f"could not start Postgres container (is Docker running?): {exc}")
    try:
        import pg8000.dbapi
        db = pg8000.dbapi.connect(user="ro", password="ro-pass", host=pg.get_container_host_ip(),
                                  port=int(pg.get_exposed_port(5432)), database="shop")
        cur = db.cursor()
        cur.execute("CREATE TABLE customers (id INT PRIMARY KEY, name VARCHAR(50))")
        cur.execute("INSERT INTO customers VALUES (1, 'Ada'), (2, 'Lin')")
        db.commit()
        db.close()
        yield pg
    finally:
        pg.stop()


def _put_library_connection(library_url: str, dataset: str, conn: dict) -> None:
    resp = httpx.put(f"{library_url}/v1/CONNECTION/{dataset}", json=conn, timeout=10)
    resp.raise_for_status()


def _put_cube_config(library_url: str, name: str, data: dict) -> None:
    resp = httpx.post(f"{library_url}/v1/CUBE_CONFIG", json={"name": name, "data": data}, timeout=10)
    resp.raise_for_status()


def test_dataset_cube_queries_the_live_source_not_the_warehouse(
        live_library_server, live_source_db, tmp_path):
    from testcontainers.core.container import DockerContainer

    library_url = live_library_server.LIBRARY_URL
    dataset = "shop_live"

    # 1) Register the connection with the real library server (Task 1).
    conn = {"db_type": "postgres", "host": "host.docker.internal",
            "port": int(live_source_db.get_exposed_port(5432)), "database": "shop",
            "user": "ro", "password": "ro-pass", "schema": "public"}
    _put_library_connection(library_url, dataset, conn)

    # 2) Register a dataSource-tagged cube (what discovery/semantic.py's `live`
    #    path, Task 2, would generate — written directly here since this test
    #    is about Cube's wiring, not discovery's draft generation).
    _put_cube_config(library_url, f"{dataset}_customers", {
        "name": f"{dataset}_customers",
        "sql": 'SELECT * FROM "public"."customers"',
        "dataSource": dataset,
        "public": True,
        "measures": {"count": {"type": "count"}},
        "dimensions": {"name": {"sql": "name", "type": "string"}},
    })

    # 3) Run the real cube container against the real cube-conf/data-models,
    #    pointed at the live library server reachable via host.docker.internal
    #    (library_url, from this test process's perspective, is 127.0.0.1:<port>
    #    — from inside the cube container that must be host.docker.internal).
    library_port = library_url.rsplit(":", 1)[1]
    cube = (
        DockerContainer("cubejs/cube:v1.6.40")
        .with_env("CUBEJS_DEV_MODE", "true")
        .with_env("CUBEJS_API_SECRET", "test-secret")
        .with_env("CUBEJS_DATAMODEL", "dynamic")
        .with_env("CUBEJS_SCHEMA_PATH", "data-models/dynamic")
        .with_env("LIBRARY_URL", f"http://host.docker.internal:{library_port}/v1/CUBE_CONFIG")
        .with_env("CUBEJS_CACHE_AND_QUEUE_DRIVER", "memory")
        .with_env("CUBEJS_REFRESH_WORKER", "false")
        .with_env("CUBEJS_DB_HOST", "host.docker.internal")  # the (unused by this test) default dataSource
        .with_volume_mapping(str(REPO_ROOT / "cube" / "cube-conf" / "cube.js"), "/cube/conf/cube.js", "rw")
        .with_volume_mapping(str(REPO_ROOT / "cube" / "data-models"), "/cube/conf/data-models", "rw")
        .with_volume_mapping(str(REPO_ROOT / "cube" / "node_modules"), "/cube/conf/node_modules", "rw")
        .with_exposed_ports(4000)
    )
    # One LIBRARY_URL, one shape: both builder.js (via data-models/library.js's
    # getLibrary(), unchanged since before this phase) and cube.js's new
    # connectionUrl() (Task 4) read this same env var expecting the full
    # .../v1/CUBE_CONFIG path, each deriving their own endpoint by replacing
    # its last path segment (/VIEW, /CONNECTION respectively) — so the one
    # override here reaches both.
    with cube:
        host, port = cube.get_container_host_ip(), cube.get_exposed_port(4000)
        base = f"http://{host}:{port}"
        deadline = time.time() + 40
        last_err = None
        while time.time() < deadline:
            try:
                r = httpx.get(f"{base}/cubejs-api/v1/meta",
                              headers={"Authorization": "test-secret"}, timeout=5)
                if r.status_code == 200 and any(
                        c["name"] == f"{dataset}_customers" for c in r.json().get("cubes", [])):
                    break
                last_err = r.text
            except Exception as e:
                last_err = str(e)
            time.sleep(1)
        else:
            pytest.fail(f"cube never registered {dataset}_customers in time: {last_err}\n"
                       f"cube container logs:\n{cube.get_logs()}")

        q = json.dumps({"measures": [f"{dataset}_customers.count"]})
        load = httpx.get(f"{base}/cubejs-api/v1/load", params={"query": q},
                         headers={"Authorization": "test-secret"}, timeout=15)
        assert load.status_code == 200, load.text
        body = load.json()
        assert body["dataSource"] == dataset
        assert body["data"] == [{f"{dataset}_customers.count": "2"}]
```

> **Note (added after this task's own code review):** an earlier draft of this test also had a
> `cube_container` fixture that was never actually used — the real container is built and torn
> down entirely inline in the test body above, via the `DockerContainer` imported at the top of
> the test function. That dead fixture has been removed from the text above; it existed only as
> a leftover from an earlier extraction attempt and would have misled a future reader into
> thinking container lifecycle was fixture-managed when it isn't.

- [ ] **Step 2: Run to verify it passes**

Run: `.venv/bin/python -m pytest -m e2e tests/e2e/test_cube_datasource_e2e.py -v`
Expected: 1 passed (needs Docker, and `cube/node_modules` must already exist locally — run `cd cube && npm install` first if it doesn't, since this test mounts it into the container rather than rebuilding an image). Takes longer than the other e2e tests (pulls the Cube image if not already cached, and Cube's own startup is a few seconds).

- [ ] **Step 3: Run the full suite to confirm nothing else broke**

Run: `.venv/bin/python -m pytest`
Expected: all passed.

- [ ] **Step 4: Commit**

```bash
git add tests/e2e/test_cube_datasource_e2e.py
git commit -m "test: e2e proof that a dataSource-tagged cube queries its live source, not the warehouse"
```

---

## Self-review

- **Spec coverage:** the design doc's "2. Credential storage" and "3. Cube-side wiring" sections (`docs/plans/generic_data_sources.md`) are both fully covered — encrypted `dataset_connections` + `/v1/CONNECTION` (Task 1), dataSource/live-schema cube generation (Task 2), the no-copy publish path (Task 3), dataSource-aware `driverFactory`/`dbType` + `dataSource` pass-through (Task 4), proven end to end against the real Cube image (Task 5). "4. UI flow" is explicitly Phase 3, not here.
- **Placeholder scan:** none — every step has complete code. Six things not in the original design doc were found and closed, four of them verified by hand before this plan's tasks were ever dispatched, and two more — real bugs, not documentation gaps — caught during execution by the implementers/reviewers of the tasks they belong to: Pydantic v2's `schema`-field-name warning (worked around with an alias), Cube's separate `dbType` requirement alongside `driverFactory` (without it, every dataSource-routed query fails outright), a naming collision where Task 4's first draft of `cube.js` read the same `LIBRARY_URL` env var as the pre-existing `data-models/library.js` but assumed a different shape for it (fixed to derive the `/CONNECTION` endpoint the same way the existing code already derives `/VIEW` — one env var, one shape), the `host.docker.internal` vs. `get_container_host_ip()` distinction needed for Task 5's own test to reach other containers correctly, Task 1's original "add this near the end of the file" instruction, which would have shipped a `/v1/CONNECTION` API silently shadowed by FastAPI's generic `/v1/{resource_type}` catch-all (fixed by moving the section next to the existing `CUBE_CONFIG`-specific routes, which already sit before that same catch-all for the identical reason — Task 1's text above now reflects the corrected placement), and Task 4's `driverFor` silently defaulting to Postgres for any unrecognized `db_type` instead of failing loudly (fixed to throw, and to share one `isDefaultDataSource` check with `dbType` instead of two independent copies — Task 4's text above now reflects this).
- **Type consistency:** the `conn` dict shape (`db_type`, `host`, `port`, `database`, `user`, `password`, `schema`) is identical across Phase 1's connectors, library's `ConnectionUpsert`/`_connection_to_dict` (Task 1), `discovery/publish.py`'s `register_connection` (Task 3), and Task 5's test — one shape, used the same way everywhere. `draft["live"]` (`{"db_type", "schema"}`) is set in Task 2, read in Task 3, and not reinterpreted anywhere else.
- **Whole-plan check (after Task 5, with all 5 tasks done):** a final cross-task review confirmed the plan's own Goal/Architecture promises are genuinely closed end to end — `library`'s encrypted store, Cube's dataSource-aware wiring, and discovery's draft generation all connect the way the top of this document says they would, with no loose end silently deferred between tasks that nobody picked up. Task 5's own first draft had two small, real issues, fixed and reflected in its text above: a dead, never-used `cube_container` fixture (removed), and a timeout failure message that didn't include the Cube container's own logs (added, via `cube.get_logs()`) — neither affected the already-passing happy path, both make a future CI flake here actually debuggable.
