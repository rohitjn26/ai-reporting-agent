# Generic Data Sources — Phase 3: Schema Tab UI Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let a person connect a live Postgres/MySQL dataset through the Schema tab — browse its tables, run discovery, review joins, and publish — using the same UI flow that already exists for CSV folders, without copying any data.

**Architecture:** The Schema tab's existing pipeline (`/discovery/run` → `/discovery/semantic` → `/discovery/describe` → `/discovery/publish`) already operates on a `DiscoveryResult`/draft, not on CSVs specifically (confirmed by reading every one of these endpoints and the front-end JS that drives them) — so this phase is mostly new UI *surface*, not a rewrite of the review screens. A `db` connection dict (`{db_type, host, port, database, user, password, schema?}` — the exact shape Phase 1's connectors already use) flows through three existing endpoints (`/discovery/db/tables` — new; `/discovery/run`; `/discovery/semantic`) the same way `files`/`folder` do today, and is sent once more, in full, at `/discovery/publish` time as `conn` for Phase 2's `register_connection()`. It is never written to browser storage (held only in one in-memory JS variable) and never persisted in the manifest (only `draft["live"] = {db_type, schema}` is — no password, exactly as Phase 2 already established).

This is Phase 3 of 3 (see `docs/plans/generic_data_sources.md` for the full design, and the Phase 1/2 plans for what this builds on — both already merged/PR'd: Postgres/MySQL discovery connectors with no copy, and `library`'s encrypted connection store + Cube's dataSource-aware wiring). This is the last phase of the original three-phase plan.

**This repo has no browser-automation tooling today** (confirmed: no Playwright/Selenium/Puppeteer anywhere in the repo or its dependencies). Task 6 adds `playwright`/`pytest-playwright` as new dev dependencies and writes a real, browser-driven test of the new toggle/form/table-picker — not a manual ask to a human, an automated one. Getting there costs something real, verified by hand before writing this plan: **`ui.py`'s own startup (`build_agent()`) eagerly connects to `cube-mcp`/`library-mcp` and fails outright if they're unreachable** (confirmed by directly calling `build_agent()` with bogus MCP URLs — it raised, not hung, within seconds). A bare `TestClient(ui.app)` (the pattern Tasks 1–2's tests use, and the one `tests/unit/test_explore.py` already uses) never triggers FastAPI's lifespan at all unless used as a `with` block, which is exactly why today's unit tests don't hit this — but a *real* browser needs a *really running* server, and that server won't start without the full local stack (`library`, `library-mcp`, `cube`, `cube-mcp`, `postgres`) reachable. Task 6's test therefore needs that whole stack up, via `make up`, plus a disposable Postgres standing in for the live source being connected to — and, like running `make up` normally, it cannot run alongside another instance of this stack already bound to the same host ports. That's not a new constraint this test introduces; it's the same one anyone already hits running this app twice on one machine.

**Tech Stack:** Python (FastAPI, the existing `agent/ui.py`), vanilla JS in a single HTML file (`agent/static/index.html`, ~3,300 lines — this repo's whole front end, no framework, no build step — all pre-existing facts about this codebase, not something this phase introduces or should fix), pytest + `fastapi.testclient.TestClient` (already used elsewhere in this repo, e.g. `tests/unit/test_explore.py`) for the backend endpoints, `testcontainers` for Task 5's real-container proof, `playwright`/`pytest-playwright` (new) for Task 6's real-browser proof.

---

## File structure

| File | Responsibility |
|---|---|
| `agent/ui.py` (modify) | New `POST /discovery/db/tables`. `/discovery/run` and `/discovery/semantic` accept a `db` connection alongside `files`/`folder`. `/discovery/publish` branches on `draft["live"]` to call `register_connection()` instead of `load_data()`/`compute_parent_sizes()`. |
| `agent/static/index.html` (modify) | A Folder/Database source toggle in the Schema tab; a connection form + Test connection button + table checklist for the database path; `runDiscovery()`/`refreshDraft()`/`publishDraft()` branch on which source is active. |
| `tests/unit/test_discovery_ui.py` | New file. `TestClient(ui.app)` tests for the four endpoint changes above, with `discovery`/`discovery.sources`/`discovery.publish` functions monkeypatched — no real Docker needed for these. |
| `tests/e2e/test_discovery_ui_db_flow_e2e.py` | New file. Drives the real endpoints, in the real sequence the browser JS uses, against a real disposable Postgres — the backend-side proof that the whole new flow actually works end to end. |
| `requirements-dev.txt` (modify) | Add `playwright` and `pytest-playwright`. |
| `tests/e2e/test_schema_tab_browser_e2e.py` | New file. Brings up the full local stack (`make up`) plus a disposable "live source" Postgres, starts a real `ui.py`, and drives a real headless browser through the Folder/Database toggle, connection form, table picker, discovery run, and publish — the one check in this whole plan that needs an actual rendered page. |

---

### Task 1: Backend — list a live source's tables, and discover against it

**Files:**
- Modify: `agent/ui.py`
- Create: `tests/unit/test_discovery_ui.py`

> **What's already true, confirmed by reading the current file (not assumed):** `_load_run_discovery()` appends the repo root to `sys.path` and returns `run_discovery` (the CSV function); `discovery/__init__.py` also exports `run_discovery_db` (Phase 1) and `draft_semantic_layer`, so any endpoint that's already called `_load_run_discovery()` can freely `from discovery import run_discovery_db` or `from discovery.sources import connector_for` afterward — the sys.path side effect is what matters, not the specific name returned. `discovery.sources.connector_for` is looked up *inside* each endpoint function body at request time (not cached at module-import time), so monkeypatching `discovery.sources.connector_for` in a test works correctly even though `agent/ui.py` never imports `discovery.sources` at module scope.

- [ ] **Step 1: Write the failing tests**

Create `tests/unit/test_discovery_ui.py`:

```python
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


def test_discovery_db_tables_requires_host_database_user(client):
    r = client.post("/discovery/db/tables", json={"db": {"db_type": "postgres"}})
    assert "required" in r.json()["error"]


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
```

- [ ] **Step 2: Run to verify they fail**

Run: `cd agent && ../.venv/bin/python -m pytest ../tests/unit/test_discovery_ui.py -v`
Expected: failures for the `/discovery/db/tables` tests (`404 Not Found` — the route doesn't exist yet) and possibly a collection error if `discovery.sources` isn't importable from the test's `sys.path` setup — if so, double check `conftest.py`'s existing `pythonpath = agent` setting (from `pytest.ini`) already makes `import ui` work; `from discovery import sources` needs the repo-root insert at the top of this test file, which is already included above.

- [ ] **Step 3: Modify `agent/ui.py`**

Add this new endpoint right after `discovery_browse` (before the `# ── column stats ──` divider):

```python
@app.post("/discovery/db/tables")
async def discovery_db_tables(request: Request):
    """List a live Postgres/MySQL source's tables, for the Schema tab's table
    picker — the live-connection equivalent of /discovery/list for a CSV
    folder. `db`: {"db_type", "host", "port"?, "database", "user", "password",
    "schema"?} — the same shape discovery/sources connectors already use."""
    body = await request.json()
    db = body.get("db") or {}
    if not db.get("host") or not db.get("database") or not db.get("user"):
        return {"error": "host, database and user are required."}
    _load_run_discovery()  # puts the repo root on sys.path
    from discovery.sources import connector_for
    try:
        connector = connector_for(db.get("db_type", ""))
        tables = await asyncio.to_thread(connector.list_tables, db)
        return {"tables": tables}
    except Exception as e:
        return {"error": str(e)}
```

Replace `discovery_run` (the whole function) with:

```python
@app.post("/discovery/run")
async def discovery_run(request: Request):
    """Run schema discovery over the chosen CSVs, or a live DB's chosen tables."""
    body = await request.json()
    run_discovery = _load_run_discovery()
    db = body.get("db")
    if db:
        tables = body.get("tables", [])
        if len(tables) < 2:
            return {"error": "Pick at least two tables."}
        from discovery import run_discovery_db
        try:
            return await asyncio.to_thread(lambda: run_discovery_db(db, tables).to_dict())
        except Exception as e:
            return {"error": str(e)}
    files = body.get("files", [])
    if len(files) < 2:
        return {"error": "Pick at least two tables."}
    try:
        return await asyncio.to_thread(lambda: run_discovery(files).to_dict())
    except Exception as e:
        return {"error": str(e)}
```

- [ ] **Step 4: Run to verify they pass**

Run: `cd agent && ../.venv/bin/python -m pytest ../tests/unit/test_discovery_ui.py -v`
Expected: 6 passed.

- [ ] **Step 5: Commit**

```bash
git add agent/ui.py tests/unit/test_discovery_ui.py
git commit -m "feat: /discovery/db/tables + /discovery/run accept a live DB connection"
```

---

### Task 2: Backend — draft generation and publish branch on a live connection

**Files:**
- Modify: `agent/ui.py`
- Modify: `tests/unit/test_discovery_ui.py`

> **Design refinement made while writing this task, not a re-litigation of Phase 2:** the design doc's original sketch had the UI sending a pre-resolved `live: {db_type, schema}` straight to `/discovery/semantic`. Having now read exactly how Phase 2's `draft_semantic_layer(live=...)` and `discovery/sources/*.schema()` fit together, the cleaner shape is for the *backend* to resolve `schema` from the same `db` connection dict already flowing through `/discovery/db/tables` and `/discovery/run`, via each connector's own `schema()` (`postgres.schema()` defaults to `"public"`, `mysql.schema()` is always the database name) — one resolution, already built and tested in Phase 2, reused here instead of duplicated in JS. The front-end (Task 3/4) sends the same `db` dict everywhere; it never computes a schema default itself.

- [ ] **Step 1: Write the failing tests**

Append to `tests/unit/test_discovery_ui.py`:

```python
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
```

- [ ] **Step 2: Run to verify they fail**

Run: `cd agent && ../.venv/bin/python -m pytest ../tests/unit/test_discovery_ui.py -v`
Expected: the 4 new tests fail (`/discovery/semantic` doesn't read `db` yet; `/discovery/publish` doesn't call `register_connection` yet — `AttributeError`/assertion failures, not import errors, since both endpoints already exist).

- [ ] **Step 3: Modify `agent/ui.py`**

Replace `discovery_semantic` (the whole function) with:

```python
@app.post("/discovery/semantic")
async def discovery_semantic(request: Request):
    """Draft cubes + views from a discovery result and the user-approved joins.
    A `db` connection (same shape as /discovery/run) means this draft is
    live-sourced: the schema is resolved from the connector's own default
    (postgres: "public" unless given; mysql: always the database name) so the
    generated cubes point at the source's real schema, not the warehouse."""
    body = await request.json()
    if not body.get("discovery"):
        return {"error": "Run discovery first."}
    try:
        draft = _load_draft_semantic_layer()
        live = None
        if body.get("db"):
            from discovery.sources import connector_for
            db = body["db"]
            live = {"db_type": db["db_type"], "schema": connector_for(db["db_type"]).schema(db)}
        return draft(body["discovery"], body.get("joins"), body.get("dataset") or None,
                     root=body.get("root") or None, descriptions=body.get("descriptions"),
                     live=live)
    except Exception as e:
        return {"error": str(e)}
```

Replace `discovery_publish` (the whole function) with:

```python
@app.post("/discovery/publish")
async def discovery_publish(request: Request):
    """Publish a draft. dry_run: say what would happen. Otherwise: for a CSV
    draft, load only the new tables' CSVs into Postgres and compute parent
    sizes; for a live draft (draft["live"] set), register its connection
    (`conn`, the full {db_type, host, port, database, user, password,
    schema?} — sent once, here, never persisted) with library instead — no
    data copy. Either way: upsert cubes + views, reload Cube — undoing the
    library writes if the schema doesn't compile — then save the manifest."""
    body = await request.json()
    draft = body.get("draft") or {}
    pub = _publisher()
    try:
        library = await asyncio.to_thread(pub.library_entries)
        plan = await asyncio.to_thread(pub.plan_publish, draft, library)
    except Exception as e:
        return {"error": str(e)}
    problem = pub.check_publishable(plan, force=bool(body.get("force")))
    if body.get("dry_run") or problem:
        return {**plan, "problem": problem}
    try:
        if draft.get("live"):
            conn = body.get("conn") or {}
            registered = await asyncio.to_thread(pub.register_connection, draft, conn)
            loaded = {}
            plan["registered"] = registered.get("dataset") if registered else None
        else:
            loaded = await asyncio.to_thread(pub.load_data, draft, pub.DEFAULT_PG_URL, plan["load_tables"])
            try:   # child counts / totals on parent tables, so "bigger orders rate lower" is findable
                sizes = await asyncio.to_thread(pub.compute_parent_sizes, draft, pub.DEFAULT_PG_URL)
                plan["size_dimensions"] = pub.add_size_dimensions(draft, sizes)
            except Exception as e:   # an optimisation: never fail a publish over it
                plan["size_dimensions_error"] = str(e)
        done = await asyncio.to_thread(pub.upsert_library, draft, library)
    except Exception as e:
        return {**plan, "error": f"publish failed: {e}"}
    reload = await _reload_cube() if done else "nothing changed in the library — Cube not reloaded"
    if reload.startswith("CUBE_SCHEMA_ERROR"):
        failed = await asyncio.to_thread(pub.undo_library, done)
        await _reload_cube()
        return {**plan, "loaded": loaded, "error": "Cube could not compile the new schema, so the "
                "library changes were undone" + (f" (except {', '.join(failed)})" if failed else "")
                + ". " + reload}
    await asyncio.to_thread(pub.record_publish, draft, body.get("state"))
    if plan["load_tables"] and not draft.get("live"):
        st = _stats()
        threading.Thread(target=lambda: _safe(st.refresh_stats, draft["dataset"], plan["load_tables"]),
                         daemon=True).start()
    return {**plan, "loaded": loaded, "written": [d["name"] for d in done], "reload": reload}
```

The only behavior changes from what's there today: the new `if draft.get("live"): ... else: ...` branch (the `else` body is byte-for-byte the prior code), and the stats-refresh thread now also checks `not draft.get("live")` — column-stats computation (`discovery/stats.py`) queries the warehouse schema directly, which doesn't exist for a live dataset, so it must not run for one.

- [ ] **Step 4: Run to verify they pass**

Run: `cd agent && ../.venv/bin/python -m pytest ../tests/unit/test_discovery_ui.py -v`
Expected: 10 passed.

- [ ] **Step 5: Run the full suite to confirm nothing else broke**

Run: `.venv/bin/python -m pytest -q`
Expected: all passed (baseline count + 10 new).

- [ ] **Step 6: Commit**

```bash
git add agent/ui.py tests/unit/test_discovery_ui.py
git commit -m "feat: /discovery/semantic and /discovery/publish branch on a live connection"
```

---

### Task 3: Front-end — source toggle, connection form, table picker

**Files:**
- Modify: `agent/static/index.html`

> **Read before writing, not assumed:** the Schema tab's "Data folder" section (`#folder-input`, `#browse-btn`, `#scan-btn`, `#file-list`, `#run-btn`) lives inside `#schema-side`, right after the dataset selector. `scanFolder()` renders `.file-cb` checkboxes into `#file-list` and enables `#run-btn`. `postJson(url, body)` (already defined, ~line 1641) is this file's existing fetch-with-error-normalization helper — use it instead of raw `fetch()` for anything new. `escapeHtml(s)` is the existing HTML-escaping helper. The existing error-status convention is a CSS rule scoped to one element id, e.g. `#publish-status.err { color: #f87171; }` — follow that same per-element pattern for the new status element, don't introduce a generic `.err` class.

- [ ] **Step 1: Add the source toggle and database form HTML**

In `agent/static/index.html`, find this block (the "Data folder" section inside `#schema-side`):

```html
    <h2>Data folder</h2>
    <div class="schema-row">
      <input id="folder-input" placeholder="/path/to/csv/folder"/>
      <button class="primary" id="browse-btn" onclick="openBrowse()">Browse…</button>
      <button class="primary" id="scan-btn" onclick="scanFolder()">Scan</button>
    </div>
    <div id="scan-status"></div>

    <h2>Tables</h2>
    <div id="file-list"><span style="color:#475569;font-size:0.82rem">Scan a folder to list CSVs.</span></div>
    <button class="primary" id="run-btn" onclick="runDiscovery()" disabled>Run discovery</button>
```

Replace it with:

```html
    <h2>Source</h2>
    <div class="schema-row">
      <button class="primary" id="src-folder-btn" onclick="switchSource('folder')">Folder</button>
      <button class="primary" id="src-db-btn" onclick="switchSource('db')">Database</button>
    </div>

    <div id="folder-source">
      <h2>Data folder</h2>
      <div class="schema-row">
        <input id="folder-input" placeholder="/path/to/csv/folder"/>
        <button class="primary" id="browse-btn" onclick="openBrowse()">Browse…</button>
        <button class="primary" id="scan-btn" onclick="scanFolder()">Scan</button>
      </div>
      <div id="scan-status"></div>
    </div>

    <div id="db-source" style="display:none">
      <h2>Connect to database</h2>
      <div class="schema-row">
        <select id="db-type"><option value="postgres">Postgres</option><option value="mysql">MySQL</option></select>
      </div>
      <div class="schema-row">
        <input id="db-host" placeholder="host"/>
        <input id="db-port" placeholder="port (optional)"/>
      </div>
      <div class="schema-row">
        <input id="db-database" placeholder="database"/>
        <input id="db-schema" placeholder="schema (optional — defaults to public/the database)"/>
      </div>
      <div class="schema-row">
        <input id="db-user" placeholder="user"/>
        <input id="db-password" type="password" placeholder="password"/>
      </div>
      <button class="primary" id="db-test-btn" onclick="testDbConnection()">Test connection</button>
      <div id="db-status"></div>
    </div>

    <h2>Tables</h2>
    <div id="file-list"><span style="color:#475569;font-size:0.82rem">Scan a folder, or connect to a database, to list tables.</span></div>
    <button class="primary" id="run-btn" onclick="runDiscovery()" disabled>Run discovery</button>
```

- [ ] **Step 2: Add the CSS for the new elements**

Find the existing `#publish-status.err { color: #f87171; }` rule and add two more lines right after it:

```css
    #db-status.err { color: #f87171; }
    #src-folder-btn.active, #src-db-btn.active { background: #1e3a2f; border-color: #22c55e; }
```

(This repo's existing `.primary` button style is the base; `.active` only needs to visually distinguish which source tab is selected — match whatever the existing active/selected-state convention looks like elsewhere in this file if one already exists for a similar toggle; if none does, the above two-color rule is sufficient and consistent with this file's existing green-accent palette, visible in `.legend .sw` and `#publish-status` success styling nearby.)

- [ ] **Step 3: Add the JS for source switching and connection testing**

Find `async function scanFolder() {` and add this new code immediately **before** it:

```javascript
  // ── database source (Phase 3) ──
  let sourceMode = 'folder';  // 'folder' | 'db'
  let dbConn = null;          // {db_type, host, port, database, user, password, schema?}
                              // in-memory only — never localStorage, never the manifest.
                              // Sent to /discovery/db/tables, /discovery/run, /discovery/semantic
                              // (profiling genuinely needs it to connect), and once more, in
                              // full, to /discovery/publish as `conn` — exactly the points
                              // where this app already does a live network round trip for
                              // this dataset; nothing stores it anywhere in between.

  function switchSource(mode) {
    sourceMode = mode;
    document.getElementById('src-folder-btn').classList.toggle('active', mode === 'folder');
    document.getElementById('src-db-btn').classList.toggle('active', mode === 'db');
    document.getElementById('folder-source').style.display = mode === 'folder' ? '' : 'none';
    document.getElementById('db-source').style.display = mode === 'db' ? '' : 'none';
    document.getElementById('file-list').innerHTML =
      '<span style="color:#475569;font-size:0.82rem">Scan a folder, or connect to a database, to list tables.</span>';
    document.getElementById('run-btn').disabled = true;
    dbConn = null;
  }

  function readDbForm() {
    const port = document.getElementById('db-port').value.trim();
    return {
      db_type: document.getElementById('db-type').value,
      host: document.getElementById('db-host').value.trim(),
      ...(port ? { port: parseInt(port, 10) } : {}),
      database: document.getElementById('db-database').value.trim(),
      user: document.getElementById('db-user').value.trim(),
      password: document.getElementById('db-password').value,
      ...(document.getElementById('db-schema').value.trim()
          ? { schema: document.getElementById('db-schema').value.trim() } : {}),
    };
  }

  async function testDbConnection() {
    const status = document.getElementById('db-status');
    const db = readDbForm();
    if (!db.host || !db.database || !db.user) {
      status.className = 'err'; status.textContent = 'Host, database and user are required.'; return;
    }
    status.className = ''; status.textContent = 'Connecting…';
    const r = await postJson('/discovery/db/tables', { db });
    if (r.error) { status.className = 'err'; status.textContent = r.error; dbConn = null; return; }
    if (!r.tables || !r.tables.length) {
      status.className = 'err'; status.textContent = 'No tables found.';
      document.getElementById('file-list').innerHTML = ''; dbConn = null; return;
    }
    dbConn = db;
    status.className = ''; status.textContent = r.tables.length + ' table(s) found.';
    document.getElementById('file-list').innerHTML = r.tables.map(t =>
      '<label><input type="checkbox" class="db-table-cb" value="' + escapeHtml(t) + '" checked/> ' +
      escapeHtml(t) + '</label>').join('');
    document.getElementById('run-btn').disabled = false;
  }

```

- [ ] **Step 4: Run the existing syntax/behavior sanity check**

This file has no JS test framework (confirmed, same as `cube/`) — the equivalent check here is: start the agent UI (`make ui`, or `cd agent && python ui.py` per this repo's own run instructions) and open it in a browser enough to confirm the page loads with no console error and the new Folder/Database toggle renders and switches the visible section. This does **not** require a live database yet — Task 4 is what makes "Run discovery" actually work in Database mode; this step only confirms the new markup/JS from Steps 1–3 doesn't break page load. If you cannot open a browser in your environment, say so explicitly in your report rather than claiming this was checked — Task 5 covers the parts that can be verified without one.

- [ ] **Step 5: Commit**

```bash
git add agent/static/index.html
git commit -m "feat: Schema tab gets a Folder/Database source toggle and connection form"
```

---

### Task 4: Front-end — wire the database source through discovery, draft, and publish

**Files:**
- Modify: `agent/static/index.html`

- [ ] **Step 1: Modify `runDiscovery()` to branch on `sourceMode`**

Find `async function runDiscovery() {` (it currently starts by reading `.file-cb:checked` unconditionally). Replace its first several lines — from the function signature down to and including the `btn.disabled = true; btn.textContent = 'Running…';` line — with:

```javascript
  async function runDiscovery() {
    const btn = document.getElementById('run-btn');
    const status = document.getElementById('scan-status');
    let body;
    if (sourceMode === 'db') {
      if (!dbConn) { status.textContent = 'Test the connection first.'; return; }
      const tables = Array.from(document.querySelectorAll('.db-table-cb:checked')).map(c => c.value);
      if (tables.length < 2) { status.textContent = 'Pick at least two tables.'; return; }
      body = { db: dbConn, tables };
    } else {
      const files = Array.from(document.querySelectorAll('.file-cb:checked')).map(c => c.value);
      if (files.length < 2) { status.textContent = 'Pick at least two tables.'; return; }
      body = { files };
    }
    btn.disabled = true; btn.textContent = 'Running…';
```

Leave the rest of the function body as it is, **except** the `fetch('/discovery/run', {...})` call just below, which currently hardcodes `body: JSON.stringify({files})` — change that one line to `body: JSON.stringify(body)` (reusing the `body` variable just built above instead of re-reading `.file-cb:checked`).

Further down in the same function, this line auto-fills the dataset name from the folder path:
```javascript
      const folder = document.getElementById('folder-input').value.trim().replace(/[/]+$/, '');
      document.getElementById('dataset-input').value = folder.split('/').pop() || '';
```
Replace it with:
```javascript
      document.getElementById('dataset-input').value = sourceMode === 'db'
        ? (dbConn.database || '')
        : document.getElementById('folder-input').value.trim().replace(/[/]+$/, '').split('/').pop() || '';
```

- [ ] **Step 2: Modify `refreshDraft()` to send `db` alongside the discovery result**

Find the `fetch('/discovery/semantic', {...})` call inside `refreshDraft()`. Its current body is:
```javascript
        body: JSON.stringify({ discovery: discData, joins,
                               dataset: document.getElementById('dataset-input').value.trim(),
                               root: document.getElementById('root-select').value,
                               descriptions: mergedDescriptions() })
```
Change it to:
```javascript
        body: JSON.stringify({ discovery: discData, joins,
                               dataset: document.getElementById('dataset-input').value.trim(),
                               root: document.getElementById('root-select').value,
                               descriptions: mergedDescriptions(),
                               ...(sourceMode === 'db' && dbConn ? { db: dbConn } : {}) })
```

- [ ] **Step 3: Modify `publishDraft()` to send `conn` for a live draft, and adjust its confirmation message**

Find `async function publishDraft() {`. Its dry-run confirmation message currently assumes a CSV copy (`'Loads ' + plan.load_tables.length + ' tables into Postgres schema ' + plan.dataset + '.'` for a first publish). Change the `msg` construction so a live draft's wording doesn't claim a copy that isn't happening:

```javascript
      const list = (label, xs) => xs && xs.length ? '\n' + label + ': ' + xs.join(', ') : '';
      const isLive = sourceMode === 'db' && dbConn;
      let msg = plan.first_publish
        ? (isLive
            ? 'Publish new live dataset "' + plan.dataset + '"? No data is copied — Cube will query ' +
              dbConn.host + '/' + dbConn.database + ' directly for ' + plan.load_tables.length + ' table(s).'
            : 'Publish new dataset "' + plan.dataset + '"?\nLoads ' + plan.load_tables.length +
              ' tables into Postgres schema ' + plan.dataset + '.')
        : 'Add to "' + plan.dataset + '"?' + (plan.load_tables.length
            ? '\n' + (isLive ? 'New tables (no copy): ' : 'New tables to load: ') + plan.load_tables.join(', ')
            : '\nNo new tables — only the cubes/views below are updated.') +
          (isLive ? '' : '\nPublished tables are not reloaded.');
```

(Everything else in the function before and after this `msg` block — the `list(...)` calls appending cube/view diffs, the `clashes`/`stale` warnings, the `confirm(msg)` call — stays exactly as it is.)

Just below, find the actual publish call:
```javascript
      const res = await postJson('/discovery/publish', { draft: d, force: plan.clashes.length > 0, state: reviewState() });
```
Change it to:
```javascript
      const res = await postJson('/discovery/publish', { draft: d, force: plan.clashes.length > 0,
                                                          state: reviewState(),
                                                          ...(isLive ? { conn: dbConn } : {}) });
```

After a successful publish, `dbConn` should stop holding the password — find the end of `publishDraft()`'s success path (right after the `scanFolder(); rebuild();` line near the function's end) and add:
```javascript
      if (isLive) dbConn = null;
```

- [ ] **Step 4: Run the full Python test suite to confirm the backend side is still correct**

Run: `.venv/bin/python -m pytest -q`
Expected: unchanged from Task 2's count — this task only touches `agent/static/index.html`, no Python.

- [ ] **Step 5: Read back the four changed JS functions once, end to end**

Since there's no JS test framework, this is the equivalent of Phase 1/4's "manual syntax check" step, but for logic, not syntax: re-read `runDiscovery()`, `refreshDraft()`, and `publishDraft()` in full after editing, and confirm by eye that `sourceMode === 'folder'` (the default, and the only mode every existing dataset has ever used) produces **exactly** the same request bodies as before this task in every one of the three functions — a live dataset is purely additive surface, not a changed default.

- [ ] **Step 6: Commit**

```bash
git add agent/static/index.html
git commit -m "feat: wire the database source through discovery, draft generation, and publish"
```

---

### Task 5: Backend end-to-end proof

**Files:**
- Create: `tests/e2e/test_discovery_ui_db_flow_e2e.py`

> **What this task proves, and what it deliberately leaves to Task 6:** it drives the real `agent/ui.py` endpoints, through `TestClient`, in the *exact sequence* the new front-end JS now makes — `/discovery/db/tables` → `/discovery/run` → `/discovery/semantic` → `/discovery/publish` — against a real disposable Postgres standing in for a live source, and a real disposable `library` (same `live_library_server` fixture used throughout Phases 1–2), proving the whole backend chain this phase adds is wired correctly, start to finish. It does **not** prove the browser renders the new toggle/form correctly or that clicking "Test connection" actually calls the right JS function — `TestClient` never renders anything. Task 6 is the one that does that, with a real headless browser; this task is deliberately lighter (no full stack, no Playwright) so the backend logic gets fast, cheap, isolated coverage on its own.

- [ ] **Step 1: Write the test**

Create `tests/e2e/test_discovery_ui_db_flow_e2e.py`:

```python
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
def ui_client(monkeypatch, live_library_server):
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
    URL passed explicitly, not to patch the constant."""
    sys.path.insert(0, str(REPO_ROOT / "agent"))
    import ui
    from discovery import publish

    async def _no_reload():
        return "skipped for this test"
    monkeypatch.setattr(ui, "_reload_cube", _no_reload)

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
```

This reuses `live_postgres_source` (already defined in `tests/conftest.py` from Phase 1 — seeded `customers`/`orders`, one FK) and `live_library_server` (already defined there from before Phase 1). No new fixtures needed.

- [ ] **Step 2: Run to verify it passes**

Run: `.venv/bin/python -m pytest -m e2e tests/e2e/test_discovery_ui_db_flow_e2e.py -v`
Expected: 1 passed (needs Docker; reports SKIPPED instead if Docker is unavailable). If it fails, debug it for real — this is the first time these four endpoints have been exercised together in sequence, so a real integration gap here (not just a typo) is a plausible, legitimate finding, the same way Phase 1's Task 6 and Phase 2's Task 5 each found one. Report honestly which it was.

- [ ] **Step 3: Run the full suite**

Run: `.venv/bin/python -m pytest -q`
Expected: all passed.

- [ ] **Step 4: Commit**

```bash
git add tests/e2e/test_discovery_ui_db_flow_e2e.py
git commit -m "test: e2e proof of the Schema tab's database-source flow, start to finish"
```

This task's own scope ends here — Task 6 is the real-browser proof, not a follow-up ask to a human.

---

### Task 6: Browser-driven proof — the full stack, a real server, a real page

**Files:**
- Modify: `requirements-dev.txt`
- Create: `tests/e2e/test_schema_tab_browser_e2e.py`

> **Verified before writing this task, each by hand, not assumed:** `playwright install chromium` downloads and launches cleanly in this environment (confirmed: launched headless Chromium, set page content, read it back). `ChatAnthropic(model=...)` construction succeeds with a dummy, non-empty `ANTHROPIC_API_KEY` string — no eager call to Anthropic's API happens at construction time — so this test doesn't need a real key. `agent/ui.py`'s own `__main__` block reads `UI_PORT` from the environment (default `8501`) before picking a free port, so a test can force a specific, less-likely-to-collide port rather than scraping it from stdout. **The one fact that makes this test's setup heavy, confirmed by directly calling `build_agent()` against bogus MCP URLs and watching it fail within seconds (not hang):** `ui.py`'s lifespan calls `build_agent()`, which calls `MultiServerMCPClient(...).get_tools()` against `cube-mcp`/`library-mcp` — if they're not reachable, the server never starts. There is no way around this without changing `ui.py`'s own startup behavior, which is out of scope here; the test instead brings up the real stack via the project's own `make up`/`make down`, the same tooling a person already uses.

- [ ] **Step 1: Add the new dev dependencies**

Add two lines to `requirements-dev.txt` (keep everything else in the file exactly as it is):

```
playwright==1.66.1
pytest-playwright==0.10.0
```

Then install them and the browser binary:

```bash
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/playwright install chromium
```

- [ ] **Step 2: Write the test**

Create `tests/e2e/test_schema_tab_browser_e2e.py`:

```python
"""Browser-driven proof that the Schema tab's Folder/Database toggle
(Phase 3) actually renders and works when clicked — not just that its
backend endpoints behave correctly in isolation (Task 5's job). Brings up
the full local stack via this project's own `make up`/`make down` (ui.py's
own startup needs cube-mcp/library-mcp reachable — see this task's header
note), plus a disposable Postgres standing in for the live source being
connected to, then drives a real headless Chromium through connect → test
connection → pick tables → run discovery → review → publish.

Needs Docker, free stack ports (same constraint as running `make up`
normally — skips, doesn't fail, if another instance already holds them),
and the chromium browser installed (`playwright install chromium`). Slow
relative to the rest of this suite (building/starting ~5 containers) —
that's inherent to what it's proving, not a bug in the test.
"""
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

pytestmark = pytest.mark.e2e

UI_PORT = "18501"
UI_BASE = f"http://127.0.0.1:{UI_PORT}"


@pytest.fixture(scope="module")
def local_stack():
    try:
        subprocess.run(["docker", "ps"], check=True, capture_output=True, timeout=10)
    except Exception as exc:
        pytest.skip(f"Docker not available: {exc}")
    try:
        subprocess.run(["make", "up"], cwd=REPO_ROOT, check=True, timeout=600,
                       capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        pytest.skip("`make up` failed — often a port conflict with another running "
                   f"instance of this stack (this test needs the same free ports `make up` "
                   f"normally does): {exc.stderr[-500:] if exc.stderr else exc}")
    try:
        yield REPO_ROOT
    finally:
        subprocess.run(["make", "down"], cwd=REPO_ROOT, timeout=120)


@pytest.fixture(scope="module")
def ui_server(local_stack):
    env = {**os.environ, "ANTHROPIC_API_KEY": "dummy-test-key-not-called", "UI_PORT": UI_PORT}
    proc = subprocess.Popen(
        [str(REPO_ROOT / ".venv" / "bin" / "python"), "ui.py"],
        cwd=local_stack / "agent", env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    deadline = time.time() + 30
    ready = False
    while time.time() < deadline:
        try:
            if httpx.get(UI_BASE, timeout=2).status_code == 200:
                ready = True
                break
        except Exception:
            pass
        if proc.poll() is not None:
            break
        time.sleep(1)
    if not ready:
        out = proc.stdout.read() if proc.stdout else ""
        proc.terminate()
        pytest.fail(f"ui.py did not become ready in time. Output:\n{out[-3000:]}")
    try:
        yield UI_BASE
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


@pytest.fixture(scope="module")
def live_source_db_browser():
    """A disposable Postgres standing in for the live source the browser
    will connect to — separate from the stack's own warehouse Postgres."""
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
        cur.execute("CREATE TABLE orders (id INT PRIMARY KEY, customer_id INT, amount NUMERIC)")
        cur.execute("INSERT INTO orders VALUES (1, 1, 10.5), (2, 1, 20.0), (3, 2, 5.0)")
        db.commit()
        db.close()
        yield pg
    finally:
        pg.stop()


def test_connect_a_live_database_through_the_schema_tab(ui_server, live_source_db_browser, page):
    page.on("dialog", lambda dialog: dialog.accept())  # publishDraft()'s confirm()

    page.goto(ui_server)
    page.click("#src-db-btn")
    page.fill("#db-host", live_source_db_browser.get_container_host_ip())
    page.fill("#db-port", str(live_source_db_browser.get_exposed_port(5432)))
    page.fill("#db-database", "shop")
    page.fill("#db-user", "ro")
    page.fill("#db-password", "ro-pass")
    page.click("#db-test-btn")

    page.wait_for_selector(".db-table-cb", timeout=15000)
    assert page.locator(".db-table-cb").count() == 2
    assert page.is_enabled("#run-btn")

    page.click("#run-btn")
    page.wait_for_function(
        "document.getElementById('scan-status').textContent.includes('accepted')", timeout=20000)
    assert "1 accepted" in page.locator("#scan-status").text_content()

    page.fill("#dataset-input", "pw_live_test")
    page.click("text=Semantic layer")
    page.wait_for_function(
        "document.getElementById('draft-publish') && !document.getElementById('draft-publish').disabled",
        timeout=15000)

    page.click("#draft-publish")
    page.wait_for_function(
        "document.getElementById('publish-status').textContent.includes('Published')", timeout=30000)
    status_text = page.locator("#publish-status").text_content()
    assert "Published" in status_text and "err" not in (
        page.get_attribute("#publish-status", "class") or "")

    resp = httpx.get(f"{ui_server}/discovery/datasets/pw_live_test", timeout=10)
    assert resp.status_code == 200
    manifest = resp.json()
    assert manifest["live"] == {"db_type": "postgres", "schema": "public"}
```

- [ ] **Step 3: Run to verify it passes**

Run: `.venv/bin/python -m pytest -m e2e tests/e2e/test_schema_tab_browser_e2e.py -v`
Expected: 1 passed. **This will skip, not fail, if another instance of this stack already holds the same ports** — that's correct behavior, not a bug; re-run it once nothing else is using them (`make down` in whichever checkout is holding them, then retry). If it genuinely fails rather than skips, debug it for real: check the captured `ui.py` stdout in the failure message first (it's included on both the readiness-timeout path and left in the subprocess for inspection), then narrow down whether it's a selector that doesn't match current markup (Task 3/4's own HTML/JS may have landed slightly differently than this test assumes — a real, first-time-exercised integration gap, same as every other e2e task in Phases 1–3 has found at least once) versus a genuine backend issue (already covered by Task 5, so less likely to be new here).

- [ ] **Step 4: Run the full suite**

Run: `.venv/bin/python -m pytest -q`
Expected: all passed.

- [ ] **Step 5: Commit**

```bash
git add requirements-dev.txt tests/e2e/test_schema_tab_browser_e2e.py
git commit -m "test: browser-driven proof of the Schema tab's live-database flow"
```

---

## Self-review

- **Spec coverage:** the design doc's "4. UI flow" section (`docs/plans/generic_data_sources.md`) is fully covered — the Folder/Database toggle, the Test connection table picker (Task 3), `/discovery/run` accepting `{db, tables}` (Task 1), the publish-time connection send with no password persisted anywhere (Tasks 2 and 4), and the review screens staying untouched because they only ever look at the `DiscoveryResult`/draft (confirmed true by reading every endpoint and JS function this phase touches, not assumed from the design doc alone).
- **Placeholder scan:** none in the code itself. One instance of real sloppiness caught and fixed while writing this plan, not left in: Task 6's `ui_server` fixture originally had a dead `X if False else Y` expression in its subprocess command — harmless (always evaluated to `Y`) but exactly the kind of leftover-reasoning cruft that shouldn't ship; removed, left as plain `Y`. The browser-automation gap that motivated Task 6 in the first place is no longer a placeholder either — it was a real limitation when this plan was first drafted, and is now closed by Task 6 itself rather than deferred to a human.
- **A design refinement, recorded here for anyone reading this plan after Phase 2:** the original design doc's sketch had the front-end computing/sending a pre-resolved `live: {db_type, schema}`. This plan has the backend resolve `schema` from the same `db` connection already flowing through `/discovery/db/tables` and `/discovery/run`, via each connector's own `schema()` from Phase 1/2 — avoiding a second, JS-side copy of logic that already exists and is already tested in Python. The front-end never computes a schema default itself.
- **Type consistency:** the `db`/`conn` dict shape (`db_type`, `host`, `port`, `database`, `user`, `password`, `schema`) is the same one Phase 1's connectors, Phase 2's `ConnectionUpsert`/`register_connection`, and this phase's three endpoints and four JS functions all use — one shape, threaded through consistently, never reshaped at any hop.
