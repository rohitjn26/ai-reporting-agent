# Plan: generic data sources — connect to Postgres/MySQL without copying

Status: design approved (2026-12-16), not yet built.

## Why

Discovery only knows one source today: CSV. `discovery/profile.py` loads a CSV into DuckDB
with `read_csv_auto`, and `discovery/publish.py` copies that same CSV into our own Postgres
warehouse (schema `<dataset>`) so Cube has something to query. To ship this as a generic
"point it at your data" agent, CSV can't be the only door in — most real data already lives
in a database (Postgres, MySQL, and eventually a warehouse like Snowflake/BigQuery/Redshift).

## Scope decisions

- **Two source categories, not one unified pipeline.**
  - *File sources* (CSV) have no live engine to query — they keep today's copy-into-our-
    warehouse path, untouched.
  - *DB/warehouse sources* (Postgres, MySQL now) are queryable engines already, so they go
    **non-copy**: Cube connects to them directly with its own native driver. No data ever
    lands in our warehouse for these.
- **One source engine per dataset.** No cross-source joins inside a dataset (e.g. a dataset
  can't join a Postgres table with a MySQL table). Letting a dataset span multiple live
  engines, or making DuckDB/MotherDuck the thing Cube queries so it can federate across
  sources or read an existing lake/DWH directly, is a bigger, separate initiative — out of
  scope here (see Deferred).
- **Connectors sit behind a small interface** so a third source (Snowflake, BigQuery, etc.)
  later is a new file, not a rewrite.
- **Both ways of adding a dataset are first-class in the Schema tab UI** — browsing a folder
  (today) and connecting to a database (new) — not a CLI-only feature.
- **Connection details are remembered**, so re-syncing a CSV-origin dataset or reopening a
  DB-origin one doesn't mean re-entering everything. For DB sources this specifically means
  the *credential*, which raises a storage question answered below.

## Design

### 1. Discovery-side connector interface

New `discovery/sources/postgres.py` and `discovery/sources/mysql.py`, each exposing:

- `list_tables(conn: dict) -> list[str]` — powers the UI's table picker.
- `attach(conn: dict, tables: list[str], con: duckdb.DuckDBPyConnection | None) -> tuple[con, tables]`
  — same return shape as today's `discovery/profile.py:load_folder(files, con)`. It runs
  `ATTACH '<url>' AS src (TYPE postgres|mysql, READ_ONLY)`, then creates a DuckDB **view**
  per chosen table (`CREATE VIEW orders AS SELECT * FROM src.schema.orders`) — a view, not a
  table, so profiling queries run live against the source instead of copying rows locally.

`profile.py`, `grain.py`, and `joins.py` only ever take a `con` and unqualified table names,
so nothing downstream of `attach()` needs to change — the rest of the discovery pipeline
can't tell a Postgres-backed view from a CSV-backed table. `discovery/pipeline.py:run_discovery()`
just needs its file-loading step swapped for whichever connector's `attach()` produced the
tables.

### 2. Credential storage

A connection's password is a credential to a third-party system, not a throwaway local dev
password — it needs real protection, and it needs to be reachable by the `cube` container at
query time (checked: `datasets/` is not mounted into any container, so the local manifest
alone can't serve it).

- `library` gets a new table, `dataset_connections` (dataset, db_type, host, port, database,
  user, schema, `password_encrypted`).
- `library` encrypts the password with a symmetric key (Fernet, via the `cryptography`
  package — new dependency in `library/requirements.txt`) read from a new env var,
  `LIBRARY_SECRET_KEY`, generated once and set in `library`'s `.env`.
- `library` exposes `GET /v1/CONNECTION/<dataset>`, which decrypts and returns the plaintext
  connection — called only by Cube's `driverFactory`, over the private docker network.
- The local manifest (`datasets/<name>.json`) keeps only non-secret bookkeeping — dataset
  name, source type, table list — the same role it already plays for CSV. The password is
  never written there.

### 3. Cube-side wiring

- `cube/cube-conf/cube.js`'s `driverFactory` becomes dataSource-aware:
  `driverFactory: ({ dataSource } = {}) => {...}`. No `dataSource` (or `'default'`) keeps
  today's static warehouse Postgres config — every CSV-origin dataset keeps using it
  unchanged. A named dataset calls `library`'s `/v1/CONNECTION/<dataset>` (Cube's
  `driverFactory` can return a Promise, so this async lookup is fine) and returns the
  matching `postgres`/`mysql` driver config.
- The dynamic schema builder (`cube/data-models/dynamic/...`) tags each generated cube with
  `dataSource: '<dataset>'` when it's DB-origin, and generates `sql` against the *source's
  own* schema/table (e.g. `SELECT * FROM public.orders` in their Postgres) instead of
  `<dataset>.<table>` in our warehouse. CSV-origin cubes are untouched.
- One new piece of metadata threads through discovery → draft → publish → manifest: whether
  a dataset is **live** or **copied**, and for live ones, the real source schema name per
  table (it won't match our dataset name). Config versioning/rollback (SCD2, PR #15) already
  operates on cube JSON regardless of what the SQL points at, so it needs no changes.

### 4. UI flow

The existing Schema tab pipeline (`/discovery/run` → `/discovery/semantic` →
`/discovery/describe` → `/discovery/publish`) already operates on a `DiscoveryResult`, not on
CSVs specifically, so new UI work is front-loaded at the start, not threaded through the
whole flow:

- A toggle at the top of the Schema tab: "Browse folder" (today, untouched) or "Connect to
  database" (new).
- The new form: db type (postgres/mysql), host/port/database/user/password, and a **Test
  connection** button → new endpoint `POST /discovery/db/tables`, which calls the
  connector's `list_tables()` and returns table names as checkboxes — the same slot the
  folder view's file checklist already occupies.
- Submitting selected tables calls `/discovery/run` with `{db: {...}, tables: [...]}` instead
  of `{files: [...]}`; `discovery_run()` picks the connector based on which key is present.
- The review screens (joins, grain, describe) are unchanged — they only look at the
  `DiscoveryResult`, which looks the same regardless of source.
- `/discovery/publish` branches on source kind: CSV keeps today's `load_data()` copy. DB
  source instead calls `library` to encrypt-and-save the connection, then pushes cube
  configs tagged with `dataSource` + the real source schema — no data copy, no wait.
- The password is sent once, straight into the new publish call for encryption — never
  written to browser storage or the manifest.

## Dataset access — decision

This feature does not add per-user or per-dataset access control. `agent/graph/agent.py`'s
existing `VIEW_SCOPE` (one global, comma-separated allow-list of view names, set via the
`AGENT_VIEW_SCOPE` env var) stays exactly as it is — already documented in its own comment
as "replace this when users get per-dataset access." A live DB-origin dataset is visible to
every chat session the same way a CSV-origin dataset already is, unless the operator
restricts `AGENT_VIEW_SCOPE` themselves. Real per-user ACL (tied to login, roles, or Cube's
security context) is a separate, later initiative — `VIEW_SCOPE` is left as the extension
point for anyone who wants to wire one in.

## Deferred (separate, later initiatives)

- Federating across multiple sources inside one dataset.
- DuckDB/MotherDuck as Cube's query engine, for zero-copy access to an existing DWH/lake a
  user already has (the more ambitious version of this; its own design, especially around
  DuckDB's concurrency model).
- Additional connectors using the same non-copy pattern (Snowflake, BigQuery, Redshift,
  Databricks — Cube has native drivers for all of them).
- Refresh/sync UX for live datasets — live sources are always current by definition, nothing
  to refresh. CSV's existing re-publish-adds-new-tables story is unaffected.
- Row sampling/capping for large tables — not needed: non-copy profiling queries run against
  the live source (with pushdown), never materializing a local copy, so table size isn't the
  risk it would be if we copied first.
- Real per-user/per-dataset ACL (login, roles, or Cube security-context-based) — see
  "Dataset access — decision" above; `VIEW_SCOPE` stays the one global placeholder.
