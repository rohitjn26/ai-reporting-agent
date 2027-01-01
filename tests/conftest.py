"""
Shared pytest fixtures.

Import notes
------------
* Agent modules (`chart.*`, `graph.*`) import fine because `pytest.ini` puts the
  `agent/` directory on the path.
* `mcp/*.py` and `library/*.py` are loaded by *file path* under unique module
  names. This avoids adding the repo root to `sys.path`, which would let the local
  `mcp/` directory shadow the installed `mcp` SDK that those modules import.
"""
import importlib.util
import os
import pathlib
import socket
import threading
import time

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent

# Charts must never try to pop open a browser during tests.
os.environ.setdefault("CHART_OPEN_BROWSER", "false")


def _load_by_path(module_name: str, rel_path: str):
    """Load a module from a file path under a unique name (no sys.path changes)."""
    spec = importlib.util.spec_from_file_location(module_name, ROOT / rel_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ── Path-loaded modules under test ────────────────────────────────────────────

@pytest.fixture(scope="session")
def cube_server_mod():
    """The `mcp/cube_server.py` module (for its pure helpers)."""
    return _load_by_path("cube_server_under_test", "mcp/cube_server.py")


@pytest.fixture(scope="session")
def library_server_mod():
    """The `mcp/library_server.py` module (validation helpers + MCP tools)."""
    return _load_by_path("library_server_under_test", "mcp/library_server.py")


@pytest.fixture(scope="session")
def library_app_mod():
    """The `library/app.py` module (pure helpers only — password encryption
    doesn't touch the DB, so this is safe to load without a live Postgres;
    `create_engine` itself doesn't connect, only queries do). Default
    `DATABASE_URL` is plain `postgresql://`, which SQLAlchemy resolves to the
    psycopg2 dialect at import time (not just on connect) — force the pure-Python
    pg8000 driver, same as the live e2e fixture below, so this doesn't need
    psycopg2 installed."""
    os.environ.setdefault(
        "DATABASE_URL", "postgresql+pg8000://postgres:postgres@localhost:5433/library"
    )
    return _load_by_path("library_app_pure_under_test", "library/app.py")


# ── End-to-end: disposable Postgres + the library API running for real ────────

@pytest.fixture(scope="session")
def live_library_server(library_server_mod):
    """
    Spin up a throwaway Postgres, run the FastAPI library app against it in a
    background uvicorn thread, and point the library MCP tools at that server.

    Yields the configured `library_server` module. Skips the whole test if Docker
    or testcontainers is unavailable, so unit tests still run on their own.
    """
    try:
        from testcontainers.postgres import PostgresContainer
    except Exception as exc:  # pragma: no cover - import guard
        pytest.skip(f"testcontainers not available: {exc}")

    try:
        postgres = PostgresContainer("postgres:16-alpine")
        postgres.start()
    except Exception as exc:  # Docker daemon down, image pull failed, etc.
        pytest.skip(f"could not start Postgres container (is Docker running?): {exc}")

    server = None
    thread = None
    try:
        # Use the pure-Python pg8000 driver so no C compiler / libpq is needed.
        raw_url = postgres.get_connection_url()  # postgresql+psycopg2://...
        db_url = raw_url.replace("+psycopg2", "+pg8000")
        os.environ["DATABASE_URL"] = db_url

        # Load the app AFTER DATABASE_URL is set (engine is built at import time).
        app_mod = _load_by_path("library_app_under_test", "library/app.py")

        import uvicorn

        port = _free_port()
        config = uvicorn.Config(app_mod.app, host="127.0.0.1", port=port, log_level="warning")
        server = uvicorn.Server(config)
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()

        base_url = f"http://127.0.0.1:{port}"
        _wait_for_health(server, base_url)

        # Point the MCP library tools at our live server.
        library_server_mod.LIBRARY_URL = base_url
        library_server_mod.library_app = app_mod  # for tests that need the app/engine directly

        yield library_server_mod
    finally:
        if server is not None:
            server.should_exit = True
        if thread is not None:
            thread.join(timeout=5)
        postgres.stop()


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


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait_for_health(server, base_url: str, timeout: float = 30.0) -> None:
    """Block until the app answers /health (its startup hook creates the table)."""
    import httpx

    deadline = time.time() + timeout
    while time.time() < deadline:
        if getattr(server, "started", False):
            try:
                r = httpx.get(f"{base_url}/health", timeout=2)
                if r.status_code == 200:
                    return
            except Exception:
                pass
        time.sleep(0.1)
    raise RuntimeError("library API did not become healthy in time")
