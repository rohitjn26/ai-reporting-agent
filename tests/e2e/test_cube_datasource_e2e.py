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
