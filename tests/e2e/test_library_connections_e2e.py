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


def test_encrypted_bytes_never_appear_in_any_response_body(live_library_server):
    base = live_library_server.LIBRARY_URL
    put_resp = httpx.put(f"{base}/v1/CONNECTION/leak_check", json=_CONN, timeout=10)
    get_resp = httpx.get(f"{base}/v1/CONNECTION/leak_check", timeout=10)
    assert "password_encrypted" not in put_resp.text
    assert "password_encrypted" not in get_resp.text
