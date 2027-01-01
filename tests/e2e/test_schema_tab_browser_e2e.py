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


@pytest.fixture
def page():
    """Our own function-scoped `page`, shadowing pytest-playwright's session-
    scoped one by name.

    pytest-playwright's `playwright`/`browser`/`page` fixtures are session
    scoped and only close at the very end of the whole pytest run. Playwright's
    sync API drives its event loop via greenlet switches on the SAME thread as
    the test — so for as long as that session fixture is open,
    `asyncio.events._get_running_loop()` reports non-None on that thread.
    Confirmed by hand: requesting the plugin's `playwright` fixture, even in a
    throwaway test, makes every pytest-asyncio test that runs afterward in the
    same session fail with "Runner.run() cannot be called from a running event
    loop" — this repo runs its whole async unit-test suite under
    `asyncio_mode = auto` in the same `pytest -q` invocation as this file, so
    that session-wide poisoning is a real, reproducible breakage, not a
    hypothetical one.
    Opening and closing a plain `sync_playwright()` context manager within a
    single test, by contrast, leaves no such trace once it exits — confirmed
    the same way. This fixture does exactly that, function-scoped, so the
    driver opens only for this one test and is fully closed (via `finally`)
    whether the test passes or fails, before any other test in the suite runs.
    (pytest-playwright still detects "page" by name and appends the harmless
    `[chromium]` id — see its `pytest_generate_tests` — with no browser chain
    of its own involved.)
    """
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            pg = browser.new_page()
            try:
                yield pg
            finally:
                pg.close()
        finally:
            browser.close()


def test_connect_a_live_database_through_the_schema_tab(ui_server, live_source_db_browser, page):
    page.on("dialog", lambda dialog: dialog.accept())  # publishDraft()'s confirm()

    page.goto(ui_server)
    # The default visible view is #view-chat (#tab-chat starts with
    # class="active" in the markup) — #view-schema, which holds
    # #src-db-btn, stays `display:none` until switchTab('schema') adds
    # `.show` to it. Confirmed by hand: clicking #src-db-btn before
    # switching tabs times out with "element is not visible".
    page.click("#tab-schema")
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

    # "Semantic layer" is ambiguous as a text= selector — both the nav tab
    # (#tab-draft) and the graph panel's "Semantic layer →" shortcut button
    # contain that text, so Playwright's (default strict-mode) text=
    # selector throws on more than one match. #tab-draft is the stable,
    # purpose-built control for switching tabs.
    #
    # #dataset-input lives inside #view-draft, which is `display:none`
    # until switchTab('draft') adds the `.show` class (index.html's
    # switchTab()) — it must be switched to BEFORE the input is filled, or
    # Playwright's actionability check (which requires visibility) times
    # out. runDiscovery() already seeded #dataset-input with the live
    # database's name and ran one refreshDraft(), so #draft-publish is
    # already enabled by the time this tab is shown; the fill below only
    # renames the dataset before publishing.
    page.click("#tab-draft")
    page.fill("#dataset-input", "pw_live_test")
    # Playwright's fill() dispatches an `input` event but not `change` —
    # confirmed by hand with a throwaway onchange handler — so the
    # dataset-input's onchange="refreshDraft()" never fires on its own.
    # Without this, the draft keeps the dataset name runDiscovery() seeded
    # it with (the live DB's own name), publish writes under THAT name, and
    # the final /discovery/datasets/pw_live_test lookup 404s — confirmed by
    # hand by running this test for real and seeing exactly that 404.
    page.dispatch_event("#dataset-input", "change")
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
