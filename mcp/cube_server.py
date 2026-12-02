"""
MCP server — Cube API tools.
Exposes: get_cube_metadata, query_cube
SSE endpoint:    http://0.0.0.0:5001/sse
Health endpoint: http://0.0.0.0:5001/health
"""
import asyncio, logging, os, json, re, urllib.parse
import httpx


class _NoHealthFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return "/health" not in record.getMessage()

logging.getLogger("uvicorn.access").addFilter(_NoHealthFilter())
from httpx import AsyncHTTPTransport
from starlette.requests import Request
from starlette.responses import JSONResponse
from mcp.server.fastmcp import FastMCP

CUBE_URL        = os.environ.get("CUBE_URL", "http://localhost:4000")
CUBE_API_SECRET = os.environ.get("CUBE_API_SECRET", "local-dev-secret")
MCP_HOST        = os.environ.get("MCP_HOST", "0.0.0.0")
MCP_PORT        = int(os.environ.get("MCP_PORT", "5001"))

mcp = FastMCP("Cube API", host=MCP_HOST, port=MCP_PORT)

_HEADERS = {
    "Content-Type": "application/json",
    "Authorization": f"Bearer {CUBE_API_SECRET}",
}


async def _cube_post(path: str, payload: dict) -> dict:
    async with httpx.AsyncClient(timeout=10) as client:
        resp = await client.post(f"{CUBE_URL}{path}", json=payload, headers=_HEADERS)
        resp.raise_for_status()
        return resp.json()


async def _cube_load(query: dict) -> dict:
    """POST /load, re-asking while Cube answers "Continue wait" (query still running)."""
    for _ in range(10):
        result = await _cube_post("/cubejs-api/v1/load", {"query": query})
        if result.get("error") != "Continue wait":
            return result
        await asyncio.sleep(0.5)
    raise RuntimeError("Cube is still running this query — try again shortly")


async def _cube_get(path: str) -> dict:
    async with httpx.AsyncClient(timeout=10) as client:
        resp = await client.get(f"{CUBE_URL}{path}", headers=_HEADERS)
        resp.raise_for_status()
        return resp.json()


@mcp.custom_route("/health", methods=["GET"])
async def health(request: Request) -> JSONResponse:
    return JSONResponse({"status": "ok", "service": "cube-mcp"})


@mcp.tool()
async def get_cube_metadata(view: str = "") -> str:
    """
    Describe the queryable schema.

    With no arguments: a short catalog — each view's name, description and how many
    measures/dimensions it has. With view="<name>": that view's measures and
    dimensions with their types, titles and descriptions.

    Not a step toward answering data questions (build_query does that), and it
    does not list saved graphs (use list_graphs).
    """
    data = await _cube_get("/cubejs-api/v1/meta")
    return format_metadata(data.get("cubes", []), view)


def format_metadata(entries: list[dict], view: str = "") -> str:
    """Render /meta for the agent: a catalog by default, one view's members on request.
    The full dump of every view's members ran to ~160k tokens on real schemas."""
    # In dev mode /meta lists private cubes too (isVisible/public=false). Views are
    # the only surface the agent should query, so skip anything not visible — this
    # keeps raw cubes and their join keys out of the agent's schema regardless of mode.
    cubes = [c for c in entries if c.get("isVisible", c.get("public", True)) is not False]
    if not cubes:
        return "No cubes available."

    if not view:
        lines = ["Views (call get_cube_metadata(view=\"<name>\") for a view's fields):"]
        for c in cubes:
            line = (f"  {c['name']}  — {len(c.get('measures', []))} measures, "
                    f"{len(c.get('dimensions', []))} dimensions")
            if c.get("description"):
                line += f"\n      {c['description']}"
            lines.append(line)
        return "\n".join(lines)

    picked = [c for c in cubes if c["name"] == view]
    if not picked:
        return f"No view named '{view}'. Available: " + ", ".join(c["name"] for c in cubes)

    def _fmt(member: dict) -> str:
        # Descriptions carry synonyms/meaning — critical for mapping NL to the
        # right field, so always surface them when present.
        base = f"    {member['name']}  type={member['type']}  title={member.get('title','')}"
        desc = member.get("description")
        return f"{base}\n        desc: {desc}" if desc else base

    c = picked[0]
    lines = [f"Cube: {c['name']}" + (f"  — {c['description']}" if c.get("description") else "")]
    if c.get("measures"):
        lines.append("  Measures:")
        lines += [_fmt(m) for m in c["measures"] if not m["name"].endswith(("_nvals", "_sumsq"))]
    if c.get("dimensions"):
        lines.append("  Dimensions:")
        lines += [_fmt(d) for d in c["dimensions"] if not d["name"].endswith("sample_bucket")]
    return "\n".join(lines)


def _inline_sql_params(sql: str, params: list) -> str:
    """
    Replace $1, $2, ... placeholders in a Cube SQL string with the actual
    parameter values so the displayed SQL is directly runnable/readable.
    Strings are single-quoted (with '' escaping); numbers/bools are inlined raw.
    Replaces higher indices first so $1 doesn't clobber $10.
    """
    def render(v) -> str:
        if v is None:
            return "NULL"
        if isinstance(v, bool):
            return "TRUE" if v else "FALSE"
        if isinstance(v, (int, float)):
            return str(v)
        return "'" + str(v).replace("'", "''") + "'"

    # only outside quoted strings: a label like '$2,500+' is not parameter 2
    def fill(part: str) -> str:
        return re.sub(r"\$(\d+)(?!\d)", lambda m: render(params[int(m.group(1)) - 1])
                      if 0 < int(m.group(1)) <= len(params) else m.group(0), part)
    parts = re.split(r"('(?:[^']|'')*')", sql)
    return "".join(p if i % 2 else fill(p) for i, p in enumerate(parts))


@mcp.tool()
async def query_cube(
    measures: list[str],
    dimensions: list[str] = [],
    filters: list[dict] = [],
    time_dimensions: list[dict] = [],
    limit: int = 1000,
    order: dict = {},
) -> str:
    """
    Execute a Cube.js query and return results as JSON.

    Args:
        measures:         e.g. ["orders.total_revenue", "orders.count"]
        dimensions:       e.g. ["orders.status", "orders.country"]
        filters:          e.g. [{"member":"orders.status","operator":"equals","values":["completed"]}]
        time_dimensions:  e.g. [{"dimension":"orders.created_at","granularity":"month"}]
        limit:            max rows (default 1000)
        order:            e.g. {"orders.total_revenue": "desc"}

    Returns:
        JSON string {"data": [...rows...], "annotation": {...}}
    """
    query: dict = {"measures": measures, "limit": limit}
    if dimensions:
        query["dimensions"] = dimensions
    if filters:
        query["filters"] = filters
    if time_dimensions:
        query["timeDimensions"] = time_dimensions
    if order:
        query["order"] = order

    sql_path = f"/cubejs-api/v1/sql?query={urllib.parse.quote(json.dumps(query))}"
    result, sql_result = await asyncio.gather(
        _cube_load(query),
        _cube_get(sql_path),
        return_exceptions=True,
    )
    if isinstance(result, Exception):
        # Surface Cube's error message clearly so the agent (and UI) can display it.
        err_msg = str(result)
        if hasattr(result, "response"):
            try:
                body = result.response.json()
                err_msg = body.get("error", err_msg)
            except Exception:
                pass
        return json.dumps({"error": err_msg})
    if result.get("error"):
        return json.dumps({"error": result["error"]})

    sql = ""
    if not isinstance(sql_result, Exception):
        try:
            raw_sql, params = sql_result["sql"]["sql"]
            sql = _inline_sql_params(raw_sql, params)
        except (KeyError, IndexError, TypeError, ValueError):
            try:
                sql = sql_result["sql"]["sql"][0]
            except (KeyError, IndexError, TypeError):
                pass

    return json.dumps(
        {"data": result.get("data", []), "annotation": result.get("annotation", {}), "sql": sql},
        default=str,
    )


@mcp.tool()
async def reload_cube_schema() -> str:
    """
    Restart the Cube.js container so it reloads the data model from the library.
    Call this after commit_cube_config_update to make schema changes live.
    Waits until Cube is healthy again before returning.
    """
    container = os.environ.get("CUBE_CONTAINER_NAME", "reporting-agent-cube-1")
    docker_sock = os.environ.get("DOCKER_SOCK", "/var/run/docker.sock")

    transport = AsyncHTTPTransport(uds=docker_sock)
    async with httpx.AsyncClient(transport=transport, base_url="http://docker", timeout=30) as docker:
        resp = await docker.post(f"/containers/{container}/restart", params={"t": 5})
        if resp.status_code not in (200, 204):
            return f"Docker restart failed: HTTP {resp.status_code} — {resp.text}"

    # Poll until Cube is ready again (up to 40 s)
    last_error = ""
    for attempt in range(20):
        await asyncio.sleep(2)
        try:
            meta = await _cube_get("/cubejs-api/v1/meta")
            n = len(meta.get("cubes", []))
            return f"Cube restarted and ready — {n} cube(s) loaded from library."
        except httpx.HTTPStatusError as e:
            # Cube returned an error response — likely a schema compile error.
            try:
                body = e.response.json()
                last_error = body.get("error", str(e))
            except Exception:
                last_error = e.response.text
            # Don't keep retrying a compile error — it won't self-heal.
            if e.response.status_code == 500 and last_error:
                return (
                    f"CUBE_SCHEMA_ERROR: Cube restarted but failed to compile the schema.\n"
                    f"Error: {last_error}\n"
                    f"Fix the cube config and call reload_cube_schema again."
                )
        except Exception as e:
            last_error = str(e)

    return f"Cube restarted but did not become healthy after 40s. Last error: {last_error}"


if __name__ == "__main__":
    mcp.run(transport="sse")
