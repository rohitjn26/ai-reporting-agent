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


def _schema(conn: dict) -> str:
    return conn.get("schema") or "public"


def list_tables(conn: dict) -> list[str]:
    con = duckdb.connect()
    try:
        con.execute("INSTALL postgres; LOAD postgres;")
        con.execute(f"ATTACH '{_url(conn)}' AS src (TYPE postgres, READ_ONLY)")
        return _ds.list_tables(con, _schema(conn))
    finally:
        con.close()


def attach(conn: dict, tables: list[str],
           con: duckdb.DuckDBPyConnection | None = None
           ) -> tuple[duckdb.DuckDBPyConnection, list[str]]:
    con = con or duckdb.connect()
    con.execute("INSTALL postgres; LOAD postgres;")
    con.execute(f"ATTACH '{_url(conn)}' AS src (TYPE postgres, READ_ONLY)")
    _ds.attach_views(con, _schema(conn), tables)
    return con, tables
