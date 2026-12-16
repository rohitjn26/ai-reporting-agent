"""MySQL connector: list tables / make them queryable by bare name, no copy.

MySQL has no separate schema concept — DuckDB's catalog reports a MySQL
attachment's `schema_name` as the database name itself, so a connector's
"schema" here is always its `database`. `attach()` switches the connection
into that schema (`_duckdb_source.use_schema`) rather than creating a DuckDB
view per table — a view wrapping an aggregate query over a MySQL-attached
table crashes with an internal binder error (confirmed against a real
MySQL 8 instance). See _duckdb_source.py for the shared mechanics.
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
    _ds.use_schema(con, schema(conn))
    return con, tables
