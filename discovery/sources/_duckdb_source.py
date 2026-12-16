"""Shared DuckDB-attach mechanics for live DB connectors.

Each connector (postgres.py, mysql.py) attaches its source read-only under
the alias `src`, then switches the connection into `src.<schema>` so chosen
tables resolve by bare name — discovery profiles them directly against the
live source, never a local copy. This module holds the attach-independent
half: listing tables already attached as `src`, and switching schemas.
"""
from __future__ import annotations

import duckdb


def _quote(ident: str) -> str:
    return '"' + ident.replace('"', '""') + '"'


def list_tables(con: duckdb.DuckDBPyConnection, schema: str) -> list[str]:
    """Tables DuckDB sees in `schema` of the attachment aliased `src`."""
    rows = con.execute(
        "SELECT table_name FROM duckdb_tables() "
        "WHERE database_name = 'src' AND schema_name = ? ORDER BY table_name",
        [schema],
    ).fetchall()
    return [r[0] for r in rows]


def use_schema(con: duckdb.DuckDBPyConnection, schema: str) -> None:
    """Make `src.<schema>`'s tables resolve by bare name on this connection.

    Not a DuckDB VIEW per table: a VIEW wrapping an aggregate query (e.g.
    discovery's own `COUNT(*)`) over a table attached via DuckDB's mysql
    extension crashes with an internal binder error (confirmed against a
    real MySQL 8 instance — direct queries and `USE` both work fine, only
    the extra VIEW layer breaks). `USE` sidesteps the VIEW layer entirely.
    Every table in `schema` becomes queryable this way, not just a chosen
    subset — callers scope which ones discovery actually touches by only
    ever passing their own chosen `tables` list to the functions that do
    the real work (profiling, join discovery), never by SQL-level access
    control here.
    """
    con.execute(f"USE src.{_quote(schema)}")
