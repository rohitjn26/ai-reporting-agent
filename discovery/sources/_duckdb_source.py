"""Shared DuckDB-attach mechanics for live DB connectors.

Each connector (postgres.py, mysql.py) attaches its source read-only under
the alias `src`, then exposes chosen tables as DuckDB views over that
attachment — never copying rows locally, so discovery profiles the live
source directly. This module holds the attach-independent half: listing
tables already attached as `src`, and turning a table list into views.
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


def attach_views(con: duckdb.DuckDBPyConnection, schema: str, tables: list[str]) -> None:
    """One DuckDB view per table, each a passthrough to `src.<schema>.<table>`."""
    for t in tables:
        con.execute(
            f"CREATE OR REPLACE VIEW {_quote(t)} AS "
            f"SELECT * FROM src.{_quote(schema)}.{_quote(t)}"
        )
