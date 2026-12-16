"""Live DB source connectors: list_tables(conn) / attach(conn, tables, con).

Each connector exposes chosen tables as DuckDB views over an attached,
read-only source — no row is ever copied locally, so discovery profiles the
live source directly (see _duckdb_source.py). Add a new db_type by adding a
module here with the same two functions and registering it in CONNECTORS.
"""
from __future__ import annotations

from . import mysql, postgres

CONNECTORS = {"postgres": postgres, "mysql": mysql}


def connector_for(db_type: str):
    try:
        return CONNECTORS[db_type]
    except KeyError:
        raise ValueError(f"Unknown db_type '{db_type}'. Supported: {sorted(CONNECTORS)}")
