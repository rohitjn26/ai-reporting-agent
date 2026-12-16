"""Live DB source connectors: list_tables(conn) / attach(conn, tables, con) /
schema(conn).

Each connector exposes chosen tables by bare name on an attached, read-only
source (see _duckdb_source.py's `use_schema`) — no row is ever copied
locally, so discovery profiles the live source directly. `schema(conn)` is
the schema each connector actually profiles against (its own default, e.g. "public" for
postgres) — callers needing to describe a live dataset's source should ask
the connector, not re-derive a guess. Add a new db_type by adding a module
here with the same three functions and registering it in CONNECTORS.
"""
from __future__ import annotations

from . import mysql, postgres

CONNECTORS = {"postgres": postgres, "mysql": mysql}


def connector_for(db_type: str):
    try:
        return CONNECTORS[db_type]
    except KeyError:
        raise ValueError(f"Unknown db_type '{db_type}'. Supported: {sorted(CONNECTORS)}")
