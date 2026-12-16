"""Orchestrate discovery and shape the result for review + graph rendering.

profile -> grain -> joins -> buckets + a node/edge graph. Deterministic; no LLM.
See docs/SCHEMA_DISCOVERY.md.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import duckdb

from .explain import explain_grain, explain_join
from .grain import GrainResult, detect_all
from .joins import JoinCandidate, classify_joins, discover_joins
from .profile import TableProfile, load_folder, profile_all
from .sources import connector_for


@dataclass
class DiscoveryResult:
    profiles: dict[str, TableProfile]
    grains: dict[str, GrainResult]
    accepted: list[JoinCandidate]
    uncertain: list[JoinCandidate]
    sources: dict[str, str] = field(default_factory=dict)  # table -> source descriptor
    # (a CSV path, or a "<db_type>://<host>/<database>/<schema>.<table>" string)

    def bridges(self) -> list[str]:
        """Tables whose whole grain is made of foreign-key columns = junctions."""
        fk_cols_by_table: dict[str, set[str]] = {}
        for j in self.accepted + self.uncertain:
            fk_cols_by_table.setdefault(j.fk_table, set()).update(j.fk_columns)
        out = []
        for t, g in self.grains.items():
            if g.key and len(g.key) >= 2 and set(g.key) <= fk_cols_by_table.get(t, set()):
                out.append(t)
        return out

    def graph(self) -> dict:
        """Node/edge graph for the UI (Cytoscape-friendly)."""
        bridges = set(self.bridges())
        nodes = []
        for t, p in self.profiles.items():
            g = self.grains[t]
            nodes.append({
                "id": t,
                "rows": p.rows,
                "grain": g.key,
                "grain_kind": g.kind,
                "role": "bridge" if t in bridges else None,
            })
        edges = []
        for status, joins in (("accepted", self.accepted), ("uncertain", self.uncertain)):
            for j in joins:
                edges.append({
                    "source": j.fk_table,
                    "target": j.pk_table,
                    "column": j.fk_column,
                    "relationship": j.relationship,
                    "confidence": round(j.confidence, 3),
                    "containment": round(j.containment, 4),
                    "status": status,
                })
        return {"nodes": nodes, "edges": edges}

    def to_dict(self) -> dict:
        bridges = self.bridges()
        return {
            "tables": {t: p.to_dict() for t, p in self.profiles.items()},
            "grains": {t: {**g.to_dict(),
                           "why": explain_grain(g, self.profiles[t], t in bridges)}
                       for t, g in self.grains.items()},
            "joins": {
                "accepted": [self._join_dict(j) for j in self.accepted],
                "uncertain": [self._join_dict(j) for j in self.uncertain],
            },
            "bridges": bridges,
            "sources": self.sources,
            "graph": self.graph(),
        }

    def _join_dict(self, j: JoinCandidate) -> dict:
        return {**j.to_dict(), "why": explain_join(j, self.profiles)}


def _from_con(con: duckdb.DuckDBPyConnection, tables: list[str],
               sources: dict[str, str]) -> DiscoveryResult:
    """profile -> grain -> joins, once (con, tables) already exist — shared by
    run_discovery (CSV) and run_discovery_db (live Postgres/MySQL)."""
    profiles = profile_all(con, tables)
    grains = detect_all(con, profiles)
    candidates = discover_joins(con, profiles, grains)
    accepted, uncertain = classify_joins(candidates)
    return DiscoveryResult(profiles, grains, accepted, uncertain, sources)


def run_discovery(files: list[str | Path],
                  con: duckdb.DuckDBPyConnection | None = None) -> DiscoveryResult:
    con, tables = load_folder(files, con)
    sources = {Path(f).stem: str(Path(f).resolve()) for f in files}
    return _from_con(con, tables, sources)


def run_discovery_db(conn: dict, tables: list[str],
                     con: duckdb.DuckDBPyConnection | None = None) -> DiscoveryResult:
    """Same as run_discovery, but `tables` come live from a Postgres/MySQL
    connection instead of CSV files — no data is copied. Each db_type's
    `attach()` switches the connection into the source's schema (see
    discovery/sources/_duckdb_source.py's `use_schema`) so `tables` resolve
    by bare name directly against the source, with profiling running right
    against it. This does NOT SQL-scope access to just `tables` — every
    table in the source's schema becomes reachable on `con` after this call,
    not only the ones requested (a DuckDB view per table would have kept
    that scoping, but crashes on at least one real engine when profiling
    aggregates through it). Nothing downstream exploits that wider reach
    today: `_from_con` and everything it calls only ever touch the exact
    `tables` list. Any future caller that enumerates or queries beyond
    `tables` on this `con` must not assume `attach()` already restricted it.

    conn: {"db_type": "postgres"|"mysql", "host", "port"?, "database", "user",
    "password", "schema"?}. `schema` defaults to "public" for postgres and to
    `database` for mysql (mysql has no separate schema concept) — see each
    connector's own `schema()`.
    """
    connector = connector_for(conn["db_type"])
    con, tables = connector.attach(conn, tables, con)
    schema = connector.schema(conn)
    sources = {t: f"{conn['db_type']}://{conn['host']}/{conn['database']}/{schema}.{t}"
              for t in tables}
    return _from_con(con, tables, sources)
