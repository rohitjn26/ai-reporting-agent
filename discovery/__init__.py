"""Schema discovery: profile CSVs and live Postgres/MySQL sources in DuckDB,
detect grain, discover joins.

Deterministic first pass over raw data; optional LLM passes (describe.py,
judge.py) run on top. See docs/SCHEMA_DISCOVERY.md.
"""

from .pipeline import run_discovery, run_discovery_db, DiscoveryResult
from .semantic import draft_semantic_layer

__all__ = ["run_discovery", "run_discovery_db", "DiscoveryResult", "draft_semantic_layer"]
