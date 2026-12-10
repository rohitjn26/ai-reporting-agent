"""
The regression suite's test dataset: small, generated from a fixed seed, with planted
patterns so every check has a known answer. Loaded into Postgres schema `regress` and
published to the library as cubes + one view (`regress_view`).

Shape (like a typical shop):  customers 1─* orders 1─* order_items *─1 products
                                                orders 1─* order_payments
                                                orders 1─1 order_reviews
Planted patterns (the cases check these):
  - split payments (orders with 2 payments) are ~15% of orders in every month — flat
  - Nov–Dec orders double, and electronics carries most of the extra freight
  - late deliveries rate lower (~2.5★ vs ~4.4★), and Nov–Dec has more late orders
  - data runs Jan 2024 – Dec 2025

    python evals/regressions/dataset.py --load     # tables + library + Cube reload
    python evals/regressions/dataset.py --drop     # remove it all again
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = "regress"
PG_URL = os.environ.get("DATA_DB_URL", "postgresql://postgres:postgres@localhost:5432/reporting")
LIBRARY = os.environ.get("LIBRARY_API_URL", "http://localhost:3001")
SEED = 20261210
N_CUSTOMERS, N_ORDERS, N_PRODUCTS = 5000, 60000, 200
CATEGORIES = ["electronics", "home", "toys", "books", "fashion"]


def generate() -> dict[str, list[tuple]]:
    """Every table's rows, deterministic for SEED."""
    rnd = random.Random(SEED)
    customers = [(i, rnd.choice(["CA", "NY", "TX", "FL", "WA"]),
                  "VIP" if i % 10 == 0 else rnd.choice(["Consumer", "Corporate"]))
                 for i in range(1, N_CUSTOMERS + 1)]
    products = [(i, CATEGORIES[i % len(CATEGORIES)], f"P{i:03d}") for i in range(1, N_PRODUCTS + 1)]
    by_cat = {c: [p for p in products if p[1] == c] for c in CATEGORIES}
    # order dates: 24 months, Nov–Dec twice as busy
    months = [(y, m) for y in (2024, 2025) for m in range(1, 13)]
    weights = [2 if m in (11, 12) else 1 for _, m in months]
    orders, items, payments, reviews = [], [], [], []
    item_no = 0
    for oid in range(1, N_ORDERS + 1):
        y, m = rnd.choices(months, weights)[0]
        day = rnd.randint(1, 28)
        ts = datetime(y, m, day, rnd.randint(0, 23), rnd.randint(0, 59))
        holiday = m in (11, 12)
        late = rnd.random() < (0.35 if holiday else 0.10)
        status = "canceled" if rnd.random() < 0.03 else "delivered"
        orders.append((oid, rnd.randint(1, N_CUSTOMERS), ts, status, "late" if late else "on_time"))
        for _ in range(rnd.choice([1, 1, 2, 2, 3])):
            item_no += 1
            # electronics is the holiday purchase, and ships heavy
            cat = "electronics" if holiday and rnd.random() < 0.6 else rnd.choice(CATEGORIES)
            prod = rnd.choice(by_cat[cat])
            price = round(rnd.uniform(20, 400), 2)
            freight = round(price * (0.12 if cat == "electronics" else 0.05), 2)
            items.append((item_no, oid, prod[0], price, freight))
        n_pay = 2 if rnd.random() < 0.15 else 1          # ~15% split, every month
        for seq in range(1, n_pay + 1):
            payments.append((oid, seq, rnd.choice(["card", "wallet"]), round(rnd.uniform(10, 300), 2)))
        if rnd.random() < 0.9:
            score = rnd.choice([1, 2, 3, 4] if late else [4, 4, 5, 5, 5])
            reviews.append((oid, score, ts + timedelta(days=rnd.randint(3, 10))))
    return {"customers": customers, "products": products, "orders": orders,
            "order_items": items, "order_payments": payments, "order_reviews": reviews}


DDL = {
    "customers": "customer_id INT PRIMARY KEY, state TEXT, segment TEXT",
    "products": "product_id INT PRIMARY KEY, category TEXT, product_name TEXT",
    "orders": "order_id INT PRIMARY KEY, customer_id INT, purchased_at TIMESTAMP, status TEXT, delivery TEXT",
    "order_items": "item_id INT PRIMARY KEY, order_id INT, product_id INT, price NUMERIC, freight NUMERIC",
    "order_payments": "order_id INT, payment_sequential INT, payment_type TEXT, amount NUMERIC",
    "order_reviews": "order_id INT, review_score INT, review_created_at TIMESTAMP",
}


def load_tables(rows: dict[str, list[tuple]]) -> None:
    import psycopg
    with psycopg.connect(PG_URL, autocommit=True) as con:
        con.execute(f"DROP SCHEMA IF EXISTS {SCHEMA} CASCADE")
        con.execute(f"CREATE SCHEMA {SCHEMA}")
        for table, cols in DDL.items():
            con.execute(f"CREATE TABLE {SCHEMA}.{table} ({cols})")
            with con.cursor().copy(f"COPY {SCHEMA}.{table} FROM STDIN") as cp:
                for r in rows[table]:
                    cp.write_row(r)
        for t, c in [("order_items", "order_id"), ("order_payments", "order_id"), ("order_reviews", "order_id")]:
            con.execute(f"CREATE INDEX ON {SCHEMA}.{t} ({c})")


def _cube(name, table, dims, measures, joins=None) -> dict:
    return {"name": f"{SCHEMA}_{name}", "data": {
        "name": f"{SCHEMA}_{name}", "sql": f"SELECT * FROM {SCHEMA}.{table}", "public": False,
        "title": name.replace("_", " ").title(), "dimensions": dims, "measures": measures,
        "joins": joins or {}}}


def _j(target, sql, rel):
    return {f"{SCHEMA}_{target}": {"sql": sql.replace("{T}", f"${{{SCHEMA}_{target}}}"), "relationship": rel}}


def cube_configs() -> dict:
    """The library entries: one cube per table and one view, like a published dataset."""
    d = lambda sql, t="string", **k: {"sql": sql, "type": t, **k}
    cubes = [
        _cube("customers", "customers",
              {"customer_id": d("customer_id", "number", primary_key=True), "state": d("state"),
               "segment": d("segment", description="Customer segment: Consumer, Corporate or VIP.")},
              {"count": {"type": "count", "title": "Number of Customers"}},
              _j("orders", "${CUBE}.customer_id = {T}.customer_id", "one_to_many")),
        _cube("orders", "orders",
              {"order_id": d("order_id", "number", primary_key=True),
               "purchased_at": d("purchased_at", "time", title="Order Purchase Date"),
               "status": d("status"),
               "delivery": d("delivery", description="Whether the order was delivered late or on time.")},
              {"count": {"type": "count", "title": "Number of Orders"}},
              {**_j("customers", "${CUBE}.customer_id = {T}.customer_id", "many_to_one"),
               **_j("order_items", "${CUBE}.order_id = {T}.order_id", "one_to_many"),
               **_j("order_payments", "${CUBE}.order_id = {T}.order_id", "one_to_many"),
               **_j("order_reviews", "${CUBE}.order_id = {T}.order_id", "one_to_many")}),
        _cube("order_items", "order_items",
              {"item_id": d("item_id", "number", primary_key=True)},
              {"count": {"type": "count", "title": "Number of Order Items"},
               "total_freight": {"sql": "freight", "type": "sum", "title": "Total Freight",
                                 "description": "Total freight (shipping cost) of order items."},
               "total_price": {"sql": "price", "type": "sum", "title": "Total Item Price"}},
              {**_j("orders", "${CUBE}.order_id = {T}.order_id", "many_to_one"),
               **_j("products", "${CUBE}.product_id = {T}.product_id", "many_to_one")}),
        _cube("products", "products",
              {"product_id": d("product_id", "number", primary_key=True), "category": d("category"),
               "product_name": d("product_name")},
              {"count": {"type": "count", "title": "Number of Products"}}),
        _cube("order_payments", "order_payments",
              {"pk": d("CONCAT(${CUBE}.order_id, '|', ${CUBE}.payment_sequential)", primary_key=True),
               "payment_sequential": d("payment_sequential", "number",
                                       description="1 for an order's first payment, 2 for a second payment."),
               "payment_type": d("payment_type")},
              {"count": {"type": "count", "title": "Number of Payments"}},
              _j("orders", "${CUBE}.order_id = {T}.order_id", "many_to_one")),
        _cube("order_reviews", "order_reviews",
              {"order_id": d("order_id", "number", primary_key=True),
               "review_score": d("review_score", "number"),
               "review_created_at": d("review_created_at", "time")},
              {"count": {"type": "count", "title": "Number of Reviews"},
               "avg_review_score": {"sql": "review_score", "type": "avg", "title": "Average Review Score",
                                    "description": "Average review rating, 1-5 stars."}},
              _j("orders", "${CUBE}.order_id = {T}.order_id", "many_to_one")),
    ]
    path = lambda *c: ".".join(f"{SCHEMA}_{x}" for x in c)
    view = {"name": f"{SCHEMA}_view", "data": {
        "name": f"{SCHEMA}_view", "public": True,
        "description": "Regression-test shop: customers, orders, items, products, payments, reviews.",
        "cubes": [
            {"join_path": path("customers"), "prefix": True, "includes": "*"},
            {"join_path": path("customers", "orders"), "prefix": True, "includes": "*"},
            {"join_path": path("customers", "orders", "order_items"), "prefix": True, "includes": "*"},
            {"join_path": path("customers", "orders", "order_items", "products"), "prefix": True, "includes": "*"},
            {"join_path": path("customers", "orders", "order_payments"), "prefix": True, "includes": "*"},
            {"join_path": path("customers", "orders", "order_reviews"), "prefix": True, "includes": "*"}]}}
    return {"cubes": cubes, "views": [view]}


def publish_library(cfg: dict) -> list[dict]:
    sys.path.insert(0, str(ROOT))
    from discovery import publish
    draft = {"cubes": cfg["cubes"], "views": cfg["views"]}
    return publish.upsert_library(draft, publish.library_entries(LIBRARY), base=LIBRARY)


def drop_library() -> None:
    sys.path.insert(0, str(ROOT))
    from discovery import publish
    have = publish.library_entries(LIBRARY)
    for rtype in ("VIEW", "CUBE_CONFIG"):        # views first: no view left on a missing cube
        for name, entry in have.get(rtype, {}).items():
            if name.startswith(f"{SCHEMA}_"):
                publish._request(f"{LIBRARY}/v1/{rtype}/{entry['id']}", None, "DELETE")


async def reload_cube() -> str:
    from langchain_mcp_adapters.client import MultiServerMCPClient
    url = os.environ.get("CUBE_MCP_URL", "http://localhost:5001/sse")
    tools = await MultiServerMCPClient({"cube": {"url": url, "transport": "sse"}}).get_tools()
    out = await next(t for t in tools if t.name == "reload_cube_schema").ainvoke({})
    return out if isinstance(out, str) else json.dumps(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--load", action="store_true")
    ap.add_argument("--drop", action="store_true")
    a = ap.parse_args()
    if a.drop:
        drop_library()
        import psycopg
        with psycopg.connect(PG_URL, autocommit=True) as con:
            con.execute(f"DROP SCHEMA IF EXISTS {SCHEMA} CASCADE")
        print("dropped:", asyncio.run(reload_cube())[:80])
    elif a.load:
        rows = generate()
        load_tables(rows)
        written = publish_library(cube_configs())
        print({t: len(r) for t, r in rows.items()}, "| library:", [w["name"] for w in written])
        print("cube:", asyncio.run(reload_cube())[:80])
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
