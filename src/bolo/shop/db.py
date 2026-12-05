import json
from importlib.resources import files
from typing import Any

from psycopg import AsyncConnection


async def init_db(conn: AsyncConnection[dict[str, Any]]) -> None:
    """Create tables and seed the sample catalog if it is empty. Safe to run repeatedly."""
    pkg = files("bolo.shop")
    await conn.execute(pkg.joinpath("schema.sql").read_text())
    cur = await conn.execute("select count(*) as n from products")
    row = await cur.fetchone()
    if row and row["n"] == 0:
        items = json.loads(pkg.joinpath("catalog.json").read_text())
        for it in items:
            it["search_terms"] = " ".join([it["name"], it["brand"] or "", *it["aliases"]]).lower()
        async with conn.cursor() as c:
            await c.executemany(
                "insert into products"
                " (name, brand, category, size, price_paise, aliases, search_terms)"
                " values (%(name)s, %(brand)s, %(category)s, %(size)s, %(price_paise)s,"
                " %(aliases)s, %(search_terms)s)",
                items,
            )
    await conn.commit()


async def drop_all(conn: AsyncConnection[Any]) -> None:
    """Drops every shop table, deleting all data. For tests and the eval only."""
    await conn.execute(
        "drop table if exists messages, calls, turn_traces, order_items, orders, "
        "customers, products cascade"
    )
