import os
from collections.abc import AsyncIterator

import httpx
import psycopg
import pytest

from bolo.shop.app import create_app

DB_URL = os.environ.get("BOLO_TEST_DATABASE_URL")
TOKEN = "test-token"


@pytest.fixture
async def shop() -> AsyncIterator[httpx.AsyncClient]:
    """Shop API on a freshly reset database (tables dropped, schema and seed reapplied)."""
    if not DB_URL:
        pytest.skip("set BOLO_TEST_DATABASE_URL to run database tests")
    async with await psycopg.AsyncConnection.connect(DB_URL, autocommit=True) as c:
        await c.execute(
            "drop table if exists turn_traces, order_items, orders, customers, products cascade"
        )
    app = create_app(DB_URL, api_token=TOKEN)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        headers = {"Authorization": f"Bearer {TOKEN}"}
        async with httpx.AsyncClient(
            transport=transport, base_url="http://shop", headers=headers
        ) as client:
            yield client
