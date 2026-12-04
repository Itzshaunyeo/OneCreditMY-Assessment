import hashlib
import random
from collections.abc import Sequence

from psycopg import AsyncConnection

from recommender.config import PROJECT_ROOT
from recommender.consumer import handle_message
from recommender.store import Outcome, create_tables
from tests.conftest import CountingEmbedder, Run

# --- Helpers: replay messages and read back the database ---

FEED_LINES = (PROJECT_ROOT / "data" / "feed.jsonl").read_text(encoding="utf-8").splitlines()


async def replay(conn: AsyncConnection, lines: Sequence[str], embedder: CountingEmbedder) -> list[str]:
    outcomes = []
    for line in lines:
        message_id = hashlib.sha256(line.encode()).hexdigest()
        result = await handle_message(conn, line.encode(), message_id, embedder)
        outcomes.append(result.outcome)
    return outcomes


async def snapshot(conn: AsyncConnection) -> list[tuple]:
    cursor = await conn.execute(
        "SELECT registration_number, company_name, nature_of_business, state, industry, data_updated_at,"
        " struck_off_at, embedding_key, embedding_source FROM companies ORDER BY registration_number"
    )
    return await cursor.fetchall()


async def scalar(conn: AsyncConnection, sql: str) -> object:
    cursor = await conn.execute(sql)  # type: ignore[arg-type]
    row = await cursor.fetchone()
    assert row is not None
    return row[0]


# --- Replaying the real feed ---

def test_replaying_the_feed_stores_every_company_once(run_in_schema: Run) -> None:
    embedder = CountingEmbedder()

    async def scenario(conn: AsyncConnection) -> None:
        await create_tables(conn)
        await replay(conn, FEED_LINES, embedder)
        assert await scalar(conn, "SELECT count(*) FROM companies") == 2000
        assert await scalar(conn, "SELECT count(*) FROM companies WHERE struck_off_at IS NOT NULL") == 8
        assert await scalar(conn, "SELECT sum(times_seen) FROM rejected_events") == 37
        assert await scalar(
            conn,
            "SELECT count(*) FROM companies WHERE embedding IS NULL"
            " AND (nature_of_business IS NOT NULL OR industry IS NOT NULL)",
        ) == 0

    run_in_schema(scenario)
    assert len(embedder.texts) == len(set(embedder.texts))
    assert len(embedder.texts) < 250


def test_replaying_the_feed_twice_changes_nothing_and_embeds_nothing(run_in_schema: Run) -> None:
    async def scenario(conn: AsyncConnection) -> None:
        await create_tables(conn)
        await replay(conn, FEED_LINES, CountingEmbedder())
        before = await snapshot(conn)
        second = CountingEmbedder()
        outcomes = await replay(conn, FEED_LINES, second)
        assert set(outcomes) <= {Outcome.STALE, Outcome.REJECTED}
        assert second.texts == []
        assert await snapshot(conn) == before

    run_in_schema(scenario)


def test_message_order_does_not_change_the_result(run_in_schema: Run) -> None:
    shuffled = FEED_LINES.copy()
    random.Random(42).shuffle(shuffled)

    async def scenario(conn: AsyncConnection) -> None:
        await create_tables(conn)
        await replay(conn, FEED_LINES, CountingEmbedder())
        in_order = await snapshot(conn)
        await conn.execute("TRUNCATE companies, embeddings, rejected_events")
        await replay(conn, shuffled, CountingEmbedder())
        assert await snapshot(conn) == in_order

    run_in_schema(scenario)


# --- Ordering edge cases ---

def test_latest_update_wins_even_when_it_arrives_first(run_in_schema: Run) -> None:
    older = (
        '{"type": "company-upserted", "registrationNumber": "SYN-009999", "updatedAt": "2026-08-14T09:00:00+08:00",'
        ' "data": {"companyName": "Old Name", "natureOfBusiness": "Bakery", "state": "Perak", "industry": "Retail"}}'
    )
    newer = (
        '{"type": "company-upserted", "registrationNumber": "SYN-009999", "updatedAt": "2026-08-14T10:00:00+08:00",'
        ' "data": {"companyName": "New Name", "natureOfBusiness": "Cafe", "state": "Johor", "industry": "F&B"}}'
    )
    embedder = CountingEmbedder()

    async def scenario(conn: AsyncConnection) -> None:
        await create_tables(conn)
        assert await replay(conn, [newer, older], embedder) == [Outcome.CREATED, Outcome.STALE]
        assert await scalar(conn, "SELECT company_name FROM companies") == "New Name"

    run_in_schema(scenario)
    assert embedder.texts == ["Cafe"]


def test_late_upsert_does_not_revive_a_struck_off_company(run_in_schema: Run) -> None:
    upsert = (
        '{"type": "company-upserted", "registrationNumber": "SYN-009998", "updatedAt": "2026-08-14T09:00:00+08:00",'
        ' "data": {"companyName": "Gone Sdn. Bhd.", "natureOfBusiness": "Bakery", "state": "Perak", "industry": null}}'
    )
    strike = '{"type": "company-struck-off", "registrationNumber": "SYN-009998", "updatedAt": "2026-08-14T12:00:00Z"}'

    async def scenario(conn: AsyncConnection) -> None:
        await create_tables(conn)
        await replay(conn, [strike, upsert], CountingEmbedder())
        row = await (await conn.execute("SELECT company_name, struck_off_at IS NOT NULL FROM companies")).fetchone()
        assert row == ("Gone Sdn. Bhd.", True)

    run_in_schema(scenario)
