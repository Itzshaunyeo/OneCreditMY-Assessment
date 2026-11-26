"""Tests for the similarity query (similarity.py) against a real Postgres with pgvector.

NOTE TO SELF: needs `just up`; skipped otherwise. Instead of real embeddings, each company gets a hand-made vector, so
we know exactly which companies are "closer" and can check the order, the tie-breaking and the exclusions.
"""

import math

from psycopg import AsyncConnection

from recommender.similarity import find_similar, get_company
from recommender.store import create_tables, to_pgvector_text
from tests.conftest import Run


def vector(x: float, y: float) -> str:
    """A 384-number unit vector pointing in direction (x, y). Same direction = same meaning."""
    length = math.hypot(x, y)
    return to_pgvector_text([x / length, y / length] + [0.0] * 382)


SAME = vector(1, 0)  # exactly the target's meaning
CLOSE = vector(0.9, 0.1)  # nearly the same
FAR = vector(0, 1)  # unrelated

COMPANIES = [
    # registration, name, industry, state, struck off?, vector
    ("SYN-000001", "Target Cafe", "Food & Beverage", "Selangor", False, SAME),
    ("SYN-000002", "Johor Retail Twin", "Retail", "Johor", False, SAME),
    ("SYN-000003", "Selangor Twin", "Retail", "Selangor", False, SAME),
    ("SYN-000004", "Johor F&B Twin", "Food & Beverage", "Johor", False, SAME),
    ("SYN-000005", "Close Cousin", "Retail", "Perak", False, CLOSE),
    ("SYN-000006", "Unrelated", "Retail", "Perak", False, FAR),
    ("SYN-000007", "Struck Off Twin", "Food & Beverage", "Selangor", True, SAME),
    ("SYN-000008", "No Vector", None, "Selangor", False, None),
]


async def load(conn: AsyncConnection) -> None:
    await create_tables(conn)
    for number, name, industry, state, struck_off, vec in COMPANIES:
        await conn.execute(
            "INSERT INTO companies (registration_number, company_name, industry, state, struck_off_at, embedding)"
            " VALUES (%s, %s, %s, %s, CASE WHEN %s THEN now() END, %s::vector)",
            (number, name, industry, state, struck_off, vec),
        )


async def similar_numbers(conn: AsyncConnection, registration_number: str, limit: int = 10) -> list[str]:
    company = await get_company(conn, registration_number)
    assert company is not None
    return [s.registration_number for s in await find_similar(conn, company, limit)]


def test_orders_by_meaning_then_state_then_industry(run_in_schema: Run) -> None:
    async def scenario(conn: AsyncConnection) -> None:
        await load(conn)
        assert await similar_numbers(conn, "SYN-000001") == [
            "SYN-000003",  # same meaning, same state (Selangor)
            "SYN-000004",  # same meaning, other state, same industry
            "SYN-000002",  # same meaning, other state, other industry
            "SYN-000005",  # close meaning
            "SYN-000006",  # unrelated: last
        ]
        # Never included: the company itself, the struck-off twin, and the company with no vector.

    run_in_schema(scenario)


def test_respects_the_limit(run_in_schema: Run) -> None:
    async def scenario(conn: AsyncConnection) -> None:
        await load(conn)
        assert await similar_numbers(conn, "SYN-000001", limit=2) == ["SYN-000003", "SYN-000004"]

    run_in_schema(scenario)


def test_similarity_score_is_1_for_the_same_meaning(run_in_schema: Run) -> None:
    async def scenario(conn: AsyncConnection) -> None:
        await load(conn)
        company = await get_company(conn, "SYN-000001")
        assert company is not None
        [first] = await find_similar(conn, company, limit=1)
        assert first.similarity == 1.0

    run_in_schema(scenario)


def test_company_without_a_vector_gets_no_results(run_in_schema: Run) -> None:
    async def scenario(conn: AsyncConnection) -> None:
        await load(conn)
        assert await similar_numbers(conn, "SYN-000008") == []

    run_in_schema(scenario)
