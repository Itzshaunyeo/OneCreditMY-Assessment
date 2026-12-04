from dataclasses import dataclass

from psycopg import AsyncConnection
from psycopg.rows import class_row

# --- Settings: how many nearest companies to consider before breaking ties ---

CANDIDATES = 100


# --- Result types ---

@dataclass(frozen=True)
class Company:
    registration_number: str
    company_name: str | None
    nature_of_business: str | None
    industry: str | None
    state: str | None
    is_struck_off: bool
    embedding: str | None


@dataclass(frozen=True)
class SimilarCompany:
    registration_number: str
    company_name: str
    industry: str | None
    state: str | None
    similarity: float


# --- Queries: look up a company, find its most similar companies ---

async def get_company(conn: AsyncConnection, registration_number: str) -> Company | None:
    async with conn.cursor(row_factory=class_row(Company)) as cursor:
        await cursor.execute(
            """
            SELECT registration_number, company_name, nature_of_business, industry, state,
                   struck_off_at IS NOT NULL AS is_struck_off,
                   embedding::text AS embedding
            FROM companies
            WHERE registration_number = %s
            """,
            (registration_number,),
        )
        return await cursor.fetchone()


async def find_similar(conn: AsyncConnection, company: Company, limit: int) -> list[SimilarCompany]:
    if company.embedding is None:
        return []

    async with conn.transaction():
        await conn.execute(f"SET LOCAL hnsw.ef_search = {CANDIDATES}")
        await conn.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")

        async with conn.cursor(row_factory=class_row(SimilarCompany)) as cursor:
            await cursor.execute(
                """
                -- Step 1: nearest companies by meaning (HNSW index)
                WITH nearest AS (
                    SELECT registration_number, company_name, industry, state,
                           embedding <=> %(vector)s::vector AS distance
                    FROM companies
                    WHERE struck_off_at IS NULL
                      AND company_name IS NOT NULL
                      AND registration_number <> %(registration_number)s
                    ORDER BY embedding <=> %(vector)s::vector
                    LIMIT %(candidates)s
                )
                -- Step 2: sort them and break ties (same state, then same industry)
                SELECT registration_number, company_name, industry, state,
                       round((1 - distance)::numeric, 4)::float AS similarity
                FROM nearest
                WHERE distance IS NOT NULL
                ORDER BY
                    round(distance::numeric, 4),
                    (state IS NOT DISTINCT FROM %(state)s) DESC,
                    (industry IS NOT DISTINCT FROM %(industry)s) DESC,
                    registration_number
                LIMIT %(limit)s
                """,
                {
                    "vector": company.embedding,
                    "registration_number": company.registration_number,
                    "state": company.state,
                    "industry": company.industry,
                    "candidates": CANDIDATES,
                    "limit": limit,
                },
            )
            return await cursor.fetchall()
