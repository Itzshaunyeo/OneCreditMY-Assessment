"""The database side of the service: look up a company, and find the companies most similar to it.

NOTE TO SELF - how "most similar" works:
- Every company has a vector (see embedding.py). Similar businesses have vectors pointing in similar directions.
- pgvector's `<=>` operator gives the COSINE DISTANCE between two vectors: 0 = same meaning, 2 = opposite.
  We show `similarity = 1 - distance`, so 1.0 means "exactly the same description".
- The HNSW index (schema.sql) lets Postgres find the nearest vectors without comparing against every company.

Ties: many companies share the exact same description, so they're equally similar. Among those we show companies in
the same state first, then the same industry, then by registration number, so the order never changes between page
loads. To be able to reorder ties, we first take the 100 nearest companies, then sort those.
"""

from dataclasses import dataclass

from psycopg import AsyncConnection
from psycopg.rows import class_row

# How many nearest companies to look at before sorting out ties. Must be bigger than the largest group of companies
# that share one description (59 in the current feed), or some tied companies would never be considered.
CANDIDATES = 100


@dataclass(frozen=True)
class Company:
    """A company as the portal shows it at the top of its page."""

    registration_number: str
    company_name: str | None  # None only for a struck-off company we never got details for
    nature_of_business: str | None
    industry: str | None
    state: str | None
    is_struck_off: bool
    embedding: str | None  # the vector as text, e.g. "[0.1,0.2,...]"; None if the company has no vector


@dataclass(frozen=True)
class SimilarCompany:
    """One "Similar companies" card."""

    registration_number: str
    company_name: str
    industry: str | None
    state: str | None
    similarity: float  # 1.0 = same description; lower = less alike


async def get_company(conn: AsyncConnection, registration_number: str) -> Company | None:
    """Read one company, or None if we've never seen it."""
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
    """The `limit` companies most similar to `company`, most similar first. Empty if the company has no vector."""
    if company.embedding is None:
        return []

    async with conn.transaction():
        # Settings for this query only (SET LOCAL lasts until the transaction ends):
        # - ef_search: how many candidates the index search keeps; must be at least CANDIDATES.
        # - iterative_scan: if the WHERE clause filters some results out, keep searching instead of returning fewer.
        await conn.execute(f"SET LOCAL hnsw.ef_search = {CANDIDATES}")
        await conn.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")

        async with conn.cursor(row_factory=class_row(SimilarCompany)) as cursor:
            await cursor.execute(
                """
                -- Step 1: the nearest companies by meaning, using the HNSW index.
                -- The first two WHERE conditions must match the index's own WHERE clause (schema.sql).
                WITH nearest AS (
                    SELECT registration_number, company_name, industry, state,
                           embedding <=> %(vector)s::vector AS distance
                    FROM companies
                    WHERE struck_off_at IS NULL
                      AND company_name IS NOT NULL
                      AND registration_number <> %(registration_number)s   -- not the company itself
                    ORDER BY embedding <=> %(vector)s::vector
                    LIMIT %(candidates)s
                )
                -- Step 2: put them in order, sorting out ties.
                SELECT registration_number, company_name, industry, state,
                       round((1 - distance)::numeric, 4)::float AS similarity
                FROM nearest
                WHERE distance IS NOT NULL
                ORDER BY
                    round(distance::numeric, 4),                         -- most similar first (rounded, so tiny
                                                                         -- float differences count as a tie)
                    (state IS NOT DISTINCT FROM %(state)s) DESC,         -- then same state
                    (industry IS NOT DISTINCT FROM %(industry)s) DESC,   -- then same industry
                    registration_number                                  -- then a fixed order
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
