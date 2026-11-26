"""The HTTP service the portal calls to draw a company page and its "Similar companies" panel.

Run it with:  uv run python -m recommender.service     then open http://localhost:8000/docs

NOTE TO SELF - the one endpoint the portal needs:

    GET /companies/{registration_number}/similar?limit=4

    200  {"company": {...details for the top of the page...}, "similar": [{...one card...}, ...]}
         "similar" is empty if the company has no description or industry to compare on.
    404  we've never heard of this company (or the number isn't a valid registration number)
    410  the company has been struck off
    422  `limit` is out of range (1-20)
    503  the database is down; the portal can show the page without the panel and try again later

There's also GET /health, for a load balancer or monitoring to check the service and its database.
"""

import asyncio
import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from psycopg import OperationalError
from psycopg_pool import AsyncConnectionPool, PoolTimeout
from pydantic import BaseModel

from recommender import similarity
from recommender.config import Settings, loop_factory
from recommender.events import InvalidEvent, parse_registration_number

log = logging.getLogger("recommender.service")

DEFAULT_LIMIT = 4  # the mock shows 4 cards
MAX_LIMIT = 20


# ---------------------------------------------------------------------------------------------------------------------
# What the service sends back. FastAPI turns these into JSON and lists them in the /docs page.
# ---------------------------------------------------------------------------------------------------------------------


class CompanyDetails(BaseModel):
    """The company itself: everything at the top of its page."""

    registration_number: str
    company_name: str
    nature_of_business: str | None
    industry: str | None
    state: str | None


class SimilarCompanyCard(BaseModel):
    """One card in the "Similar companies" panel. Clicking it opens /companies/{registration_number}."""

    registration_number: str
    company_name: str
    industry: str | None
    state: str | None
    similarity: float  # 1.0 = same description; the portal doesn't have to show it, but it helps when debugging


class SimilarCompaniesResponse(BaseModel):
    company: CompanyDetails
    similar: list[SimilarCompanyCard]  # most similar first


# ---------------------------------------------------------------------------------------------------------------------
# Database access, behind a small class so the tests can swap in a fake one.
# ---------------------------------------------------------------------------------------------------------------------


class CompanyFinder:
    """Looks things up in Postgres, borrowing a connection from the pool for each lookup."""

    def __init__(self, pool: AsyncConnectionPool) -> None:
        self.pool = pool

    async def get_company(self, registration_number: str) -> similarity.Company | None:
        # timeout: if no connection is free within 2 s, give up (-> 503) rather than keep the page waiting.
        async with self.pool.connection(timeout=2) as conn:
            return await similarity.get_company(conn, registration_number)

    async def find_similar(self, company: similarity.Company, limit: int) -> list[similarity.SimilarCompany]:
        async with self.pool.connection(timeout=2) as conn:
            return await similarity.find_similar(conn, company, limit)

    async def is_database_up(self) -> bool:
        try:
            async with self.pool.connection(timeout=2) as conn:
                await conn.execute("SELECT 1")
            return True
        except (OperationalError, PoolTimeout):
            return False


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Runs once when the service starts (before `yield`) and once when it stops (after)."""
    settings = Settings.from_env()
    pool = AsyncConnectionPool(
        settings.database_url,
        min_size=1,
        max_size=10,
        # autocommit: we only read. statement_timeout: never let one slow query hold a page for more than 2 s.
        kwargs={"autocommit": True, "options": "-c statement_timeout=2000"},
        open=False,
    )
    # wait=False: start even if Postgres isn't up yet. Requests get a 503 until it is, then it just works.
    await pool.open(wait=False)
    app.state.finder = CompanyFinder(pool)
    yield
    await pool.close()


app = FastAPI(title="Similar companies", lifespan=lifespan)


def get_finder(request: Request) -> CompanyFinder:
    """FastAPI calls this for each request to hand the endpoint its CompanyFinder. Tests replace it with a fake."""
    return request.app.state.finder


# ---------------------------------------------------------------------------------------------------------------------
# Endpoints.
# ---------------------------------------------------------------------------------------------------------------------


@app.get(
    "/companies/{registration_number}/similar",
    response_model=SimilarCompaniesResponse,
    responses={404: {"description": "Unknown company"}, 410: {"description": "Company struck off"}},
)
async def similar_companies(
    registration_number: str,
    limit: int = Query(DEFAULT_LIMIT, ge=1, le=MAX_LIMIT, description="How many similar companies to return"),
    finder: CompanyFinder = Depends(get_finder),
) -> SimilarCompaniesResponse:
    # Accept the number the same way the consumer stores it, so " syn-001550" finds SYN-001550.
    try:
        registration_number = parse_registration_number(registration_number)
    except InvalidEvent:
        raise HTTPException(404, "No company with that registration number") from None

    company = await finder.get_company(registration_number)
    if company is None:
        raise HTTPException(404, "No company with that registration number")
    if company.is_struck_off:
        raise HTTPException(410, "This company has been struck off")
    # (A company with no name only exists as a struck-off record, so from here on it always has a name.)

    similar = await finder.find_similar(company, limit)

    return SimilarCompaniesResponse(
        company=CompanyDetails(
            registration_number=company.registration_number,
            company_name=company.company_name or "",
            nature_of_business=company.nature_of_business,
            industry=company.industry,
            state=company.state,
        ),
        similar=[
            SimilarCompanyCard(
                registration_number=s.registration_number,
                company_name=s.company_name,
                industry=s.industry,
                state=s.state,
                similarity=s.similarity,
            )
            for s in similar
        ],
    )


@app.get("/health")
async def health(finder: CompanyFinder = Depends(get_finder)) -> JSONResponse:
    if await finder.is_database_up():
        return JSONResponse({"status": "ok"})
    return JSONResponse({"status": "database unavailable"}, status_code=503)


@app.exception_handler(OperationalError)
@app.exception_handler(PoolTimeout)
async def database_unavailable(request: Request, error: Exception) -> JSONResponse:
    """If Postgres is down or too busy, answer 503 quickly instead of crashing or hanging the page."""
    log.error("database problem on %s: %s", request.url.path, error)
    return JSONResponse({"detail": "Database unavailable, try again shortly"}, status_code=503)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    host = os.environ.get("SERVICE_HOST", "127.0.0.1")
    port = int(os.environ.get("SERVICE_PORT", "8000"))
    server = uvicorn.Server(uvicorn.Config(app, host=host, port=port))
    # Started this way (not `uvicorn recommender.service:app`) so Windows gets the event loop psycopg needs.
    asyncio.run(server.serve(), loop_factory=loop_factory())


if __name__ == "__main__":
    main()
