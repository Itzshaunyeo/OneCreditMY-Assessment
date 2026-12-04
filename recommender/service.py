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

# --- Settings: number of cards per panel ---

DEFAULT_LIMIT = 4
MAX_LIMIT = 20


# --- Response shapes: what the portal receives ---

class CompanyDetails(BaseModel):
    registration_number: str
    company_name: str
    nature_of_business: str | None
    industry: str | None
    state: str | None


class SimilarCompanyCard(BaseModel):
    registration_number: str
    company_name: str
    industry: str | None
    state: str | None
    similarity: float


class SimilarCompaniesResponse(BaseModel):
    company: CompanyDetails
    similar: list[SimilarCompanyCard]


# --- Database access: connection pool and lookups ---

class CompanyFinder:
    def __init__(self, pool: AsyncConnectionPool) -> None:
        self.pool = pool

    async def get_company(self, registration_number: str) -> similarity.Company | None:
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
    settings = Settings.from_env()
    pool = AsyncConnectionPool(
        settings.database_url,
        min_size=1,
        max_size=10,
        kwargs={"autocommit": True, "options": "-c statement_timeout=2000"},
        open=False,
    )
    await pool.open(wait=False)
    app.state.finder = CompanyFinder(pool)
    yield
    await pool.close()


app = FastAPI(title="Similar companies", lifespan=lifespan)


def get_finder(request: Request) -> CompanyFinder:
    return request.app.state.finder


# --- Endpoints: similar companies and health check ---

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
    try:
        registration_number = parse_registration_number(registration_number)
    except InvalidEvent:
        raise HTTPException(404, "No company with that registration number") from None

    company = await finder.get_company(registration_number)
    if company is None:
        raise HTTPException(404, "No company with that registration number")
    if company.is_struck_off:
        raise HTTPException(410, "This company has been struck off")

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


# --- Error handling: database down -> 503 ---

@app.exception_handler(OperationalError)
@app.exception_handler(PoolTimeout)
async def database_unavailable(request: Request, error: Exception) -> JSONResponse:
    log.error("database problem on %s: %s", request.url.path, error)
    return JSONResponse({"detail": "Database unavailable, try again shortly"}, status_code=503)


# --- Entry point: uv run python -m recommender.service ---

def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    host = os.environ.get("SERVICE_HOST", "127.0.0.1")
    port = int(os.environ.get("SERVICE_PORT", "8000"))
    server = uvicorn.Server(uvicorn.Config(app, host=host, port=port))
    asyncio.run(server.serve(), loop_factory=loop_factory())


if __name__ == "__main__":
    main()
