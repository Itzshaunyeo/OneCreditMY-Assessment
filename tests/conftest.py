import asyncio
import hashlib
import uuid
from collections.abc import Awaitable, Callable, Iterator, Sequence

import numpy as np
import psycopg
import pytest
from psycopg import AsyncConnection

from recommender.config import Settings, loop_factory


# --- Fake model: fast, repeatable vectors, and it counts model calls ---

class CountingEmbedder:
    model_name = "test-model"
    dimensions = 384

    def __init__(self) -> None:
        self.texts: list[str] = []

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        self.texts.extend(texts)
        vectors = []
        for text in texts:
            seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:8])
            vector = np.random.default_rng(seed).normal(size=self.dimensions)
            vectors.append((vector / np.linalg.norm(vector)).tolist())
        return vectors


# --- Database fixture: a throwaway schema per test, skipped if Postgres is down ---

type Run = Callable[[Callable[[AsyncConnection], Awaitable[object]]], object]


@pytest.fixture
def run_in_schema() -> Iterator[Run]:
    url = Settings.from_env().database_url
    try:
        psycopg.connect(url, connect_timeout=2).close()
    except psycopg.OperationalError:
        pytest.skip("Postgres isn't running; start it with `just up`")
    schema = f"test_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(url, autocommit=True) as admin:
        admin.execute("CREATE EXTENSION IF NOT EXISTS vector")
        admin.execute(f"CREATE SCHEMA {schema}")

    def run(fn: Callable[[AsyncConnection], Awaitable[object]]) -> object:
        async def main() -> object:
            async with await AsyncConnection.connect(
                url, autocommit=True, options=f"-c search_path={schema},public"
            ) as conn:
                return await fn(conn)

        return asyncio.run(main(), loop_factory=loop_factory())

    try:
        yield run
    finally:
        with psycopg.connect(url, autocommit=True) as admin:
            admin.execute(f"DROP SCHEMA {schema} CASCADE")
