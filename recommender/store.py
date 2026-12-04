import asyncio
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from psycopg import AsyncConnection
from psycopg.rows import class_row

from recommender.embedding import Embedder, cache_key, text_to_embed
from recommender.events import CompanyStruckOff, CompanyUpserted, InvalidEvent

# --- Schema file and result types ---

SCHEMA_FILE = Path(__file__).with_name("schema.sql")


class Outcome:
    CREATED = "created"
    UPDATED = "updated"
    STALE = "stale"
    STRUCK_OFF = "struck_off"
    REJECTED = "rejected"


@dataclass(frozen=True)
class Result:
    outcome: str
    embedded: bool = False


@dataclass(frozen=True)
class StoredCompany:
    data_updated_at: datetime | None
    data_message_id: str | None
    struck_off_at: datetime | None
    embedding_key: str | None


# --- Ordering rules: latest wins, strike-offs stay hidden (no database code) ---

def is_newer(stored: StoredCompany | None, event: CompanyUpserted, message_id: str | None) -> bool:
    if stored is None or stored.data_updated_at is None:
        return True
    return (event.updated_at, message_id or "") > (stored.data_updated_at, stored.data_message_id or "")


def struck_off_after_update(stored: StoredCompany | None, event: CompanyUpserted) -> datetime | None:
    if stored is None or stored.struck_off_at is None:
        return None
    if event.updated_at > stored.struck_off_at:
        return None
    return stored.struck_off_at


def should_strike_off(stored: StoredCompany | None, event: CompanyStruckOff) -> bool:
    if stored is None:
        return True
    if stored.struck_off_at is not None:
        return False
    if stored.data_updated_at is not None and stored.data_updated_at > event.updated_at:
        return False
    return True


# --- Saving events: upserts, strike-offs and rejected messages ---

async def create_tables(conn: AsyncConnection) -> None:
    async with conn.transaction():
        await conn.execute("SELECT pg_advisory_xact_lock(hashtext('create_tables'))")
        await conn.execute(SCHEMA_FILE.read_text(encoding="utf-8"))  # type: ignore[arg-type]


async def save_upsert(conn: AsyncConnection, event: CompanyUpserted, message_id: str | None, embedder: Embedder) -> Result:
    async with conn.transaction():
        await lock_company(conn, event.registration_number)
        stored = await get_company(conn, event.registration_number)

        if not is_newer(stored, event, message_id):
            return Result(Outcome.STALE)

        embedded = False
        text = text_to_embed(event)
        key = cache_key(embedder.model_name, text.text) if text else None
        if text and key != (stored.embedding_key if stored else None):
            embedded = await make_sure_embedding_exists(conn, key, text.text, embedder)

        await conn.execute(
            """
            INSERT INTO companies (
                registration_number, company_name, nature_of_business, state, industry,
                data_updated_at, data_message_id, struck_off_at, embedding, embedding_key, embedding_source
            ) VALUES (
                %(registration_number)s, %(company_name)s, %(nature_of_business)s, %(state)s, %(industry)s,
                %(updated_at)s, %(message_id)s, %(struck_off_at)s,
                (SELECT embedding FROM embeddings WHERE cache_key = %(key)s),
                %(key)s, %(source)s
            )
            ON CONFLICT (registration_number) DO UPDATE SET
                company_name       = EXCLUDED.company_name,
                nature_of_business = EXCLUDED.nature_of_business,
                state              = EXCLUDED.state,
                industry           = EXCLUDED.industry,
                data_updated_at    = EXCLUDED.data_updated_at,
                data_message_id    = EXCLUDED.data_message_id,
                struck_off_at      = EXCLUDED.struck_off_at,
                embedding          = EXCLUDED.embedding,
                embedding_key      = EXCLUDED.embedding_key,
                embedding_source   = EXCLUDED.embedding_source,
                last_changed_at    = now()
            """,
            {
                "registration_number": event.registration_number,
                "company_name": event.company_name,
                "nature_of_business": event.nature_of_business,
                "state": event.state,
                "industry": event.industry,
                "updated_at": event.updated_at,
                "message_id": message_id,
                "struck_off_at": struck_off_after_update(stored, event),
                "key": key,
                "source": text.source if text else None,
            },
        )
    return Result(Outcome.CREATED if stored is None else Outcome.UPDATED, embedded)


async def save_struck_off(conn: AsyncConnection, event: CompanyStruckOff) -> Result:
    async with conn.transaction():
        await lock_company(conn, event.registration_number)
        stored = await get_company(conn, event.registration_number)
        if not should_strike_off(stored, event):
            return Result(Outcome.STALE)
        await conn.execute(
            """
            INSERT INTO companies (registration_number, struck_off_at) VALUES (%s, %s)
            ON CONFLICT (registration_number) DO UPDATE SET struck_off_at = EXCLUDED.struck_off_at, last_changed_at = now()
            """,
            (event.registration_number, event.updated_at),
        )
    return Result(Outcome.STRUCK_OFF)


async def save_rejected(conn: AsyncConnection, body: bytes, message_id: str | None, error: InvalidEvent) -> Result:
    await conn.execute(
        """
        INSERT INTO rejected_events (message_id, reason, detail, body) VALUES (%s, %s, %s, %s)
        ON CONFLICT (message_id) DO UPDATE SET times_seen = rejected_events.times_seen + 1, last_seen_at = now()
        """,
        (message_id, error.reason, error.detail[:1000], body.decode("utf-8", errors="replace")),
    )
    return Result(Outcome.REJECTED)


# --- Database helpers: locking, reading a company, reusing embeddings ---

async def lock_company(conn: AsyncConnection, registration_number: str) -> None:
    await conn.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (registration_number,))


async def get_company(conn: AsyncConnection, registration_number: str) -> StoredCompany | None:
    async with conn.cursor(row_factory=class_row(StoredCompany)) as cursor:
        await cursor.execute(
            "SELECT data_updated_at, data_message_id, struck_off_at, embedding_key"
            " FROM companies WHERE registration_number = %s",
            (registration_number,),
        )
        return await cursor.fetchone()


async def make_sure_embedding_exists(conn: AsyncConnection, key: str, text: str, embedder: Embedder) -> bool:
    cursor = await conn.execute("SELECT 1 FROM embeddings WHERE cache_key = %s", (key,))
    if await cursor.fetchone():
        return False

    [vector] = await asyncio.to_thread(embedder.embed, [text])
    await conn.execute(
        "INSERT INTO embeddings (cache_key, model, input_text, embedding) VALUES (%s, %s, %s, %s::vector)"
        " ON CONFLICT (cache_key) DO NOTHING",
        (key, embedder.model_name, text, to_pgvector_text(vector)),
    )
    return True


def to_pgvector_text(vector: list[float]) -> str:
    return "[" + ",".join(str(x) for x in vector) + "]"
