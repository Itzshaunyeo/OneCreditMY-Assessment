"""Saves events to Postgres.

NOTE TO SELF - the three rules that make this safe, whatever order messages arrive in:

1. LATEST WINS. Each company row remembers the `updatedAt` of the message its details came from. A new message only
   replaces the details if it's newer. So duplicates and late, older messages change nothing.
   (If two messages ever have the exact same `updatedAt`, the bigger message_id wins, so every consumer agrees.)

2. STRUCK-OFF STAYS HIDDEN. A strike-off sets `struck_off_at`, which hides the company from recommendations. An
   older update arriving late can fill in details but can't un-hide it. Only a newer update can (the company was
   registered again).

3. ONE COMPANY AT A TIME. Each message is saved inside a transaction that first takes a lock on the registration
   number. If two consumers get messages for the same company, the second one waits for the first to finish.

And the efficiency rule: EMBED ONLY WHEN NEEDED. We skip stale messages before embedding, reuse the company's current
vector if its text hasn't changed, and reuse a vector from the `embeddings` table if another company has the exact
same text. Only a brand-new text goes to the model.
"""

import asyncio
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from psycopg import AsyncConnection
from psycopg.rows import class_row

from recommender.embedding import Embedder, cache_key, text_to_embed
from recommender.events import CompanyStruckOff, CompanyUpserted, InvalidEvent

SCHEMA_FILE = Path(__file__).with_name("schema.sql")


class Outcome:
    """What happened to a message. Used for logging and in the tests."""

    CREATED = "created"  # first time we've seen this company
    UPDATED = "updated"  # newer details replaced older ones
    STALE = "stale"  # older than (or same as) what we have: nothing changed
    STRUCK_OFF = "struck_off"  # company is now hidden
    REJECTED = "rejected"  # unusable message, saved to rejected_events


@dataclass(frozen=True)
class Result:
    outcome: str  # one of the Outcome values
    embedded: bool = False  # True if we had to call the embedding model for this message


@dataclass(frozen=True)
class StoredCompany:
    """The columns of an existing company row that we need to decide what a new message does."""

    data_updated_at: datetime | None  # updatedAt of the message the details came from
    data_message_id: str | None
    struck_off_at: datetime | None
    embedding_key: str | None  # fingerprint of the text the current vector was made from


# ---------------------------------------------------------------------------------------------------------------------
# The rules, as small functions with no database code, so they're easy to read and to test.
# ---------------------------------------------------------------------------------------------------------------------


def is_newer(stored: StoredCompany | None, event: CompanyUpserted, message_id: str | None) -> bool:
    """Rule 1: should this upsert replace what we have?"""
    if stored is None or stored.data_updated_at is None:
        return True  # nothing stored yet
    # Compare timestamps first; only if they're equal does the message_id decide. ("" stands in for a missing id.)
    return (event.updated_at, message_id or "") > (stored.data_updated_at, stored.data_message_id or "")


def struck_off_after_update(stored: StoredCompany | None, event: CompanyUpserted) -> datetime | None:
    """Rule 2: after applying this upsert, is the company still struck off? Returns the strike-off time, or None."""
    if stored is None or stored.struck_off_at is None:
        return None  # wasn't struck off
    if event.updated_at > stored.struck_off_at:
        return None  # this update is newer than the strike-off: the company is back
    return stored.struck_off_at  # this update is older: keep it hidden


def should_strike_off(stored: StoredCompany | None, event: CompanyStruckOff) -> bool:
    """Rule 2, the other way round: should this strike-off hide the company?"""
    if stored is None:
        return True  # never seen it: still record the strike-off, so a late update can't bring it back
    if stored.struck_off_at is not None:
        return False  # already struck off
    if stored.data_updated_at is not None and stored.data_updated_at > event.updated_at:
        return False  # we already have an update from after the strike-off: it was registered again
    return True


# ---------------------------------------------------------------------------------------------------------------------
# Database code.
# ---------------------------------------------------------------------------------------------------------------------


async def create_tables(conn: AsyncConnection) -> None:
    """Run schema.sql. It's safe to run every time the consumer starts (it uses IF NOT EXISTS)."""
    async with conn.transaction():
        # Take a lock first, in case two consumers start at the same moment.
        await conn.execute("SELECT pg_advisory_xact_lock(hashtext('create_tables'))")
        await conn.execute(SCHEMA_FILE.read_text(encoding="utf-8"))  # type: ignore[arg-type]


async def save_upsert(conn: AsyncConnection, event: CompanyUpserted, message_id: str | None, embedder: Embedder) -> Result:
    """Save a company's details, following the rules at the top of this file."""
    async with conn.transaction():
        await lock_company(conn, event.registration_number)  # rule 3
        stored = await get_company(conn, event.registration_number)

        if not is_newer(stored, event, message_id):  # rule 1
            return Result(Outcome.STALE)  # stops here: no embedding, no write

        # Work out the vector. Only call the model if this text is brand new to us.
        embedded = False
        text = text_to_embed(event)
        key = cache_key(embedder.model_name, text.text) if text else None
        if text and key != (stored.embedding_key if stored else None):  # the text changed (or it's a new company)
            embedded = await make_sure_embedding_exists(conn, key, text.text, embedder)

        # Insert the company, or update it if it already exists. The vector is copied from the embeddings table.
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
                "struck_off_at": struck_off_after_update(stored, event),  # rule 2
                "key": key,
                "source": text.source if text else None,
            },
        )
    return Result(Outcome.CREATED if stored is None else Outcome.UPDATED, embedded)


async def save_struck_off(conn: AsyncConnection, event: CompanyStruckOff) -> Result:
    """Hide a company from recommendations, following rule 2."""
    async with conn.transaction():
        await lock_company(conn, event.registration_number)  # rule 3
        stored = await get_company(conn, event.registration_number)
        if not should_strike_off(stored, event):
            return Result(Outcome.STALE)
        # If the company doesn't exist yet, this creates an empty row that only records the strike-off.
        await conn.execute(
            """
            INSERT INTO companies (registration_number, struck_off_at) VALUES (%s, %s)
            ON CONFLICT (registration_number) DO UPDATE SET struck_off_at = EXCLUDED.struck_off_at, last_changed_at = now()
            """,
            (event.registration_number, event.updated_at),
        )
    return Result(Outcome.STRUCK_OFF)


async def save_rejected(conn: AsyncConnection, body: bytes, message_id: str | None, error: InvalidEvent) -> Result:
    """Keep an unusable message, with the reason, so it isn't lost. If it's redelivered, just count it again."""
    await conn.execute(
        """
        INSERT INTO rejected_events (message_id, reason, detail, body) VALUES (%s, %s, %s, %s)
        ON CONFLICT (message_id) DO UPDATE SET times_seen = rejected_events.times_seen + 1, last_seen_at = now()
        """,
        (message_id, error.reason, error.detail[:1000], body.decode("utf-8", errors="replace")),
    )
    return Result(Outcome.REJECTED)


async def lock_company(conn: AsyncConnection, registration_number: str) -> None:
    """Rule 3: lock this registration number until the transaction ends.

    We use an "advisory lock" (a lock on any value we choose) instead of locking the row, because the row may not
    exist yet for a new company.
    """
    await conn.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (registration_number,))


async def get_company(conn: AsyncConnection, registration_number: str) -> StoredCompany | None:
    """Read the stored company, or None if we've never seen it."""
    async with conn.cursor(row_factory=class_row(StoredCompany)) as cursor:
        await cursor.execute(
            "SELECT data_updated_at, data_message_id, struck_off_at, embedding_key"
            " FROM companies WHERE registration_number = %s",
            (registration_number,),
        )
        return await cursor.fetchone()


async def make_sure_embedding_exists(conn: AsyncConnection, key: str, text: str, embedder: Embedder) -> bool:
    """Make sure the embeddings table has a vector for this text. Returns True if we had to call the model."""
    cursor = await conn.execute("SELECT 1 FROM embeddings WHERE cache_key = %s", (key,))
    if await cursor.fetchone():
        return False  # another company already has this exact text: reuse its vector

    # The model uses the CPU heavily. Running it in a separate thread keeps the RabbitMQ connection responsive.
    [vector] = await asyncio.to_thread(embedder.embed, [text])
    await conn.execute(
        # ON CONFLICT DO NOTHING: another consumer may have saved the same text a moment ago, which is fine.
        "INSERT INTO embeddings (cache_key, model, input_text, embedding) VALUES (%s, %s, %s, %s::vector)"
        " ON CONFLICT (cache_key) DO NOTHING",
        (key, embedder.model_name, text, to_pgvector_text(vector)),
    )
    return True


def to_pgvector_text(vector: list[float]) -> str:
    """pgvector accepts vectors written as text, e.g. '[0.1,0.2,0.3]'."""
    return "[" + ",".join(str(x) for x in vector) + "]"
