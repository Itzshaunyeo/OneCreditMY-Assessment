"""Reads messages from the `company-events` queue and saves them to Postgres.

Run it with:  uv run python -m recommender.consumer     (stop with Ctrl+C)

NOTE TO SELF - what happens to each message:
    1. events.py cleans it up (or says it's unusable)
    2. store.py saves it: company details, a strike-off, or a rejected message
    3. only after the save is committed do we "ack" the message (tell RabbitMQ we're done with it)

Because of step 3, if the consumer crashes halfway, RabbitMQ simply delivers the message again. That's safe, because
saving the same message twice changes nothing (see "latest wins" in store.py).
"""

import asyncio
import logging
from collections import Counter

import aio_pika
from aio_pika.abc import AbstractIncomingMessage
from psycopg import AsyncConnection, OperationalError

from recommender.config import QUEUE, Settings, loop_factory
from recommender.embedding import Embedder, FastEmbedder
from recommender.events import CompanyUpserted, InvalidEvent, parse_event
from recommender.store import Result, create_tables, save_rejected, save_struck_off, save_upsert

log = logging.getLogger("recommender.consumer")


async def handle_message(conn: AsyncConnection, body: bytes, message_id: str | None, embedder: Embedder) -> Result:
    """Clean one message and save it. This is the whole job of the consumer; the rest of this file is plumbing."""
    try:
        event = parse_event(body)
    except InvalidEvent as error:
        log.warning("rejected message %s: %s", message_id, error)
        return await save_rejected(conn, body, message_id, error)

    if isinstance(event, CompanyUpserted):
        return await save_upsert(conn, event, message_id, embedder)
    return await save_struck_off(conn, event)


class Consumer:
    def __init__(self, settings: Settings, embedder: Embedder) -> None:
        self.settings = settings
        self.embedder = embedder
        self.db: AsyncConnection | None = None
        self.counts: Counter[str] = Counter()  # how many messages ended up created / updated / stale / ...

    async def run(self) -> None:
        # Load the model now rather than on the first message, so a missing model fails straight away.
        log.info("loading embedding model %s", self.embedder.model_name)
        await asyncio.to_thread(self.embedder.embed, ["warm-up"])

        self.db = await self.connect_to_postgres()
        await create_tables(self.db)

        # connect_robust: if RabbitMQ restarts, aio-pika reconnects by itself.
        rabbit = await aio_pika.connect_robust(self.settings.rabbitmq_url)
        async with rabbit:
            channel = await rabbit.channel()
            await channel.set_qos(prefetch_count=self.settings.prefetch)
            # Declare the queue exactly as the registry team does (durable, no extra arguments).
            # If the settings didn't match, RabbitMQ would refuse the connection.
            queue = await channel.declare_queue(QUEUE, durable=True)
            log.info("waiting for messages on %s", QUEUE)

            progress = asyncio.create_task(self.log_progress())
            try:
                async with queue.iterator() as messages:
                    async for message in messages:
                        await self.process(message)
            finally:
                progress.cancel()
                await self.db.close()

    async def process(self, message: AbstractIncomingMessage) -> None:
        try:
            result = await handle_message(self.db, message.body, message.message_id, self.embedder)
        except OperationalError as error:
            # Postgres is unreachable. Put the message back on the queue, reconnect, and carry on.
            log.error("database error, putting message %s back on the queue: %s", message.message_id, error)
            await message.nack(requeue=True)
            await self.db.close()
            self.db = await self.connect_to_postgres()
            return
        except Exception as error:
            # A bug in our code, not bad data. Keep the message in rejected_events so it isn't lost, and move on,
            # instead of retrying it forever and blocking the queue.
            log.exception("unexpected error on message %s", message.message_id)
            result = await save_rejected(
                self.db, message.body, message.message_id, InvalidEvent("processing_error", repr(error))
            )

        await message.ack()  # only now is the message removed from the queue
        self.counts[result.outcome] += 1
        if result.embedded:
            self.counts["model_calls"] += 1

    async def connect_to_postgres(self) -> AsyncConnection:
        """Keep trying until Postgres answers, waiting a little longer each time (1s, 2s, 5s, 10s, then 30s)."""
        waits = [1, 2, 5, 10, 30]
        attempt = 0
        while True:
            try:
                return await AsyncConnection.connect(self.settings.database_url, autocommit=True)
            except OperationalError as error:
                wait = waits[min(attempt, len(waits) - 1)]
                log.warning("can't reach Postgres (%s); trying again in %ss", error, wait)
                await asyncio.sleep(wait)
                attempt += 1

    async def log_progress(self) -> None:
        """Every 5 seconds, print the running totals, but only if something new happened."""
        last_total = 0
        while True:
            await asyncio.sleep(5)
            total = self.counts.total()
            if total != last_total:
                log.info("so far: %s", dict(self.counts))
                last_total = total


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("aio_pika").setLevel(logging.WARNING)  # these libraries are chatty at INFO
    logging.getLogger("aiormq").setLevel(logging.WARNING)

    settings = Settings.from_env()
    consumer = Consumer(settings, FastEmbedder(settings.model_cache_dir))
    try:
        asyncio.run(consumer.run(), loop_factory=loop_factory())
    except KeyboardInterrupt:
        log.info("stopped")


if __name__ == "__main__":
    main()
