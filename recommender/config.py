"""Settings, read from environment variables. The defaults match docker-compose.yml, so locally nothing needs setting."""

import asyncio
import os
import sys
from dataclasses import dataclass
from pathlib import Path

QUEUE = "company-events"  # owned by the registry team; we only read from it

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    database_url: str
    rabbitmq_url: str
    prefetch: int  # how many messages RabbitMQ hands us at a time before we ack them
    model_cache_dir: Path  # where the embedding model is downloaded to

    @classmethod
    def from_env(cls) -> "Settings":
        # Same port variables as the README, so `export POSTGRES_PORT=...` works for us too.
        pg_port = os.environ.get("POSTGRES_PORT", "5432")
        mq_port = os.environ.get("RABBITMQ_PORT", "5672")
        return cls(
            database_url=os.environ.get(
                "DATABASE_URL", f"postgresql://postgres:postgres@localhost:{pg_port}/companies"
            ),
            rabbitmq_url=os.environ.get("RABBITMQ_URL", f"amqp://guest:guest@localhost:{mq_port}/"),
            prefetch=int(os.environ.get("CONSUMER_PREFETCH", "50")),
            model_cache_dir=Path(os.environ.get("MODEL_CACHE_DIR", PROJECT_ROOT / ".cache" / "fastembed")),
        )


def loop_factory():
    """Which asyncio event loop to use.

    NOTE TO SELF: the Postgres library (psycopg) can't run async on Windows' default event loop, so on Windows we
    pick the "selector" loop instead. On Mac/Linux the default is fine, so we return None.
    """
    return asyncio.SelectorEventLoop if sys.platform == "win32" else None
