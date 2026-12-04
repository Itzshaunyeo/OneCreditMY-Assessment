import asyncio
import os
import sys
from dataclasses import dataclass
from pathlib import Path

# --- Settings: queue name, database and RabbitMQ addresses, model folder ---

QUEUE = "company-events"

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    database_url: str
    rabbitmq_url: str
    prefetch: int
    model_cache_dir: Path

    @classmethod
    def from_env(cls) -> "Settings":
        pg_port = os.environ.get("POSTGRES_PORT", "5432")
        mq_port = os.environ.get("RABBITMQ_PORT", "5672")
        return cls(
            database_url=os.environ.get(
                "DATABASE_URL", f"postgresql://postgres:postgres@127.0.0.1:{pg_port}/companies"
            ),
            rabbitmq_url=os.environ.get("RABBITMQ_URL", f"amqp://guest:guest@127.0.0.1:{mq_port}/"),
            prefetch=int(os.environ.get("CONSUMER_PREFETCH", "50")),
            model_cache_dir=Path(os.environ.get("MODEL_CACHE_DIR", PROJECT_ROOT / ".cache" / "fastembed")),
        )


# --- Event loop: Windows needs the selector loop for psycopg ---

def loop_factory():
    return asyncio.SelectorEventLoop if sys.platform == "win32" else None
