"""Decides what text to embed for a company, and runs the embedding model.

NOTE TO SELF: an "embedding" is a list of 384 numbers that captures the meaning of a text. Texts with similar meaning
get similar numbers, which is how we find similar companies.

Running the model is the slowest step, so we try hard not to do it twice for the same text (see store.py).
"""

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from recommender.events import CompanyUpserted

# Multilingual, because about a quarter of the descriptions are in Malay. An English-only model wouldn't see that
# "Perunding pengurusan untuk PKS" and "Management consulting for SMEs" mean the same thing.
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DIMENSIONS = 384  # how many numbers the model outputs per text; must match vector(384) in schema.sql


@dataclass(frozen=True)
class TextToEmbed:
    text: str
    source: str  # "description" or "industry": which field the text came from


def text_to_embed(company: CompanyUpserted) -> TextToEmbed | None:
    """Use the description if there is one. If not, fall back to the industry. If neither, return None."""
    if company.nature_of_business:
        return TextToEmbed(company.nature_of_business, "description")
    if company.industry:
        return TextToEmbed(company.industry, "industry")
    return None


def cache_key(model_name: str, text: str) -> str:
    """A short fingerprint of (model, text). Same model + same text always gives the same vector, so we can reuse it."""
    return hashlib.sha256(f"{model_name}\n{text}".encode()).hexdigest()


class Embedder(Protocol):
    """Anything with a model_name and an embed() method. The tests use a fake one, so they don't need the real model."""

    model_name: str

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class FastEmbedder:
    """The real model, run on the CPU with the fastembed library."""

    model_name = MODEL_NAME

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = cache_dir  # where the downloaded model files are kept
        self.model = None  # loaded the first time embed() is called

    def embed(self, texts: list[str]) -> list[list[float]]:
        if self.model is None:
            from fastembed import TextEmbedding  # slow to import, so only done when actually needed

            self.model = TextEmbedding(self.model_name, cache_dir=str(self.cache_dir))

        vectors = np.array(list(self.model.embed(texts)))
        # Scale every vector to length 1. Then comparing two vectors only looks at their direction (their meaning),
        # which is what cosine similarity measures.
        vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors.tolist()
