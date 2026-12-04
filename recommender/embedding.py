import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from recommender.events import CompanyUpserted

# --- Model settings ---

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DIMENSIONS = 384


# --- Choosing the text: description first, industry as a fallback ---

@dataclass(frozen=True)
class TextToEmbed:
    text: str
    source: str


def text_to_embed(company: CompanyUpserted) -> TextToEmbed | None:
    if company.nature_of_business:
        return TextToEmbed(company.nature_of_business, "description")
    if company.industry:
        return TextToEmbed(company.industry, "industry")
    return None


# --- Cache key: same model + same text = same vector ---

def cache_key(model_name: str, text: str) -> str:
    return hashlib.sha256(f"{model_name}\n{text}".encode()).hexdigest()


# --- Embedding models: the interface and the real fastembed model ---

class Embedder(Protocol):
    model_name: str

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class FastEmbedder:
    model_name = MODEL_NAME

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = cache_dir
        self.model = None

    def embed(self, texts: list[str]) -> list[list[float]]:
        if self.model is None:
            from fastembed import TextEmbedding

            self.model = TextEmbedding(self.model_name, cache_dir=str(self.cache_dir))

        vectors = np.array(list(self.model.embed(texts)))
        vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors.tolist()
