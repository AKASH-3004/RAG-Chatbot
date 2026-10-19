from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer

from rag import config


@lru_cache(maxsize=1)
def _model() -> SentenceTransformer:
    return SentenceTransformer(config.EMBED_MODEL, device="cpu")


def embed_passages(texts: list[str]) -> np.ndarray:
    return _model().encode(texts, normalize_embeddings=True, show_progress_bar=len(texts) > 50)


def embed_query(query: str) -> np.ndarray:
    return _model().encode(config.QUERY_PREFIX + query, normalize_embeddings=True)


def count_tokens(text: str) -> int:
    """Tokens as the embedding model sees them (it silently truncates past 512)."""
    return len(_model().tokenizer(text, add_special_tokens=False, verbose=False)["input_ids"])
