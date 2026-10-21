from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer

from rag import config


def load_cached_first(cls, name: str, **kwargs):
    """Load a Hugging Face model from the local cache without contacting the Hub (the online
    "is there a newer version?" check cost 8–60 s per start on a slow network); download only
    when the model isn't cached yet."""
    try:
        return cls(name, local_files_only=True, **kwargs)
    except Exception:
        return cls(name, **kwargs)


@lru_cache(maxsize=1)
def _model() -> SentenceTransformer:
    return load_cached_first(SentenceTransformer, config.EMBED_MODEL, device="cpu")


def embed_passages(texts: list[str]) -> np.ndarray:
    return _model().encode(texts, normalize_embeddings=True, show_progress_bar=len(texts) > 50)


def embed_query(query: str) -> np.ndarray:
    return _model().encode(config.QUERY_PREFIX + query, normalize_embeddings=True)


def count_tokens(text: str) -> int:
    """Tokens as the embedding model sees them (it silently truncates past 512)."""
    return len(_model().tokenizer(text, add_special_tokens=False, verbose=False)["input_ids"])
