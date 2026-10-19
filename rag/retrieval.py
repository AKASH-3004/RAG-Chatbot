"""Retrievers: dense (pgvector), lexical (BM25 or Postgres FTS) and hybrid (RRF fusion)."""
import re
from dataclasses import dataclass, field, replace

import numpy as np
from rank_bm25 import BM25Okapi

from rag import config
from rag.store import get_conn, index_meta

MODES = ("dense", "lexical", "hybrid")
LEXICAL_BACKENDS = ("bm25", "pg_fts")


@dataclass
class RetrievedChunk:
    chunk_id: str
    source: str
    text: str
    score: float
    # 1-based rank from each retriever that found this chunk, e.g. {"dense": 3, "lexical": 1}
    ranks: dict = field(default_factory=dict)
    # Parent-child indexes: the bigger section this (small) chunk belongs to
    parent_id: str | None = None
    parent_text: str | None = None


_COLUMNS = "chunk_id, source, content, parent_id, parent_content"


def _chunk(row: tuple, score: float, ranks: dict) -> RetrievedChunk:
    chunk_id, source, content, parent_id, parent_content = row
    return RetrievedChunk(chunk_id, source, content, score, ranks, parent_id, parent_content)


# ---------------- Dense ----------------

def dense_search(query_vec: np.ndarray, k: int) -> list[RetrievedChunk]:
    # <=> is pgvector's cosine distance (0 = identical); similarity score = 1 - distance
    rows = get_conn().execute(
        f"""SELECT {_COLUMNS}, 1 - (embedding <=> %(q)s) AS score
            FROM {config.TABLE}
            ORDER BY embedding <=> %(q)s
            LIMIT %(k)s""",
        {"q": query_vec, "k": k},
    ).fetchall()
    return [_chunk(row[:5], row[5], {"dense": i}) for i, row in enumerate(rows, 1)]


# ---------------- Lexical: Postgres full-text search ----------------

def pg_fts_search(question: str, k: int) -> list[RetrievedChunk]:
    # plainto_tsquery ANDs every word (too strict for natural questions), so OR the terms instead.
    # Note: the 'english' parser drops symbols like ?? and %, and ts_rank_cd has no IDF.
    rows = get_conn().execute(
        f"""WITH q AS (
                SELECT to_tsquery('english', replace(plainto_tsquery('english', %(q)s)::text, ' & ', ' | ')) AS query
            )
            SELECT {_COLUMNS}, ts_rank_cd(tsv, q.query) AS score
            FROM {config.TABLE}, q
            WHERE tsv @@ q.query
            ORDER BY score DESC
            LIMIT %(k)s""",
        {"q": question, "k": k},
    ).fetchall()
    return [_chunk(row[:5], row[5], {"lexical": i}) for i, row in enumerate(rows, 1)]


# ---------------- Lexical: BM25 with a code-aware tokenizer ----------------

# Words, or runs of symbols (so operators like ?? % === ?. => ... survive as tokens)
_TOKEN_RE = re.compile(r"[a-z0-9_]+|[^\sa-z0-9_]+")
_STRIP = "()[]{}\"'`,;"            # wrapping punctuation around operators, e.g. `%` or (a
_SENTENCE_PUNCT = {"?", ".", ":", "!", "-", "//", "#", "##", "###"}
_STOPWORDS = set("""a an and are as at be by can do does for from how i if in into is it its me my of on or
should so than that the their then there these this to use used using was what when where which while who
why will with you your""".split())


def tokenize(text: str) -> list[str]:
    tokens = []
    for tok in _TOKEN_RE.findall(text.lower()):
        if tok[0].isalnum() or tok[0] == "_":
            if tok in _STOPWORDS:
                continue
            # Crude plural stemming: operators -> operator, arrays -> array
            if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
                tok = tok[:-1]
        else:
            tok = tok.strip(_STRIP)
            if not tok or tok in _SENTENCE_PUNCT:
                continue
        tokens.append(tok)
    return tokens


_bm25_cache: dict = {}


def _bm25_index() -> dict:
    """In-memory BM25 over all chunks; rebuilt automatically after a re-index."""
    built_at = index_meta().get("built_at")
    if _bm25_cache.get("built_at") != built_at or "rows" not in _bm25_cache:
        rows = get_conn().execute(f"SELECT {_COLUMNS} FROM {config.TABLE} ORDER BY id").fetchall()
        _bm25_cache.clear()
        _bm25_cache.update(
            built_at=built_at,
            rows=rows,
            bm25=BM25Okapi([tokenize(r[2]) for r in rows]) if rows else None,
        )
    return _bm25_cache


def bm25_search(question: str, k: int) -> list[RetrievedChunk]:
    index = _bm25_index()
    if index["bm25"] is None:
        return []
    scores = index["bm25"].get_scores(tokenize(question))
    order = [i for i in np.argsort(scores)[::-1] if scores[i] > 0][:k]
    return [_chunk(index["rows"][i], float(scores[i]), {"lexical": rank}) for rank, i in enumerate(order, 1)]


def lexical_search(question: str, k: int, backend: str) -> list[RetrievedChunk]:
    if backend == "bm25":
        return bm25_search(question, k)
    if backend == "pg_fts":
        return pg_fts_search(question, k)
    raise ValueError(f"Unknown lexical backend {backend!r}; expected one of {LEXICAL_BACKENDS}")


# ---------------- Hybrid fusion ----------------

def rrf_fuse(result_lists: dict[str, list[RetrievedChunk]], k: int, rrf_k: int = config.RRF_K) -> list[RetrievedChunk]:
    """Reciprocal Rank Fusion: score = sum over retrievers of 1 / (rrf_k + rank).
    Uses only ranks, so dense (cosine) and lexical (BM25) scores never need to be on the same scale."""
    fused: dict[str, RetrievedChunk] = {}
    for name, results in result_lists.items():
        for rank, c in enumerate(results, 1):
            entry = fused.setdefault(c.chunk_id, replace(c, score=0.0, ranks={}))
            entry.score += 1 / (rrf_k + rank)
            entry.ranks[name] = rank
    return sorted(fused.values(), key=lambda c: c.score, reverse=True)[:k]
