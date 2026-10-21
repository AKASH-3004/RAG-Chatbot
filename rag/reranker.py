"""Cross-encoder reranking: read (question, chunk) pairs together and re-score the candidate pool.

Retrievers (bi-encoders, BM25) are fast but approximate; a cross-encoder is slow but precise,
so it only runs on the small candidate pool the retrievers return ("retrieve wide, rerank narrow").
"""
from dataclasses import replace
from functools import lru_cache

from sentence_transformers import CrossEncoder

from rag import config
from rag.embedder import load_cached_first
from rag.retrieval import RetrievedChunk


@lru_cache(maxsize=2)
def _model(name: str) -> CrossEncoder:
    # 512 tokens covers question + one chunk; longer inputs only slow the CPU down
    return load_cached_first(CrossEncoder, name, device="cpu", max_length=512)


def warm_up(name: str) -> None:
    """Load the model (and download it on first use) so the first query isn't charged for it."""
    _model(name).predict([("warm up", "warm up")])


def rerank(question: str, candidates: list[RetrievedChunk], top_k: int, model_name: str) -> list[RetrievedChunk]:
    if not candidates:
        return []
    scores = _model(model_name).predict([(question, c.text) for c in candidates])
    order = sorted(range(len(candidates)), key=lambda i: scores[i], reverse=True)[:top_k]
    reranked = []
    for new_rank, i in enumerate(order, 1):
        c = candidates[i]
        reranked.append(replace(
            c,
            score=float(scores[i]),
            # Keep where retrieval had it, so the UI/logs show how much the reranker moved it
            ranks={**c.ranks, "retrieval": i + 1, "rerank": new_rank},
        ))
    return reranked
