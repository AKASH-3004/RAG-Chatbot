"""Retrieval + latency metrics.

A retrieved chunk is "relevant" if it contains one of the golden evidence snippets.
Matching on text (not chunk IDs) keeps the golden set valid when chunking changes.
"""
import re


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def retrieval_scores(chunk_texts: list[str], evidence: list[str]) -> dict:
    chunks = [normalize(t) for t in chunk_texts]
    ev = [normalize(e) for e in evidence]
    found = [any(e in c for c in chunks) for e in ev]
    first_rank = next((rank for rank, c in enumerate(chunks, 1) if any(e in c for e in ev)), None)
    return {
        "hit": first_rank is not None,             # any evidence in top-k
        "recall": sum(found) / len(ev),             # share of evidence snippets found (matters for multi-hop)
        "rr": 1 / first_rank if first_rank else 0,  # reciprocal rank -> averaged into MRR
        "first_rank": first_rank,
        "missing_evidence": [e for e, f in zip(evidence, found, strict=True) if not f],
    }


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def percentile(values: list[float], p: float) -> float | None:
    """Linear-interpolated percentile (same as numpy's default)."""
    if not values:
        return None
    s = sorted(values)
    k = (len(s) - 1) * p / 100
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)
