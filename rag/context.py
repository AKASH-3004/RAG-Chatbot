"""Context assembly: turn the selected chunks into the passages the LLM actually reads.

Runs after retrieval/rerank/dynamic-k, before the prompt:
  expand_to_parents → dedup → merge_adjacent → compress
"""
import re
from dataclasses import replace

import numpy as np

from rag.chunking import split_blocks
from rag.embedder import embed_passages, embed_query
from rag.retrieval import RetrievedChunk, tokenize


def expand_to_parents(chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
    """Parent-child: swap each matched child for its parent section; several children of
    the same parent collapse into one passage (kept at the best child's position)."""
    out, seen = [], set()
    for c in chunks:
        if not c.parent_id:
            out.append(c)
        elif c.parent_id not in seen:
            seen.add(c.parent_id)
            out.append(replace(c, chunk_id=c.parent_id, text=c.parent_text,
                               ranks={**c.ranks, "matched_child": c.chunk_id}))
    return out


def dedup(chunks: list[RetrievedChunk], threshold: float = 0.9) -> list[RetrievedChunk]:
    """Drop a chunk whose words almost entirely overlap an earlier (higher-ranked) one."""
    kept, kept_tokens = [], []
    for c in chunks:
        toks = set(tokenize(c.text))
        if any(toks and len(toks & k) / len(toks | k) >= threshold for k in kept_tokens):
            continue
        kept.append(c)
        kept_tokens.append(toks)
    return kept


def _position(chunk_id: str) -> int | None:
    m = re.search(r"::(\d+)$", chunk_id)
    return int(m.group(1)) if m else None


def merge_adjacent(chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
    """Chunks that are neighbours in the same document become one passage in reading order,
    so the LLM sees continuous text instead of fragments."""
    groups: list[list[RetrievedChunk]] = []
    for c in chunks:
        pos = _position(c.chunk_id)
        for g in groups:
            if pos is not None and g[0].source == c.source and any(
                    abs(pos - _position(x.chunk_id)) == 1 for x in g):
                g.append(c)
                break
        else:
            groups.append([c])
    merged = []
    for g in groups:  # groups stay in best-rank order
        if len(g) == 1:
            merged.append(g[0])
            continue
        g = sorted(g, key=lambda x: _position(x.chunk_id))
        merged.append(replace(
            g[0],
            chunk_id="+".join(x.chunk_id for x in g),
            # Keep only the first "Section: ..." breadcrumb: with one per part, the LLM took a merged
            # passage for several passages and cited numbers that don't exist ([2] for passage [1])
            text="\n\n".join([g[0].text, *(_SECTION_HEADER.sub("", x.text, count=1).lstrip() for x in g[1:])]),
            score=max(x.score for x in g),
            ranks={"merged": [x.chunk_id for x in g]},
        ))
    return merged


_SECTION_HEADER = re.compile(r"^Section: [^\n]*")  # first line only (no $: chunk text goes on)


def compress(question: str, chunks: list[RetrievedChunk], margin: float) -> list[RetrievedChunk]:
    """Extractive compression: keep only the blocks (paragraphs / code blocks) of each chunk whose
    embedding similarity to the question is within `margin` of the best block overall.
    The best block of every chunk is always kept, and so is the "Section: ..." header."""
    per_chunk = []
    for c in chunks:
        blocks = split_blocks(c.text)
        header = [b for b in blocks[:1] if _SECTION_HEADER.match(b)]
        per_chunk.append((header, blocks[len(header):]))
    all_blocks = [b for _, blocks in per_chunk for b in blocks]
    if not all_blocks:
        return chunks
    sims = embed_passages(all_blocks) @ embed_query(question)
    best = float(np.max(sims))

    out, i = [], 0
    for c, (header, blocks) in zip(chunks, per_chunk, strict=True):
        s = sims[i:i + len(blocks)]
        i += len(blocks)
        if not blocks:
            out.append(c)
            continue
        keep = [j for j, v in enumerate(s) if v >= best - margin] or [int(np.argmax(s))]
        if int(np.argmax(s)) not in keep:
            keep.append(int(np.argmax(s)))
        parts, prev = [], None
        for j in sorted(keep):
            if prev is not None and j != prev + 1:
                parts.append("[...]")  # tell the LLM text was left out here
            parts.append(blocks[j])
            prev = j
        out.append(replace(c, text="\n\n".join(header + parts)))
    return out
