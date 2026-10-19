"""Load documents -> chunks -> embed -> store in Postgres (pgvector).

  python -m rag.ingest                                  # defaults from config.py
  python -m rag.ingest --chunking fixed_words --size 300 --overlap 50
  python -m rag.ingest --chunking structure --max-tokens 400 --no-headers
  python -m rag.ingest --chunking parent_child --max-tokens 400 --child-tokens 128
"""
import argparse
import time
from datetime import datetime
from pathlib import Path

from rag import config
from rag.chunking import STRATEGIES, chunk_fixed, chunk_parent_child, chunk_structure
from rag.embedder import count_tokens, embed_passages
from rag.logger import fmt_seconds, get_logger
from rag.store import get_conn, reset_schema

log = get_logger("ingest")


def load_documents(data_dir: Path = config.DATA_DIR) -> list[tuple[str, str]]:
    docs = []
    for path in sorted(data_dir.rglob("*")):
        if path.suffix.lower() in {".md", ".txt"}:
            docs.append((str(path.relative_to(data_dir)), path.read_text(encoding="utf-8")))
    return docs


def build_index(chunking: str = config.CHUNKING,
                size: int = config.CHUNK_SIZE_WORDS, overlap: int = config.CHUNK_OVERLAP_WORDS,
                max_tokens: int = config.CHUNK_MAX_TOKENS, headers: bool = config.CHUNK_HEADERS,
                child_tokens: int = config.CHILD_MAX_TOKENS) -> dict:
    t = time.perf_counter()
    docs = load_documents()
    if not docs:
        raise SystemExit(f"No .md/.txt files found in {config.DATA_DIR}")

    if chunking == "fixed_words":
        chunks = [c for source, text in docs for c in chunk_fixed(source, text, size, overlap)]
        params = {"chunk_size": size, "overlap": overlap}
    elif chunking == "structure":
        chunks = [c for source, text in docs for c in chunk_structure(source, text, max_tokens, headers)]
        params = {"max_tokens": max_tokens, "headers": headers}
    elif chunking == "parent_child":
        chunks = [c for source, text in docs for c in chunk_parent_child(source, text, max_tokens, child_tokens, headers)]
        params = {"max_tokens": max_tokens, "child_tokens": child_tokens, "headers": headers,
                  "parents": len({c.parent_id for c in chunks})}
    else:
        raise ValueError(f"Unknown chunking {chunking!r}; expected one of {STRATEGIES}")
    vectors = embed_passages([c.text for c in chunks])

    tokens = [count_tokens(c.text) for c in chunks]
    meta = {
        "chunking": chunking, **params, "embed_model": config.EMBED_MODEL,
        "avg_tokens": round(sum(tokens) / len(tokens)), "max_tokens_seen": max(tokens),
        # Chunks over 512 tokens get silently truncated by the embedder and the rerankers
        "chunks_over_512": sum(n > 512 for n in tokens),
        "built_at": datetime.now().isoformat(),  # lets in-memory indexes (BM25) detect a re-index
    }
    reset_schema(dim=vectors.shape[1], meta=meta)
    with get_conn().cursor() as cur:
        cur.executemany(
            f"""INSERT INTO {config.TABLE} (chunk_id, source, content, embedding, parent_id, parent_content)
                VALUES (%s, %s, %s, %s, %s, %s)""",
            [(c.chunk_id, c.source, c.text, vec, c.parent_id, c.parent_text) for c, vec in zip(chunks, vectors)],
        )

    stats = {"docs": len(docs), "chunks": len(chunks), **{k: v for k, v in meta.items() if k != "built_at"},
             "seconds": round(time.perf_counter() - t, 3)}
    log.info("ingest | %s", stats)
    print(f"Indexed {stats['docs']} docs -> {stats['chunks']} chunks ({chunking}) in {fmt_seconds(stats['seconds'])} | "
          f"tokens/chunk avg {meta['avg_tokens']}, max {meta['max_tokens_seen']}, over 512: {meta['chunks_over_512']}")
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chunking", choices=STRATEGIES, default=config.CHUNKING)
    ap.add_argument("--size", type=int, default=config.CHUNK_SIZE_WORDS, help="fixed_words: words per chunk")
    ap.add_argument("--overlap", type=int, default=config.CHUNK_OVERLAP_WORDS, help="fixed_words: overlap words")
    ap.add_argument("--max-tokens", type=int, default=config.CHUNK_MAX_TOKENS, help="structure: token budget")
    ap.add_argument("--child-tokens", type=int, default=config.CHILD_MAX_TOKENS,
                    help="parent_child: token budget per child (parents use --max-tokens)")
    ap.add_argument("--no-headers", dest="headers", action="store_false", default=config.CHUNK_HEADERS,
                    help="structure: don't prepend 'Section: ...' headers")
    a = ap.parse_args()
    build_index(a.chunking, a.size, a.overlap, a.max_tokens, a.headers, a.child_tokens)
