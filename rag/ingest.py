"""Load documents -> chunks -> embed -> store in the vector store (pgvector or Pinecone, see .env).

  python -m rag.ingest                                  # defaults from config.py
  python -m rag.ingest --chunking fixed_words --size 300 --overlap 50
  python -m rag.ingest --chunking structure --max-tokens 400 --no-headers
  python -m rag.ingest --chunking parent_child --max-tokens 400 --child-tokens 128
  python -m rag.ingest --images vision         # PDF/DOCX images: none | ocr | vision
"""
import argparse
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from rag import config
from rag.chunking import STRATEGIES, chunk_fixed, chunk_parent_child, chunk_structure
from rag.embedder import count_tokens, embed_passages
from rag.loaders import IMAGE_MODES, SUPPORTED, to_markdown
from rag.logger import fmt_seconds, get_logger
from rag.store import get_store

log = get_logger("ingest")


def convert_document(path: Path, name: str, image_mode: str = config.IMAGE_MODE) -> str:
    """One file → Markdown, also saved to PROCESSED_DIR so a bad conversion can be inspected
    after the source file is gone."""
    t = time.perf_counter()
    text = to_markdown(path, image_mode)
    out = config.PROCESSED_DIR / f"{name}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    log.info("convert | %s | %s chars | %.2f s", name, len(text), time.perf_counter() - t)
    return text


def load_documents(data_dir: Path = config.DATA_DIR, image_mode: str = config.IMAGE_MODE) -> list[tuple[str, str]]:
    """Every supported file in data_dir, converted to Markdown."""
    return [(str(path.relative_to(data_dir)), convert_document(path, str(path.relative_to(data_dir)), image_mode))
            for path in sorted(p for p in data_dir.rglob("*") if p.suffix.lower() in SUPPORTED)]


@dataclass
class IngestOptions:
    """How to build the index. One object instead of seven positional arguments, so callers
    (CLI, UI, API) name what they set and a new option does not touch every call site."""
    chunking: str = config.CHUNKING
    image_mode: str = config.IMAGE_MODE
    # fixed_words
    size: int = config.CHUNK_SIZE_WORDS
    overlap: int = config.CHUNK_OVERLAP_WORDS
    # structure / parent_child
    max_tokens: int = config.CHUNK_MAX_TOKENS
    child_tokens: int = config.CHILD_MAX_TOKENS
    headers: bool = config.CHUNK_HEADERS

    def chunk(self, source: str, text: str) -> list:
        """Split one document with the configured strategy."""
        if self.chunking == "fixed_words":
            return chunk_fixed(source, text, self.size, self.overlap)
        if self.chunking == "structure":
            return chunk_structure(source, text, self.max_tokens, self.headers)
        if self.chunking == "parent_child":
            return chunk_parent_child(source, text, self.max_tokens, self.child_tokens, self.headers)
        raise ValueError(f"Unknown chunking {self.chunking!r}; expected one of {STRATEGIES}")

    def describe(self, chunks: list) -> dict:
        """The strategy's settings, recorded in the index metadata."""
        if self.chunking == "fixed_words":
            return {"chunk_size": self.size, "overlap": self.overlap}
        if self.chunking == "parent_child":
            return {"max_tokens": self.max_tokens, "child_tokens": self.child_tokens,
                    "headers": self.headers, "parents": len({c.parent_id for c in chunks})}
        return {"max_tokens": self.max_tokens, "headers": self.headers}


def _merge_index_meta(previous: dict, added: dict, chunks_added: int, total_chunks: int) -> dict:
    """Index metadata after adding documents to an existing index.

    `_index_meta` describes the chunks it was given, which is exactly right for a rebuild and
    wrong for a partial write: adding one small document must not relabel a 75-chunk `structure`
    index as `fixed_words` with `avg_tokens: 10`. This keeps the settings that still describe the
    bulk of the index and recomputes the counts, because `built_at` here is the cache key and
    `/index` reports these numbers to clients.

    The token averages are weighted across the old and new chunks rather than recomputed, since
    the chunks already in the store are not re-read on an incremental write. That makes
    `avg_tokens` approximate after an add-then-remove cycle (it keeps the blended value rather
    than returning to the original), which is accepted: it feeds a UI metric and the ingest log,
    nothing that makes a decision. A rebuild recomputes it exactly.
    """
    if not previous:
        return added
    kept = previous | {k: added[k] for k in ("docs", "built_at", "embed_model", "vector_store")}
    kept["chunks"] = total_chunks
    old_chunks = max(total_chunks - chunks_added, 0)
    if old_chunks and previous.get("avg_tokens"):
        kept["avg_tokens"] = round(
            (previous["avg_tokens"] * old_chunks + added["avg_tokens"] * chunks_added) / total_chunks)
    else:
        kept["avg_tokens"] = added["avg_tokens"]
    kept["max_tokens_seen"] = max(previous.get("max_tokens_seen", 0), added["max_tokens_seen"])
    kept["chunks_over_512"] = previous.get("chunks_over_512", 0) + added["chunks_over_512"]
    # A mixed index is honest about being mixed: a later reader must not assume one strategy.
    # Collected as a set of the strategies present, so repeated writes cannot nest the label
    # into "mixed (mixed (structure+fixed_words)+fixed_words)".
    strategies = _strategies_in(previous.get("chunking")) | {added["chunking"]}
    kept["chunking"] = next(iter(strategies)) if len(strategies) == 1 \
        else f"mixed ({'+'.join(sorted(strategies))})"
    return kept


def _strategies_in(label: str | None) -> set[str]:
    """The chunking strategies a (possibly already mixed) metadata label represents."""
    if not label:
        return set()
    if label.startswith("mixed (") and label.endswith(")"):
        return {s for s in label[len("mixed ("):-1].split("+") if s}
    return {label}


def _index_meta(chunks: list, options: IngestOptions, docs: int) -> dict:
    """How this index was built. The same shape whether it was rebuilt or added to, so `/index`
    and the cache key (which uses `built_at`) do not depend on which path wrote it."""
    tokens = [count_tokens(c.text) for c in chunks]
    return {
        "docs": docs, "chunks": len(chunks), "vector_store": config.VECTOR_STORE,
        "image_mode": options.image_mode, "chunking": options.chunking, **options.describe(chunks),
        "embed_model": config.EMBED_MODEL,
        "avg_tokens": round(sum(tokens) / len(tokens)) if tokens else 0,
        "max_tokens_seen": max(tokens, default=0),
        # Chunks over 512 tokens get silently truncated by the embedder and the rerankers
        "chunks_over_512": sum(n > 512 for n in tokens),
        # Changes on every write, which is what invalidates the query cache and the BM25 index
        "built_at": datetime.now().isoformat(),
    }


def add_documents(paths: list[Path], options: IngestOptions | None = None,
                  delete_after: bool = config.DELETE_AFTER_INGEST,
                  names: list[str] | None = None) -> dict:
    """Add or replace specific documents in the index, leaving the rest of the corpus alone.

    `delete_after` removes each source file once its chunks are committed — the point of an upload
    API, where the file is a transfer artefact rather than the system of record. The converted
    Markdown stays in PROCESSED_DIR, so a conversion can still be inspected afterwards.

    Deletion happens only after the store write succeeds: a failed ingest must leave the file for
    a retry, never consume it silently.

    `names` overrides the document names, because a staged upload is stored under a collision-proof
    filename that the user never chose and should never see in search results.
    """
    options = options or IngestOptions()
    t = time.perf_counter()
    if not paths:
        raise ValueError("No documents to add")
    unsupported = [p.name for p in paths if p.suffix.lower() not in SUPPORTED]
    if unsupported:
        raise ValueError(f"Unsupported file type(s): {', '.join(unsupported)}. Supported: {', '.join(SUPPORTED)}")
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise ValueError(f"File(s) not found: {', '.join(missing)}")

    if names and len(names) != len(paths):
        raise ValueError("names must have one entry per path")

    chunks, converted = [], []
    for path, name in zip(paths, names or [p.name for p in paths], strict=True):
        chunks.extend(options.chunk(name, convert_document(path, name, options.image_mode)))
        converted.append((name, path))
    if not chunks:
        raise ValueError(f"No text could be extracted from: {', '.join(p.name for p in paths)}")

    vectors = embed_passages([c.text for c in chunks])
    store = get_store()
    indexed = store.sources()
    # Counts after this write, not just what was added. A re-ingest replaces a document's chunks,
    # so its previous chunks do not survive and must not be counted twice.
    total_docs = len(set(indexed) | {name for name, _ in converted})
    replaced = sum(count for name, count in indexed.items() if name in {n for n, _ in converted})
    total_chunks = sum(indexed.values()) - replaced + len(chunks)
    meta = _merge_index_meta(store.meta(), _index_meta(chunks, options, docs=total_docs),
                             chunks_added=len(chunks), total_chunks=total_chunks)
    store.add_documents([(c.chunk_id, c.source, c.text, c.parent_id, c.parent_text) for c in chunks],
                        vectors, meta)

    deleted = []
    if delete_after:
        for name, path in converted:
            try:
                path.unlink()
                deleted.append(name)
            except OSError as e:
                # The chunks are committed; a file left behind is untidy, not a failure
                log.warning("could not delete %s after ingest (%s)", path, e)

    stats = {"documents": [name for name, _ in converted], "chunks": len(chunks),
             "deleted_source_files": deleted, "seconds": round(time.perf_counter() - t, 3)}
    log.info("ingest | added | %s", stats)
    return stats


def remove_documents(sources: list[str]) -> dict:
    """Drop documents from the index by name."""
    if not sources:
        raise ValueError("No documents to remove")
    store = get_store()
    known = store.sources()
    unknown = [s for s in sources if s not in known]
    if unknown:
        raise ValueError(f"Not indexed: {', '.join(unknown)}")
    removed = store.delete_documents(sources)
    return {"documents": sources, "chunks_removed": removed}


def build_index(options: IngestOptions | None = None) -> dict:
    options = options or IngestOptions()
    t = time.perf_counter()
    docs = load_documents(image_mode=options.image_mode)
    if not docs:
        raise SystemExit(f"No {'/'.join(SUPPORTED)} files found in {config.DATA_DIR}")

    chunks = [c for source, text in docs for c in options.chunk(source, text)]
    vectors = embed_passages([c.text for c in chunks])

    meta = _index_meta(chunks, options, docs=len(docs))
    get_store().replace_all([(c.chunk_id, c.source, c.text, c.parent_id, c.parent_text) for c in chunks],
                            vectors, meta)

    stats = {**{k: v for k, v in meta.items() if k != "built_at"},
             "seconds": round(time.perf_counter() - t, 3)}
    log.info("ingest | %s", stats)
    print(f"Indexed {stats['docs']} docs -> {stats['chunks']} chunks ({options.chunking}) "
          f"into {config.VECTOR_STORE} "
          f"in {fmt_seconds(stats['seconds'])} | "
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
    ap.add_argument("--images", choices=IMAGE_MODES, default=config.IMAGE_MODE,
                    help="images in PDF/DOCX: none | ocr (Tesseract) | vision (+ VISION_MODEL description)")
    a = ap.parse_args()
    build_index(IngestOptions(chunking=a.chunking, image_mode=a.images, size=a.size, overlap=a.overlap,
                              max_tokens=a.max_tokens, child_tokens=a.child_tokens, headers=a.headers))
