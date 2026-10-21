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


def load_documents(data_dir: Path = config.DATA_DIR, image_mode: str = config.IMAGE_MODE) -> list[tuple[str, str]]:
    """Every supported file in data_dir, converted to Markdown (also saved to PROCESSED_DIR for inspection)."""
    docs = []
    for path in sorted(p for p in data_dir.rglob("*") if p.suffix.lower() in SUPPORTED):
        name = str(path.relative_to(data_dir))
        t = time.perf_counter()
        text = to_markdown(path, image_mode)
        out = config.PROCESSED_DIR / f"{name}.md"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        log.info("convert | %s | %s chars | %.2f s", name, len(text), time.perf_counter() - t)
        docs.append((name, text))
    return docs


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


def build_index(options: IngestOptions | None = None) -> dict:
    options = options or IngestOptions()
    t = time.perf_counter()
    docs = load_documents(image_mode=options.image_mode)
    if not docs:
        raise SystemExit(f"No {'/'.join(SUPPORTED)} files found in {config.DATA_DIR}")

    chunks = [c for source, text in docs for c in options.chunk(source, text)]
    vectors = embed_passages([c.text for c in chunks])

    tokens = [count_tokens(c.text) for c in chunks]
    meta = {
        "docs": len(docs), "chunks": len(chunks), "vector_store": config.VECTOR_STORE,
        "image_mode": options.image_mode, "chunking": options.chunking, **options.describe(chunks),
        "embed_model": config.EMBED_MODEL,
        "avg_tokens": round(sum(tokens) / len(tokens)), "max_tokens_seen": max(tokens),
        # Chunks over 512 tokens get silently truncated by the embedder and the rerankers
        "chunks_over_512": sum(n > 512 for n in tokens),
        "built_at": datetime.now().isoformat(),  # lets in-memory indexes (BM25) detect a re-index
    }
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
