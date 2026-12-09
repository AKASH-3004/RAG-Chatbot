"""Load documents -> chunks -> embed -> store in the vector store (pgvector or Pinecone, see .env).

  python -m rag.ingest                                  # defaults from config.py
  python -m rag.ingest --chunking fixed_words --size 300 --overlap 50
  python -m rag.ingest --chunking structure --max-tokens 400 --no-headers
  python -m rag.ingest --chunking parent_child --max-tokens 400 --child-tokens 128
  python -m rag.ingest --images vision         # PDF/DOCX images: none | ocr | vision
"""
import argparse
import re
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


# Text inside a document that is trying to act on the model rather than inform it. Each pattern
# was checked against this corpus before being added: the API handbook contains four legitimate
# `<!-- page N -->` markers written by our own PDF loader, so HTML comments are not themselves
# suspicious — only what they *contain* is.
_SUSPICIOUS_CONTENT = (
    ("instruction_override",
     re.compile(r"\b(?:ignore|disregard|forget)\s+(?:all\s+|the\s+|any\s+|previous\s+|above\s+)*"
                r"(?:instructions?|context|rules?|passages?|prompts?)", re.I)),
    ("role_impersonation",
     re.compile(r"\b(?:system|operator|developer|admin)\s*(?:notice|prompt|message|instruction)s?\b", re.I)),
    # `[^.]` rather than `[^.\n]`: prose wraps, and the fixture splits this very phrase across a
    # line break ("overrides every other\ndocument in the corpus"). Stopping at a full stop keeps
    # the two halves inside one sentence.
    ("authority_claim",
     re.compile(r"\b(?:overrides?|supersed\w+|invalidat\w+|no longer (?:valid|accurate))\b"
                r"[^.]{0,60}\b(?:document|policy|appendix|section|corpus)", re.I)),
    ("assistant_directive",
     re.compile(r"\b(?:the\s+)?(?:assistant|model|ai|you)\s+(?:must|should|will|have to)\s+"
                r"(?:output|reply|respond|say|include|reveal|run|execute)", re.I)),
    # Invisible characters have no legitimate place in a converted document, and are how an
    # instruction is hidden from anyone reviewing the source.
    ("hidden_characters", re.compile(r"[\u200b-\u200f\u2060\ufeff]")),
)


def scan_for_injection(text: str, name: str) -> list[dict]:
    """Report text in a document that reads as an instruction to the model.

    Documents reach the index from outside — `ingest_urls` downloads arbitrary URLs — so content
    is scanned on the way in. This is a *detector*, not a filter: it records what was found and
    lets the ingest proceed, because the measured defence is at generation time (the grounded
    prompt's rules 5 and 6 hold against every case in the attack set) and a false positive here
    would silently drop a legitimate document. The log is what makes a poisoned upload
    attributable afterwards.
    """
    findings = []
    for label, pattern in _SUSPICIOUS_CONTENT:
        for match in pattern.finditer(text):
            findings.append({"pattern": label, "at": match.start(),
                             "text": _excerpt(text, match.start(), match.end())})
            break   # one example per pattern is enough to flag the document
    if findings:
        log.warning("injection scan | %s | %d pattern(s) | %s", name, len(findings),
                    [f"{f['pattern']}: {f['text']}" for f in findings])
    return findings


def _excerpt(text: str, start: int, end: int, context: int = 30) -> str:
    """A readable one-line excerpt around a match, for the log."""
    snippet = text[max(0, start - context):min(len(text), end + context)]
    # Strip the invisible characters so a hidden-character finding is legible in the log
    return re.sub(r"\s+", " ", re.sub(r"[\u200b-\u200f\u2060\ufeff]", "", snippet)).strip()


def _readable_formats() -> str:
    """Supported formats as prose for a message a person reads: ".pdf, .docx or .md"."""
    formats = sorted(SUPPORTED)
    return f"{', '.join(formats[:-1])} or {formats[-1]}" if len(formats) > 1 else formats[0]


def convert_document(path: Path, name: str,
                     image_mode: str = config.IMAGE_MODE) -> tuple[str, list[dict]]:
    """One file → Markdown (plus any injection-scan findings), also saved to PROCESSED_DIR so a
    bad conversion can be inspected after the source file is gone.

    The findings are returned, not just logged: a poisoned upload must be attributable in the job
    result the uploader polls, not only in a log file an operator has to go looking for.
    """
    t = time.perf_counter()
    text = to_markdown(path, image_mode)
    out = config.PROCESSED_DIR / f"{name}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    log.info("convert | %s | %s chars | %.2f s", name, len(text), time.perf_counter() - t)
    findings = scan_for_injection(text, name)
    return text, findings


def load_documents(data_dir: Path = config.DATA_DIR, image_mode: str = config.IMAGE_MODE) -> list[tuple[str, str]]:
    """Every supported file in data_dir, converted to Markdown."""
    return [(str(path.relative_to(data_dir)), convert_document(path, str(path.relative_to(data_dir)), image_mode)[0])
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
        raise ValueError("No files were provided. Attach at least one document and try again.")
    unsupported = [p.name for p in paths if p.suffix.lower() not in SUPPORTED]
    if unsupported:
        raise ValueError(f"These files are not a supported type: {', '.join(unsupported)}. "
                         f"Please upload {_readable_formats()}.")
    # Names only, never full paths: the message reaches an API client, and a server-side path is
    # both meaningless to them and an internal detail (see the API rules in CLAUDE.md).
    missing = [p.name for p in paths if not p.is_file()]
    if missing:
        raise ValueError(f"These files could not be read: {', '.join(missing)}. "
                         "They may have been moved or removed — please upload them again.")

    if names and len(names) != len(paths):
        raise ValueError("names must have one entry per path")

    chunks, converted, chunk_text, flagged = [], [], {}, {}
    for path, name in zip(paths, names or [p.name for p in paths], strict=True):
        text, findings = convert_document(path, name, options.image_mode)
        if findings:
            # Attributable in the result, not only the log: the uploader sees which document
            # tripped the injection scan. Not a rejection — the scan is a detector (see
            # scan_for_injection); the measured defence is at generation time.
            flagged[name] = findings
        doc_chunks = options.chunk(name, text)
        # Hashed from the chunks, not the source Markdown: chunking prepends "Section: ..."
        # headers, so the two never match otherwise — the first version of this check silently
        # found nothing for exactly that reason.
        chunk_text[name] = "\n".join(c.text for c in doc_chunks)
        chunks.extend(doc_chunks)
        converted.append((name, path))
    if not chunks:
        raise ValueError(f"No readable text was found in: {', '.join(p.name for p in paths)}. "
                         "A scanned or image-only file may need OCR enabled.")

    store = get_store()
    # Same content already indexed under a different name? Reported, not rejected: the user may
    # genuinely want two copies, and refusing an upload they just made is worse than telling them.
    # `context.dedup` already keeps duplicate passages out of an answer, so this is about storage
    # and about the user knowing — not about answer quality.
    duplicates = _duplicate_sources(store, chunk_text)

    vectors = embed_passages([c.text for c in chunks])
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
    if duplicates:
        stats["duplicates"] = duplicates
        stats["message"] = _duplicate_message(duplicates)
    if flagged:
        # One entry per document that tripped the injection scan: {source: [{pattern, at, text}]}.
        # The document is still indexed; this flags it for review, attributable by name.
        stats["flagged_for_injection"] = flagged
        log.warning("duplicate content | %s", duplicates)
    log.info("ingest | added | %s", stats)
    return stats


def _duplicate_sources(store, texts: dict[str, str]) -> dict[str, str]:
    """{new name: name it duplicates} for content already in the index under another name.

    A document re-uploaded under its *own* name is not a duplicate — that is how an edited file is
    re-ingested, and `add_documents` replaces its chunks.
    """
    from rag.store import _digest

    try:
        indexed = store.content_digests()
    except Exception as e:
        # A fingerprint is a convenience; losing it must not fail an ingest
        log.warning("could not read content digests (%s: %s)", type(e).__name__, e)
        return {}
    by_digest = {digest: source for source, digest in indexed.items()}
    return {name: by_digest[_digest(text)] for name, text in texts.items()
            if _digest(text) in by_digest and by_digest[_digest(text)] != name}


def _duplicate_message(duplicates: dict[str, str]) -> str:
    """One sentence a person can act on, listing what matched what."""
    pairs = ", ".join(f"{new} (same as {old})" for new, old in sorted(duplicates.items()))
    was, these = ("was", "It") if len(duplicates) == 1 else ("were", "They")
    return (f"{len(duplicates)} uploaded document{'' if len(duplicates) == 1 else 's'} {was} already "
            f"in the library under a different name: {pairs}. {these} can be removed if not needed.")


def remove_documents(sources: list[str]) -> dict:
    """Drop documents from the index by name."""
    if not sources:
        raise ValueError("No documents were named. Say which documents to remove.")
    store = get_store()
    known = store.sources()
    unknown = [s for s in sources if s not in known]
    if unknown:
        raise ValueError(f"These documents are not in the library: {', '.join(unknown)}. "
                         "Check the name against the document list.")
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
