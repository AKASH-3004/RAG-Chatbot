"""Chunking strategies.

fixed_words — baseline: N words with overlap, blind to structure (cuts code blocks, sections, sentences).
structure   — follows the markdown: sections by heading, code blocks and paragraphs kept whole,
              sized in *tokens* so nothing exceeds the embedding/reranker 512-token window.
              Optional contextual header: "Section: Doc > 15. Promises" prepended to every chunk.
parent_child — small children (paragraph/code-block level) are searched; their structure-chunk
              parent is what the LLM reads.
"""
import re
from dataclasses import dataclass

from rag import config
from rag.embedder import count_tokens

STRATEGIES = ("fixed_words", "structure", "parent_child")


@dataclass
class Chunk:
    chunk_id: str
    source: str
    text: str
    parent_id: str | None = None      # parent-child: the section this child belongs to
    parent_text: str | None = None


def chunk_fixed(source: str, text: str,
                size: int = config.CHUNK_SIZE_WORDS,
                overlap: int = config.CHUNK_OVERLAP_WORDS) -> list[Chunk]:
    """Naive chunking: split on words, ignore document structure (headings etc)."""
    if not 0 <= overlap < size:
        raise ValueError(f"overlap ({overlap}) must be >= 0 and smaller than size ({size})")
    words = text.split()
    chunks = []
    step = size - overlap
    for i, start in enumerate(range(0, max(len(words), 1), step)):
        piece = words[start:start + size]
        if not piece:
            break
        chunks.append(Chunk(f"{source}::{i}", source, " ".join(piece)))
        if start + size >= len(words):
            break
    return chunks


# ---------------- Structure-aware ----------------

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE = "```"


@dataclass
class _Section:
    path: list[str]      # heading titles from the top, e.g. ["JavaScript Complete Notes", "15. Promises"]
    group: tuple         # sections are only packed together if they share this (their level-2 ancestor)
    body: str            # includes the section's own heading line


def _split_sections(text: str) -> list[_Section]:
    sections, stack, lines, in_code = [], [], [], False

    def flush():
        body = "\n".join(lines).strip()
        # Skip heading-only sections (e.g. a document title with nothing under it) — no content to retrieve
        if body and not (len(body.splitlines()) == 1 and _HEADING_RE.match(body)):
            path = [title for _, title in stack]
            sections.append(_Section(path, tuple(path[:2]), body))

    for line in text.splitlines():
        if line.strip().startswith(_FENCE):
            in_code = not in_code
        m = None if in_code else _HEADING_RE.match(line)
        if m:
            flush()
            lines = []
            level = len(m.group(1))
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, m.group(2).replace("**", "").strip()))  # converters often bold headings
        lines.append(line)
    flush()
    return sections


def split_blocks(body: str) -> list[str]:
    """Paragraphs split on blank lines; a fenced code block is always one block."""
    blocks, current, in_code = [], [], False
    for line in body.splitlines():
        if line.strip().startswith(_FENCE):
            in_code = not in_code
        if not in_code and not line.strip() and not line.strip().startswith(_FENCE):
            if current:
                blocks.append("\n".join(current))
                current = []
            continue
        current.append(line)
    if current:
        blocks.append("\n".join(current))
    return blocks


def _pack(pieces: list[str], budget: int, sep: str) -> list[str]:
    """Greedily pack pieces into groups of at most `budget` tokens (a single oversized piece stands alone)."""
    out, current = [], []
    for piece in pieces:
        candidate = sep.join([*current, piece])
        if current and count_tokens(candidate) > budget:
            out.append(sep.join(current))
            current = [piece]
        else:
            current.append(piece)
    if current:
        out.append(sep.join(current))
    return out


# Sentence end followed by whitespace. Kept simple on purpose: this only has to break up prose
# that is already too long, so splitting after "e.g." now and then is harmless.
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def _split_line(line: str, budget: int) -> list[str]:
    """Break one over-long line into parts that fit: by sentence, then by word.

    Without this, a paragraph written as a single line could not be split at all — it became one
    oversized chunk that the embedder and reranker silently truncate at their 512-token window,
    so the tail of the text was indexed as if it did not exist.
    """
    if count_tokens(line) <= budget:
        return [line]
    sentences = _pack(_SENTENCE_END.split(line), budget, " ")
    # A single sentence can still be too long (minified code, a run-on paragraph): fall back to words
    return [part for s in sentences
            for part in ([s] if count_tokens(s) <= budget else _pack(s.split(" "), budget, " "))]


def _fit(body: str, budget: int) -> list[str]:
    """Split one section into parts that fit the budget: by block, then line, then sentence/word."""
    if count_tokens(body) <= budget:
        return [body]
    pieces = []
    for block in split_blocks(body):
        if count_tokens(block) <= budget:
            pieces.append(block)
            continue
        lines = [part for line in block.splitlines() for part in _split_line(line, budget)]
        pieces.extend(_pack(lines, budget, "\n"))
    return _pack(pieces, budget, "\n\n")


def chunk_structure(source: str, text: str,
                    max_tokens: int = config.CHUNK_MAX_TOKENS,
                    headers: bool = config.CHUNK_HEADERS) -> list[Chunk]:
    def header(path: list[str]) -> str:
        return f"Section: {' > '.join(path)}\n\n" if headers and path else ""

    # 1) Pack consecutive small sections that share a parent (e.g. "For Loop" + "While Loop" under "6. Loops")
    groups: list[tuple[list[str], list[str]]] = []  # (header path, section bodies)
    for sec in _split_sections(text):
        if groups and groups[-1][0] == list(sec.group) and len(sec.path) > 2:
            groups[-1][1].append(sec.body)
        else:
            groups.append((list(sec.group) if len(sec.path) > 2 else sec.path, [sec.body]))

    # 2) Fit each group into the token budget (the header's tokens count against it)
    texts = []
    for path, bodies in groups:
        h = header(path)
        budget = max_tokens - count_tokens(h)
        for part in _pack([p for body in bodies for p in _fit(body, budget)], budget, "\n\n"):
            texts.append(h + part)
    return [Chunk(f"{source}::{i}", source, t) for i, t in enumerate(texts)]


# ---------------- Parent-child ----------------

_HEADER_RE = re.compile(r"^Section: [^\n]*\n\n")


def chunk_parent_child(source: str, text: str,
                       parent_max_tokens: int = config.CHUNK_MAX_TOKENS,
                       child_max_tokens: int = config.CHILD_MAX_TOKENS,
                       headers: bool = config.CHUNK_HEADERS) -> list[Chunk]:
    """Small children are what gets embedded and searched (precise matches);
    each one points to its structure-chunk parent, which is what the LLM reads (full context)."""
    children = []
    for parent in chunk_structure(source, text, parent_max_tokens, headers):
        m = _HEADER_RE.match(parent.text)
        header = m.group(0) if m else ""
        body = parent.text[len(header):]
        budget = child_max_tokens - count_tokens(header)
        pieces = _pack([p for block in split_blocks(body) for p in _fit(block, budget)], budget, "\n\n")
        for j, piece in enumerate(pieces):
            children.append(Chunk(f"{parent.chunk_id}.{j}", source, header + piece,
                                  parent_id=parent.chunk_id, parent_text=parent.text))
    return children
