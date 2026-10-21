"""Prompt styles and citation parsing.

naive    — the original baseline: unlabeled context + "answer using the context".
grounded — numbered passages, answer ONLY from them, cite [n] for every claim, fixed "I don't know" sentence.
"""
import re

from rag.retrieval import RetrievedChunk

ABSTAIN_SENTENCE = "I don't know based on the provided documents."

SYSTEM_PROMPTS = {
    "naive": "You are a helpful assistant. Answer the question using the context below.",
    "grounded": f"""You are a documentation assistant. Answer the user's question using ONLY the numbered context passages.

Rules:
1. Use only facts stated in the passages. Do not add background knowledge, assumptions or extra details — even if you know them to be true.
2. Cite the passage number(s) supporting each statement in square brackets, e.g. [1] or [2][3].
3. If the passages do not contain the answer, reply exactly: "{ABSTAIN_SENTENCE}" Do not guess.
4. If the passages answer only part of the question, answer that part (with citations) and say which part is not covered.
5. Be concise. Reply in the same language and style as the question.""",
}
PROMPT_STYLES = tuple(SYSTEM_PROMPTS)


def build_messages(question: str, chunks: list[RetrievedChunk], style: str, system_prompt: str | None = None
                   ) -> list[dict]:
    if style not in SYSTEM_PROMPTS:
        raise ValueError(f"Unknown prompt style {style!r}; expected one of {PROMPT_STYLES}")
    if style == "grounded":
        # Number each passage so the model can cite it; the source helps it say where facts come from
        context = "\n\n".join(f"[{i}] (source: {c.source})\n{c.text}" for i, c in enumerate(chunks, 1))
        user = f"Context passages:\n\n{context}\n\nQuestion: {question}"
    else:
        context = "\n\n---\n\n".join(c.text for c in chunks)
        user = f"Context:\n{context}\n\nQuestion: {question}"
    return [
        {"role": "system", "content": system_prompt or SYSTEM_PROMPTS[style]},
        {"role": "user", "content": user},
    ]


_CODE_RE = re.compile(r"```.*?```|`[^`\n]*`", re.DOTALL)
# Passages are numbered from 1, so [0] is never a citation — it is an array index in prose that
# the author forgot to put in backticks (`arr[0]`), and reporting it as an invalid citation was
# noise that hid real ones.
_CITATION_RE = re.compile(r"\[([1-9]\d*)\]")


def parse_citations(answer: str, chunks: list[RetrievedChunk]) -> dict:
    """Find [n] markers in the answer and map them to chunk IDs.
    Code is stripped first so things like `numbers[0]` aren't mistaken for citations."""
    numbers = sorted({int(n) for n in _CITATION_RE.findall(_CODE_RE.sub(" ", answer or ""))})
    valid = [n for n in numbers if n <= len(chunks)]
    return {
        "cited": [chunks[n - 1].chunk_id for n in valid],
        "invalid": [n for n in numbers if n not in valid],  # cites a passage that wasn't given
    }


def is_abstention(answer: str | None) -> bool:
    return bool(answer) and ABSTAIN_SENTENCE.lower().rstrip(".") in answer.lower()
