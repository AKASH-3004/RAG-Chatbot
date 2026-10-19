"""LLM-as-judge for generation quality: faithfulness, correctness, abstention."""
import json

from groq import BadRequestError

from rag.pipeline import _groq

JUDGE_PROMPT = """You are grading the answer of a retrieval-augmented QA system. Be strict and literal.

<context>
{context}
</context>

Question: {question}
Reference answer: {reference}
System answer: {answer}

Grade the system answer and reply with JSON only, using exactly these keys:
- "faithful": true if EVERY factual claim in the system answer is supported by the context above, else false.
  Judge only against the context, not your own knowledge.
- "unsupported_claims": list of claims in the system answer that the context does not support (empty list if none).
- "correctness": "correct", "partial" or "incorrect" — how well the system answer matches the reference answer.
- "abstained": true if the system answer says the information is not available / it cannot answer, else false."""


def _parse(text: str) -> dict:
    # Tolerate prose or <think> blocks around the JSON object
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"No JSON in judge output: {text[:200]!r}")
    return json.loads(text[start:end + 1])


def judge(question: str, reference: str, answer: str, context: str, model: str) -> dict:
    kwargs = dict(
        model=model,
        temperature=0,
        messages=[{"role": "user", "content": JUDGE_PROMPT.format(
            context=context, question=question, reference=reference, answer=answer)}],
    )
    try:
        resp = _groq().chat.completions.create(response_format={"type": "json_object"}, **kwargs)
    except BadRequestError:
        # Some models don't support JSON mode; fall back to plain output + parsing
        resp = _groq().chat.completions.create(**kwargs)
    verdict = _parse(resp.choices[0].message.content)
    return {
        "faithful": bool(verdict.get("faithful")),
        "unsupported_claims": verdict.get("unsupported_claims") or [],
        "correctness": verdict.get("correctness", "incorrect"),
        "abstained": bool(verdict.get("abstained")),
    }
