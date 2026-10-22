"""Run the golden set through the RAG pipeline and score it.

  python -m evals.run --label baseline                   # retrieval + generation + LLM judge
  python -m evals.run --label baseline --retrieval-only  # fast & free: retrieval metrics only
  python -m evals.run --label k10 --top-k 10 --types hinglish,exact_term
  python -m evals.run --label hybrid-bm25 --retrieval hybrid --lexical-backend bm25 --retrieval-only
  python -m evals.run --label rerank-minilm --reranker cross-encoder/ms-marco-MiniLM-L-6-v2 --retrieval-only

Outputs:
  evals/results/<timestamp>_<label>.json   full per-question details
  evals/results/history.csv                one summary row per run (compare experiments here)
"""
import argparse
import json
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

from evals.judge import judge
from evals.metrics import normalize, retrieval_scores
from evals.report import _fmt, print_report
from evals.scoring import _normalize_number, by_type, summarize
from evals.storage import EVAL_DIR, HISTORY, save
from rag import config
from rag.embedder import count_tokens
from rag.llm import APIConnectionError, APIError, InternalServerError, RateLimitError, set_max_retries
from rag.logger import fmt_seconds, get_logger
from rag.pipeline import _retrieval_label, answer, warm_up
from rag.prompts import is_abstention
from rag.settings import (
    RagSettings,
    add_settings_arguments,
    settings_fields,
    settings_from_args,
)
from rag.store import index_stats

log = get_logger("evals")

MAX_RATE_LIMIT_WAITS = 20


def load_golden(path: Path) -> list[dict]:
    items = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    # Check evidence against what was actually indexed: the Markdown ingest produced from every source
    corpus = normalize(" ".join(p.read_text(encoding="utf-8") for p in config.PROCESSED_DIR.rglob("*.md")))
    if not corpus:
        raise SystemExit(f"No converted documents in {config.PROCESSED_DIR} — run ingest first")
    missing = [(it["id"], e) for it in items for e in it["evidence"] if normalize(e) not in corpus]
    # Not fatal: either a typo in the golden set, or conversion lost the fact (OCR/vision/layout) —
    # in that case those questions *should* fail retrieval, and this list says why
    for qid, e in missing:
        print(f"⚠ evidence not in converted text — typo, or lost in conversion: {qid}: {e!r}")
    return items


def wait_on_rate_limit(fn, *args, **kwargs):
    """Free tier = 8k tokens/min per model. Wait outside the timed call so latency numbers stay honest.
    Also rides out transient network blips / 5xx, which would otherwise kill a 15-minute run."""
    for attempt in range(MAX_RATE_LIMIT_WAITS):
        try:
            return fn(*args, **kwargs)
        except RateLimitError as e:
            wait = float(e.response.headers.get("retry-after", 10)) + 1
            print(f"         rate-limited, waiting {wait:.0f} s ...")
        except (APIConnectionError, InternalServerError) as e:  # APITimeoutError is an APIConnectionError
            wait = min(5 * 2 ** attempt, 60)  # exponential backoff: 5, 10, 20, 40, 60, 60...
            print(f"         {type(e).__name__}, retrying in {wait} s ...")
        time.sleep(wait)
    return fn(*args, **kwargs)


def evaluate_item(item: dict, settings: RagSettings, judge_model: str | None) -> dict:
    res = wait_on_rate_limit(answer, item["question"], settings,
                             generate_answer=judge_model is not None, log_trace=False)
    row = {
        "id": item["id"], "type": item["type"], "question": item["question"],
        "settings_prompt": settings.prompt_style,
        "answer": res.answer,
        "retrieved": [{"chunk_id": c.chunk_id, "score": round(c.score, 4)} for c in res.chunks],
        "timings_s": res.timings_s, "usage": res.usage,
        # Size of what the LLM would read — measurable even in retrieval-only runs
        "context_tokens": sum(count_tokens(c.text) for c in res.chunks),
    }
    if item["evidence"]:
        row.update(retrieval_scores([c.text for c in res.chunks], item["evidence"]))
    if item.get("expect_route") and res.answer is not None:
        # Retrieval-only runs never route (no LLM call), so recording route_ok there would
        # report a meaningless 0.4 instead of "not measured"
        row["route"] = res.route
        row["route_ok"] = item["expect_route"] in ("any", res.route)
        if res.sql:
            row["sql"] = res.sql["query"]
    if item.get("must_contain") and res.answer:
        # Exact-value check for computed answers: the judge is too lenient about numbers
        missing = [v for v in item["must_contain"] if _normalize_number(v) not in _normalize_number(res.answer)]
        row["values_ok"] = not missing
        row["missing_values"] = missing
    if res.verification:
        row["verified"] = res.verification["verified"]
        row["unsupported"] = res.verification["unsupported"]
    if res.answer is not None:
        row["citations"] = res.citations
        row["abstained_rule"] = is_abstention(res.answer)  # exact "I don't know" sentence (grounded prompt)
        if item["evidence"] and res.citations["cited"]:
            # Citation support: does at least one cited chunk actually contain the golden evidence?
            cited_texts = [c.text for c in res.chunks if c.chunk_id in res.citations["cited"]]
            row["citation_supported"] = retrieval_scores(cited_texts, item["evidence"])["hit"]
    if judge_model:
        try:
            # The SQL route has no chunks: grade it against the query and its result rows instead,
            # otherwise every computed answer looks "unsupported" to the judge
            context = (f"SQL query: {res.sql['query']}\nResult rows: {json.dumps(res.sql['rows'], default=str)}"
                       if res.route == "sql" else "\n\n---\n\n".join(c.text for c in res.chunks))
            row["judge"] = wait_on_rate_limit(judge, item["question"], item["reference_answer"], res.answer,
                                              context, judge_model)
        except Exception as e:
            log.exception("Judge failed for %s", item["id"])
            row["judge"] = {"error": f"{type(e).__name__}: {e}"}
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", required=True, help="name for this experiment, e.g. baseline, hybrid, rerank")
    ap.add_argument("--golden", type=Path, default=EVAL_DIR / "golden.jsonl")
    add_settings_arguments(ap)   # one flag per RagSettings field, from its metadata
    ap.add_argument("--judge-model", default=config.JUDGE_MODEL)
    ap.add_argument("--retrieval-only", action="store_true", help="skip generation + judge (no LLM calls)")
    ap.add_argument("--types", help="comma-separated question types to include")
    ap.add_argument("--limit", type=int, help="only the first N questions (quick smoke run)")
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # show progress live even when piped
    # The eval retries 429s itself, outside the timed calls, so latency numbers stay honest.
    # But a question can make several LLM calls (router -> SQL -> answer, plus the judge); if an
    # inner call is rate-limited the whole question would be skipped, so leave a few SDK retries
    # as a safety net. They only affect the rare retried call, not the normal timings.
    set_max_retries(3)

    items = load_golden(args.golden)
    if args.types:
        wanted = set(args.types.split(","))
        items = [it for it in items if it["type"] in wanted]
    items = items[:args.limit] if args.limit else items

    settings = settings_from_args(args)
    if settings.use_cache:
        # An eval must measure the pipeline, not the cache: a second run would otherwise report
        # 0 ms and the previous run's answers, hiding whatever change is being evaluated.
        settings = replace(settings, use_cache=False)
        print("Cache disabled for this run (evals measure the pipeline, not cache hits).")
    judge_model = None if args.retrieval_only else args.judge_model
    index = index_stats()
    mode = "retrieval_only" if args.retrieval_only else "full"
    context_steps = [f.name for f in settings_fields(group="Context assembly") if getattr(settings, f.name)]
    print(f"Eval '{args.label}' | {len(items)} questions | mode={mode} | "
          f"retrieval={_retrieval_label(settings)} | context=[{', '.join(context_steps) or '-'}] | "
          f"prompt={settings.prompt_style} | top_k={settings.top_k} | "
          f"model={settings.model} | judge={judge_model or '-'} | index={index['meta']}")

    warm_up(settings)  # load models first so question #1 isn't charged seconds of cold start (or a download)
    rows, failed = [], []
    for i, item in enumerate(items, 1):
        try:
            row = evaluate_item(item, settings, judge_model)
        except APIError as e:
            # Don't throw away the whole run because one question hit a long API/network outage.
            # Anything else (bug, DB error) is not transient — let it crash instead of skipping everything.
            log.exception("Eval item %s failed", item["id"])
            print(f"  [{i:>2}/{len(items)}] {item['id']} FAILED ({type(e).__name__}: {e}) — skipped")
            failed.append(item["id"])
            continue
        rows.append(row)
        retr = (f"hit={'Y' if row['hit'] else 'N'} rr={row['rr']:.2f}" if "hit" in row
                else f"route={row['route']}" if "route" in row else "(unanswerable)")
        j = row.get("judge", {})
        gen = "" if not j else "judge-error" if "error" in j else \
            f"{j['correctness']:<9} faithful={'Y' if j['faithful'] else 'N'} abstain={'Y' if j['abstained'] else 'N'}"
        print(f"  [{i:>2}/{len(items)}] {item['id']} {item['type']:<12} {retr:<16} {gen}  "
              f"{fmt_seconds(row['timings_s']['total_s'])}")

    if not rows:
        raise SystemExit("Every question failed — nothing saved. See logs/rag.log.")
    summary = summarize(rows, args.top_k)
    summary["questions_scored"] = len(rows)
    summary["questions_failed"] = len(failed)
    types = by_type(rows)
    print_report(summary, types, rows)
    meta = {"label": args.label, "mode": mode, "settings": asdict(settings), "judge_model": judge_model,
            "index": index, "golden": str(args.golden)}
    out = save(args.label, meta, summary, types, rows)
    log.info("eval | label=%s | mode=%s | %s", args.label, mode, {k: _fmt(v) for k, v in summary.items()})
    print(f"\nSaved: {out.relative_to(config.ROOT)}  (+ row in {HISTORY.relative_to(config.ROOT)})")


if __name__ == "__main__":
    main()
