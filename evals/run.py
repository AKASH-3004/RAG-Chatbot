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
import csv
import json
import re
import sys
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from evals.judge import judge
from evals.metrics import mean, normalize, percentile, retrieval_scores
from rag import config
from rag.logger import fmt_seconds, get_logger
from rag.embedder import count_tokens
from rag.llm import APIConnectionError, APIError, InternalServerError, RateLimitError, set_max_retries
from rag.pipeline import RagSettings, answer, warm_up
from rag.prompts import PROMPT_STYLES, is_abstention
from rag.retrieval import LEXICAL_BACKENDS, MODES
from rag.store import index_stats

log = get_logger("evals")

EVAL_DIR = Path(__file__).parent
RESULTS_DIR = EVAL_DIR / "results"
HISTORY = RESULTS_DIR / "history.csv"
CORRECTNESS_SCORE = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}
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


def summarize(rows: list[dict], k: int) -> dict:
    answerable = [r for r in rows if "recall" in r]
    totals = [r["timings_s"]["total_s"] for r in rows]
    gens = [r["timings_s"]["generation_s"] for r in rows if "generation_s" in r["timings_s"]]
    s = {
        f"recall@{k}": mean([r["recall"] for r in answerable]),
        # Stricter cut-offs from the same run: was the first relevant chunk in the top 1 / 3?
        **{f"hit@{n}": mean([float(bool(r["first_rank"]) and r["first_rank"] <= n) for r in answerable])
           for n in (1, 3) if n < k},
        f"hit@{k}": mean([float(r["hit"]) for r in answerable]),
        "mrr": mean([r["rr"] for r in answerable]),
        **({"route_accuracy": mean([float(r["route_ok"]) for r in rows if "route_ok" in r])}
           if any("route_ok" in r for r in rows) else {}),
        **({"value_accuracy": mean([float(r["values_ok"]) for r in rows if "values_ok" in r])}
           if any("values_ok" in r for r in rows) else {}),
        "avg_chunks_sent": mean([len(r["retrieved"]) for r in rows]),
        "avg_context_tokens": mean([r["context_tokens"] for r in rows]),
        "p50_total_s": percentile(totals, 50),
        "p95_total_s": percentile(totals, 95),
        "p95_generation_s": percentile(gens, 95),
        "avg_prompt_tokens": mean([r["usage"]["prompt_tokens"] for r in rows if r["usage"]]),
        "avg_completion_tokens": mean([r["usage"]["completion_tokens"] for r in rows if r["usage"]]),
    }
    judged = [r for r in rows if "judge" in r and "error" not in r["judge"]]
    if judged:
        # Answerable = retrievable evidence, or a value the SQL route should compute
        ans_j = [r for r in judged if "recall" in r or "values_ok" in r]
        # Genuinely unanswerable items only: no retrievable evidence and no value to compute.
        # A SQL-route answer has no chunk evidence either, but it should NOT have abstained.
        unans_j = [r for r in judged if "recall" not in r and "values_ok" not in r]
        s["faithfulness"] = mean([float(r["judge"]["faithful"]) for r in judged])
        s["correctness"] = mean([CORRECTNESS_SCORE.get(r["judge"]["correctness"], 0.0) for r in ans_j])
        # Unanswerable questions: the right behaviour is to say "I don't know"
        s["abstention_accuracy"] = mean([float(r["judge"]["abstained"]) for r in unans_j])
        # Answerable questions where the system wrongly refused
        s["false_abstention"] = mean([float(r["judge"]["abstained"]) for r in ans_j])
        s["judge_errors"] = len(rows) - len(judged)
    # Citations: only answerable questions where the model actually answered (didn't say "I don't know")
    answered = [r for r in rows if "recall" in r and "citations" in r and not r["abstained_rule"]]
    if answered:
        s["citation_rate"] = mean([float(bool(r["citations"]["cited"])) for r in answered])
        cited = [r for r in answered if "citation_supported" in r]
        s["citation_support"] = mean([float(r["citation_supported"]) for r in cited])
        s["invalid_citations"] = sum(len(r["citations"]["invalid"]) for r in answered)
    return s


def by_type(rows: list[dict]) -> dict:
    out = {}
    for t in sorted({r["type"] for r in rows}):
        group = [r for r in rows if r["type"] == t]
        judged = [r for r in group if "judge" in r and "error" not in r["judge"]]
        out[t] = {
            "n": len(group),
            "recall": mean([r["recall"] for r in group if "recall" in r]),
            "mrr": mean([r["rr"] for r in group if "rr" in r]),
            "correctness": mean([CORRECTNESS_SCORE.get(r["judge"]["correctness"], 0.0)
                                 for r in judged if "recall" in r]),
            "abstained": mean([float(r["judge"]["abstained"]) for r in judged]),
        }
    return out


def _normalize_number(text: str) -> str:
    """Compare numbers regardless of formatting: "4,303,898" / "4303898" / "43,03,898" all match."""
    return re.sub(r"(?<=\d)[,\s](?=\d)", "", str(text)).lower()


def _fmt(v, seconds=False) -> str:
    if v is None:
        return "—"
    return fmt_seconds(v) if seconds else f"{v:.3f}" if isinstance(v, float) else str(v)


def print_report(summary: dict, types: dict, rows: list[dict]) -> None:
    print("\n=== Summary ===")
    for key, v in summary.items():
        print(f"  {key:<22} {_fmt(v, seconds=key.endswith('_s'))}")

    print("\n=== By question type ===")
    print(f"  {'type':<14}{'n':>3}  {'recall':>7}  {'mrr':>7}  {'correct':>8}  {'abstain':>8}")
    for t, m in types.items():
        print(f"  {t:<14}{m['n']:>3}  {_fmt(m['recall']):>7}  {_fmt(m['mrr']):>7}  "
              f"{_fmt(m['correctness']):>8}  {_fmt(m['abstained']):>8}")

    print("\n=== Failures (read these!) ===")
    any_fail = False
    for r in rows:
        problems = []
        if "recall" in r and r["recall"] < 1:
            problems.append(f"retrieval missed {len(r['missing_evidence'])} evidence (first hit rank: {r['first_rank']})")
        if r.get("route_ok") is False:
            problems.append(f"wrong route: took {r['route']}")
        if r.get("values_ok") is False:
            problems.append(f"answer missing expected value(s): {r['missing_values']}")
        j = r.get("judge", {})
        if "error" in j:
            problems.append(f"judge error: {j['error']}")
        elif j:
            if not j["faithful"]:
                problems.append(f"UNFAITHFUL: {j['unsupported_claims']}")
            if ("recall" in r or "values_ok" in r) and j["correctness"] != "correct":
                problems.append(f"answer {j['correctness']}")
            if "recall" not in r and "values_ok" not in r and not j["abstained"]:
                problems.append("should have said 'I don't know' but answered")
            if r["settings_prompt"] == "grounded" and "abstained_rule" in r and r["abstained_rule"] != j["abstained"]:
                problems.append(f"judge says abstained={j['abstained']} but exact 'I don't know' sentence "
                                f"{'IS' if r['abstained_rule'] else 'is NOT'} present — check the judge")
        if "citations" in r and r["settings_prompt"] == "grounded" and "recall" in r and not r["abstained_rule"]:
            if not r["citations"]["cited"]:
                problems.append("answer has no citations")
            elif r.get("citation_supported") is False:
                problems.append(f"cited {r['citations']['cited']} but none contains the evidence")
            if r["citations"]["invalid"]:
                problems.append(f"cites passages that don't exist: {r['citations']['invalid']}")
        if problems:
            any_fail = True
            print(f"  {r['id']} [{r['type']}] {r['question']}")
            for p in problems:
                print(f"      - {p}")
    if not any_fail:
        print("  none 🎉")


def save(label: str, meta: dict, summary: dict, types: dict, rows: list[dict]) -> Path:
    RESULTS_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = RESULTS_DIR / f"{stamp}_{label}.json"
    out.write_text(json.dumps({**meta, "summary": summary, "by_type": types, "rows": rows},
                              indent=2, ensure_ascii=False), encoding="utf-8")

    index = meta["index"].get("meta", {})
    record = {
        "timestamp": stamp, "label": label, "mode": meta["mode"],
        "chunking": index.get("chunking"), "chunk_size": index.get("chunk_size"), "overlap": index.get("overlap"),
        "max_tokens": index.get("max_tokens"), "headers": index.get("headers"), "index_chunks": meta["index"]["chunks"],
        "retrieval": meta["settings"]["retrieval"], "lexical_backend": meta["settings"]["lexical_backend"],
        "reranker": meta["settings"]["reranker"] or "",
        "dynamic_k_margin": meta["settings"]["dynamic_k_margin"] if meta["settings"]["dynamic_k"] else "",
        "context_steps": "+".join(step for step in ("expand_parents", "dedup", "merge_adjacent", "compress")
                                  if meta["settings"][step]),
        "compress_margin": meta["settings"]["compress_margin"] if meta["settings"]["compress"] else "",
        "prompt_style": meta["settings"]["prompt_style"],
        "top_k": meta["settings"]["top_k"], "model": meta["settings"]["model"],
        **{k: round(v, 4) if isinstance(v, float) else v for k, v in summary.items()},
    }
    new_file = not HISTORY.exists()
    if not new_file:
        # Columns differ between retrieval-only and full runs; union them so the CSV stays rectangular
        with HISTORY.open(encoding="utf-8") as f:
            old_rows = list(csv.DictReader(f))
        fields = list(dict.fromkeys([*(old_rows[0].keys() if old_rows else []), *record]))
        with HISTORY.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows([*old_rows, record])
    else:
        with HISTORY.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(record))
            w.writeheader()
            w.writerow(record)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", required=True, help="name for this experiment, e.g. baseline, hybrid, rerank")
    ap.add_argument("--golden", type=Path, default=EVAL_DIR / "golden.jsonl")
    ap.add_argument("--top-k", type=int, default=config.TOP_K)
    ap.add_argument("--retrieval", choices=MODES, default=config.RETRIEVAL_MODE)
    ap.add_argument("--lexical-backend", choices=LEXICAL_BACKENDS, default=config.LEXICAL_BACKEND)
    ap.add_argument("--reranker", default=config.RERANKER,
                    help=f"cross-encoder model name, or 'none'. Options: {', '.join(config.RERANKER_MODELS)}")
    ap.add_argument("--dynamic-k", action=argparse.BooleanOptionalAction, default=config.DYNAMIC_K,
                    help="with a reranker: keep only chunks within --margin of the best score")
    ap.add_argument("--margin", type=float, default=config.DYNAMIC_K_MARGIN, help="dynamic-k score margin")
    ap.add_argument("--expand-parents", action=argparse.BooleanOptionalAction, default=config.EXPAND_PARENTS,
                    help="parent_child index: send parent sections instead of matched children")
    ap.add_argument("--dedup", action=argparse.BooleanOptionalAction, default=config.DEDUP)
    ap.add_argument("--merge-adjacent", action=argparse.BooleanOptionalAction, default=config.MERGE_ADJACENT)
    ap.add_argument("--compress", action=argparse.BooleanOptionalAction, default=config.COMPRESS)
    ap.add_argument("--compress-margin", type=float, default=config.COMPRESS_MARGIN)
    ap.add_argument("--sql-routing", action=argparse.BooleanOptionalAction, default=config.SQL_ROUTING,
                    help="route spreadsheet aggregation questions to text-to-SQL")
    ap.add_argument("--prompt-style", choices=PROMPT_STYLES, default=config.PROMPT_STYLE)
    ap.add_argument("--model", default=config.LLM_MODEL)
    ap.add_argument("--judge-model", default=config.JUDGE_MODEL)
    ap.add_argument("--retrieval-only", action="store_true", help="skip generation + judge (no LLM calls)")
    ap.add_argument("--types", help="comma-separated question types to include")
    ap.add_argument("--limit", type=int, help="only the first N questions (quick smoke run)")
    args = ap.parse_args()
    if args.reranker in ("none", ""):
        args.reranker = None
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

    settings = RagSettings(top_k=args.top_k, retrieval=args.retrieval,
                           lexical_backend=args.lexical_backend, reranker=args.reranker,
                           dynamic_k=args.dynamic_k, dynamic_k_margin=args.margin,
                           expand_parents=args.expand_parents, dedup=args.dedup, merge_adjacent=args.merge_adjacent,
                           compress=args.compress, compress_margin=args.compress_margin,
                           prompt_style=args.prompt_style, sql_routing=args.sql_routing, model=args.model)
    judge_model = None if args.retrieval_only else args.judge_model
    index = index_stats()
    mode = "retrieval_only" if args.retrieval_only else "full"
    print(f"Eval '{args.label}' | {len(items)} questions | mode={mode} | retrieval={args.retrieval}"
          f"{'' if args.retrieval == 'dense' else ':' + args.lexical_backend} | reranker={args.reranker or '-'}"
          f"{f' dynamic_k(margin={args.margin})' if args.reranker and args.dynamic_k else ''} | "
          f"context=[{', '.join(k for k in ('dedup', 'merge_adjacent', 'compress') if getattr(args, k)) or '-'}] | "
          f"prompt={args.prompt_style} | top_k={args.top_k} | "
          f"model={args.model} | judge={judge_model or '-'} | index={index['meta']}")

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
