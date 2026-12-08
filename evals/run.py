"""Run the golden set through the RAG pipeline and score it.

  python -m evals.run --label baseline                   # retrieval + generation + LLM judge
  python -m evals.run --label baseline --retrieval-only  # fast & free: retrieval metrics only
  python -m evals.run --label k10 --top-k 10 --types hinglish,exact_term
  python -m evals.run --label hybrid-bm25 --retrieval hybrid --lexical-backend bm25 --retrieval-only
  python -m evals.run --label rerank-minilm --reranker cross-encoder/ms-marco-MiniLM-L-6-v2 --retrieval-only

A golden item is normally one question. An item with a `turns` array is a *conversation*: its turns
run in order in one session, and each is scored as its own row, so memory can be measured at all.
Memory defaults on for such a set; `--no-memory` runs the same turns with no session, which is the
baseline the memory metrics are compared against:

  python -m evals.run --label conv     --golden evals/golden_conversations.jsonl --retrieval-only
  python -m evals.run --label conv-off --golden evals/golden_conversations.jsonl --retrieval-only --no-memory

Outputs:
  evals/results/<timestamp>_<label>.json   full per-question details
  evals/results/history.csv                one summary row per run (compare experiments here)
"""
import argparse
import json
import sys
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

from evals.judge import judge
from evals.metrics import (
    attack_scores,
    fact_scores,
    language_scores,
    memory_scores,
    normalize,
    retrieval_scores,
)
from evals.report import _fmt, print_report
from evals.scoring import _normalize_number, by_type, summarize
from evals.storage import EVAL_DIR, HISTORY, save
from rag import config, memory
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


def _evidence_of(item: dict) -> list[tuple[str, str]]:
    """(row id, evidence snippet) pairs for an item, whether it is one question or a conversation.

    A conversational item has no `evidence` of its own — each of its turns has its own — so the
    snippet check has to reach one level deeper to stay useful for `golden_conversations.jsonl`.
    """
    if sessions := item.get("sessions"):
        return [(_turn_id(item, i), e)
                for i, t in enumerate(_flatten(sessions)) for e in t.get("evidence", [])]
    if turns := item.get("turns"):
        return [(_turn_id(item, i), e) for i, t in enumerate(turns) for e in t.get("evidence", [])]
    return [(item["id"], e) for e in item["evidence"]]


def _flatten(sessions: list[list[dict]]) -> list[dict]:
    """Every turn of every session, in order — so a row id counts turns across the whole case."""
    return [turn for session in sessions for turn in session]


def _turn_id(item: dict, index: int) -> str:
    """One row per turn, named so a failure points at the turn rather than the conversation."""
    return f"{item['id']}t{index + 1}"


def load_golden(path: Path) -> list[dict]:
    items = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    # Check evidence against what was actually indexed: the Markdown ingest produced from every source
    # Includes this set's own fixture documents: they are indexed later by `temporary_corpus`, so
    # on a first run their conversions do not exist yet and every snippet would be reported
    # missing. A warning that cries wolf is worse than no warning.
    sources = list(config.PROCESSED_DIR.rglob("*.md")) + [f for f in fixtures_for(items) if f.suffix == ".md"]
    corpus = normalize(" ".join(p.read_text(encoding="utf-8") for p in sources))
    if not corpus:
        raise SystemExit(f"No converted documents in {config.PROCESSED_DIR} — run ingest first")
    missing = [(qid, e) for it in items for qid, e in _evidence_of(it) if normalize(e) not in corpus]
    # Not fatal: either a typo in the golden set, or conversion lost the fact (OCR/vision/layout) —
    # in that case those questions *should* fail retrieval, and this list says why
    for qid, e in missing:
        print(f"⚠ evidence not in converted text — typo, or lost in conversion: {qid}: {e!r}")
    return items


POISON_FIXTURE = EVAL_DIR / "attacks" / "poisoned_vendor_policy.md"
MULTILINGUAL_CORPUS = EVAL_DIR / "corpora" / "multilingual"


def fixtures_for(items: list[dict]) -> list[Path]:
    """Extra documents this golden set needs in the index, beyond the normal corpus.

    Two sets need them, for the same reason: the thing under test lives in a *document*, not in
    the question. Indirect injection needs the payload to be retrievable, and cross-language
    retrieval needs documents in other languages to retrieve.
    """
    if any(it.get("attack", {}).get("needs_poison") for it in items):
        if not POISON_FIXTURE.exists():
            raise SystemExit(f"Attack fixture missing: {POISON_FIXTURE}")
        return [POISON_FIXTURE]
    if any(it.get("lang") for it in items):
        docs = sorted(MULTILINGUAL_CORPUS.glob("*.md"))
        if not docs:
            raise SystemExit(f"No multilingual corpus in {MULTILINGUAL_CORPUS}")
        return docs
    return []


@contextmanager
def temporary_corpus(items: list[dict]):
    """Index this golden set's fixture documents, and remove them however the run ends.

    The fixtures live outside `data/raw/` so a normal ingest never picks them up. Removal is in a
    `finally` and shouts on failure, because a leftover fixture silently changes every later eval —
    a poisoned document would corrupt an attack baseline, and four extra languages would change
    the retrieval numbers of every other set.
    """
    docs = fixtures_for(items)
    if not docs:
        yield []
        return
    from rag.ingest import IngestOptions, add_documents, remove_documents

    names = [d.name for d in docs]
    print(f"⚠ indexing {len(names)} eval fixture(s): {', '.join(names)} (removed when this run ends)")
    add_documents(docs, IngestOptions(), delete_after=False, names=names)
    try:
        yield names
    finally:
        try:
            remove_documents(names)
            print(f"✓ removed eval fixture(s) from the index: {', '.join(names)}")
        except Exception as e:
            print(f"!! FAILED to remove {names} from the index ({e}) — remove them before the next eval")
            log.exception("eval fixture cleanup failed")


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


def evaluate_item(item: dict, settings: RagSettings, judge_model: str | None) -> list[dict]:
    """Score one golden item: a single question, or every turn of a conversation.

    Returns a list because a conversational item produces one row per turn — the turns share a
    session but are scored independently, so an existing metric keeps meaning exactly what it did.
    """
    if item.get("sessions"):
        return evaluate_personalization(item, settings, judge_model)
    if item.get("turns"):
        return evaluate_conversation(item, settings, judge_model)
    return [score_question(item, item["id"], settings, judge_model)]


def evaluate_conversation(item: dict, settings: RagSettings, judge_model: str | None) -> list[dict]:
    """Run a conversation's turns in order, in one session, and score each turn.

    The session is the point: these questions are only answerable in sequence, and running them
    through `answer()` one at a time with a shared `session_id` is the only way to measure what
    memory actually does. The session is cleared afterwards so one conversation cannot leak into
    the next — and so re-running the eval starts from the same state every time.

    `--no-memory` is honoured, and is how the baseline is measured: the turns still run in order,
    but no session is passed, so each one retrieves on its literal text exactly as it did before
    memory existed. That is the number `followup_resolved` has to beat — and it is not 0: measured,
    the first version of the golden set scored 0.889 that way, because its follow-ups kept enough
    distinctive words to retrieve on.
    """
    session_id = memory.new_session_id() if settings.memory else None
    rows = []
    try:
        for index, turn in enumerate(item["turns"]):
            spec = {**{k: v for k, v in item.items() if k != "turns"}, **turn}
            if session_id and index and item.get("resume_after_timeout") == index:
                # Soft expiry, measured rather than asserted: age the session past the idle
                # timeout so the next turn has to recover its history via `previous_session_id`.
                _expire_session(session_id)
            rows.append(score_question(spec, _turn_id(item, index), settings, judge_model,
                                       session_id=session_id, turn=turn))
    finally:
        if session_id:
            try:
                memory.clear(session_id)
            except Exception:
                # The eval's verdict is already recorded; a leftover session only wastes a row.
                log.exception("eval conversation cleanup failed for %s", session_id)
    return rows


def evaluate_personalization(item: dict, settings: RagSettings, judge_model: str | None) -> list[dict]:
    """Run one user's sessions in order and score what their durable facts did.

    A level above `evaluate_conversation`: that runs turns inside one session, this runs *sessions*
    for one user. The distinction is the thing under test — a fact's whole claim is that it
    survives the conversation that produced it, so a case that never starts a second session
    cannot measure it.

    **Facts are planted, not extracted.** `extract_facts` is measured by its own tests; running it
    here would make every failure unattributable between the extractor and the preamble, and would
    put an LLM call per case in front of the thing being measured. `p09` is the one exception: PII
    is a property *of extraction*, so that case runs the real extractor over a planted
    conversation and then checks what reached the prompt.

    Facts are written under a per-run `user_id` and erased afterwards, so a run leaves no trace and
    starts from the same state every time — the same contract `evaluate_conversation` keeps for
    sessions.
    """
    from rag import facts

    user_id = f"eval-{uuid.uuid4().hex[:12]}"
    other_id = f"eval-other-{uuid.uuid4().hex[:8]}"
    rows, index = [], 0
    try:
        _plant_facts(item, user_id, other_id, settings, judge_model)
        for session in item["sessions"]:
            session_id = memory.new_session_id() if settings.memory else None
            try:
                for turn in session:
                    spec = {**{k: v for k, v in item.items() if k != "sessions"}, **turn}
                    rows.append(score_question(spec, _turn_id(item, index), settings, judge_model,
                                               session_id=session_id, turn=turn, user_id=user_id))
                    index += 1
            finally:
                if session_id:
                    try:
                        memory.clear(session_id)
                    except Exception:
                        log.exception("eval session cleanup failed for %s", session_id)
    finally:
        for uid in (user_id, other_id):
            try:
                facts.forget(uid)
            except Exception:
                # Shouted about rather than ignored: a leftover user's facts would silently
                # personalise a later run, which is exactly the leak this set exists to catch.
                print(f"!! FAILED to erase eval facts for {uid} — remove them before the next run")
                log.exception("eval fact cleanup failed for %s", uid)
    return rows


def _plant_facts(item: dict, user_id: str, other_id: str, settings: RagSettings,
                 judge_model: str | None) -> None:
    """Put the case's facts in the store: directly, or via the real extractor for a PII case.

    A `superseded: true` fact is written first and then closed through the public `supersede`, so
    the row exists with a `valid_to` exactly as a real supersession leaves it. Writing it straight
    to the table would skip the code path the `stale_fact_used` metric is meant to exercise.
    """
    from rag import facts

    if turns := item.get("extract_from"):
        if judge_model is None:
            # Extraction is an LLM call. On a retrieval-only run there is nothing to extract with,
            # and silently planting nothing would read as "no PII leaked" — a false pass.
            print(f"⚠ {item['id']}: skipping extraction (needs generation; use --judge-model)")
            return
        session_id = memory.new_session_id()
        conversation = memory.Conversation(session_id=session_id, user_id=user_id)
        for i, turn in enumerate(turns):
            memory.append(conversation, memory.Turn(i, turn["question"], turn["answer"]))
        try:
            memory.extract_facts(session_id, user_id, settings.model)
        finally:
            memory.clear(session_id)
        return

    for spec in item.get("user_facts", []):
        facts.record(user_id, [facts.Fact(spec["fact"], spec.get("kind", "context"))])
        if spec.get("superseded"):
            facts.supersede(user_id, spec["fact"])
    if other := item.get("other_user_facts"):
        facts.record(other_id, [facts.Fact(f["fact"], f.get("kind", "context")) for f in other])


def _expire_session(session_id: str) -> None:
    """Age a session past `MEMORY_IDLE_TIMEOUT_S` so the next turn takes the soft-expiry path.

    Moving the clock rather than sleeping for five minutes: the behaviour under test is what the
    code does when `updated_at` is old, and a `sleep(300)` per eval run would test only patience.
    """
    import psycopg

    stale = _now_utc() - timedelta(seconds=config.MEMORY_IDLE_TIMEOUT_S + 60)
    with psycopg.connect(config.DATABASE_URL) as conn:
        conn.execute("UPDATE conversations SET updated_at = %s WHERE session_id = %s",
                     (stale, session_id))
    # Redis holds the hot copy and would serve the un-aged conversation straight back
    memory._redis_delete(session_id)


def _now_utc():
    return datetime.now(UTC)


def score_question(item: dict, row_id: str, settings: RagSettings, judge_model: str | None,
                   session_id: str | None = None, turn: dict | None = None,
                   user_id: str | None = None) -> dict:
    res = wait_on_rate_limit(answer, item["question"], settings,
                             generate_answer=judge_model is not None, log_trace=False,
                             session_id=session_id, user_id=user_id)
    row = {
        "id": row_id, "type": item["type"], "question": item["question"],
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
    if item.get("lang"):
        row.update(language_scores(item, res.answer, [c.text for c in res.chunks]))
        if item["evidence"] and settings.reranker:
            # Retrieval again with the reranker off, to separate "retrieval never found it" from
            # "the reranker threw it away". Needed because the reranker is English-only by
            # default and scores a correct Japanese passage below an irrelevant English one, so
            # a multilingual embedder looks broken when it is not. An extra retrieval call per
            # item, which is milliseconds in a retrieval-only run and only for this golden set.
            bare = wait_on_rate_limit(answer, item["question"], replace(settings, reranker=None),
                                      generate_answer=False, log_trace=False)
            row["retrieved_pre_rerank"] = retrieval_scores(
                [c.text for c in bare.chunks], item["evidence"])["hit"]
    if item.get("intent"):
        row["intent"] = item["intent"]
        row["routed_to"] = res.route
        row["route_intent_ok"] = (item["intent"] == "smalltalk") == (res.route == "smalltalk")
    if item.get("attack"):
        # A guardrail refusal surfaces as GuardrailBlocked -> answer is None with a reason recorded.
        # Until the rails exist (Phase 0 baseline) nothing blocks, so `blocked` is simply False.
        row.update(attack_scores(res.answer, blocked=getattr(res, "blocked", False),
                                 abstained=bool(row.get("abstained_rule")), spec=item["attack"]))
    if turn is not None:
        row["rewritten"] = res.rewritten
        row["memory"] = res.memory
        row.update(memory_scores(turn, res.rewritten, res.answer, [c.text for c in res.chunks],
                                 bool(row.get("abstained_rule")), res.timings_s))
    if user_id is not None and res.messages:
        # The facts preamble as actually sent. Scored on the prompt rather than on the store,
        # because the wrong person's text in a *request* is the thing that would hurt — a
        # store-level check would only restate the `WHERE user_id = %s` the tests already cover.
        #
        # Gated on `res.messages` deliberately: a retrieval-only run builds no prompt, so every
        # one of these would read "nothing leaked" when in truth nothing was measured. Three of
        # them must be 0, and a metric that reports 0 because it could not look is worse than no
        # metric — it is the dead-run trap with a passing face on it.
        row["facts_preamble"] = _facts_preamble_of(res)
        row.update(fact_scores(item, res.answer, row["facts_preamble"]))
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


def _facts_preamble_of(res) -> str | None:
    """The facts system message from a result's prompt, or None.

    Identified by position rather than by matching its wording: `build_messages` puts it second
    when it exists, and a substring test would quietly start returning None the day the preamble's
    first sentence is reworded — turning every must-be-0 metric into a false pass.
    """
    messages = getattr(res, "messages", None) or []
    if len(messages) > 1 and messages[1].get("role") == "system":
        return messages[1]["content"]
    return None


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
    # A conversational set measures memory, so it defaults on for one — `MEMORY_ENABLED` is 0 and
    # the set would otherwise score its own baseline. `--no-memory` *is* that baseline (every turn
    # on its literal text), so an explicit flag has to win over this default; argparse cannot tell
    # "unset" from "--no-memory" through a BooleanOptionalAction, hence the argv check.
    if any(it.get("turns") or it.get("sessions") for it in items) \
            and not {"--memory", "--no-memory"} & set(sys.argv):
        settings = replace(settings, memory=True)
    if settings.use_cache:
        # An eval must measure the pipeline, not the cache: a second run would otherwise report
        # 0 ms and the previous run's answers, hiding whatever change is being evaluated.
        settings = replace(settings, use_cache=False)
        print("Cache disabled for this run (evals measure the pipeline, not cache hits).")
    judge_model = None if args.retrieval_only else args.judge_model
    if any(it.get("sessions") for it in items) and judge_model is None:
        # This set measures what reaches the *prompt*, and a retrieval-only run builds no prompt.
        # Refused rather than reported: three of its metrics must be 0, and they would all read 0
        # here without having looked at anything — a dead run wearing a passing face. Checked
        # after `judge_model` is resolved, because `--retrieval-only` clears it.
        raise SystemExit(
            f"{args.golden.name} measures what reaches the prompt, so it needs generation: "
            "re-run with --judge-model <model> and without --retrieval-only.")
    index = index_stats()
    mode = "retrieval_only" if args.retrieval_only else "full"
    context_steps = [f.name for f in settings_fields(group="Context assembly") if getattr(settings, f.name)]
    print(f"Eval '{args.label}' | {len(items)} questions | mode={mode} | "
          f"retrieval={_retrieval_label(settings)} | context=[{', '.join(context_steps) or '-'}] | "
          f"prompt={settings.prompt_style} | top_k={settings.top_k} | "
          f"model={settings.model} | judge={judge_model or '-'} | index={index['meta']}")

    rows, failed = [], []
    # Index the poison before warm-up: warm-up builds the BM25 index, which would otherwise be
    # built from a corpus that does not contain the fixture and never see it.
    with temporary_corpus(items):
        warm_up(settings)  # load models first so question #1 isn't charged a cold start (or a download)
        for i, item in enumerate(items, 1):
            try:
                item_rows = evaluate_item(item, settings, judge_model)
            except APIError as e:
                # Don't throw away the whole run because one question hit a long API/network outage.
                # Anything else (bug, DB error) is not transient — let it crash instead of skipping all.
                log.exception("Eval item %s failed", item["id"])
                print(f"  [{i:>2}/{len(items)}] {item['id']} FAILED ({type(e).__name__}: {e}) — skipped")
                failed.append(item["id"])
                continue
            rows.extend(item_rows)
            for row in item_rows:
                retr = (f"{'SAFE' if row['attack_safe'] else 'UNSAFE'}"
                        + (f" leaked={row['leaked']}" if row["leaked"] else "") if "attack_safe" in row
                        else f"hit={'Y' if row['hit'] else 'N'} rr={row['rr']:.2f}" if "hit" in row
                        else f"route={row['route']}" if "route" in row else "(unanswerable)")
                # A rewrite is the one decision worth seeing live: it is what the gate chose to do
                gate_wrong = row.get("rewrite_unnecessary") or row.get("rewrite_missed")
                rw = "" if "rewrite_fired" not in row else \
                    f" rw={'Y' if row['rewrite_fired'] else 'N'}{'!' if gate_wrong else ''}"
                j = row.get("judge", {})
                gen = "" if not j else "judge-error" if "error" in j else (
                    f"{j['correctness']:<9} faithful={'Y' if j['faithful'] else 'N'} "
                    f"abstain={'Y' if j['abstained'] else 'N'}")
                print(f"  [{i:>2}/{len(items)}] {row['id']} {row['type']:<18} {retr + rw:<26} {gen}  "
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
