"""Conversation memory: what was said earlier in this session.

Three tiers, which is where every production memory design converges (Letta's core/archival split,
Zep's temporal graph, Mem0's add/update API all reduce to it):

    working   the last MEMORY_WINDOW_TURNS turns, verbatim        -> the prompt
    episodic  older turns, folded into one rolling summary        -> the prompt, compressed
    semantic  durable facts about a user, across sessions         -> not here yet

Postgres is the record, Redis is the hot read. That split is deliberate and the opposite of
`rag/cache.py`: a cache may always answer "miss", because recomputing is merely slower. Losing a
conversation mid-chat is a visible product failure, so the durable copy is the source of truth and
Redis only saves a round trip on the next turn. Redis down => we read Postgres and nothing breaks.

A session is bounded by *time*, not turn count (see `_expired`). Turn count is the wrong signal: a
long active conversation is still one conversation, while "and its price?" two hours later refers
to something nobody can recover.

Nothing here runs an LLM on the request path. Summarising a conversation is an LLM call, so an
evicted turn only sets `summary_pending` and a worker folds it in later (CLAUDE.md: long work does
not belong in a request). The only in-request LLM call memory can make is the query rewrite, which
is gated, timed out and falls back to the user's original words.
"""
import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta

from rag import config, embedder
from rag.logger import get_logger

log = get_logger("memory")

# Bumped when a change makes cached conversations unreadable. Old keys simply never match.
_REDIS_VERSION = "v1"
# A session id is a database key and reaches us from a client, so it is validated at the edge
# (api.py) and again here — this module is also called by the UI and the CLI.
_ID_MAX_LENGTH = 128


@dataclass
class Turn:
    """One exchange. `rewritten` is kept apart from `question` so a bad rewrite stays visible.

    `turn_index` is **overwritten by `append`** with the index the database assigned, so what a
    caller passes for a new turn is ignored: a caller-computed index is stale the moment a second
    request shares the session (see `_pg_append`). It is a real value on a turn read from storage,
    and the field keeps its position because 30-odd call sites construct a Turn positionally.
    """
    turn_index: int
    question: str
    answer: str | None = None
    rewritten: str | None = None
    cited: list[str] = field(default_factory=list)
    route: str = "retrieval"


@dataclass
class Conversation:
    session_id: str
    turns: list[Turn] = field(default_factory=list)   # the verbatim window only
    summary: str | None = None                        # everything evicted from it
    turn_count: int = 0                               # monotonic; the next turn's index
    user_id: str | None = None
    previous_session_id: str | None = None
    resumed: bool = False                             # this id had gone idle and was rolled over

    @property
    def empty(self) -> bool:
        return not self.turns and not self.summary


def new_session_id() -> str:
    """A fresh session id.

    The server mints these, never the client: a client-chosen id means two users can collide on
    "test" and read each other's conversation.
    """
    return uuid.uuid4().hex


def valid_session_id(session_id: str | None) -> bool:
    """Whether this is a usable key. Mirrors the API's pattern constraint."""
    if not session_id or len(session_id) > _ID_MAX_LENGTH:
        return False
    return all(c.isalnum() or c in "-_" for c in session_id)


def load(session_id: str | None, user_id: str | None = None) -> Conversation:
    """The conversation for this id, or an empty one.

    Never raises and never 404s. An id that is unknown, expired, malformed, or that belongs to a
    database we cannot reach all produce an empty conversation under a usable id, because the
    alternative is breaking a chat over a storage problem the user cannot act on.
    """
    if not valid_session_id(session_id):
        return Conversation(session_id=new_session_id(), user_id=user_id)

    cached = _redis_load(session_id)
    if cached is not None:
        return cached
    try:
        conversation = _pg_load(session_id, user_id)
    except Exception as e:
        # Degrade to a fresh conversation rather than failing the query: the user keeps a working
        # assistant that has forgotten, which beats an error page.
        log.warning("memory | load failed, continuing without history | %s: %s", type(e).__name__, e)
        return Conversation(session_id=session_id, user_id=user_id)
    _redis_store(conversation)
    return conversation


def append(conversation: Conversation, turn: Turn) -> None:
    """Record one completed turn.

    `turn.turn_index` is **assigned here**, by the database, and the caller's `Turn` is updated
    with it: two concurrent requests on one session must not land on the same index (see
    `_pg_append`). Whatever index the caller set is ignored.
    """
    if not valid_session_id(conversation.session_id):
        return
    try:
        _pg_append(conversation, turn)
    except Exception as e:
        # The answer has already been given; losing the record must not turn it into an error.
        log.warning("memory | append failed | %s: %s", type(e).__name__, e)
        return
    conversation.turns.append(turn)
    conversation.turn_count = max(conversation.turn_count, turn.turn_index + 1)
    # Trim to the window in memory too, so the object matches what the next load would return
    del conversation.turns[:-config.MEMORY_WINDOW_TURNS or None]
    _redis_store(conversation)


def clear(session_id: str) -> bool:
    """Delete a conversation and its turns. Returns whether anything was there."""
    if not valid_session_id(session_id):
        return False
    _redis_delete(session_id)
    try:
        with _connect() as conn:
            deleted = conn.execute("DELETE FROM conversations WHERE session_id = %s",
                                   (session_id,)).rowcount
    except Exception as e:
        log.warning("memory | clear failed | %s: %s", type(e).__name__, e)
        return False
    log.info("memory | cleared | session=%s | existed=%s", session_id, bool(deleted))
    return bool(deleted)


def as_messages(conversation: Conversation) -> list[dict]:
    """The window as chat messages, with the summary ahead of it.

    Real `assistant` turns rather than one transcript blob: the model is trained on that shape, and
    it keeps the boundary between what it said and what the user said unambiguous — a transcript
    inside a user message is a place for injected text to pose as an earlier instruction.
    """
    messages: list[dict] = []
    if conversation.summary:
        messages.append({"role": "system",
                         "content": f"Summary of earlier conversation:\n{conversation.summary}"})
    for turn in conversation.turns:
        messages.append({"role": "user", "content": turn.question})
        if turn.answer:
            messages.append({"role": "assistant", "content": turn.answer})
    return messages


def history_text(conversation: Conversation, max_chars: int = config.MEMORY_REWRITE_HISTORY_CHARS) -> str:
    """A compact transcript for the rewriter, newest exchanges last and oldest dropped first.

    Deliberately not `as_messages`: a rewrite needs the last exchange or two to resolve a
    reference, and more history mainly raises the chance of dragging in a stale topic.
    """
    lines = []
    for turn in conversation.turns:
        lines.append(f"Q: {turn.question}")
        if turn.answer:
            lines.append(f"A: {turn.answer}")
    text = "\n".join(lines)
    while len(text) > max_chars and lines:
        del lines[:2]                     # drop the oldest exchange, not a half of one
        text = "\n".join(lines)
    return text


def history_digest(conversation: Conversation) -> str | None:
    """A fingerprint of the history, for the query cache key.

    Without this the cache is actively wrong: "and the Pro plan?" is the same string in two
    conversations with two different correct answers, and whichever was cached first would answer
    both. None when there is no history, so a first turn keeps sharing cache entries with every
    other stateless query.
    """
    import hashlib

    if conversation.empty:
        return None
    payload = json.dumps([conversation.summary,
                          [(t.question, t.answer) for t in conversation.turns]], default=str)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


# ---------------------------------------------------------------- query rewriting
#
# The one LLM call memory makes on the request path. Three rules, each from a documented failure
# mode rather than from taste:
#
#   1. Only run it when the question needs it (`embedder.depends_on_history`). Rewriting an
#      already-clean query measurably *hurts* retrieval, and repeated rewriting drifts.
#   2. Return the question unchanged when the reference cannot be resolved. Measured: without an
#      explicit rule and a declining example, "and what about Zephyr's policy?" came back as
#      "What is the rate limit for Zephyr's policy?" — a fabricated referent, which is worse than
#      an unresolved follow-up because it retrieves confidently against the wrong thing.
#   3. Keep the question's language. Measured: the first version answered a Japanese follow-up in
#      English, which would send a Japanese question at English passages and undo the cross-lingual
#      work the embedder and reranker were chosen for.
#
# The few-shot examples carry rules 2 and 3 far better than prose did: stating them as a list made
# "return unchanged" the easy default and the rewriter declined three resolvable cases.

_REWRITE_PROMPT = (
    "Rewrite the user's latest question as a standalone question, replacing words that point "
    "back at the conversation (it, its, that, they, theirs, or an omitted subject) with what "
    "they refer to. Resolve references and change nothing else.\n\n"
    "Always answer in the SAME LANGUAGE as the latest question, even when the conversation "
    "is in another language.\n\n"
    "If the question already names its own subject, or the conversation does not say what it "
    "refers to, return it EXACTLY as written. Never invent a subject the conversation does "
    "not contain.\n\n"
    "Return only the question.\n\n"
    "Example 1\n"
    "Conversation:\nQ: What is the refund window?\nA: 30 days from purchase.\n"
    "Latest question: and for the Pro plan?\n"
    "Output: What is the refund window for the Pro plan?\n\n"
    "Example 2\n"
    "Conversation:\nQ: What is the refund window?\nA: 30 days from purchase.\n"
    "Latest question: what does the Zephyr contract say?\n"
    "Output: what does the Zephyr contract say?\n\n"
    "Example 3\n"
    "Conversation:\nQ: What is the refund window?\nA: 30 days from purchase.\n"
    "Latest question: そして Pro プランは?\n"
    "Output: Pro プランの返金期限は?"
)
# A standalone question is the same question with its references spelled out, so a reply far longer
# than the original is the model explaining itself or drifting, not rewriting.
_REWRITE_MAX_GROWTH = 4


def rewrite_question(question: str, conversation: Conversation, model: str) -> str:
    """The question with its references resolved, or the question unchanged.

    Unchanged is always a safe answer: it is what the pipeline used before memory existed, so every
    failure here — no history, a timeout, a provider error, a suspicious reply — costs a missed
    rewrite rather than a wrong one.
    """
    history = history_text(conversation)
    if not history:
        return question
    messages = [{"role": "system", "content": _REWRITE_PROMPT},
                {"role": "user", "content": f"Conversation:\n{history}\nLatest question: {question}\nOutput:"}]
    try:
        rewritten, _ = _chat_with_timeout(messages, model)
    except Exception as e:
        # Includes the timeout. A provider stall must not turn a 1.4 s query into a 30 s one.
        log.warning("memory | rewrite failed, using the original question | %s: %s", type(e).__name__, e)
        return question
    return _accept_rewrite(question, rewritten, f"{question}\n{history}")


def _chat_with_timeout(messages: list[dict], model: str, timeout: float | None = None,
                       max_tokens: int | None = None,
                       json_mode: bool = False) -> tuple[str, dict]:
    """One chat completion, abandoned if it outlives `timeout`.

    A thread rather than the SDK's own timeout: `llm.chat` is shared by every caller, and memory's
    calls are the only ones that would rather have no answer than a slow one. The rewrite's
    config values are the fallbacks because it is the latency-critical caller; the worker's
    extraction and summary fold pass their own, far looser, bounds.

    `None` rather than `config.X` as the default: a default argument is evaluated once at import,
    which would freeze the knob at startup and make it unoverridable at runtime. Caught by a test
    that sets MEMORY_REWRITE_TIMEOUT_S to 0.1 s and watched a 2 s call run to completion.

    The pool is deliberately *not* used as a context manager. `ThreadPoolExecutor.__exit__` joins
    its workers, so a `with` block waits for the very call the timeout just abandoned — measured
    under a loaded provider: a 1 s timeout still took 2.2–4.2 s, which is exactly the stall the
    timeout exists to prevent. Shutting down without waiting lets the request move on; the
    orphaned thread finishes into nothing and the pool is collected with it.
    """
    from concurrent.futures import ThreadPoolExecutor

    from rag import llm

    pool = ThreadPoolExecutor(max_workers=1)
    try:
        return pool.submit(
            llm.chat, messages, model, 0.0,
            max_tokens if max_tokens is not None else config.MEMORY_REWRITE_MAX_TOKENS,
            json_mode,
        ).result(timeout=timeout if timeout is not None else config.MEMORY_REWRITE_TIMEOUT_S)
    finally:
        pool.shutdown(wait=False)


def _accept_rewrite(question: str, rewritten: str | None, topic: str) -> str:
    """The rewrite if it looks like one, else the original.

    A rewriter is a model asked to return one line, so it can also return an apology, a preamble,
    or the whole conversation summarised. Each of those would become the retrieval query, so the
    reply is checked rather than trusted.
    """
    candidate = (rewritten or "").strip().strip('"').strip()
    if not candidate or "\n" in candidate:
        return question
    if len(candidate) > max(len(question) * _REWRITE_MAX_GROWTH, 120):
        return question
    if candidate == question.strip():
        # The prompt's "return it EXACTLY as written" path. Nothing changed, so there is nothing to
        # verify — and checking it anyway would risk rejecting a correct decline.
        return question
    # The length checks above pass any plausible one-liner, including "I cannot help with that",
    # which then becomes the retrieval query. A rewrite restates the question it was given, so a
    # reply that has stopped being about the topic is the model talking about itself.
    if not embedder.restates_topic(candidate, topic):
        log.warning("memory | rewrite ignored, reply was not about the question | %r", candidate)
        return question
    return candidate


# ---------------------------------------------------------------- session lifecycle


def _transcript(turns: list[Turn], max_chars: int) -> str:
    """A whole conversation as text for a worker's prompt, oldest exchanges dropped first.

    Separate from `history_text`, which takes a Conversation and shows only the prompt window: a
    worker reads stored turns and wants as much of them as the cap allows.
    """
    lines = []
    for turn in turns:
        lines.append(f"User: {turn.question}")
        if turn.answer:
            lines.append(f"Assistant: {turn.answer}")
    text = "\n".join(lines)
    while len(text) > max_chars and lines:
        del lines[:2]
        text = "\n".join(lines)
    return text


def _parse_facts(text: str, session_id: str) -> list:
    """The model's JSON as `facts.Fact`s, dropping anything malformed instead of raising.

    A provider that returns prose despite `json_mode` must cost this conversation its facts, not
    the whole sweep. The cap is applied here rather than asked for in the prompt because a prompt
    is a request and a slice is a guarantee.
    """
    from rag import facts

    try:
        payload = json.loads(text or "{}")
        items = payload.get("facts") or []
    except (json.JSONDecodeError, AttributeError) as e:
        log.warning("memory | extraction returned unparseable output | %s | %s", session_id, e)
        return []

    out = []
    for item in items[:config.MEMORY_FACTS_PER_SESSION]:
        if not isinstance(item, dict) or not isinstance(item.get("fact"), str):
            continue
        supersedes = item.get("supersedes")
        out.append(facts.Fact(
            fact=item["fact"],
            kind=item.get("kind") if isinstance(item.get("kind"), str) else "context",
            session_id=session_id,
            supersedes=supersedes if isinstance(supersedes, str) and supersedes.strip() else None,
        ))
    return out


def _mark_extracted(session_id: str) -> None:
    """Record that extraction has run, whatever the outcome.

    Called on every exit from `extract_facts`, including its failures: `facts_at IS NULL` is what
    the sweep claims on, so a session left unmarked is re-claimed every five minutes forever.
    """
    with _connect() as conn:
        conn.execute("UPDATE conversations SET facts_at = now() WHERE session_id = %s",
                     (session_id,))


def _clear_pending(session_id: str) -> None:
    """Record that the fold has been attempted, whatever the outcome. See `_mark_extracted`."""
    with _connect() as conn:
        conn.execute("UPDATE conversations SET summary_pending = false WHERE session_id = %s",
                     (session_id,))


def _now() -> datetime:
    return datetime.now(UTC)


def _expired(created_at: datetime, updated_at: datetime) -> str | None:
    """Why this session is over, or None if it is still live.

    Two timers, which is standard session practice: idle ends a conversation, absolute caps one the
    user never goes idle in. Both are enforced here rather than by a cleanup job, so the answer
    does not depend on when a sweep last ran.
    """
    now = _now()
    if now - updated_at > timedelta(seconds=config.MEMORY_IDLE_TIMEOUT_S):
        return "idle"
    if now - created_at > timedelta(seconds=config.MEMORY_ABSOLUTE_MAX_S):
        return "absolute"
    return None


def _rolled_over(session_id: str, reason: str, user_id: str | None) -> Conversation:
    """Start a fresh conversation, remembering which one it replaced.

    Soft expiry. The idle timeout is short enough to cut a real conversation — someone reads a long
    answer, is interrupted, comes back at six minutes — and we have no way to warn them first. So
    the history is not used by default, but `previous_session_id` lets the pipeline fall back to it
    when the first question of the new session turns out to need it (see `resume_previous`).
    """
    log.info("memory | session rolled over | session=%s | reason=%s", session_id, reason)
    return Conversation(session_id=new_session_id(), user_id=user_id,
                        previous_session_id=session_id, resumed=True)


def resume_previous(conversation: Conversation) -> Conversation | None:
    """The conversation this one rolled over from, if it is still readable.

    Called only when the gate says the first question of a rolled-over session depends on history —
    one extra read, on one turn, instead of answering a dangling reference.
    """
    if not conversation.resumed or not conversation.previous_session_id:
        return None
    try:
        previous = _pg_load(conversation.previous_session_id, conversation.user_id, honour_expiry=False)
    except Exception as e:
        log.warning("memory | resume failed | %s: %s", type(e).__name__, e)
        return None
    if previous.empty:
        return None
    log.info("memory | resumed previous session | from=%s | into=%s",
             conversation.previous_session_id, conversation.session_id)
    # Keep the new session's identity; borrow only its history
    previous.session_id, previous.resumed = conversation.session_id, True
    previous.previous_session_id = conversation.previous_session_id
    previous.turn_count = conversation.turn_count
    return previous


# ---------------------------------------------------------------- Postgres (the record)


def _connect():
    import psycopg

    if not config.DATABASE_URL:
        raise RuntimeError("DATABASE_URL missing — conversation memory needs Postgres")
    return psycopg.connect(config.DATABASE_URL, autocommit=True)


def _pg_load(session_id: str, user_id: str | None, honour_expiry: bool = True) -> Conversation:
    with _connect() as conn:
        row = conn.execute("""
            SELECT user_id, summary, turn_count, previous_session_id, created_at, updated_at
            FROM conversations WHERE session_id = %s
        """, (session_id,)).fetchone()
        if row is None:
            # An unknown id becomes a usable session under that same id: a client's id can outlive
            # its Redis entry, and a 404 would break a chat the user can still see on screen.
            return Conversation(session_id=session_id, user_id=user_id)

        stored_user, summary, turn_count, previous, created_at, updated_at = row
        if honour_expiry and (reason := _expired(created_at, updated_at)):
            return _rolled_over(session_id, reason, user_id or stored_user)

        turns = conn.execute("""
            SELECT turn_index, question, answer, rewritten, cited, route FROM turns
            WHERE session_id = %s ORDER BY turn_index DESC LIMIT %s
        """, (session_id, config.MEMORY_WINDOW_TURNS)).fetchall()
    return Conversation(
        session_id=session_id,
        # Newest-first from the query (that is what the index serves); oldest-first in the prompt
        turns=[Turn(i, q, a, r, c or [], route) for i, q, a, r, c, route in reversed(turns)],
        summary=summary,
        turn_count=turn_count,
        user_id=user_id or stored_user,
        previous_session_id=previous,
    )


def _pg_append(conversation: Conversation, turn: Turn) -> None:
    from psycopg.types.json import Jsonb

    with _connect() as conn, conn.transaction():
        # The database assigns the turn index, not the caller. `conversation.turn_count` was read
        # when the conversation was loaded, so two concurrent requests on one session both compute
        # the same index and the second `ON CONFLICT DO UPDATE` *overwrites* the first turn instead
        # of appending. Measured: 5 concurrent requests on one session stored 1 turn.
        #
        # `turn_count` is incremented inside the same statement and returned, which serialises the
        # two requests on that row's lock — so each gets a distinct index without a SELECT first.
        stored_user, next_index = conn.execute("""
            INSERT INTO conversations (session_id, user_id, previous_session_id, turn_count)
            VALUES (%s, %s, %s, 1)
            ON CONFLICT (session_id) DO UPDATE
               SET updated_at = now(),
                   turn_count = conversations.turn_count + 1,
                   -- Only fill user_id in; never let a later turn blank an existing one
                   user_id = COALESCE(EXCLUDED.user_id, conversations.user_id)
            RETURNING user_id, turn_count - 1
        """, (conversation.session_id, conversation.user_id,
              conversation.previous_session_id)).fetchone()
        # Adopt what was actually persisted. The caller's object is about to be written to Redis,
        # and a stale None here would be served back by the next load instead of the stored id.
        conversation.user_id = stored_user
        turn.turn_index = next_index
        conn.execute("""
            INSERT INTO turns (session_id, turn_index, question, rewritten, answer, cited, route)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (session_id, turn_index) DO UPDATE
               SET question = EXCLUDED.question, rewritten = EXCLUDED.rewritten,
                   answer = EXCLUDED.answer, cited = EXCLUDED.cited, route = EXCLUDED.route
        """, (conversation.session_id, turn.turn_index, turn.question, turn.rewritten,
              turn.answer, Jsonb(turn.cited), turn.route))
        # Mark, don't summarise: folding evicted turns into prose is an LLM call, and a worker owns
        # it. The window already bounds the prompt, so only the compression waits.
        if turn.turn_index + 1 > config.MEMORY_WINDOW_TURNS:
            conn.execute("UPDATE conversations SET summary_pending = true WHERE session_id = %s",
                         (conversation.session_id,))


def turns_of(session_id: str, limit: int = 50) -> list[Turn]:
    """Every stored turn, oldest first — for a client rebuilding a chat view.

    Separate from `load`, which deliberately returns only the prompt window.
    """
    if not valid_session_id(session_id):
        return []
    with _connect() as conn:
        rows = conn.execute("""
            SELECT turn_index, question, answer, rewritten, cited, route FROM turns
            WHERE session_id = %s ORDER BY turn_index LIMIT %s
        """, (session_id, limit)).fetchall()
    return [Turn(i, q, a, r, c or [], route) for i, q, a, r, c, route in rows]


# ---------------------------------------------------------------- fact extraction (worker only)
#
# The semantic tier's writer. `rag/facts.py` owns the storage; this owns reading a finished
# conversation and deciding what about the *user* is worth keeping.
#
# Why at session end and not per turn: the whole conversation is what disambiguates a preference a
# single turn states ambiguously ("shorter please" — shorter than what?). The accepted cost is
# stated in the plan: personalisation does not apply inside the conversation that produced it.
#
# Why no LLM call on the request path: this is seconds of work for a result nobody is waiting on,
# so `rag/tasks.py` schedules it. Nothing here may be called from a handler.

_EXTRACT_PROMPT = (
    "Read this conversation and list what is durably true about the USER — things that would "
    "still be useful in a different conversation weeks from now.\n\n"
    "Record only:\n"
    "- preference: how they want answers (length, tone, language, format, level of detail)\n"
    "- context: what they work on or with (role, domain, tools, the project at hand)\n"
    "- correction: something they told us was wrong about them or their situation\n\n"
    "Never record personal identifiers. No names, email addresses, phone numbers, card or "
    "account numbers, postal addresses, ID numbers or exact dates of birth. A city is context; "
    "a street address is an identifier — leave it out.\n\n"
    "Never record what they merely asked about. A question about pricing is not a fact about the "
    "user; 'is comparing pricing plans for their team' is.\n\n"
    "Each fact is one short sentence in the third person, starting with a verb: "
    "'prefers short answers', 'works on a Django backend'.\n\n"
    "Some facts are already on record below. If this conversation contradicts one of them, or "
    "contradicts something said earlier in the conversation itself, record the NEW fact and copy "
    "the old one's exact wording into \"supersedes\". Do not repeat a fact that is already on "
    "record and still true.\n\n"
    "Return nothing but JSON: {{\"facts\": [{{\"fact\": \"...\", \"kind\": \"preference\", "
    "\"supersedes\": null}}]}}\n"
    "An empty list is the right answer for a conversation that says nothing about the user. "
    "Most conversations say nothing — do not invent.\n\n"
    "{known}Conversation:\n{history}"
)


def extract_facts(session_id: str, user_id: str, model: str) -> int:
    """Read one finished conversation and store what it says about the user. Returns facts written.

    Best-effort by construction: every failure path marks the session done rather than leaving it
    to be retried forever. A conversation that cannot be extracted twice will not extract on the
    third attempt either, and an un-markable session is claimed by every subsequent sweep — which
    is how a single malformed conversation becomes an infinite LLM bill.
    """
    from rag import facts  # imported here: facts.py reads this module's connection and id rule

    turns = turns_of(session_id)
    if not turns:
        _mark_extracted(session_id)
        return 0

    history = _transcript(turns, config.MEMORY_EXTRACT_HISTORY_CHARS)
    # The user's live facts go in too, and this is not optional: `supersedes` names the exact
    # wording of the fact being replaced, and a model cannot name what it was never shown. Measured
    # — without this block, a session saying only "I've moved to Pune" returned
    # supersedes=None, so "is based in Delhi" stayed live beside it and the store accumulated
    # contradictions, which is precisely the add-only failure the validity window exists to avoid.
    known = "\n".join(f"- {f.fact}" for f in facts.live(user_id))
    try:
        text, usage = _chat_with_timeout(
            [{"role": "user", "content": _EXTRACT_PROMPT.format(
                history=history, known=f"Already on record about this user:\n{known}\n\n" if known else "")}], model,
            timeout=config.MEMORY_EXTRACT_TIMEOUT_S,
            max_tokens=config.MEMORY_FACTS_PER_SESSION * 40, json_mode=True)
    except Exception as e:
        log.warning("memory | fact extraction failed | %s | %s: %s", session_id, type(e).__name__, e)
        _mark_extracted(session_id)
        return 0

    candidates = _parse_facts(text, session_id)
    try:
        written = facts.record(user_id, candidates) if candidates else 0
    except Exception as e:
        # The same rule as the LLM failure above, and easy to miss because it is one branch later:
        # a write that raises here must still mark the session, or the sweep reclaims it every five
        # minutes and pays for the extraction again each time.
        log.warning("memory | fact write failed | %s | %s: %s", session_id, type(e).__name__, e)
        _mark_extracted(session_id)
        return 0
    _mark_extracted(session_id)
    log.info("memory | extracted", session_id=session_id, user_id=user_id,
             candidates=len(candidates), written=written, tokens=usage.get("completion_tokens"))
    return written


def claim_for_extraction(limit: int | None = None) -> list[tuple[str, str]]:
    """Claim idle sessions that still owe facts. Returns the (session_id, user_id) pairs to extract.

    The claim *is* the UPDATE, not a read followed by a write: with `facts_at IS NULL` in the
    subquery, two workers racing the same row leave exactly one of them holding it, so a
    conversation is never extracted twice. It is set before the LLM call rather than after, for the
    same reason `extract_facts` marks on failure — an unclaimed row is claimed again next sweep.

    Anonymous sessions are claimed in the same statement and then filtered out, rather than
    skipped: a fact is scoped to a user, so a conversation with no `user_id` has nowhere to put
    one, and leaving it unclaimed means every future sweep re-reads it forever.
    """
    with _connect() as conn, conn.transaction():
        rows = conn.execute("""
            UPDATE conversations SET facts_at = now()
            WHERE session_id IN (
                SELECT session_id FROM conversations
                WHERE facts_at IS NULL
                  AND updated_at < now() - make_interval(secs => %s)
                ORDER BY updated_at LIMIT %s
            )
            RETURNING session_id, user_id
        """, (config.MEMORY_IDLE_TIMEOUT_S, limit or config.MEMORY_SWEEP_BATCH)).fetchall()
    return [(session_id, user_id) for session_id, user_id in rows if user_id]


# ---------------------------------------------------------------- the summary fold (worker only)


_SUMMARY_PROMPT = (
    "Summarise this conversation in at most {max_words} words, as notes that let someone answer "
    "the next question in it. Keep the subjects, names and numbers that a later question could "
    "point back at; drop pleasantries and anything already obvious.\n\n"
    "Write it in the conversation's own language. Return only the summary.\n\n"
    "{existing}Conversation:\n{history}"
)


def fold_summary(session_id: str, model: str) -> bool:
    """Fold the turns outside the window into the rolling summary. True if the summary changed.

    This is the deferred half of `append`: an evicted turn sets `summary_pending` there because
    summarising is an LLM call, and the window already bounds the prompt — only the compression
    waits. Clears the flag on every path, for the reason `extract_facts` documents.
    """
    with _connect() as conn:
        row = conn.execute("SELECT summary, turn_count FROM conversations WHERE session_id = %s",
                           (session_id,)).fetchone()
    if row is None:
        return False
    existing, turn_count = row

    evicted = turns_of(session_id, limit=max(turn_count - config.MEMORY_WINDOW_TURNS, 0))
    if not evicted:
        _clear_pending(session_id)
        return False

    prompt = _SUMMARY_PROMPT.format(
        max_words=config.MEMORY_SUMMARY_MAX_WORDS,
        # The previous summary goes in as the thing to extend: folding is incremental, so without
        # it each fold would describe only the newly-evicted turns and silently drop the rest.
        existing=f"Summary so far:\n{existing}\n\n" if existing else "",
        history=_transcript(evicted, config.MEMORY_EXTRACT_HISTORY_CHARS))
    try:
        text, _ = _chat_with_timeout([{"role": "user", "content": prompt}], model,
                                     timeout=config.MEMORY_EXTRACT_TIMEOUT_S,
                                     max_tokens=config.MEMORY_SUMMARY_MAX_WORDS * 3)
    except Exception as e:
        log.warning("memory | summary fold failed | %s | %s: %s", session_id, type(e).__name__, e)
        _clear_pending(session_id)
        return False

    summary = (text or "").strip()
    if not summary:
        _clear_pending(session_id)
        return False
    with _connect() as conn:
        conn.execute("UPDATE conversations SET summary = %s, summary_pending = false "
                     "WHERE session_id = %s", (summary, session_id))
    _redis_delete(session_id)   # the cached copy still holds the stale summary
    log.info("memory | summary folded", session_id=session_id, turns=len(evicted),
             chars=len(summary))
    return True


def claim_for_summary(limit: int | None = None) -> list[str]:
    """Claim conversations whose summary is owed. Returns their session ids.

    Unlike `claim_for_extraction` this claims by clearing the flag the work is keyed on, so the
    same race argument applies: the UPDATE is the claim. A fold that then fails does not set the
    flag again — a conversation that cannot be summarised is not improved by retrying it, and the
    verbatim window keeps the prompt correct meanwhile.
    """
    with _connect() as conn, conn.transaction():
        rows = conn.execute("""
            UPDATE conversations SET summary_pending = false
            WHERE session_id IN (
                SELECT session_id FROM conversations
                WHERE summary_pending ORDER BY updated_at LIMIT %s
            )
            RETURNING session_id
        """, (limit or config.MEMORY_SWEEP_BATCH,)).fetchall()
    return [session_id for (session_id,) in rows]


def prune_expired() -> int:
    """Delete conversations past MEMORY_TTL_S. Returns how many went.

    The TTL is far longer than the idle timeout on purpose: a session ending and its data being
    erased are different events, and a user who returns in twenty minutes should still be able to
    scroll up.
    """
    try:
        with _connect() as conn:
            removed = conn.execute(
                "DELETE FROM conversations WHERE updated_at < now() - make_interval(secs => %s)",
                (config.MEMORY_TTL_S,)).rowcount
    except Exception as e:
        log.warning("memory | prune failed | %s: %s", type(e).__name__, e)
        return 0
    if removed:
        log.info("memory | pruned %d expired conversation(s)", removed)
    return removed


# ---------------------------------------------------------------- Redis (the hot read)
#
# Reuses rag.cache's connection: one Redis client per process, and it already degrades to None when
# Redis is unreachable instead of raising.


def _redis_key(session_id: str) -> str:
    return f"rag:memory:{_REDIS_VERSION}:{session_id}"


def _redis_load(session_id: str) -> Conversation | None:
    from rag import cache

    client = cache._client()
    if client is None:
        return None
    try:
        raw = client.get(_redis_key(session_id))
    except Exception:
        return None                       # treat any Redis trouble as a miss; Postgres answers
    if not raw:
        return None
    try:
        data = json.loads(raw)
        conversation = Conversation(**{**data, "turns": [Turn(**t) for t in data["turns"]]})
    except (json.JSONDecodeError, TypeError, KeyError):
        # Written by an incompatible version: drop it and let Postgres answer
        client.delete(_redis_key(session_id))
        return None
    # The cached copy carries no timestamps, so expiry cannot be judged from it. Keeping the Redis
    # TTL at the idle timeout makes that safe: an idle session's key is already gone, so a hit here
    # means the session was active within the window.
    return conversation


def _redis_store(conversation: Conversation) -> None:
    from rag import cache

    client = cache._client()
    if client is None:
        return
    try:
        client.setex(_redis_key(conversation.session_id), config.MEMORY_IDLE_TIMEOUT_S,
                     json.dumps(asdict(conversation), default=str))
    except Exception:
        pass                              # Redis is an optimisation here; Postgres holds the record


def _redis_delete(session_id: str) -> None:
    from rag import cache

    client = cache._client()
    if client is None:
        return
    try:
        client.delete(_redis_key(session_id))
    except Exception:
        pass
