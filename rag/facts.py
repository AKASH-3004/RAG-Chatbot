"""Durable facts about a user: the semantic tier of memory.

`rag/memory.py` owns what was said in *this session* and expires with it. A fact outlives every
session it came from and is scoped to a user, so it lives here — different scope, different
lifetime, different trigger (a worker at session end, never a request).

**Superseding, not overwriting.** "I'm in Delhi", then later "I moved to Pune": the first fact gets
`valid_to` set and stays. This is the documented failure of add-only stores — contradicting facts
pile up and the newest does not reliably win. Keeping the window also means the history is
auditable, and "how do you know that?" has an answer, which a delete destroys.

**Facts are context, never evidence.** Nothing in this module decides that, but it is why the
module exists in this shape: a fact is read back as a short preamble, never numbered as a passage
and never citable. The grounded prompt's rule is "use only facts stated in the passages", so
letting a user-supplied fact become citable would break our own injection guardrail from the
inside. Facts shape *how* an answer is given, not *what* it says.

No LLM call here. Extraction is an LLM call and belongs to a worker (`rag/tasks.py`); this module
is the storage it writes through.
"""
from dataclasses import dataclass, replace
from datetime import datetime

from rag import config
from rag.logger import get_logger
from rag.memory import _connect, valid_session_id

log = get_logger("memory")

# The closed set of kinds. `kind` drives how the preamble phrases a fact, so an unknown kind is a
# bug in the extractor rather than something to store and puzzle over later.
KINDS = ("preference", "context", "correction")


@dataclass
class Fact:
    """One durable statement about a user, with where it came from.

    `session_id`/`turn_index` are provenance and may be None: a fact survives the deletion of the
    conversation that taught it (the FK is ON DELETE SET NULL), because a fact's lifetime is the
    user's, not the session's.

    `supersedes` is the exact text of the earlier fact this one replaces, when the extractor can
    say so. It is not stored: it is an instruction to `record`, which closes that fact's validity
    window. Left None, this fact is simply added — two true things about a user are not rivals.
    """
    fact: str
    kind: str = "context"
    session_id: str | None = None
    turn_index: int | None = None
    valid_from: datetime | None = None
    valid_to: datetime | None = None
    supersedes: str | None = None


def valid_user_id(user_id: str | None) -> bool:
    """Whether this is a usable key. Same rule as a session id: it reaches a database the same way.

    Shared with `memory.valid_session_id` rather than re-implemented — one charset, one cap, and
    `api.py` constrains both fields with the single `_ID_PATTERN`.
    """
    return valid_session_id(user_id)


def normalise_user_id(user_id: str | None) -> str:
    """One person, one fact store.

    A user id is a name a caller types, not an opaque token, so "Akash" and "akash" are the same
    person — but an un-normalised id made them two users with two fact stores and, because facts
    are folded into the cache key, two different answers to the same question. CLAUDE.md:
    "Normalise before storing or hashing ... so the same input does not produce two records."

    Applied at every entry point below rather than in the SQL, so the stored value and the lookup
    value are the same string and an index on `user_id` still works.
    """
    return (user_id or "").strip().casefold()


def live(user_id: str | None, limit: int = config.MEMORY_MAX_FACTS) -> list[Fact]:
    """The user's currently-true facts, newest first.

    Newest first because the cap below it is a budget: if something has to be dropped, drop the
    oldest. Degrades to an empty list rather than raising — a missing preamble costs
    personalisation, while a failed request costs the answer (CLAUDE.md: an optional dependency
    degrades, never fails).
    """
    user_id = normalise_user_id(user_id)
    if not valid_user_id(user_id):
        return []
    try:
        with _connect() as conn:
            rows = conn.execute("""
                SELECT fact, kind, session_id, turn_index, valid_from, valid_to FROM user_facts
                WHERE user_id = %s AND valid_to IS NULL
                ORDER BY valid_from DESC, id DESC LIMIT %s
            """, (user_id, limit)).fetchall()
    except Exception as e:
        log.warning("facts | read failed, continuing without them | %s: %s", type(e).__name__, e)
        return []
    return [Fact(*row) for row in rows]


def all_of(user_id: str | None, limit: int = 200) -> list[Fact]:
    """Every fact including superseded ones, newest first — for the "what do you know about me?"
    view. Separate from `live`, which is what reaches a prompt.

    Raises on a database failure, unlike `live`: this answers someone asking what is stored about
    them, and an empty list would be a false answer to that question rather than a degraded one.
    """
    user_id = normalise_user_id(user_id)
    if not valid_user_id(user_id):
        return []
    with _connect() as conn:
        rows = conn.execute("""
            SELECT fact, kind, session_id, turn_index, valid_from, valid_to FROM user_facts
            WHERE user_id = %s ORDER BY valid_from DESC, id DESC LIMIT %s
        """, (user_id, limit)).fetchall()
    return [Fact(*row) for row in rows]


def record(user_id: str, facts: list[Fact]) -> int:
    """Store facts for a user, superseding what they contradict. Returns how many were written.

    Idempotent on re-extraction: a fact already live for this user is left exactly as it is, so
    re-running the worker over the same conversation does not churn `valid_from` or supersede a
    fact with itself. That matters because the sweep can legitimately see a session twice.
    """
    user_id = normalise_user_id(user_id)
    if not valid_user_id(user_id):
        raise ValueError("a user_id may only contain letters, digits, '-' and '_'")
    clean = [f for f in (_clean(f) for f in facts) if f]
    if not clean:
        return 0

    written = 0
    # `conn.transaction()` because `_connect` is autocommit: without it, a crash between a
    # supersede and its replacement leaves the user with neither fact live. Verified by a test that
    # raises mid-batch.
    with _connect() as conn, conn.transaction():
        existing = {row[0] for row in conn.execute(
            "SELECT fact FROM user_facts WHERE user_id = %s AND valid_to IS NULL",
            (user_id,)).fetchall()}
        for fact in clean:
            if fact.fact in existing:
                continue
            if fact.supersedes:
                # Only what the extractor says this fact replaces. Inferring it here was tried
                # and is wrong: superseding every live fact of the same `kind` made two
                # unrelated preferences rivals, so recording "prefers short answers" and
                # "prefers Python examples" together left one of them live. Which fact
                # contradicts which is a question about meaning, and the extractor is the only
                # part of this that reads meaning (step 9).
                _supersede(conn, user_id, fact.supersedes)
            conn.execute("""
                INSERT INTO user_facts (user_id, fact, kind, session_id, turn_index)
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (user_id, fact, valid_from) DO NOTHING
            """, (user_id, fact.fact, fact.kind, fact.session_id, fact.turn_index))
            written += 1
    if written:
        log.info("facts | recorded", user_id=user_id, written=written, seen=len(clean))
    return written


def supersede(user_id: str, fact: str) -> bool:
    """Mark one fact as no longer true, keeping it on the record. True if something changed."""
    user_id = normalise_user_id(user_id)
    if not valid_user_id(user_id):
        return False
    with _connect() as conn:
        return bool(_supersede(conn, user_id, fact))


def forget(user_id: str) -> int:
    """Erase everything stored about a user. Returns how many rows went.

    A real delete, not a `valid_to`: this answers an erasure request, where keeping an auditable
    history is precisely what is being refused. Superseding is for a fact that stopped being true;
    this is for a fact that must stop existing.
    """
    user_id = normalise_user_id(user_id)
    if not valid_user_id(user_id):
        return 0
    with _connect() as conn:
        removed = conn.execute("DELETE FROM user_facts WHERE user_id = %s", (user_id,)).rowcount
    if removed:
        log.info("facts | forgot every fact for a user", user_id=user_id, removed=removed)
    return removed


# ---------------------------------------------------------------- helpers


def _clean(fact: Fact) -> Fact | None:
    """A storable fact, or None if there is nothing worth storing.

    Normalised before it is written, so the same statement cannot land twice under two spellings
    and defeat the UNIQUE constraint (CLAUDE.md: normalise before storing or hashing).
    """
    text = " ".join((fact.fact or "").split())
    if not text or len(text) > config.MEMORY_FACT_MAX_CHARS:
        return None
    kind = fact.kind if fact.kind in KINDS else "context"
    # `replace`, not a positional rebuild: this returns every field, so adding one to Fact cannot
    # silently drop it here. An earlier version rebuilt the fact positionally and lost
    # `supersedes`, which made every supersede a no-op while `record` still reported success.
    return replace(fact, fact=text, kind=kind)


def _supersede(conn, user_id: str, superseded: str) -> int:
    """Close one fact's validity window. Returns how many rows changed (0 if it was already gone).

    Matched on exact text because that is what the extractor is given to echo back. A fact that no
    longer exists is not an error: the sweep may see a session after the user erased their facts.
    """
    return conn.execute("""
        UPDATE user_facts SET valid_to = now()
        WHERE user_id = %s AND fact = %s AND valid_to IS NULL
    """, (user_id, " ".join(superseded.split()))).rowcount
