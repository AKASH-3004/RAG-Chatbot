"""Characterization tests for the semantic tier: durable facts about a user.

Facts carry risks the session tiers do not. A session is scoped to one id and expires; a fact is
scoped to a *person*, lives until contradicted, and is read back into a prompt. So the three things
pinned hardest here are **isolation** (user A's fact must never reach user B), **supersession** (a
corrected fact must stop being used without being destroyed), and **erasure** (a deletion request
must actually delete).

Real Postgres, like `test_memory.py`: the point is the SQL — the validity window, the partial
index, the idempotent re-extraction — and a mock would only test the mock.
"""
import uuid

import pytest

from rag import config, facts
from rag.facts import Fact


def _reachable() -> bool:
    try:
        with facts._connect() as conn:
            conn.execute("SELECT 1 FROM user_facts LIMIT 1")
        return True
    except Exception:
        return False


needs_pg = pytest.mark.skipif(not _reachable(),
                              reason="Postgres (or the 0004 migration) not available")


@pytest.fixture
def user_id():
    """A unique user per test, erased afterwards however the test ends."""
    uid = f"test-{uuid.uuid4().hex[:12]}"
    yield uid
    try:
        facts.forget(uid)
    except Exception:
        pass


@pytest.fixture
def other_user():
    uid = f"other-{uuid.uuid4().hex[:12]}"
    yield uid
    try:
        facts.forget(uid)
    except Exception:
        pass


class TestValidUserId:
    """A user_id becomes a Postgres key, so it is checked here as well as at the API edge: this
    module is also called by the worker, the CLI and the UI."""

    @pytest.mark.parametrize("bad", [
        "a'; drop table user_facts; --", "../../etc/passwd", "has spaces", "", None, "x" * 129,
    ])
    def test_a_junk_id_is_refused(self, bad):
        assert facts.valid_user_id(bad) is False

    @pytest.mark.parametrize("good", ["akash", "user-1", "user_1", "aZ09-_", "x" * 128])
    def test_a_usable_id_is_accepted(self, good):
        assert facts.valid_user_id(good) is True

    @needs_pg
    @pytest.mark.parametrize("bad", ["a'; drop table user_facts; --", "has spaces", ""])
    def test_a_junk_id_reads_empty_and_cannot_write(self, bad):
        assert facts.live(bad) == []
        with pytest.raises(ValueError):
            facts.record(bad, [Fact("something")])

    @needs_pg
    def test_the_table_survives_an_injection_shaped_id(self, user_id):
        """The id is a parameter, never interpolated — so the obvious attack is a no-op, and this
        asserts the table is still there afterwards rather than trusting that."""
        facts.live("'; DROP TABLE user_facts; --")
        facts.record(user_id, [Fact("still working")])
        assert [f.fact for f in facts.live(user_id)] == ["still working"]


@needs_pg
class TestRecordAndRead:
    def test_a_recorded_fact_comes_back_live(self, user_id):
        assert facts.record(user_id, [Fact("works on the billing service", "context")]) == 1
        live = facts.live(user_id)
        assert [f.fact for f in live] == ["works on the billing service"]
        assert live[0].kind == "context"
        assert live[0].valid_to is None

    def test_newest_first_because_the_cap_is_a_budget(self, user_id):
        """If a fact has to be dropped to fit the prompt, it must be the oldest one."""
        for n in range(3):
            facts.record(user_id, [Fact(f"fact number {n}", "context")])
        assert [f.fact for f in facts.live(user_id, limit=2)] == ["fact number 2", "fact number 1"]

    def test_re_extraction_writes_nothing_new(self, user_id):
        """The sweep can legitimately see one session twice, and a fact already live must not be
        rewritten — that would churn valid_from and reorder the preamble for no reason."""
        batch = [Fact("prefers short answers", "preference"), Fact("uses Postgres", "context")]
        assert facts.record(user_id, batch) == 2
        assert facts.record(user_id, batch) == 0
        assert len(facts.live(user_id)) == 2

    def test_provenance_is_kept(self, user_id):
        """What makes "how do you know that?" answerable."""
        facts.record(user_id, [Fact("prefers Python", "preference", session_id=None, turn_index=3)])
        assert facts.live(user_id)[0].turn_index == 3

    def test_an_unknown_kind_falls_back_rather_than_failing(self, user_id):
        """`kind` only decides how the preamble phrases a fact, so a bad one is not worth losing
        the fact over — but it must not reach the database unchecked either."""
        facts.record(user_id, [Fact("something true", "wild-guess")])
        assert facts.live(user_id)[0].kind == "context"

    @pytest.mark.parametrize("text", ["", "   ", "\n\t "])
    def test_an_empty_fact_is_not_stored(self, user_id, text):
        assert facts.record(user_id, [Fact(text)]) == 0
        assert facts.live(user_id) == []

    def test_a_fact_over_the_cap_is_not_stored(self, user_id):
        """An extraction that returns a paragraph has summarised the conversation instead of
        stating a fact about the user."""
        assert facts.record(user_id, [Fact("x" * (config.MEMORY_FACT_MAX_CHARS + 1))]) == 0
        assert facts.record(user_id, [Fact("y" * config.MEMORY_FACT_MAX_CHARS)]) == 1

    def test_whitespace_is_normalised_before_storing(self, user_id):
        """Otherwise the same statement lands twice under two spellings and the UNIQUE constraint
        never sees it (CLAUDE.md: normalise before storing or hashing)."""
        facts.record(user_id, [Fact("  prefers   short\n answers ", "preference")])
        assert [f.fact for f in facts.live(user_id)] == ["prefers short answers"]
        assert facts.record(user_id, [Fact("prefers short answers", "preference")]) == 0

    def test_an_empty_batch_is_not_an_error(self, user_id):
        assert facts.record(user_id, []) == 0


@needs_pg
class TestSupersession:
    def test_two_unrelated_facts_are_not_rivals(self, user_id):
        """The bug this module was first written with: superseding every live fact of the same
        `kind` made two unrelated preferences contradict each other, so recording both left one
        live. Two true things about a person are both true."""
        assert facts.record(user_id, [
            Fact("prefers short answers", "preference"),
            Fact("prefers examples in Python", "preference"),
        ]) == 2
        assert len(facts.live(user_id)) == 2

    def test_a_superseded_fact_stops_being_live(self, user_id):
        facts.record(user_id, [Fact("lives in Delhi", "context")])
        facts.record(user_id, [Fact("lives in Pune", "context", supersedes="lives in Delhi")])
        assert [f.fact for f in facts.live(user_id)] == ["lives in Pune"]

    def test_a_superseded_fact_stays_on_the_record(self, user_id):
        """A validity window, not a delete: the history is what makes the change auditable."""
        facts.record(user_id, [Fact("lives in Delhi", "context")])
        facts.record(user_id, [Fact("lives in Pune", "context", supersedes="lives in Delhi")])
        history = {f.fact: f.valid_to for f in facts.all_of(user_id)}
        assert history["lives in Pune"] is None
        assert history["lives in Delhi"] is not None

    def test_superseding_is_normalised_the_same_way_as_storing(self, user_id):
        """The extractor echoes back a fact it was shown, so the two spellings must match after
        normalisation or every supersede silently becomes a no-op."""
        facts.record(user_id, [Fact("lives in Delhi", "context")])
        facts.record(user_id, [Fact("lives in Pune", "context",
                                    supersedes="  lives   in Delhi  ")])
        assert [f.fact for f in facts.live(user_id)] == ["lives in Pune"]

    def test_superseding_something_that_is_gone_is_not_an_error(self, user_id):
        """The sweep may reach a session after the user erased their facts."""
        assert facts.record(user_id, [Fact("lives in Pune", "context",
                                           supersedes="never recorded")]) == 1
        assert [f.fact for f in facts.live(user_id)] == ["lives in Pune"]

    def test_supersede_reports_whether_anything_changed(self, user_id):
        facts.record(user_id, [Fact("prefers short answers", "preference")])
        assert facts.supersede(user_id, "prefers short answers") is True
        assert facts.supersede(user_id, "prefers short answers") is False
        assert facts.live(user_id) == []

    def test_supersede_refuses_a_junk_user_id(self):
        assert facts.supersede("has spaces", "anything") is False

    def test_a_crash_mid_batch_leaves_no_half_applied_supersede(self, user_id, monkeypatch):
        """`_connect` is autocommit, so `record` opens an explicit transaction. Without it a crash
        between a supersede and its replacement would leave the user with *neither* fact live —
        worse than either outcome, and invisible until they noticed the loss."""
        facts.record(user_id, [Fact("lives in Delhi", "context")])
        real = facts._supersede

        def crash_after_superseding(conn, uid, text):
            real(conn, uid, text)
            raise RuntimeError("provider died mid-batch")

        monkeypatch.setattr(facts, "_supersede", crash_after_superseding)
        with pytest.raises(RuntimeError):
            facts.record(user_id, [Fact("lives in Pune", "context", supersedes="lives in Delhi")])
        assert [f.fact for f in facts.live(user_id)] == ["lives in Delhi"]


@needs_pg
class TestIsolation:
    """One user's fact appearing in another's answer is both a privacy breach and a quality bug,
    so it gets its own class."""

    def test_facts_do_not_cross_users(self, user_id, other_user):
        facts.record(user_id, [Fact("works on billing", "context")])
        facts.record(other_user, [Fact("works on search", "context")])
        assert [f.fact for f in facts.live(user_id)] == ["works on billing"]
        assert [f.fact for f in facts.live(other_user)] == ["works on search"]

    def test_the_same_fact_text_for_two_users_is_two_facts(self, user_id, other_user):
        """The UNIQUE constraint is scoped by user_id, so identical text must not collide."""
        assert facts.record(user_id, [Fact("prefers short answers", "preference")]) == 1
        assert facts.record(other_user, [Fact("prefers short answers", "preference")]) == 1

    def test_superseding_one_user_leaves_the_other_alone(self, user_id, other_user):
        facts.record(user_id, [Fact("lives in Delhi", "context")])
        facts.record(other_user, [Fact("lives in Delhi", "context")])
        facts.supersede(user_id, "lives in Delhi")
        assert facts.live(user_id) == []
        assert [f.fact for f in facts.live(other_user)] == ["lives in Delhi"]

    def test_forgetting_one_user_leaves_the_other_alone(self, user_id, other_user):
        facts.record(user_id, [Fact("works on billing", "context")])
        facts.record(other_user, [Fact("works on search", "context")])
        assert facts.forget(user_id) == 1
        assert [f.fact for f in facts.live(other_user)] == ["works on search"]


@needs_pg
class TestErasure:
    def test_forget_removes_superseded_facts_too(self, user_id):
        """An erasure request covers the history, not just what is currently true — that is the
        difference between `forget` and `supersede`."""
        facts.record(user_id, [Fact("lives in Delhi", "context")])
        facts.record(user_id, [Fact("lives in Pune", "context", supersedes="lives in Delhi")])
        assert facts.forget(user_id) == 2
        assert facts.all_of(user_id) == []

    def test_forgetting_twice_is_not_an_error(self, user_id):
        """Idempotent, so a retried deletion request cannot fail (CLAUDE.md: make writes
        idempotent)."""
        facts.record(user_id, [Fact("works on billing", "context")])
        assert facts.forget(user_id) == 1
        assert facts.forget(user_id) == 0

    def test_forget_refuses_a_junk_user_id(self):
        assert facts.forget("has spaces") == 0


@needs_pg
class TestProvenanceOutlivesTheConversation:
    def test_deleting_a_conversation_keeps_what_it_taught(self, user_id):
        """ON DELETE SET NULL, not CASCADE. A user who clears their chat history must not silently
        lose their preferences — a fact's lifetime is the user's, not the session's."""
        from rag import memory
        from rag.memory import Conversation, Turn

        session = f"test-{uuid.uuid4().hex[:12]}"
        conversation = Conversation(session_id=session, user_id=user_id)
        memory.append(conversation, Turn(0, "I prefer short answers", "Noted."))
        facts.record(user_id, [Fact("prefers short answers", "preference",
                                    session_id=session, turn_index=0)])

        memory.clear(session)

        live = facts.live(user_id)
        assert [f.fact for f in live] == ["prefers short answers"]
        assert live[0].session_id is None   # provenance is gone, the fact is not


class TestDegradation:
    """`live` is on the request path and the others are not, so they fail differently on purpose."""

    def test_a_read_for_a_prompt_degrades_to_no_facts(self, monkeypatch):
        """A missing preamble costs personalisation; a raise would cost the answer (CLAUDE.md: a
        failing optional dependency degrades, never fails the request)."""
        monkeypatch.setattr(facts, "_connect",
                            lambda: (_ for _ in ()).throw(RuntimeError("postgres is down")))
        assert facts.live("someone") == []

    def test_a_read_for_a_person_does_not_pretend_to_be_empty(self, monkeypatch):
        """`all_of` answers "what do you know about me?". An empty list there is a false answer,
        not a degraded one."""
        monkeypatch.setattr(facts, "_connect",
                            lambda: (_ for _ in ()).throw(RuntimeError("postgres is down")))
        with pytest.raises(RuntimeError):
            facts.all_of("someone")

    def test_a_failed_write_is_not_swallowed(self, monkeypatch):
        """`record` runs in a worker, so the task must be able to retry it."""
        monkeypatch.setattr(facts, "_connect",
                            lambda: (_ for _ in ()).throw(RuntimeError("postgres is down")))
        with pytest.raises(RuntimeError):
            facts.record("someone", [Fact("x")])
