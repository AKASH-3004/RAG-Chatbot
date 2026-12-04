"""Characterization tests for conversation memory.

Memory adds two risks the rest of the pipeline does not have: a conversation can be *lost*
(storage failure mid-chat) or *confused* (one conversation's history answering another's question).
These pin both, plus the session lifecycle, which is where the timing rules live.

The Postgres tests use real tables — the point is the SQL (idempotent upsert, cascade, expiry
windows), and a mock would only test the mock. They are skipped when no database is reachable.
"""
import uuid
from datetime import timedelta

import pytest

from rag import config, memory
from rag.memory import Conversation, Turn


def _reachable() -> bool:
    try:
        with memory._connect() as conn:
            conn.execute("SELECT 1 FROM conversations LIMIT 1")
        return True
    except Exception:
        return False


needs_pg = pytest.mark.skipif(not _reachable(),
                              reason="Postgres (or the 0003 migration) not available")


@pytest.fixture
def session_id():
    """A unique id per test, removed afterwards however the test ends."""
    sid = f"test-{uuid.uuid4().hex[:12]}"
    yield sid
    try:
        memory.clear(sid)
    except Exception:
        pass


def _conversation(session_id: str, n: int) -> Conversation:
    """A conversation with n turns already recorded."""
    conversation = Conversation(session_id=session_id)
    for i in range(n):
        memory.append(conversation, Turn(i, f"question {i}", f"answer {i}"))
    return conversation


class TestSessionIdValidation:
    """A session id is a database key that arrives from a client, so it is hostile input."""

    @pytest.mark.parametrize("value", ["abc", "a" * 128, "a-b_c-123", uuid.uuid4().hex])
    def test_accepts_plain_identifiers(self, value):
        assert memory.valid_session_id(value)

    @pytest.mark.parametrize("value", [
        None, "", "a" * 129,
        "../../etc/passwd",          # path traversal
        "a'; DROP TABLE turns; --",  # SQL metacharacters (queries are parameterised, but still)
        "has space", "has\nnewline", "emoji-🙂",
    ])
    def test_rejects_anything_else(self, value):
        assert not memory.valid_session_id(value)

    def test_minted_ids_are_valid_and_unique(self):
        ids = {memory.new_session_id() for _ in range(100)}
        assert len(ids) == 100
        assert all(memory.valid_session_id(i) for i in ids)

    def test_a_malformed_id_still_yields_a_usable_session(self):
        """Never raise at the user: an unusable id is replaced by a fresh one."""
        conversation = memory.load("has space")
        assert memory.valid_session_id(conversation.session_id)
        assert conversation.empty


class TestAsMessages:
    def test_empty_conversation_contributes_nothing(self):
        assert memory.as_messages(Conversation("s")) == []

    def test_turns_become_alternating_user_and_assistant_messages(self):
        conversation = Conversation("s", turns=[Turn(0, "q1", "a1"), Turn(1, "q2", "a2")])
        assert memory.as_messages(conversation) == [
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "q2"},
            {"role": "assistant", "content": "a2"},
        ]

    def test_an_unanswered_turn_adds_no_assistant_message(self):
        """A turn whose generation failed is still recorded; it must not become an empty answer."""
        messages = memory.as_messages(Conversation("s", turns=[Turn(0, "q1", None)]))
        assert messages == [{"role": "user", "content": "q1"}]

    def test_summary_leads_as_a_system_message(self):
        messages = memory.as_messages(Conversation("s", turns=[Turn(0, "q", "a")], summary="earlier: x"))
        assert messages[0]["role"] == "system" and "earlier: x" in messages[0]["content"]

    def test_history_never_becomes_a_single_user_blob(self):
        """A transcript inside one user message is a place for injected text to pose as history."""
        conversation = Conversation("s", turns=[Turn(0, "q1", "a1"), Turn(1, "q2", "a2")])
        assert sum(1 for m in memory.as_messages(conversation) if m["role"] == "user") == 2


class TestHistoryText:
    def test_oldest_exchange_is_dropped_first(self):
        conversation = Conversation("s", turns=[Turn(i, f"question {i}", f"answer {i}") for i in range(6)])
        text = memory.history_text(conversation, max_chars=60)
        assert len(text) <= 60
        assert "question 5" in text and "question 0" not in text

    def test_drops_whole_exchanges_not_halves(self):
        conversation = Conversation("s", turns=[Turn(i, f"question {i}", f"answer {i}") for i in range(6)])
        lines = memory.history_text(conversation, max_chars=60).splitlines()
        assert lines[0].startswith("Q:")  # never begins mid-exchange with a stray answer

    def test_empty_conversation_is_empty_text(self):
        assert memory.history_text(Conversation("s")) == ""


class TestHistoryDigest:
    """The cache-correctness guard: the same follow-up in two conversations is two questions."""

    def test_no_history_means_no_digest(self):
        """A first turn has nothing to distinguish, so it shares cache entries with other queries."""
        assert memory.history_digest(Conversation("s")) is None

    def test_different_histories_give_different_digests(self):
        a = Conversation("s1", turns=[Turn(0, "What is the refund window?", "30 days.")])
        b = Conversation("s2", turns=[Turn(0, "What is the warranty?", "2 years.")])
        assert memory.history_digest(a) != memory.history_digest(b)

    def test_identical_histories_give_the_same_digest(self):
        """Two sessions that genuinely said the same things may share a cached answer."""
        turns = [Turn(0, "q", "a")]
        assert memory.history_digest(Conversation("s1", turns=turns)) == \
               memory.history_digest(Conversation("s2", turns=list(turns)))

    def test_the_summary_is_part_of_the_digest(self):
        turns = [Turn(0, "q", "a")]
        assert memory.history_digest(Conversation("s", turns=turns, summary="about plans")) != \
               memory.history_digest(Conversation("s", turns=turns, summary="about refunds"))

    def test_session_id_is_not_part_of_the_digest(self):
        """Keyed by what was *said*, not by who said it — otherwise nothing is ever reusable."""
        assert memory.history_digest(Conversation("aaa", turns=[Turn(0, "q", "a")])) == \
               memory.history_digest(Conversation("bbb", turns=[Turn(0, "q", "a")]))


class TestExpiry:
    """Sessions end on time, not on turn count: a long active chat is still one conversation."""

    def test_a_fresh_session_is_live(self):
        now = memory._now()
        assert memory._expired(now, now) is None

    def test_idle_past_the_timeout_ends_it(self):
        now = memory._now()
        stale = now - timedelta(seconds=config.MEMORY_IDLE_TIMEOUT_S + 1)
        assert memory._expired(stale, stale) == "idle"

    def test_just_inside_the_idle_timeout_survives(self):
        now = memory._now()
        recent = now - timedelta(seconds=config.MEMORY_IDLE_TIMEOUT_S - 10)
        assert memory._expired(recent, recent) is None

    def test_an_active_session_still_ends_at_the_absolute_cap(self):
        """A tab open all day is not one conversation, however often it is used."""
        now = memory._now()
        old = now - timedelta(seconds=config.MEMORY_ABSOLUTE_MAX_S + 60)
        assert memory._expired(old, now) == "absolute"

    def test_idle_is_reported_before_absolute(self):
        """Both can be true at once; the idle reason is the more useful one to log."""
        old = memory._now() - timedelta(seconds=config.MEMORY_ABSOLUTE_MAX_S + 60)
        assert memory._expired(old, old) == "idle"


@needs_pg
class TestRoundTrip:
    def test_an_unknown_id_keeps_its_id_and_starts_empty(self, session_id):
        """Not a 404: a client's id can outlive its Redis entry, and their chat is still on screen."""
        conversation = memory.load(session_id)
        assert conversation.session_id == session_id
        assert conversation.empty and conversation.turn_count == 0

    def test_a_turn_survives_a_reload(self, session_id):
        memory.append(Conversation(session_id), Turn(0, "What is the refund window?", "30 days."))
        reloaded = memory.load(session_id)
        assert [t.question for t in reloaded.turns] == ["What is the refund window?"]
        assert reloaded.turns[0].answer == "30 days."
        assert reloaded.turn_count == 1

    def test_turns_come_back_oldest_first(self, session_id):
        """The index serves newest-first; the prompt needs chronological order."""
        _conversation(session_id, 3)
        assert [t.turn_index for t in memory.load(session_id).turns] == [0, 1, 2]

    def test_each_append_gets_its_own_index_even_from_a_stale_conversation(self, session_id):
        """Two appends are two turns, whatever index the caller thought was next.

        This is the concurrency fix, stated as a property: the index comes from the database, so a
        caller holding a stale `turn_count` — which every concurrent request does — cannot
        overwrite an existing turn. Measured before the fix: 5 concurrent requests on one session
        stored **1** turn, because all five computed index 0 and four `ON CONFLICT DO UPDATE`s
        overwrote the first.

        The cost of that is deliberate and worth naming: an append is no longer idempotent on
        `turn_index`, so a retried request records a second turn. Real idempotency needs a
        client-supplied request key, which this API does not have — and two identical questions in
        one conversation are genuinely two turns, so appending is the safer default than silently
        discarding the second.
        """
        memory.append(Conversation(session_id), Turn(0, "q", "first answer"))
        memory._redis_delete(session_id)
        memory.append(Conversation(session_id), Turn(0, "q", "second answer"))
        assert [t.turn_index for t in memory.turns_of(session_id)] == [0, 1]
        assert [t.answer for t in memory.turns_of(session_id)] == ["first answer", "second answer"]

    def test_concurrent_appends_on_one_session_all_survive(self, session_id):
        """The bug this fixed, driven the way it actually happened: several requests that each
        loaded the conversation before any of them wrote."""
        from concurrent.futures import ThreadPoolExecutor

        # Every thread loads first, so all of them hold turn_count == 0
        conversations = [memory.load(session_id) for _ in range(5)]
        with ThreadPoolExecutor(max_workers=5) as pool:
            list(pool.map(lambda pair: memory.append(pair[1], Turn(pair[1].turn_count, f"q{pair[0]}", "a")),
                          enumerate(conversations)))
        stored = memory.turns_of(session_id)
        assert len(stored) == 5, f"lost {5 - len(stored)} turn(s) to a stale index"
        assert sorted(t.turn_index for t in stored) == [0, 1, 2, 3, 4]

    def test_only_the_window_is_loaded(self, session_id):
        """Older turns survive in the summary, not in the prompt."""
        _conversation(session_id, config.MEMORY_WINDOW_TURNS + 3)
        assert len(memory.load(session_id).turns) == config.MEMORY_WINDOW_TURNS

    def test_turns_of_returns_everything_for_a_chat_view(self, session_id):
        total = config.MEMORY_WINDOW_TURNS + 3
        _conversation(session_id, total)
        assert len(memory.turns_of(session_id)) == total

    def test_evicting_a_turn_marks_the_summary_pending_rather_than_summarising(self, session_id):
        """Folding evicted turns into prose is an LLM call, so a worker owns it, not the request."""
        _conversation(session_id, config.MEMORY_WINDOW_TURNS + 1)
        with memory._connect() as conn:
            pending = conn.execute("SELECT summary_pending FROM conversations WHERE session_id = %s",
                                   (session_id,)).fetchone()[0]
        assert pending is True

    def test_nothing_is_pending_while_the_window_is_not_full(self, session_id):
        _conversation(session_id, config.MEMORY_WINDOW_TURNS)
        with memory._connect() as conn:
            assert conn.execute("SELECT summary_pending FROM conversations WHERE session_id = %s",
                                (session_id,)).fetchone()[0] is False

    def test_a_rewritten_question_is_stored_beside_the_original(self, session_id):
        """Kept apart so a bad rewrite is visible instead of replacing the user's words."""
        memory.append(Conversation(session_id),
                      Turn(0, "and the Pro plan?", "Also 30 days.",
                           rewritten="What is the refund window for the Pro plan?"))
        turn = memory.load(session_id).turns[0]
        assert turn.question == "and the Pro plan?"
        assert turn.rewritten == "What is the refund window for the Pro plan?"

    def test_citations_survive_the_round_trip(self, session_id):
        memory.append(Conversation(session_id), Turn(0, "q", "a", cited=["doc.md::1", "doc.md::2"]))
        assert memory.load(session_id).turns[0].cited == ["doc.md::1", "doc.md::2"]

    def test_user_id_is_recorded_for_long_term_memory(self, session_id):
        memory.append(Conversation(session_id, user_id="user-1"), Turn(0, "q", "a"))
        assert memory.load(session_id).user_id == "user-1"

    def test_a_later_turn_never_blanks_an_existing_user_id(self, session_id):
        """One client sending no user_id must not erase what another recorded."""
        memory.append(Conversation(session_id, user_id="user-1"), Turn(0, "q", "a"))
        memory.append(Conversation(session_id, user_id=None), Turn(1, "q2", "a2"))
        assert memory.load(session_id).user_id == "user-1"

    def test_clear_removes_the_conversation_and_its_turns(self, session_id):
        _conversation(session_id, 2)
        assert memory.clear(session_id) is True
        assert memory.load(session_id).empty
        with memory._connect() as conn:  # the FK cascade, not an orphaned row
            assert conn.execute("SELECT count(*) FROM turns WHERE session_id = %s",
                                (session_id,)).fetchone()[0] == 0

    def test_clearing_an_unknown_session_reports_that_nothing_was_there(self, session_id):
        assert memory.clear(session_id) is False


@needs_pg
class TestSoftExpiry:
    """5 minutes is short enough to cut a real conversation, so expiry keeps a way back."""

    def _age(self, session_id: str, seconds: int) -> None:
        with memory._connect() as conn:
            conn.execute("UPDATE conversations SET updated_at = now() - make_interval(secs => %s) "
                         "WHERE session_id = %s", (seconds, session_id))
        memory._redis_delete(session_id)   # the hot copy would otherwise mask the age

    def test_an_idle_session_rolls_over_to_a_new_id(self, session_id):
        _conversation(session_id, 2)
        self._age(session_id, config.MEMORY_IDLE_TIMEOUT_S + 60)
        rolled = memory.load(session_id)
        assert rolled.session_id != session_id
        assert rolled.previous_session_id == session_id
        assert rolled.resumed and rolled.empty      # history is not used by default

    def test_the_previous_conversation_can_be_recovered_on_demand(self, session_id):
        """One extra read, on one turn, instead of answering a dangling reference."""
        _conversation(session_id, 2)
        self._age(session_id, config.MEMORY_IDLE_TIMEOUT_S + 60)
        resumed = memory.resume_previous(memory.load(session_id))
        assert resumed is not None
        assert [t.question for t in resumed.turns] == ["question 0", "question 1"]

    def test_a_resumed_conversation_keeps_the_new_session_identity(self, session_id):
        """Borrow the history, not the id — new turns belong to the new session."""
        _conversation(session_id, 1)
        self._age(session_id, config.MEMORY_IDLE_TIMEOUT_S + 60)
        rolled = memory.load(session_id)
        resumed = memory.resume_previous(rolled)
        assert resumed.session_id == rolled.session_id != session_id

    def test_nothing_to_resume_on_a_normal_session(self, session_id):
        _conversation(session_id, 1)
        assert memory.resume_previous(memory.load(session_id)) is None

    def test_resuming_an_empty_previous_session_gives_nothing(self, session_id):
        conversation = Conversation(memory.new_session_id(), previous_session_id=session_id, resumed=True)
        assert memory.resume_previous(conversation) is None


@needs_pg
class TestPrune:
    def test_a_conversation_past_the_ttl_is_deleted(self, session_id):
        _conversation(session_id, 1)
        with memory._connect() as conn:
            conn.execute("UPDATE conversations SET updated_at = now() - make_interval(secs => %s) "
                         "WHERE session_id = %s", (config.MEMORY_TTL_S + 3600, session_id))
        assert memory.prune_expired() >= 1
        with memory._connect() as conn:
            assert conn.execute("SELECT count(*) FROM conversations WHERE session_id = %s",
                                (session_id,)).fetchone()[0] == 0

    def test_an_idle_but_recent_conversation_is_kept(self, session_id):
        """The TTL is far longer than the idle timeout: ending a chat is not erasing it."""
        _conversation(session_id, 1)
        with memory._connect() as conn:
            conn.execute("UPDATE conversations SET updated_at = now() - make_interval(secs => %s) "
                         "WHERE session_id = %s", (config.MEMORY_IDLE_TIMEOUT_S + 60, session_id))
        memory.prune_expired()
        assert memory.turns_of(session_id)      # still scrollable


class TestDegradation:
    """Storage trouble must cost the user their history, never their answer."""

    def test_load_survives_an_unreachable_database(self, monkeypatch, session_id):
        monkeypatch.setattr(memory, "_redis_load", lambda _: None)
        monkeypatch.setattr(memory, "_connect", lambda: (_ for _ in ()).throw(RuntimeError("down")))
        conversation = memory.load(session_id)
        assert conversation.session_id == session_id and conversation.empty

    def test_append_survives_an_unreachable_database(self, monkeypatch, session_id):
        """The answer has already been given; losing the record must not raise."""
        monkeypatch.setattr(memory, "_connect", lambda: (_ for _ in ()).throw(RuntimeError("down")))
        memory.append(Conversation(session_id), Turn(0, "q", "a"))   # must not raise

    def test_clear_reports_failure_rather_than_raising(self, monkeypatch, session_id):
        monkeypatch.setattr(memory, "_connect", lambda: (_ for _ in ()).throw(RuntimeError("down")))
        assert memory.clear(session_id) is False

    @needs_pg
    def test_redis_being_down_falls_back_to_postgres(self, monkeypatch, session_id):
        """Unlike the query cache, memory must not simply answer 'miss' — it reads the record."""
        _conversation(session_id, 1)
        monkeypatch.setattr("rag.cache._client", lambda: None)
        assert [t.question for t in memory.load(session_id).turns] == ["question 0"]

    def test_a_corrupt_redis_entry_is_dropped(self, monkeypatch):
        from rag import cache

        if not cache.available():
            pytest.skip("Redis not reachable")
        sid = f"test-corrupt-{uuid.uuid4().hex[:8]}"
        cache._client().setex(memory._redis_key(sid), 30, "{not json")
        assert memory._redis_load(sid) is None
        assert cache._client().get(memory._redis_key(sid)) is None   # removed, not left to rot


@needs_pg
class TestThroughThePipeline:
    """The wiring, with the LLM stubbed: what reaches the prompt and what gets recorded."""

    @pytest.fixture
    def settings(self):
        from dataclasses import replace

        from rag.settings import RagSettings
        # Cache off so each turn really runs; small talk off so a short question is not rerouted
        return replace(RagSettings(), memory=True, use_cache=False, verify_answers=False,
                       sql_routing=False, smalltalk_routing=False)

    @pytest.fixture
    def stub_llm(self, monkeypatch):
        """Record the messages each turn sent, and answer without calling a provider.

        The rewriter is stubbed separately, to the identity: it also goes through `llm.chat`, so a
        single stub would feed its canned reply back as the retrieval query — which is how the
        first version of this fixture made a prompt-shape test depend on rewriter behaviour.
        """
        sent = []

        def fake_chat(messages, *_args, **_kwargs):
            sent.append(messages)
            return f"answer {len(sent)}", {"prompt_tokens": 1, "completion_tokens": 1}

        monkeypatch.setattr("rag.pipeline.llm.chat", fake_chat)
        monkeypatch.setattr("rag.memory.rewrite_question", lambda question, *a: question)
        return sent

    def test_the_first_turn_carries_no_history(self, settings, stub_llm, session_id):
        from rag.pipeline import answer

        answer("What is the rate limit?", settings, session_id=session_id, log_trace=False)
        assert [m["role"] for m in stub_llm[0]] == ["system", "user"]

    def test_the_second_turn_carries_the_first(self, settings, stub_llm, session_id):
        from rag.pipeline import answer

        answer("What is the rate limit?", settings, session_id=session_id, log_trace=False)
        answer("and the Pro plan?", settings, session_id=session_id, log_trace=False)
        roles = [m["role"] for m in stub_llm[1]]
        assert roles == ["system", "user", "assistant", "user"]
        assert stub_llm[1][1]["content"] == "What is the rate limit?"
        assert stub_llm[1][2]["content"] == "answer 1"

    def test_each_turn_is_recorded_once(self, settings, stub_llm, session_id):
        from rag.pipeline import answer

        answer("first?", settings, session_id=session_id, log_trace=False)
        answer("second?", settings, session_id=session_id, log_trace=False)
        assert [t.question for t in memory.turns_of(session_id)] == ["first?", "second?"]

    def test_the_session_id_is_returned_for_the_client_to_continue(self, settings, stub_llm, session_id):
        from rag.pipeline import answer

        assert answer("q?", settings, session_id=session_id, log_trace=False).session_id == session_id

    def test_memory_off_sends_no_history_and_records_nothing(self, settings, stub_llm, session_id):
        """The switch must remove memory from the path, not merely hide it from the response."""
        from dataclasses import replace

        from rag.pipeline import answer

        off = replace(settings, memory=False)
        answer("first?", off, session_id=session_id, log_trace=False)
        answer("second?", off, session_id=session_id, log_trace=False)
        assert [m["role"] for m in stub_llm[1]] == ["system", "user"]
        assert memory.turns_of(session_id) == []

    def test_a_failed_generation_records_no_turn(self, settings, monkeypatch, session_id):
        """A turn with no answer would poison the next turn's history."""
        from rag.pipeline import answer

        monkeypatch.setattr("rag.pipeline.llm.chat",
                            lambda *a, **k: (_ for _ in ()).throw(RuntimeError("provider down")))
        with pytest.raises(RuntimeError):
            answer("q?", settings, session_id=session_id, log_trace=False)
        assert memory.turns_of(session_id) == []

    def test_small_talk_skips_memory_entirely(self, settings, session_id):
        """The cheapest route stays cheapest: no history load, no rewrite, no retrieval."""
        from dataclasses import replace

        from rag.pipeline import answer

        result = answer("hello", replace(settings, smalltalk_routing=True),
                        session_id=session_id, log_trace=False)
        assert result.route == "smalltalk"
        assert "memory_load_s" not in result.timings_s

    def test_citations_from_the_answer_are_recorded_with_the_turn(self, settings, monkeypatch, session_id):
        from rag.pipeline import answer

        monkeypatch.setattr("rag.pipeline.llm.chat",
                            lambda *a, **k: ("The limit is 100/min [1].", {"prompt_tokens": 1,
                                                                           "completion_tokens": 1}))
        result = answer("What is the rate limit?", settings, session_id=session_id, log_trace=False)
        recorded = memory.turns_of(session_id)[0]
        assert recorded.cited == result.citations["cited"]


_REFUND_TOPIC = ("and the Pro plan?\n"
                 "Q: What is the refund window?\nA: 30 days from purchase.")


class TestAcceptRewrite:
    """A rewriter is a model asked for one line, so its reply is checked rather than trusted:
    whatever comes back becomes the retrieval query."""

    def test_a_plain_rewrite_is_accepted(self):
        assert memory._accept_rewrite("and the Pro plan?",
                                      "What is the refund window for the Pro plan?",
                                      _REFUND_TOPIC) == \
               "What is the refund window for the Pro plan?"

    def test_surrounding_quotes_are_stripped(self):
        assert memory._accept_rewrite("and theirs?", '"What is their refund window?"',
                                      _REFUND_TOPIC) == "What is their refund window?"

    @pytest.mark.parametrize("reply", [None, "", "   "])
    def test_an_empty_reply_falls_back_to_the_question(self, reply):
        assert memory._accept_rewrite("and the Pro plan?", reply,
                                      _REFUND_TOPIC) == "and the Pro plan?"

    def test_a_multi_line_reply_is_refused(self):
        """A preamble or an explanation, not a question."""
        assert memory._accept_rewrite("and theirs?", "Sure!\nWhat is their refund window?",
                                      _REFUND_TOPIC) == "and theirs?"

    def test_a_reply_far_longer_than_the_question_is_refused(self):
        """The model summarising the conversation instead of rewriting one question."""
        assert memory._accept_rewrite("why?", "Here is everything we discussed: " + "x" * 200,
                                      _REFUND_TOPIC) == "why?"

    def test_a_long_question_may_grow_proportionally(self):
        """The cap is relative, so resolving a long question is not refused for being long."""
        question = "and what does it say about the deployment rollback procedure for staging?"
        rewritten = ("and what does the AcmeCart deployment playbook say about the deployment "
                     "rollback procedure for staging?")
        topic = f"{question}\nQ: Where is the deployment playbook?\nA: In the ops handbook."
        assert memory._accept_rewrite(question, rewritten, topic) == rewritten

    @pytest.mark.parametrize("reply", [
        "I cannot help with that request.",
        "I am sorry, but I am unable to assist with that.",
        "As an AI language model, I do not have access to that information.",
        "Rate limit exceeded. Please try again later.",
        "Error: service unavailable.",
        "I do not have enough context to rewrite this question.",
    ])
    def test_a_reply_about_the_model_instead_of_the_topic_is_refused(self, reply):
        """The length and line-count checks pass any plausible one-liner, so a refusal used to
        become the retrieval query — measured: it embedded and searched "I cannot help with that".

        These are the replies a rate-limited or guard-railed provider actually returns. Each is one
        short line, so only the topic check rejects them.
        """
        assert memory._accept_rewrite("and the Pro plan?", reply,
                                      _REFUND_TOPIC) == "and the Pro plan?"

    def test_an_unchanged_reply_is_never_topic_checked(self, monkeypatch):
        """The prompt's "return it EXACTLY as written" path. Nothing changed, so there is nothing
        to verify — and a short dangling fragment scores close enough to the refusal anchors that
        checking it would risk rejecting a correct decline."""
        monkeypatch.setattr(memory.embedder, "restates_topic",
                            lambda *a: pytest.fail("an unchanged reply needs no embedding"))
        assert memory._accept_rewrite("and theirs?", "and theirs?",
                                      _REFUND_TOPIC) == "and theirs?"


class TestRewriteQuestion:
    def test_no_history_means_no_rewrite_and_no_llm_call(self, monkeypatch):
        """The first turn of a conversation has nothing to resolve against."""
        monkeypatch.setattr(memory, "_chat_with_timeout",
                            lambda *a: pytest.fail("should not call the LLM without history"))
        conversation = Conversation("s")
        assert memory.rewrite_question("and the Pro plan?", conversation, "model") == "and the Pro plan?"

    def test_a_timeout_falls_back_to_the_original_question(self, monkeypatch):
        """A provider stall must not turn a 1.4 s query into a 30 s one."""
        from concurrent.futures import TimeoutError as FutureTimeout

        monkeypatch.setattr(memory, "_chat_with_timeout",
                            lambda *a: (_ for _ in ()).throw(FutureTimeout()))
        conversation = Conversation("s", turns=[Turn(0, "What is the refund window?", "30 days.")])
        assert memory.rewrite_question("and the Pro plan?", conversation, "m") == "and the Pro plan?"

    def test_a_provider_error_falls_back_to_the_original_question(self, monkeypatch):
        monkeypatch.setattr(memory, "_chat_with_timeout",
                            lambda *a: (_ for _ in ()).throw(RuntimeError("502")))
        conversation = Conversation("s", turns=[Turn(0, "q", "a")])
        assert memory.rewrite_question("and theirs?", conversation, "m") == "and theirs?"

    def test_the_history_reaches_the_prompt(self, monkeypatch):
        sent = {}

        def capture(messages, _model):
            sent["messages"] = messages
            return "What is the refund window for the Pro plan?", {}

        monkeypatch.setattr(memory, "_chat_with_timeout", capture)
        conversation = Conversation("s", turns=[Turn(0, "What is the refund window?", "30 days.")])
        memory.rewrite_question("and the Pro plan?", conversation, "m")
        user = sent["messages"][-1]["content"]
        assert "What is the refund window?" in user and "30 days." in user
        assert "Latest question: and the Pro plan?" in user

    def test_the_timeout_is_bounded_by_config(self):
        """The knob is honoured, not decorative."""
        import inspect

        source = inspect.getsource(memory._chat_with_timeout)
        assert "MEMORY_REWRITE_TIMEOUT_S" in source

    def test_a_stalled_provider_does_not_hold_the_request(self, monkeypatch):
        """The timeout must bound the *caller's* wall time, not just abandon the result.

        Regression test for a real bug: `_chat_with_timeout` used the thread pool as a context
        manager, and `ThreadPoolExecutor.__exit__` joins its workers — so the call waited for the
        very request the timeout had given up on. Measured under a loaded provider, a 1 s timeout
        took 2.2-4.2 s, which is the stall the timeout exists to prevent.
        """
        import time

        slow = 2.0
        monkeypatch.setattr(config, "MEMORY_REWRITE_TIMEOUT_S", 0.1)
        monkeypatch.setattr("rag.llm.chat", lambda *a, **k: (time.sleep(slow), ("x", {}))[1])
        conversation = Conversation("s", turns=[Turn(0, "q", "a")])

        started = time.perf_counter()
        assert memory.rewrite_question("and theirs?", conversation, "m") == "and theirs?"
        elapsed = time.perf_counter() - started
        # Generous bound: the point is that it returns on the timeout, not after the 2 s call
        assert elapsed < slow / 2, f"waited {elapsed:.2f}s for an abandoned {slow}s call"


@pytest.mark.skipif(not config.LLM_API_KEY, reason="no LLM key configured")
class TestRewriteAgainstTheRealModel:
    """The three failure modes the prompt was built around. Each was observed before being fixed,
    so these are regression tests, not hopes."""

    HISTORY = Conversation("s", turns=[
        Turn(0, "What is the rate limit for the AcmeCart API?", "The rate limit is 100 requests per minute."),
    ])

    @pytest.fixture(autouse=True)
    def _skip_when_the_provider_is_unavailable(self):
        """Skip rather than pass when the rewrite cannot actually run.

        `rewrite_question` degrades to returning the question unchanged on any failure, which is
        the right behaviour and makes every "unchanged" assertion here pass *vacuously*. Found the
        hard way: the daily token budget ran out mid-session and these tests kept passing while
        measuring nothing, which also invalidated two prompt comparisons made at the same time.

        The probe sends a prompt of the same order as a real rewrite rather than one token: the
        budget that runs out is tokens-per-day, so a 1-token ping still succeeds while a 360-token
        rewrite is refused — which is exactly the gap that made the first version of this guard
        useless.

        The probe alone is still not enough right at the budget's edge, where it can succeed and
        the test's own call then fail, so `rewrite_question` is also wrapped: whatever it logged as
        a failure becomes a skip rather than an assertion about nothing.
        """
        from rag import llm

        try:
            llm.chat([{"role": "system", "content": memory._REWRITE_PROMPT},
                      {"role": "user", "content": "Conversation:\nQ: ping\nA: pong\n"
                                                  "Latest question: and theirs?\nOutput:"}],
                     config.LLM_MODEL, 0.0, config.MEMORY_REWRITE_MAX_TOKENS)
        except Exception as e:
            pytest.skip(f"provider unavailable, so a fallback would look like a pass: "
                        f"{type(e).__name__}")

    @pytest.fixture(autouse=True)
    def _skip_if_a_rewrite_falls_back(self, monkeypatch):
        """Turn a mid-test provider failure into a skip, for the same reason as the probe above.

        This works because `pytest.skip` raises an `OutcomeException`, which derives from
        `BaseException` rather than `Exception` — so `rewrite_question`'s blanket `except
        Exception` does not swallow it. Verified directly, since the whole guard would be silently
        useless otherwise.
        """
        real = memory._chat_with_timeout

        def guarded(*args, **kwargs):
            try:
                return real(*args, **kwargs)
            except Exception as e:
                pytest.skip(f"the rewrite could not run, so its fallback proves nothing: "
                            f"{type(e).__name__}")

        monkeypatch.setattr(memory, "_chat_with_timeout", guarded)

    @pytest.mark.parametrize("question", ["and what happens if I exceed it?", "and what is its timeout?"])
    def test_a_reference_is_resolved(self, question):
        rewritten = memory.rewrite_question(question, self.HISTORY, config.LLM_MODEL)
        assert rewritten != question
        assert "acmecart" in rewritten.lower() or "rate limit" in rewritten.lower()

    def test_an_unresolvable_reference_is_never_invented(self):
        """Measured before the prompt was fixed: "and what about Zephyr's policy?" came back as
        "What is the rate limit for Zephyr's policy?" — confident retrieval against a fabrication."""
        question = "and what about Zephyr's policy?"
        assert memory.rewrite_question(question, self.HISTORY, config.LLM_MODEL) == question

    @pytest.mark.xfail(reason="known, reproducible: a bare possessive is resolved to the previous "
                              "turn's topic instead of being declined. See LEARNINGS session 27.",
                       strict=False)
    def test_a_bare_possessive_has_no_owner_to_resolve_to(self):
        """The same fabrication as the test above, in the shape the prompt does not yet catch.

        Measured 6 times out of 6: with a one-turn history about list endpoints,
        *"and what about theirs?"* came back as *"and what about the maximum page size for list
        endpoints?"*. "Theirs" needs an owner, and a topic is not an owner — so this is a
        fabricated referent, which is the failure mode that retrieves confidently against the
        wrong thing.

        Marked xfail rather than fixed because the fix is not yet *validated*: adding a declining
        few-shot example fixed this case and broke resolvable ones, and the provider turned out to
        be non-deterministic at temperature 0 (the same input resolved 3/5, 1/5 and 0/5), so a
        prompt change cannot be judged on single-shot probes. It needs repeated trials over the
        eval set, which the daily token budget cut short.

        `strict=False` on purpose: the provider's non-determinism means this can pass by luck, and
        a surprise pass must not fail the suite.
        """
        history = Conversation("s", turns=[
            Turn(0, "What is the maximum page size for list endpoints?", "The maximum is 200 items."),
        ])
        question = "and what about theirs?"
        assert memory.rewrite_question(question, history, config.LLM_MODEL) == question

    @pytest.mark.parametrize("question", [
        "How long is the hardware warranty?", "What are the support hours?",
    ])
    def test_a_self_contained_question_is_returned_unchanged(self, question):
        """Rewriting an already-clean query measurably hurts retrieval."""
        assert memory.rewrite_question(question, self.HISTORY, config.LLM_MODEL) == question

    def test_the_question_language_is_preserved(self):
        """Measured: the first version answered a Japanese follow-up in English, which would send a
        Japanese question at English passages and undo the cross-lingual work."""
        from evals.metrics import script_of

        rewritten = memory.rewrite_question("そして Pro プランは?", self.HISTORY, config.LLM_MODEL)
        assert rewritten != "そして Pro プランは?"
        assert script_of(rewritten) == "kana"
