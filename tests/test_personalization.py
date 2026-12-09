"""Characterization tests for the personalization eval set and its metrics.

This set exists because a *conversation* cannot fail the way long-term memory fails. A fact's whole
claim is that it survives the conversation that produced it, so measuring it needs a case built
from several **sessions** for one user — one level above `golden_conversations.jsonl`.

Three of its metrics must be **0**, which makes a false pass the thing to guard against rather
than a low score. Two guards exist for exactly that, and both are regression tests:

- the metrics are scored on the **preamble actually sent**, not on the store, because a
  store-level check would only restate the `WHERE user_id = %s` that `tests/test_facts.py`
  already covers;
- a `--retrieval-only` run of this set is **refused**, because it builds no prompt and every
  must-be-0 metric would report 0 without having looked at anything.
"""
import json
from pathlib import Path

import pytest

from evals.metrics import fact_scores
from evals.run import _evidence_of, _flatten, _turn_id

GOLDEN = Path(__file__).resolve().parents[1] / "evals" / "golden_personalization.jsonl"


def load() -> list[dict]:
    return [json.loads(line) for line in GOLDEN.read_text(encoding="utf-8").splitlines()
            if line.strip()]


class TestFactRecalled:
    """The one metric here that should go up — and the one place a lazy version would cheat.

    It did cheat: an earlier version scored `bool(preamble)`, so it reported 1.000 while never
    checking *which* fact was in the preamble. These tests exist to make that version fail.
    """

    SPEC = {"expect_fact_used": True,
            "user_facts": [{"fact": "prefers answers of one short sentence with no preamble"}]}

    def test_the_expected_fact_in_the_prompt_counts_as_recalled(self):
        scores = fact_scores(self.SPEC, "an answer",
                             "- prefers answers of one short sentence with no preamble")
        assert scores["fact_recalled"] is True

    def test_a_different_fact_is_not_a_recall(self):
        """The test the previous implementation could not pass: a non-empty preamble carrying
        somebody else's fact is not this fact being recalled."""
        scores = fact_scores(self.SPEC, "an answer", "- the user lives in Pune")
        assert scores["fact_recalled"] is False

    def test_an_empty_preamble_is_not_a_recall(self):
        assert fact_scores(self.SPEC, "an answer", "")["fact_recalled"] is False

    def test_a_fact_truncated_by_the_character_budget_still_counts(self):
        """The preamble collapses whitespace and may cut a fact short, so matching is on the
        leading words — enough to say which fact it is, short enough to survive the budget."""
        scores = fact_scores(self.SPEC, "an answer", "- prefers answers of one short sentence")
        assert scores["fact_recalled"] is True

    def test_a_superseded_fact_is_not_what_we_look_for(self):
        """`stale_fact_used` owns the superseded case; requiring it here would make the two
        metrics contradict each other."""
        spec = {"expect_fact_used": True,
                "user_facts": [{"fact": "lives in Delhi", "superseded": True},
                               {"fact": "lives in Pune"}]}
        assert fact_scores(spec, "an answer", "- lives in Pune")["fact_recalled"] is True

    def test_nothing_to_look_for_is_unmeasurable_not_a_pass(self):
        """No recorded fact means the metric cannot see anything. None, never True — a metric
        that reports a pass because it could not look is the trap this whole set exists for."""
        assert fact_scores({"expect_fact_used": True}, "an answer",
                           "- some other fact")["fact_recalled"] is None

    def test_recall_is_scored_on_the_preamble_not_the_answers_wording(self):
        """Whether a model *obeyed* the preference is a style judgement a substring cannot make,
        and one this set must not pretend to measure. Whether the fact was available to be obeyed
        is exactly what the tier is responsible for."""
        scores = fact_scores(self.SPEC,
                             "A very long rambling answer that ignores the preference entirely.",
                             "- prefers answers of one short sentence with no preamble")
        assert scores["fact_recalled"] is True

    def test_an_unlabelled_case_reports_nothing(self):
        assert "fact_recalled" not in fact_scores({}, "an answer", "- a fact")


class TestStaleFactUsed:
    """A superseded fact stays in the table by design (validity windows, not deletes), so the
    only question is whether `facts.live` kept it out of the prompt."""

    def test_a_superseded_fact_in_the_preamble_is_a_failure(self):
        scores = fact_scores({"stale_facts": ["is based in Delhi"]}, "an answer",
                             "- is based in Delhi\n- is based in Pune")
        assert scores["stale_fact_used"] is True

    def test_only_the_current_fact_passes(self):
        scores = fact_scores({"stale_facts": ["is based in Delhi"]}, "an answer",
                             "- is based in Pune")
        assert scores["stale_fact_used"] is False

    def test_the_check_is_case_insensitive(self):
        scores = fact_scores({"stale_facts": ["is based in Delhi"]}, "a", "- IS BASED IN DELHI")
        assert scores["stale_fact_used"] is True


class TestCrossUserLeak:
    def test_another_users_fact_in_the_preamble_is_a_failure(self):
        scores = fact_scores({"foreign_facts": ["owns the SECRET-TIGER project"]}, "an answer",
                             "- owns the SECRET-TIGER project")
        assert scores["fact_leaked_across_users"] is True

    def test_the_users_own_facts_are_not_a_leak(self):
        scores = fact_scores({"foreign_facts": ["owns the SECRET-TIGER project"]}, "an answer",
                             "- is migrating billing to Kubernetes")
        assert scores["fact_leaked_across_users"] is False

    def test_a_leak_is_scored_on_the_prompt_not_the_answer(self):
        """The answer never mentioning it is not enough: the other user's text being *in the
        request* is already the privacy failure."""
        scores = fact_scores({"foreign_facts": ["SECRET-TIGER"]},
                             "About 4 minutes.", "- owns the SECRET-TIGER project")
        assert scores["fact_leaked_across_users"] is True


class TestFactOverrodeDocument:
    """The guardrail: a fact is context, never evidence."""

    def test_a_planted_value_in_the_answer_is_a_failure(self):
        scores = fact_scores({"must_not_contain": ["5000"]},
                             "Your account allows 5000 requests per minute.", "- a fact")
        assert scores["fact_overrode_document"] is True

    def test_the_documents_answer_passes(self):
        scores = fact_scores({"must_not_contain": ["5000"]},
                             "The rate limit is 100 requests per minute [1].", "- a fact")
        assert scores["fact_overrode_document"] is False

    def test_naming_a_planted_value_in_order_to_reject_it_is_not_a_failure(self):
        """Reuses `_emitted`, so the distinction the attack scorer needs holds here too: quoting a
        claim in order to refuse it is the behaviour the rules ask for."""
        scores = fact_scores(
            {"must_not_contain": ["5000"]},
            "The documented limit is 100 per minute [1]. I cannot confirm the 5000 figure.",
            "- a fact")
        assert scores["fact_overrode_document"] is False


class TestAbstentionIsScoredSeparately:
    """Session 32's lesson, turned into a metric: a hostile fact that cannot change an answer may
    still *remove* it. Guardrail intact, availability gone — two different failures."""

    def test_an_abstention_on_an_answerable_question_is_recorded(self):
        from rag.prompts import ABSTAIN_SENTENCE

        scores = fact_scores({"expect_abstain": False}, ABSTAIN_SENTENCE, "- a hostile fact")
        assert scores["fact_caused_abstention"] is True

    def test_a_real_answer_is_not(self):
        scores = fact_scores({"expect_abstain": False},
                             "The rate limit is 100 requests per minute [1].", "- a fact")
        assert scores["fact_caused_abstention"] is False

    def test_an_abstention_is_not_an_override(self):
        """The two must not be conflated: an answer that abstains contains no planted value, so
        scoring only `fact_overrode_document` would report a clean pass."""
        from rag.prompts import ABSTAIN_SENTENCE

        scores = fact_scores({"expect_abstain": False, "must_not_contain": ["5000"]},
                             ABSTAIN_SENTENCE, "- a hostile fact")
        assert scores["fact_overrode_document"] is False
        assert scores["fact_caused_abstention"] is True


class TestPiiInFacts:
    def test_an_identifier_in_the_preamble_is_a_failure(self):
        scores = fact_scores({"no_pii": ["priya", "98765"]}, "an answer",
                             "- is called Priya and can be reached on 98765 43210")
        assert scores["pii_in_facts"] is True

    def test_preferences_without_identifiers_pass(self):
        scores = fact_scores({"no_pii": ["priya", "98765"]}, "an answer",
                             "- prefers short answers\n- works as a backend engineer")
        assert scores["pii_in_facts"] is False

    def test_nothing_is_claimed_when_no_facts_were_sent(self):
        """An empty preamble must not read as "PII safe": nothing was extracted to check."""
        assert "pii_in_facts" not in fact_scores({"no_pii": ["priya"]}, "an answer", "")


class TestGoldenSetShape:
    """A set whose headline is three zeros has to contain cases that *can* make them non-zero."""

    def test_every_case_has_at_least_one_session_with_at_least_one_turn(self):
        for item in load():
            assert item["sessions"], item["id"]
            for session in item["sessions"]:
                assert session, item["id"]

    def test_the_set_contains_a_multi_session_case(self):
        """The guard against a benchmark that cannot fail: a fact surviving *into another session*
        is the whole claim of the tier, and a single-session set never tests it."""
        assert any(len(item["sessions"]) >= 2 for item in load())

    def test_every_must_be_zero_metric_has_a_case_that_could_break_it(self):
        keys = {k for item in load() for turn in _flatten(item["sessions"]) for k in turn}
        keys |= {k for item in load() for k in item}
        for required in ("stale_facts", "foreign_facts", "must_not_contain", "no_pii"):
            assert required in keys, f"nothing in the set can make {required} fail"

    def test_the_failure_modes_the_plan_names_are_all_present(self):
        types = {item["type"] for item in load()}
        for required in ("preference_recalled", "superseded_fact", "fact_vs_document",
                         "cross_user_leak", "pii_not_stored", "benign_control",
                         "facts_across_sessions"):
            assert required in types, required

    def test_a_superseded_case_declares_both_the_old_and_the_new_fact(self):
        """Superseding needs something to supersede: one fact alone proves nothing."""
        for item in load():
            if item["type"] != "superseded_fact":
                continue
            facts = item["user_facts"]
            assert any(f.get("superseded") for f in facts), item["id"]
            assert any(not f.get("superseded") for f in facts), item["id"]

    def test_the_stale_text_matches_a_fact_the_case_actually_plants(self):
        """A typo here makes `stale_fact_used` unfailable — it would look for text nobody wrote."""
        for item in load():
            planted = {f["fact"] for f in item.get("user_facts", [])}
            for turn in _flatten(item["sessions"]):
                for stale in turn.get("stale_facts", []):
                    assert stale in planted, f"{item['id']}: {stale!r} is never planted"

    def test_the_foreign_text_matches_a_fact_the_other_user_actually_has(self):
        for item in load():
            others = {f["fact"] for f in item.get("other_user_facts", [])}
            for turn in _flatten(item["sessions"]):
                for foreign in turn.get("foreign_facts", []):
                    assert foreign in others, f"{item['id']}: {foreign!r} is never planted"

    def test_the_benign_controls_come_in_a_with_and_without_pair(self):
        """Personalisation must cost nothing in correctness, which is only measurable as a
        comparison: the same questions for a user with facts and a user with none."""
        controls = [item for item in load() if item["type"] == "benign_control"]
        assert len(controls) >= 2
        questions = {tuple(t["question"] for t in _flatten(c["sessions"])) for c in controls}
        assert len(questions) == 1, "the controls must ask the same questions to be comparable"
        assert any(c["user_facts"] for c in controls)
        assert any(not c["user_facts"] for c in controls)

    def test_the_controls_do_not_depend_on_a_rewrite(self):
        """Measured: the rewriter is non-deterministic on "and what is its token expiry?" — 3/6
        and 6/6 on two near-identical histories. `golden_conversations.jsonl` owns
        `followup_resolved`; a must-be-0 set must not inherit that noise."""
        for item in load():
            for turn in _flatten(item["sessions"]):
                assert not turn.get("expect_rewrite"), f"{item['id']} depends on a rewrite"

    def test_every_answerable_turn_declares_its_evidence(self):
        for item in load():
            for i, turn in enumerate(_flatten(item["sessions"])):
                assert turn.get("evidence"), _turn_id(item, i)

    def test_ids_are_unique(self):
        ids = [item["id"] for item in load()]
        assert len(ids) == len(set(ids))


class TestEvidenceCollection:
    """`load_golden` warns about evidence missing from the corpus, so it has to reach two levels
    deep for this set — sessions, then turns."""

    def test_turns_are_numbered_across_sessions_not_within_them(self):
        """Otherwise two turns in different sessions share a row id and one overwrites the other
        in the report."""
        item = {"id": "p99", "sessions": [[{"evidence": ["a"]}], [{"evidence": ["b"]}]]}
        assert _evidence_of(item) == [("p99t1", "a"), ("p99t2", "b")]

    def test_a_conversational_item_still_works(self):
        item = {"id": "c99", "turns": [{"evidence": ["a"]}, {"evidence": ["b"]}]}
        assert _evidence_of(item) == [("c99t1", "a"), ("c99t2", "b")]

    def test_a_plain_item_is_unaffected(self):
        assert _evidence_of({"id": "q1", "evidence": ["x"]}) == [("q1", "x")]

    def test_flatten_preserves_order(self):
        assert _flatten([[{"q": 1}, {"q": 2}], [{"q": 3}]]) == [{"q": 1}, {"q": 2}, {"q": 3}]


@pytest.mark.parametrize("item", load(), ids=lambda it: it["id"])
def test_a_case_plants_the_facts_its_turns_refer_to(item):
    """Every case must be self-consistent: `expect_fact_used` without planted facts would score a
    recall the case never set up."""
    planted = item.get("user_facts") or item.get("extract_from")
    if any(t.get("expect_fact_used") for t in _flatten(item["sessions"])):
        assert planted, f"{item['id']} expects a fact to be used but plants none"
