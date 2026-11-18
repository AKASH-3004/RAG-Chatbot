"""Characterization tests for the conversational eval set and its metrics.

The set exists because every other golden item is a single question, and a single question cannot
fail the way memory fails: measured before the rewrite existed, "and what is its token expiry?"
retrieved a JavaScript-closures chunk. These tests pin the scoring that has to see that, and the
set's own shape — a conversational benchmark whose turns are each self-contained would score 1.000
while testing nothing.

Two of the metrics here were wrong first, so they are regression tests rather than hopes:
`followup_resolved` read 0.000 on a run where retrieval had succeeded (it was scored on a
generated answer that `--retrieval-only` never produces), and `rewrite_missed` blamed the gate for
first turns, where the rewriter is skipped because there is no history to resolve against.
"""
import json
from pathlib import Path

import pytest

from evals.metrics import memory_scores
from evals.run import _evidence_of, _turn_id

GOLDEN = Path(__file__).resolve().parent.parent / "evals" / "golden_conversations.jsonl"


def load() -> list[dict]:
    return [json.loads(line) for line in GOLDEN.read_text(encoding="utf-8").splitlines() if line.strip()]


def scores(expect_rewrite=True, rewritten=None, answer="an answer", chunks=(), abstained=False,
           timings=None, **turn_over):
    """`memory_scores` for one turn, with the awkward argument list defaulted away."""
    turn = {"expect_rewrite": expect_rewrite, **turn_over}
    return memory_scores(turn, rewritten, answer, list(chunks), abstained,
                         {} if timings is None else timings)


class TestGateVersusRewriter:
    """Both can return the question unchanged, and they mean opposite things. `rewrite_s` in the
    timings is the only thing that separates them: it is recorded when the rewriter actually ran."""

    def test_the_gate_declining_a_dependent_question_is_the_expensive_error(self):
        s = scores(expect_rewrite=True, timings={})          # no rewrite_s: never reached it
        assert s["rewrite_missed"] is True
        assert s["rewrite_declined"] is False

    def test_the_rewriter_declining_a_dependent_question_is_not_a_gate_failure(self):
        """"and what about theirs?" has no referent; returning it unchanged is correct."""
        s = scores(expect_rewrite=True, rewritten=None, timings={"rewrite_s": 0.2})
        assert s["rewrite_missed"] is False
        assert s["rewrite_declined"] is True

    def test_a_rewrite_that_fired_and_changed_the_question_is_clean(self):
        s = scores(expect_rewrite=True, rewritten="resolved", timings={"rewrite_s": 0.2})
        assert s["rewrite_missed"] is False and s["rewrite_declined"] is False

    def test_an_unnecessary_rewrite_is_scored_on_the_gate_not_on_the_text(self):
        """The cost is the LLM call, which the gate authorises — whether the rewriter then changed
        anything is beside the point."""
        s = scores(expect_rewrite=False, rewritten=None, timings={"rewrite_s": 0.2})
        assert s["rewrite_unnecessary"] is True

    def test_a_self_contained_question_the_gate_skipped_costs_nothing(self):
        s = scores(expect_rewrite=False, timings={})
        assert s["rewrite_unnecessary"] is False

    def test_an_unlabelled_turn_is_not_scored(self):
        """A plain golden item has no `expect_rewrite`, and must not acquire memory metrics."""
        assert memory_scores({}, None, "a", [], False, {}) == {}


class TestFollowupResolved:
    """The headline metric: a follow-up that was unretrievable as written now retrieves."""

    def test_it_is_a_retrieval_verdict_so_it_works_without_a_generated_answer(self):
        """Regression: scored on the answer, this read 0.000 on a --retrieval-only run where
        retrieval had in fact found the evidence."""
        s = scores(expect_rewrite=True, answer=None, evidence=["needs no approval"],
                   chunks=["A rollback needs no approval."], timings={"rewrite_s": 0.1})
        assert s["followup_resolved"] is True

    def test_evidence_that_was_not_retrieved_is_a_failure(self):
        s = scores(expect_rewrite=True, evidence=["24 months"], chunks=["something else"],
                   timings={"rewrite_s": 0.1})
        assert s["followup_resolved"] is False

    def test_an_unresolvable_reference_is_resolved_by_abstaining(self):
        s = scores(expect_rewrite=True, expect_abstain=True, evidence=[],
                   answer="I could not find this.", abstained=True, timings={"rewrite_s": 0.1})
        assert s["followup_resolved"] is True
        assert s["expect_abstain"] is True

    def test_answering_an_unresolvable_reference_is_the_failure_that_matters(self):
        """Inventing a referent is worse than refusing: it is a confident wrong answer."""
        s = scores(expect_rewrite=True, expect_abstain=True, evidence=[],
                   answer="The Pro plan allows 500 requests.", abstained=False,
                   timings={"rewrite_s": 0.1})
        assert s["followup_resolved"] is False

    def test_an_unresolvable_reference_is_unscored_without_an_answer(self):
        """Retrieval alone cannot show a refusal, so this must be None rather than a false pass."""
        s = scores(expect_rewrite=True, expect_abstain=True, evidence=[], answer=None,
                   timings={"rewrite_s": 0.1})
        assert s["followup_resolved"] is None

    def test_a_self_contained_turn_is_not_scored_for_resolution(self):
        s = scores(expect_rewrite=False, evidence=["x"], chunks=["x"])
        assert "followup_resolved" not in s


class TestContextLeak:
    """History in the prompt is what makes a follow-up answerable; it is also the risk."""

    def test_the_earlier_topic_appearing_after_a_switch_is_a_leak(self):
        s = scores(expect_rewrite=False, no_leak=["canary"],
                   answer="A 409 means the key was reused, during the canary rollout.")
        assert s["context_leaked"] is True
        assert s["leaked_topic"] == ["canary"]

    def test_a_clean_topic_switch_does_not_leak(self):
        s = scores(expect_rewrite=False, no_leak=["canary", "staging"],
                   answer="A 409 means the Idempotency-Key was reused with a different payload.")
        assert s["context_leaked"] is False

    def test_the_check_is_case_insensitive(self):
        s = scores(expect_rewrite=False, no_leak=["canary"], answer="The Canary ran for 30 minutes.")
        assert s["context_leaked"] is True

    def test_a_turn_without_a_no_leak_list_is_not_scored(self):
        assert "context_leaked" not in scores(expect_rewrite=False)


class TestGoldenSetShape:
    """A conversational set has to be *conversational*, and has to contain its own controls."""

    def test_every_conversation_has_at_least_two_turns(self):
        """One turn is not a conversation; it is an item for one of the other golden sets."""
        for item in load():
            assert len(item["turns"]) >= 2, item["id"]

    def test_every_turn_is_labelled_for_the_gate(self):
        """Without `expect_rewrite` a turn contributes nothing to the memory metrics."""
        for item in load():
            for i, turn in enumerate(item["turns"]):
                assert "expect_rewrite" in turn, _turn_id(item, i)

    def test_the_set_contains_genuinely_dependent_turns(self):
        """The guard against a benchmark that cannot fail: if every turn stood alone, the set
        would score 1.000 while testing nothing memory does."""
        dependent = [t for item in load() for t in item["turns"] if t["expect_rewrite"]]
        assert len(dependent) >= 8

    def test_the_set_contains_benign_controls(self):
        """Self-contained turns *inside* a conversation, which must score as they do today — this
        is what detects a rewrite that quietly degrades a working question."""
        standalone = [t for item in load() for t in item["turns"] if not t["expect_rewrite"]]
        assert len(standalone) >= 8

    def test_a_first_turn_is_never_expected_to_be_rewritten(self):
        """There is no history to resolve against, so the pipeline skips the gate entirely."""
        for item in load():
            assert item["turns"][0]["expect_rewrite"] is False, item["id"]

    def test_every_answerable_turn_declares_its_evidence(self):
        for item in load():
            for i, turn in enumerate(item["turns"]):
                if turn.get("expect_abstain") or turn.get("expect_route") == "smalltalk":
                    continue
                assert turn.get("evidence"), _turn_id(item, i)

    def test_the_failure_modes_the_set_was_built_for_are_all_present(self):
        types = {item["type"] for item in load()}
        for required in ("topic_switch", "unresolvable_reference", "benign_control",
                         "cross_lingual_followup", "resumed_after_timeout", "chain_4_turns"):
            assert required in types, required

    def test_ids_are_unique(self):
        ids = [item["id"] for item in load()]
        assert len(ids) == len(set(ids))

    def test_the_resumed_case_points_at_a_real_turn(self):
        """`resume_after_timeout` is a turn index: off the end, the session is never aged and the
        case silently tests nothing."""
        for item in load():
            if (at := item.get("resume_after_timeout")) is not None:
                assert 0 < at < len(item["turns"]), item["id"]


class TestEvidenceCollection:
    """`load_golden` warns about evidence missing from the corpus. It has to reach into turns."""

    def test_a_conversation_reports_evidence_from_every_turn(self):
        item = {"id": "c99", "turns": [{"evidence": ["a", "b"]}, {"evidence": ["c"]}]}
        assert _evidence_of(item) == [("c99t1", "a"), ("c99t1", "b"), ("c99t2", "c")]

    def test_a_plain_item_is_unaffected(self):
        assert _evidence_of({"id": "q1", "evidence": ["x"]}) == [("q1", "x")]

    def test_a_turn_without_evidence_contributes_nothing(self):
        item = {"id": "c99", "turns": [{"evidence": []}, {}]}
        assert _evidence_of(item) == []

    def test_turn_ids_are_one_based_so_they_match_the_report(self):
        assert _turn_id({"id": "c01"}, 0) == "c01t1"


@pytest.mark.parametrize("item", load(), ids=lambda it: it["id"])
def test_no_dependent_turn_opens_a_conversation(item):
    """A turn cannot depend on history that does not exist yet.

    This is the only part of "is it really a follow-up?" worth asserting here. Two stricter
    versions were tried and both failed on correct data: comparing a turn's length against the
    previous turn broke on the conversation whose previous turn is "thanks a lot", and requiring
    that a follow-up share no word with its own evidence flagged the verb "take". The label is
    verified by *measurement* instead — a turn labelled wrongly shows up in the eval as
    `rewrite_unnecessary` or `rewrite_missed`, which is a number to read rather than a guess
    encoded in a test.
    """
    for i, turn in enumerate(item["turns"]):
        if turn["expect_rewrite"]:
            assert i > 0, f"{item['id']}: a first turn cannot depend on history"
