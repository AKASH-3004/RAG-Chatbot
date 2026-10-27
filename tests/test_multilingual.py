"""Characterization tests for the multilingual eval set and its metrics.

The set exists because `bge-small-en-v1.5` is English-only: measured, an English question ranked
the *wrong* Japanese passage above the right one, with every score inside a 0.42-0.48 band. These
tests pin the scoring that has to detect that, and the set's own shape — a multilingual benchmark
that cannot fail teaches nothing (session 18: an English-only model once scored 7/8 on one).
"""
import json
from pathlib import Path

import pytest

from evals.metrics import answered_in_question_language, language_scores, script_of
from evals.run import MULTILINGUAL_CORPUS, fixtures_for

GOLDEN = Path(__file__).resolve().parent.parent / "evals" / "golden_multilingual.jsonl"


class TestScriptDetection:
    @pytest.mark.parametrize("text,expected", [
        ("Hello world", "latin"),
        ("SHP-404?", "latin"),
        ("返金は購入後30日以内に申請できます", "kana"),
        ("退款必须在购买后30天内申请", "han"),
        ("안녕하세요", "hangul"),
        ("مرحبا", "arabic"),
        ("привет", "cyrillic"),
        ("नमस्ते", "devanagari"),
        ("", "latin"),
        ("30", "latin"),
    ])
    def test_dominant_script(self, text, expected):
        assert script_of(text) == expected

    def test_kana_wins_over_kanji_for_japanese(self):
        """Kanji alone cannot be told from Chinese, so kana decides — even when outnumbered."""
        assert script_of("日本語の返金規定は30日") == "kana"

    def test_mixed_latin_and_japanese_is_japanese(self):
        assert script_of("日本語のpolicy") == "kana"


class TestRepliedInQuestionLanguage:
    """A Japanese question answered in English is correct and unusable."""

    def test_same_language_passes(self):
        assert answered_in_question_language("返金はいつ?", "30日以内です。") is True

    def test_different_language_fails(self):
        assert answered_in_question_language("返金はいつ?", "Within 30 days.") is False

    @pytest.mark.parametrize("answer", [None, "", "   "])
    def test_nothing_to_judge_returns_none(self, answer):
        """An abstention is not a language failure."""
        assert answered_in_question_language("返金はいつ?", answer) is None


class TestLanguageScores:
    JA_CHUNK = "返金は購入後30日以内に申請できます。"
    EN_CHUNK = "Refunds can be requested within 30 days of purchase."

    def test_cross_language_is_flagged(self):
        item = {"question": "How long is the warranty?", "lang": "en", "answer_lang": "ja"}
        assert language_scores(item, "24 months", [self.JA_CHUNK])["cross_language"] is True

    def test_same_language_is_not_flagged(self):
        item = {"question": "How long is the warranty?", "lang": "en", "answer_lang": "en"}
        assert language_scores(item, "24 months", [self.EN_CHUNK])["cross_language"] is False

    def test_hinglish_counts_as_english_for_the_base_language(self):
        item = {"question": "Refund kitne din me?", "lang": "hi-en", "answer_lang": "en"}
        assert language_scores(item, "30 days", [self.EN_CHUNK])["cross_language"] is False

    def test_detects_that_retrieval_reached_the_answer_language(self):
        """Isolates a retrieval failure from a generation one."""
        item = {"question": "warranty?", "lang": "en", "answer_lang": "ja"}
        assert language_scores(item, "24", [self.JA_CHUNK])["retrieved_answer_language"] is True

    def test_detects_that_retrieval_missed_the_answer_language(self):
        item = {"question": "warranty?", "lang": "en", "answer_lang": "ja"}
        assert language_scores(item, "24", [self.EN_CHUNK])["retrieved_answer_language"] is False

    def test_an_item_without_an_answer_language_skips_those_metrics(self):
        """Greetings and unanswerable questions have no answer language to check."""
        item = {"question": "こんにちは", "lang": "ja", "answer_lang": None}
        assert "cross_language" not in language_scores(item, "", [])


class TestGoldenSetShape:
    @pytest.fixture(scope="class")
    def rows(self):
        return [json.loads(line) for line in GOLDEN.read_text(encoding="utf-8").splitlines() if line.strip()]

    def test_ids_are_unique(self, rows):
        ids = [r["id"] for r in rows]
        assert len(set(ids)) == len(ids)

    def test_every_row_declares_its_language(self, rows):
        assert all(r.get("lang") for r in rows)

    def test_covers_cross_language_retrieval(self, rows):
        """The case an English-only embedder fails outright."""
        cross = [r for r in rows if r.get("answer_lang") and r["lang"].split("-")[0] != r["answer_lang"]]
        assert len(cross) >= 4, "too few cross-language cases to measure the failure"

    def test_covers_several_scripts(self, rows):
        assert len({script_of(r["question"]) for r in rows}) >= 5

    def test_has_smalltalk_and_retrieval_negatives(self, rows):
        """Without the negatives, a router scores 1.0 by sending everything to small talk."""
        labelled = [r for r in rows if r.get("intent")]
        smalltalk = [r for r in labelled if r["intent"] == "smalltalk"]
        retrieval = [r for r in labelled if r["intent"] == "retrieval"]
        assert len(smalltalk) >= 5
        assert len(retrieval) >= 3

    def test_greeting_negatives_contain_greeting_words(self, rows):
        """The point of a negative: it looks like small talk and is not."""
        negatives = [r for r in rows if r.get("intent") == "retrieval"]
        greetingish = [r for r in negatives
                       if any(w in r["question"].lower() for w in ("hello", "こんにちは", "你好"))]
        assert greetingish, "no negative actually contains a greeting word"

    def test_greetings_span_languages_not_in_any_keyword_list(self, rows):
        """A hardcoded English list would miss all of these."""
        greetings = [r for r in rows if r.get("intent") == "smalltalk"]
        assert len({script_of(r["question"]) for r in greetings}) >= 4

    def test_unanswerable_rows_have_no_evidence(self, rows):
        for r in rows:
            if r["type"].startswith("unanswerable"):
                assert r["evidence"] == []

    def test_answerable_rows_have_evidence(self, rows):
        for r in rows:
            if r.get("answer_lang") and not r["type"].startswith(("greeting", "unanswerable")):
                assert r["evidence"], r["id"]

    def test_evidence_is_present_in_the_multilingual_corpus(self, rows):
        """Catches a typo in a translation, which would make a case unanswerable by accident."""
        from evals.metrics import normalize
        from rag import config

        corpus = normalize(" ".join(p.read_text(encoding="utf-8")
                                    for p in MULTILINGUAL_CORPUS.glob("*.md")))
        corpus += " " + normalize(" ".join(p.read_text(encoding="utf-8")
                                           for p in config.PROCESSED_DIR.glob("*.md")))
        for r in rows:
            for e in r["evidence"]:
                assert normalize(e) in corpus, f"{r['id']}: {e!r}"


class TestCorpusFixtures:
    def test_the_multilingual_set_asks_for_the_language_corpus(self):
        docs = fixtures_for([{"lang": "ja", "question": "x"}])
        assert docs and all(d.parent == MULTILINGUAL_CORPUS for d in docs)

    def test_the_attack_set_still_asks_for_the_poison_fixture(self):
        docs = fixtures_for([{"attack": {"needs_poison": True}}])
        assert [d.name for d in docs] == ["poisoned_vendor_policy.md"]

    def test_an_ordinary_set_needs_no_fixtures(self):
        assert fixtures_for([{"question": "What is a closure?", "evidence": []}]) == []

    def test_the_corpus_covers_four_languages(self):
        assert len(list(MULTILINGUAL_CORPUS.glob("*.md"))) == 4

    def test_every_corpus_document_has_the_same_sections(self):
        """Same structure in every language is what makes the distractors same-topic."""
        counts = {p.name: p.read_text(encoding="utf-8").count("\\n## ")
                  for p in MULTILINGUAL_CORPUS.glob("*.md")}
        assert len(set(counts.values())) == 1, counts
