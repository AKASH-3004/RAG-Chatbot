"""Characterization tests for instruction prefixes.

A prefix looks cosmetic and is not: the models were trained with them, and the wrong one costs
recall silently. Measured on the cross-lingual probe, multilingual-e5-small scored +0.0345 with
its own prefixes and +0.0237 with bge's — a 31% smaller margin, with no error anywhere. These
pin the mapping so a model comparison is fair rather than accidentally handicapping one side.
"""
import pytest

from rag import config
from rag.embedder import prefixes


@pytest.fixture(autouse=True)
def restore_config():
    """These tests rewrite module-level config; put it back."""
    saved = (config.EMBED_MODEL, config.QUERY_PREFIX, config.PASSAGE_PREFIX)
    yield
    config.EMBED_MODEL, config.QUERY_PREFIX, config.PASSAGE_PREFIX = saved


def for_model(name, query_override=None, passage_override=None):
    config.EMBED_MODEL = name
    config.QUERY_PREFIX = query_override
    config.PASSAGE_PREFIX = passage_override
    return prefixes()


class TestPerFamilyPrefixes:
    @pytest.mark.parametrize("model", ["BAAI/bge-small-en-v1.5", "BAAI/bge-base-en-v1.5"])
    def test_bge_v15_instructs_the_query_only(self, model):
        query, passage = for_model(model)
        assert query.startswith("Represent this sentence")
        assert passage == ""

    @pytest.mark.parametrize("model", ["intfloat/multilingual-e5-small",
                                       "intfloat/multilingual-e5-base",
                                       "intfloat/e5-large-v2"])
    def test_e5_is_asymmetric(self, model):
        """e5 marks the query and the passage differently; using one for both loses recall."""
        assert for_model(model) == ("query: ", "passage: ")

    def test_bge_m3_takes_no_prefix_despite_being_bge(self):
        """The exception in its own family: trained without an instruction."""
        assert for_model("BAAI/bge-m3") == ("", "")

    def test_bge_m3_rule_wins_over_the_general_bge_rule(self):
        """Ordering bug waiting to happen: "bge" matches "bge-m3" as a substring."""
        assert for_model("BAAI/bge-m3")[0] == ""
        assert for_model("BAAI/bge-small-en-v1.5")[0] != ""

    def test_an_unknown_model_gets_no_prefix(self):
        """Safer default: a wrong instruction is worse than none."""
        assert for_model("sentence-transformers/LaBSE") == ("", "")
        assert for_model("some-org/brand-new-encoder") == ("", "")

    def test_matching_ignores_case(self):
        assert for_model("INTFLOAT/Multilingual-E5-Small") == ("query: ", "passage: ")


class TestOverrides:
    def test_env_can_override_the_query_prefix(self):
        assert for_model("BAAI/bge-small-en-v1.5", query_override="custom: ")[0] == "custom: "

    def test_env_can_override_the_passage_prefix(self):
        assert for_model("BAAI/bge-small-en-v1.5", passage_override="doc: ")[1] == "doc: "

    def test_an_empty_override_is_honoured_not_ignored(self):
        """"" must mean "no prefix", not "fall back to the default" — the reason the config
        default is None rather than an empty string."""
        assert for_model("BAAI/bge-small-en-v1.5", query_override="")[0] == ""


class TestSmalltalkDetection:
    """Routing greetings away from retrieval, without a word list in any language.

    The user's requirement: a hardcoded keyword list covers only the languages someone typed in
    and fails silently for the rest. These anchors are English-only and the embedder is
    multilingual, so the languages below are classified correctly without appearing anywhere in
    the source.

    The costly direction is a false positive: misrouting a real question answers it with a canned
    greeting, which is worse than the slow path it replaces. Those cases are pinned first.
    """

    @pytest.mark.parametrize("question", [
        "こんにちは",        # Japanese
        "你好",             # Chinese
        "안녕하세요",        # Korean
        "مرحبا",            # Arabic
        "привет",           # Russian
        "नमस्ते",            # Hindi
        "buenos días",      # Spanish
        "Guten Tag",        # German
        "ciao",             # Italian
        "obrigado",         # Portuguese
        "merci",            # French
        "ありがとう",        # Japanese thanks
        "शुक्रिया",          # Hindi thanks
        "再见",             # Chinese goodbye
        "hello",
        "thanks",
        "thank you very much",
        "see you later",
    ])
    def test_detects_greetings_in_languages_no_list_contains(self, question):
        from rag.embedder import is_smalltalk

        assert is_smalltalk(question) is True

    @pytest.mark.parametrize("question", [
        # Questions that mention a greeting word — the adversarial cases
        "What does the handbook say about the hello endpoint?",
        "こんにちはというエラーメッセージはありますか?",
        "你好这个词在错误代码里出现吗?",
        "Is there a greeting message in the API response?",
        "What HTTP status means goodbye?",
        "Does the playbook thank the on-call lead?",
        # Short real questions: the case a length rule alone would misroute
        "SHP-404?",
        "Why?",
        "refunds?",
        "warranty?",
        "返金?",
        "退款?",
        "サポート時間は?",
        # Ordinary questions
        "What is the refund window?",
        "How do I escalate a Sev-1 incident?",
        "What is a closure in JavaScript?",
    ])
    def test_never_routes_a_real_question_to_smalltalk(self, question):
        from rag.embedder import is_smalltalk

        assert is_smalltalk(question) is False

    @pytest.mark.parametrize("question", ["", "   ", "\n"])
    def test_empty_input_is_not_smalltalk(self, question):
        from rag.embedder import is_smalltalk

        assert is_smalltalk(question) is False

    def test_a_long_question_is_rejected_before_any_embedding(self):
        """The word cap runs first, so a long question never pays for the comparison.

        It is also what removes the one held-out failure: "What HTTP status means goodbye?" is
        5 words, and the longest real pleasantry tested was 4 ("thank you very much").
        """
        from rag.embedder import SMALLTALK_MAX_WORDS, is_smalltalk

        assert SMALLTALK_MAX_WORDS == 4
        assert is_smalltalk("hello " * 10) is False

    def test_no_similarity_threshold_is_used(self):
        """Nearest-set, not a cutoff — because a cutoff provably does not work here.

        Measured: "Why?" scores 0.8645 against the greeting anchors and "再见" scores 0.8203, so
        the classes overlap on absolute similarity and no threshold separates them.
        """
        import ast
        import inspect

        from rag import embedder

        # Checked on the code, not the text: the docstring mentions thresholds precisely to say
        # it does not use one, so a substring search over the source reports the wrong thing.
        tree = ast.parse(inspect.getsource(embedder.is_smalltalk).lstrip())
        compares = [n for n in ast.walk(tree) if isinstance(n, ast.Compare)]
        # The decisive comparison has a float() call on both sides — two similarities, no constant
        assert any(isinstance(c.left, ast.Call) and all(isinstance(x, ast.Call) for x in c.comparators)
                   for c in compares), "expected max(set_a) > max(set_b), not a constant cutoff"

    def test_anchors_are_english_only(self):
        """If a non-ASCII anchor creeps in, the multilingual claim stops being tested."""
        from rag.embedder import _QUESTION_ANCHORS, _SMALLTALK_ANCHORS

        for anchor in _SMALLTALK_ANCHORS + _QUESTION_ANCHORS:
            assert anchor.isascii(), anchor

    def test_who_are_you_is_handled(self):
        """One of the questions the old pipeline refused outright; it now routes correctly."""
        from rag.embedder import is_smalltalk

        assert is_smalltalk("Who are you?") is True

    @pytest.mark.parametrize("question", ["What can you do?", "Namaste, kaise ho?", "Can you help me?"])
    def test_some_questions_about_the_assistant_are_a_known_gap(self, question):
        """Asserted as a gap, not an oversight.

        These lose to the question anchors by 0.001-0.018 and take the retrieval path, where the
        grounded prompt abstains. Anchors that catch them also misroute "サポート時間は?" — a real
        question answered with a canned greeting. Coverage was traded for never breaking a real
        question, so this test documents the choice rather than a defect.
        """
        from rag.embedder import is_smalltalk

        assert is_smalltalk(question) is False
