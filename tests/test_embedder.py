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
