from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer

from rag import config


def load_cached_first(cls, name: str, **kwargs):
    """Load a Hugging Face model from the local cache without contacting the Hub (the online
    "is there a newer version?" check cost 8–60 s per start on a slow network); download only
    when the model isn't cached yet."""
    try:
        return cls(name, local_files_only=True, **kwargs)
    except Exception:
        return cls(name, **kwargs)


@lru_cache(maxsize=1)
def _model() -> SentenceTransformer:
    return load_cached_first(SentenceTransformer, config.EMBED_MODEL, device="cpu")


# Instruction prefixes by model family. These are not cosmetic: the models were trained with them,
# and using the wrong one measurably costs recall — on the cross-lingual probe, e5 with bge's
# prefix scored +0.0237 against +0.0345 with its own. Matched on a substring of the model name,
# because each family ships several sizes.
_PREFIXES = (
    # e5 is asymmetric: the query and the passage are marked differently
    ("e5", ("query: ", "passage: ")),
    # bge-m3 is the exception in its own family: trained without an instruction, so it must be
    # matched before the general "bge" rule below.
    ("bge-m3", ("", "")),
    # bge v1.5 instructs the query only; passages are embedded bare
    ("bge", ("Represent this sentence for searching relevant passages: ", "")),
)


def prefixes() -> tuple[str, str]:
    """(query prefix, passage prefix) for the configured model.

    An unknown model gets no prefix, which is the safe default: a wrong instruction is worse than
    none, and most models outside these two families expect bare text. `.env` can override.
    """
    name = config.EMBED_MODEL.lower()
    query, passage = next((p for key, p in _PREFIXES if key in name), ("", ""))
    if config.QUERY_PREFIX is not None:
        query = config.QUERY_PREFIX
    if config.PASSAGE_PREFIX is not None:
        passage = config.PASSAGE_PREFIX
    return query, passage


def embed_passages(texts: list[str]) -> np.ndarray:
    prefix = prefixes()[1]
    if prefix:
        texts = [prefix + t for t in texts]
    return _model().encode(texts, normalize_embeddings=True, show_progress_bar=len(texts) > 50)


@lru_cache(maxsize=config.EMBED_CACHE_SIZE)
def _embed_query_cached(query: str, _model_name: str) -> tuple:
    # Cached as a tuple because lru_cache needs hashable values; `_model_name` is part of the key
    # so switching EMBED_MODEL cannot hand back vectors from the previous model.
    return tuple(_model().encode(prefixes()[0] + query, normalize_embeddings=True).tolist())


def embed_query(query: str) -> np.ndarray:
    """Embed one query, reusing the result for repeated questions.

    Worth caching because the same question really does recur (dashboards, retries, evals re-run
    while tuning) and because every caller pays for it before anything else can start.
    """
    return np.array(_embed_query_cached(query, config.EMBED_MODEL), dtype=np.float32)


def embed_cache_info():
    """Hits/misses, for the /health endpoint and the UI."""
    return _embed_query_cached.cache_info()


def embedding_dim() -> int:
    """Output size of the configured embedding model, read from the model itself.

    Never hardcode this or guess it from the model name: a name says nothing reliable about the
    dimension (all-MiniLM-L12-v2 is 384 despite a 768 hidden size, because of a projection layer),
    and a wrong guess only shows up as a vector-store error — or, worse, silently bad recall.
    """
    model = _model()
    # Renamed in sentence-transformers 6; keep working on older versions too
    getter = getattr(model, "get_embedding_dimension", None) or model.get_sentence_embedding_dimension
    dim = getter()
    if not dim:
        # Last resort for exotic models: embed something and measure the result
        dim = len(embed_query("dimension probe"))
    return int(dim)


def count_tokens(text: str) -> int:
    """Tokens as the embedding model sees them (it silently truncates past 512)."""
    return len(_model().tokenizer(text, add_special_tokens=False, verbose=False)["input_ids"])


# Two contrasting anchor sets. The classifier picks whichever side a question is nearer to, so
# there is no similarity threshold to tune — which matters, because a threshold did not work:
# measured against short real questions, "Why?" scored 0.8645 and the greeting "再见" 0.8203, so
# the classes overlap on absolute similarity and no cutoff separates them.
#
# English-only on purpose. The embedder is multilingual, so these anchors generalise: greetings
# in Korean, Russian, Chinese, Japanese, Arabic, Hindi, Spanish, German, Thai, Vietnamese,
# Turkish, Polish and Portuguese all route correctly without appearing here. A hardcoded word
# list per language would cover only the languages someone thought to type.
_SMALLTALK_ANCHORS = (
    "hello", "hi there", "good morning", "thanks a lot", "goodbye", "how are you",
)
# The second set is what makes the hard cases work: a question that merely *mentions* a greeting
# ("what does the handbook say about the hello endpoint?") is nearer to these than to a greeting.
# Deliberately generic — phrasings, not copies of any test case.
_QUESTION_ANCHORS = (
    "what is the refund window?", "how long is the warranty?", "what does this error mean?",
    "where is the documentation?", "which document is authoritative?", "why?",
    "what does the handbook say about this?", "is this mentioned in the documentation?",
)
# Small talk is short by nature. The longest real pleasantry tested was "thank you very much"
# (4 words), and the shortest adversarial question was "What HTTP status means goodbye?" (5), so
# this cap costs no greeting and removes the one held-out failure. A cheap check first also means
# a long question never pays for two embeddings.
SMALLTALK_MAX_WORDS = 4

# Known limit, kept deliberately. Some questions *about the assistant* — "What can you do?",
# "Can you help me?", "Namaste, kaise ho?" — lose to the question anchors by 0.001-0.018 and take the
# retrieval path, where the grounded prompt abstains. Adding "who are you"/"what can you do"
# anchors catches three of them, and also misroutes "サポート時間は?" ("what are the support
# hours?") — a real question answered with a canned greeting, which is worse than a slow correct
# answer. Coverage was traded for never breaking a real question; revisit with labelled traffic.


@lru_cache(maxsize=2)
def _anchor_vectors(_model_name: str) -> tuple:
    """Anchor embeddings, computed once per process. Keyed on the model name so switching
    EMBED_MODEL cannot reuse the previous model's vectors."""
    return (embed_passages(list(_SMALLTALK_ANCHORS)), embed_passages(list(_QUESTION_ANCHORS)))


def is_smalltalk(question: str) -> bool:
    """True when a question is a greeting or pleasantry rather than something to look up.

    Nearest-set classification, not a threshold: the question is embedded once and compared with
    both anchor sets. Costs one query embedding, which retrieval would have paid for anyway, and
    the anchors are embedded once per process.
    """
    words = question.split()
    if not words or len(words) > SMALLTALK_MAX_WORDS:
        return False
    greetings, questions = _anchor_vectors(config.EMBED_MODEL)
    vector = embed_query(question)
    return float(max(greetings @ vector)) > float(max(questions @ vector))
