"""Runtime settings: one declaration that the API, the CLI and the UI all read.

A knob is added to `RagSettings` and nowhere else. Its metadata (see `_opt`) says what it means,
which widget draws it and whether it gets a CLI flag, so `api.py` generates its schema,
`evals/run.py` its flags and `app.py` its sidebar from the same place.
"""
from argparse import BooleanOptionalAction
from dataclasses import dataclass, field, fields

from rag import config
from rag.prompts import PROMPT_STYLES
from rag.retrieval import LEXICAL_BACKENDS, MODES


def _opt(default, doc: str, *, choices: tuple | None = None, group: str = "", ui: str = "",
         range: tuple | None = None, step=None, cli: bool = True):
    """One runtime knob, described once.

    `doc` is the Swagger description, the CLI help and the UI tooltip; `choices`/`range`/`step`/`ui`
    tell the UI which widget to draw; `group` is its sidebar section. Everything that consumes
    RagSettings (api.py, app.py, evals/run.py) reads this instead of repeating the field list.
    """
    return field(default=default, metadata={"doc": doc, "choices": choices, "group": group,
                                            "ui": ui, "range": range, "step": step, "cli": cli})


@dataclass
class RagSettings:
    """Runtime knobs. Defaults come from config; the UI, the API and evals override them per query.

    The field metadata (see `_opt`) is the single source of truth: the API schema, the CLI flags and
    the Streamlit widgets are all generated from it, so a new knob is added here and nowhere else.
    """
    top_k: int = _opt(config.TOP_K, "Max chunks sent to the LLM.",
                      group="Query", ui="slider", range=(1, 20))
    retrieval: str = _opt(config.RETRIEVAL_MODE, "Retriever: dense | lexical | hybrid (dense + lexical, RRF).",
                          choices=MODES, group="Retrieval", ui="radio")
    lexical_backend: str = _opt(config.LEXICAL_BACKEND,
                                "Keyword search: bm25 (keeps symbols like ?? %) | pg_fts (pgvector store only).",
                                choices=LEXICAL_BACKENDS, group="Retrieval", ui="radio")
    reranker: str | None = _opt(config.RERANKER, "Cross-encoder model name, or null to disable reranking.",
                                choices=config.RERANKER_MODELS, group="Retrieval", ui="select_or_off")
    dynamic_k: bool = _opt(config.DYNAMIC_K, "With a reranker: send only chunks close to the best score.",
                           group="Retrieval")
    dynamic_k_margin: float = _opt(config.DYNAMIC_K_MARGIN, "Dynamic-k margin, in reranker score units.",
                                   group="Retrieval", ui="slider", range=(0.0, 15.0), step=0.5)
    parallel_retrieval: bool = _opt(config.PARALLEL_RETRIEVAL,
                                    "Run dense and lexical retrieval at the same time (hybrid only).",
                                    group="Retrieval")
    selective_rerank: bool = _opt(config.SELECTIVE_RERANK,
                                  "Skip the reranker when dense and lexical already agree on the best chunk.",
                                  group="Retrieval")
    expand_parents: bool = _opt(config.EXPAND_PARENTS, "parent_child index: send parent sections, not children.",
                                group="Context assembly")
    dedup: bool = _opt(config.DEDUP, "Drop near-duplicate chunks.", group="Context assembly")
    merge_adjacent: bool = _opt(config.MERGE_ADJACENT, "Join neighbouring chunks into one passage.",
                                group="Context assembly")
    compress: bool = _opt(config.COMPRESS, "Keep only paragraphs/code blocks similar to the question.",
                          group="Context assembly")
    compress_margin: float = _opt(config.COMPRESS_MARGIN, "Compression cosine margin; higher keeps more.",
                                  group="Context assembly", ui="slider", range=(0.0, 0.5), step=0.05)
    model: str = _opt(config.LLM_MODEL, "LLM model id (provider set by LLM_PROVIDER).",
                      group="Generation", ui="model_select")
    temperature: float = _opt(0.0, "LLM sampling temperature.",
                              group="Generation", ui="slider", range=(0.0, 1.0), step=0.1)
    max_tokens: int = _opt(1024, "Max output tokens.",
                           group="Generation", ui="number", range=(64, 8192), step=64)
    prompt_style: str = _opt(config.PROMPT_STYLE, "naive | grounded (answer only from context, [n] citations).",
                             choices=PROMPT_STYLES, group="Generation", ui="radio")
    smalltalk_routing: bool = _opt(config.SMALLTALK_ROUTING,
                                   "Answer greetings from a fixed reply instead of running retrieval.",
                                   group="Retrieval")
    sql_routing: bool = _opt(config.SQL_ROUTING,
                             "Route aggregation questions about spreadsheets to text-to-SQL instead of retrieval.",
                             group="Generation")
    verify_answers: bool = _opt(config.VERIFY_ANSWERS,
                                "Check each cited sentence against the passage it cites (local, no extra LLM call).",
                                group="Generation")
    memory: bool = _opt(config.MEMORY_ENABLED,
                        "Remember earlier turns of the conversation (needs a session id).",
                        group="Memory")
    memory_window_turns: int = _opt(config.MEMORY_WINDOW_TURNS,
                                    "Turns kept verbatim in the prompt; older ones only via the summary.",
                                    group="Memory", ui="slider", range=(1, 20))
    rewrite_queries: bool = _opt(True,
                                 "Rewrite a follow-up into a standalone question before retrieval "
                                 "(only when it depends on the conversation).",
                                 group="Memory")
    user_facts: bool = _opt(True,
                            "Include durable facts about the user (needs a user id) as prompt "
                            "context. They shape how an answer is written, never what it says: "
                            "they are unnumbered and cannot be cited.",
                            group="Memory")
    use_cache: bool = _opt(config.CACHE_ENABLED,
                           "Reuse a cached answer for an identical question and settings.",
                           group="Query")
    semantic_cache: bool = _opt(config.SEMANTIC_CACHE,
                                "Also reuse the answer to a sufficiently similar question (see threshold).",
                                group="Query")
    semantic_threshold: float = _opt(config.SEMANTIC_THRESHOLD,
                                     "Cosine similarity required to reuse another question's answer.",
                                     group="Query", ui="slider", range=(0.80, 1.0), step=0.01)
    # Free-form text: a CLI flag would be unusable, and the UI needs a text area
    system_prompt: str | None = _opt(None, "Custom system prompt; null = the prompt style's default.",
                                     group="Generation", ui="textarea", cli=False)


def settings_fields(group: str | None = None, cli_only: bool = False) -> list:
    """RagSettings fields, optionally filtered — the list every consumer iterates over."""
    out = [f for f in fields(RagSettings) if not group or f.metadata.get("group") == group]
    return [f for f in out if f.metadata.get("cli", True)] if cli_only else out


def add_settings_arguments(parser) -> None:
    """Add one CLI flag per RagSettings field, derived from its metadata.

    Keeps `evals/run.py` from repeating the field list — and from drifting out of sync with it,
    which is how four settings ended up with no flag at all.
    """
    for f in settings_fields(cli_only=True):
        flag = "--" + f.name.replace("_", "-")
        meta = f.metadata
        # argparse runs help text through %-formatting, so a literal % in a doc must be escaped
        doc = meta["doc"].replace("%", "%%")
        if f.type is bool or isinstance(f.default, bool):
            parser.add_argument(flag, action=BooleanOptionalAction, default=f.default, help=doc)
        elif meta.get("choices"):
            # `reranker` also accepts "none"; validating it here would reject that
            parser.add_argument(flag, default=f.default, help=f"{doc} Options: {', '.join(meta['choices'])}")
        else:
            parser.add_argument(flag, type=type(f.default), default=f.default, help=doc)


def settings_from_args(args) -> RagSettings:
    """Build RagSettings from a namespace produced by add_settings_arguments()."""
    values = {f.name: getattr(args, f.name) for f in settings_fields(cli_only=True)}
    if values.get("reranker") in ("none", ""):  # CLI has no null, so spell it out
        values["reranker"] = None
    return RagSettings(**values)
