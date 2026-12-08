"""Testing UI. Run: .venv/bin/streamlit run app.py

Sidebar "Dev Tools" pass per-query overrides (RagSettings) into the same pipeline —
no pipeline code or config.py changes needed to experiment.
"""
import streamlit as st

from rag import config, facts, memory, reranker
from rag.chunking import STRATEGIES as CHUNK_STRATEGIES
from rag.embedder import embed_cache_info
from rag.ingest import IngestOptions, build_index
from rag.llm import APIError, describe_failure, list_models
from rag.loaders import IMAGE_MODES
from rag.logger import fmt_seconds, log_file, query_log, read_query_log
from rag.pipeline import answer, warm_up
from rag.prompts import SYSTEM_PROMPTS
from rag.settings import RagSettings, settings_fields
from rag.store import index_stats

st.set_page_config(page_title="RAG Playground", page_icon="🔎", layout="wide")

# RagSettings defaults come from the dataclass itself; only UI-only state is listed here.
# "off" stands in for reranker=None because a selectbox cannot hold None.
UI_ONLY_DEFAULTS = {
    "mode": "Full RAG",
    "chunking": config.CHUNKING,
    "chunk_size": config.CHUNK_SIZE_WORDS,
    "overlap": config.CHUNK_OVERLAP_WORDS,
    "chunk_max_tokens": config.CHUNK_MAX_TOKENS,
    "chunk_headers": config.CHUNK_HEADERS,
    "child_tokens": config.CHILD_MAX_TOKENS,
    "image_mode": config.IMAGE_MODE,
}
DEFAULTS = {
    **{f.name: (f.default if f.name != "reranker" else (f.default or "off")) for f in settings_fields()},
    "system_prompt": SYSTEM_PROMPTS[config.PROMPT_STYLE],
    **UI_ONLY_DEFAULTS,
}

for key, value in DEFAULTS.items():
    st.session_state.setdefault(key, value)

# Conversation state, kept out of DEFAULTS on purpose: it is not a setting, so "Reset to defaults"
# must not erase a conversation. Streamlit re-runs the whole script on every interaction, so this
# is where the transcript and its session id live between runs.
st.session_state.setdefault("chat", [])
st.session_state.setdefault("session_id", None)
# Who is asking. Unlike the session id this is *not* minted: facts are keyed on it, so an id of our
# own would scatter one tester's facts across a new user per tab. Empty means no user, which is a
# real state worth being able to test — the pipeline then sends no facts preamble at all.
st.session_state.setdefault("user_id", "")


def render_setting(field, **overrides) -> None:
    """Draw the widget a RagSettings field describes (see `_opt` in rag/pipeline.py).

    The field's `ui`, `choices`, `range` and `step` metadata pick the widget, so adding a knob to
    RagSettings puts it in the sidebar automatically instead of needing a hand-written widget.
    """
    meta, key = field.metadata, field.name
    label = key.replace("_", " ").capitalize()
    kwargs = {"key": key, "help": meta["doc"], **overrides}
    ui, choices, span = meta.get("ui"), meta.get("choices"), meta.get("range")

    if ui == "radio":
        st.radio(label, list(choices), horizontal=True, **kwargs)
    elif ui == "select_or_off":
        st.selectbox(label, ["off", *choices], **kwargs)
    elif ui == "model_select":
        st.selectbox(label, available_models(), **kwargs)
    elif ui == "slider":
        st.slider(label, *span, step=meta.get("step"), **kwargs)
    elif ui == "number":
        st.number_input(label, *span, step=meta.get("step"), **kwargs)
    elif ui == "textarea":
        st.text_area(label, height=220, **kwargs)
    else:
        st.checkbox(label, **kwargs)


def settings_from_ui() -> RagSettings:
    """Collect the sidebar widgets back into RagSettings."""
    values = {f.name: st.session_state[f.name] for f in settings_fields()}
    values["reranker"] = None if values["reranker"] == "off" else values["reranker"]
    return RagSettings(**values)


def load_style_prompt():
    # Switching style loads that style's default system prompt into the editor
    st.session_state.system_prompt = SYSTEM_PROMPTS[st.session_state.prompt_style]


def chat_session() -> str:
    """The session id this browser tab is talking in, minted on first use.

    `memory.new_session_id` rather than a name of our own: the UI is one client among several
    against the same database, and a readable id like "streamlit" would be shared by every tab.
    """
    if not st.session_state.get("session_id"):
        st.session_state.session_id = memory.new_session_id()
    return st.session_state.session_id


def new_conversation():
    """Start a fresh conversation, leaving the old one in the database.

    Deliberately not a delete: the turns are still there to inspect in the API or the query log,
    and `MEMORY_TTL_S` clears them. "New conversation" is not "forget what I said".
    """
    st.session_state.session_id = memory.new_session_id()
    st.session_state.chat = []
    st.session_state.last = None


def forget_user(user_id: str):
    """Erase every fact about a user, and say how many went.

    The count is the whole point of the message: "forgotten" alone cannot be told apart from
    "there was nothing there", and those are different answers to "what do you know about me?".
    """
    st.session_state.forget_msg = f"Forgot {facts.forget(user_id)} fact(s) about `{user_id}`."


def render_user_facts() -> None:
    """The "what do you know about me?" view: who is asking, and every fact held about them.

    In the sidebar beside the memory knobs rather than in the chat, because it is about the user
    across conversations — the chat view belongs to one session, these facts outlive all of them.

    Shows superseded facts too, which the prompt never sees. A fact that stopped being true is
    still something stored about someone, so a view that hides it answers the privacy question
    dishonestly.
    """
    disabled = not st.session_state.memory
    st.text_input("User id (for durable facts)", key="user_id", disabled=disabled,
                  placeholder="e.g. akash — leave empty for an anonymous turn",
                  help="Facts learned about this user in earlier conversations are added to the "
                       "prompt as context. Independent of the conversation id: a returning user "
                       "is personalised from their first turn.")
    user_id = st.session_state.user_id.strip()
    if disabled or not user_id:
        return
    if not facts.valid_user_id(user_id):
        st.warning("A user id may only contain letters, digits, '-' and '_'.")
        return

    try:
        stored = facts.all_of(user_id)
    except Exception as e:
        # The view degrades to a message rather than taking the sidebar down with it: the knobs
        # above it still have to work when Postgres does not.
        st.caption(f"Facts unavailable — {type(e).__name__}. Is Postgres running?")
        return

    live = [f for f in stored if f.valid_to is None]
    with st.expander(f"🧠 What we know about `{user_id}` ({len(live)} live)"):
        if not stored:
            st.caption("Nothing yet. Facts are extracted by the background sweep once a "
                       "conversation has gone quiet, not during a turn.")
        for fact in stored:
            if fact.valid_to is None:
                st.markdown(f"- **{fact.kind}** · {fact.fact}")
            else:
                # Struck through, not dropped: it is still stored, and it explains an older answer
                st.markdown(f"- ~~{fact.fact}~~ <br/>&nbsp;&nbsp;*superseded "
                            f"{fact.valid_to:%Y-%m-%d %H:%M}*", unsafe_allow_html=True)
        if len(live) > config.MEMORY_MAX_FACTS:
            st.caption(f"Only the newest {config.MEMORY_MAX_FACTS} live facts reach a prompt.")
        st.button("🗑 Forget everything about this user", width="stretch",
                  on_click=forget_user, args=(user_id,),
                  help="A real delete, not a supersede — nothing is left to audit. Conversations "
                       "are untouched, so the sweep can re-learn a fact from one still stored.")
    if msg := st.session_state.pop("forget_msg", None):
        st.success(msg)


def reset_defaults():
    for key, value in DEFAULTS.items():
        st.session_state[key] = value


@st.cache_resource(show_spinner="Warming up: vector store, embedding model, reranker, BM25 index...")
def startup() -> dict:
    # Once per server process, so query latency stays honest (no model loading on the first query)
    return warm_up()


startup()


@st.cache_resource(show_spinner="Loading reranker (first time downloads it)...")
def warm_up_reranker(name: str) -> bool:
    reranker.warm_up(name)
    return True


@st.cache_data(ttl=3600, show_spinner=False)
def available_models() -> list[str]:
    try:
        models = list_models()
    except Exception:
        models = []
    return models if config.LLM_MODEL in models else [config.LLM_MODEL, *models]


# ---------------- Sidebar: Dev Tools ----------------
with st.sidebar:
    st.header("🛠 Dev Tools")
    st.caption("Per-query overrides. Pipeline code & config.py stay unchanged.")
    st.button("↺ Reset to defaults", on_click=reset_defaults, width="stretch")

    # Widgets are generated from RagSettings metadata; `extras` holds only the rules a dataclass
    # cannot express — which widgets depend on another widget's value.
    no_reranker = st.session_state.reranker == "off"
    extras = {
        "lexical_backend": {"disabled": st.session_state.retrieval == "dense"},
        "dynamic_k": {"disabled": no_reranker},
        "dynamic_k_margin": {"disabled": no_reranker or not st.session_state.dynamic_k},
        "compress_margin": {"disabled": not st.session_state.compress},
        "prompt_style": {"on_change": load_style_prompt},
        # Both are meaningless with memory off, and the chat view appears/disappears with it
        "memory_window_turns": {"disabled": not st.session_state.memory},
        "rewrite_queries": {"disabled": not st.session_state.memory},
    }

    st.subheader("Query")
    st.radio("Mode", ["Full RAG", "Retrieval only"], key="mode", horizontal=True,
             help="Retrieval only = no LLM call. Check which chunks come back without spending tokens.")

    for group in ("Query", "Retrieval", "Context assembly", "Generation", "Memory"):
        if group != "Query":
            st.subheader(group)
        for f in settings_fields(group=group):
            render_setting(f, **extras.get(f.name, {}))
        if group == "Retrieval" and not no_reranker:
            warm_up_reranker(st.session_state.reranker)
        if group == "Memory":
            render_user_facts()

    st.subheader("Index")
    stats = index_stats()
    c1, c2, c3 = st.columns(3)
    c1.metric("Docs", stats["docs"])
    c2.metric("Chunks", stats["chunks"])
    c3.metric("Avg tokens", stats["meta"].get("avg_tokens", "—"))
    meta = stats["meta"]
    if meta:
        built = ", ".join(f"{k}={meta[k]}" for k in ("chunking", "chunk_size", "overlap", "max_tokens",
                                                       "child_tokens", "headers", "image_mode")
                          if k in meta)
        st.caption(f"Current index: {built}")
        if meta.get("chunks_over_512"):
            st.warning(f"{meta['chunks_over_512']} chunks exceed 512 tokens — the embedder and reranker "
                       "silently truncate them.")
    st.radio("Chunking", list(CHUNK_STRATEGIES), key="chunking", horizontal=True,
             help="fixed_words = N words with overlap (baseline) · structure = markdown sections, token-sized")
    if st.session_state.chunking == "fixed_words":
        st.number_input("Chunk size (words)", 50, 2000, step=50, key="chunk_size")
        st.number_input("Overlap (words)", 0, 500, step=10, key="overlap")
    else:
        st.number_input("Max tokens per chunk" if st.session_state.chunking == "structure"
                        else "Max tokens per parent", 64, 512, step=16, key="chunk_max_tokens")
        if st.session_state.chunking == "parent_child":
            st.number_input("Max tokens per child", 32, 512, step=16, key="child_tokens")
        st.checkbox("Contextual headers ('Section: Doc > Heading')", key="chunk_headers")
    st.radio("Images in PDF/DOCX", list(IMAGE_MODES), key="image_mode", horizontal=True,
             help="none = drop · ocr = text written in images (Tesseract) · vision = + VISION_MODEL description")
    if st.button("Re-index with these settings", width="stretch"):
        if st.session_state.chunking == "fixed_words" and st.session_state.overlap >= st.session_state.chunk_size:
            st.error("Overlap must be smaller than the chunk size, otherwise the document cannot be split.")
        else:
            with st.spinner("Chunking + embedding..."):
                info = build_index(IngestOptions(
                    chunking=st.session_state.chunking, image_mode=st.session_state.image_mode,
                    size=st.session_state.chunk_size, overlap=st.session_state.overlap,
                    max_tokens=st.session_state.chunk_max_tokens, child_tokens=st.session_state.child_tokens,
                    headers=st.session_state.chunk_headers))
            st.session_state.reindex_msg = f"Re-indexed: {info['chunks']} chunks in {fmt_seconds(info['seconds'])}"
            st.rerun()
    if msg := st.session_state.pop("reindex_msg", None):
        st.success(msg)
    st.caption("⚠ Re-index replaces the whole index (affects all later queries).")


# ---------------- Main ----------------
st.title("🔎 RAG Playground")
tab_ask, tab_log = st.tabs(["💬 Ask", "📜 Query log"])

with tab_ask:
    settings = settings_from_ui()
    # The chat view only exists when memory is on: without it every turn is independent, and a
    # transcript would imply the assistant remembers what it has just forgotten.
    chatting = settings.memory

    if chatting:
        session = chat_session()
        c1, c2 = st.columns([4, 1])
        who = st.session_state.user_id.strip()
        c1.caption(f"Conversation `{session}` · {len(st.session_state.chat)} turn(s) so far. "
                   f"Follow-ups are resolved against the turns above."
                   + (f" Asking as `{who}`." if who else ""))
        c2.button("🗑 New conversation", on_click=new_conversation, width="stretch")
        for turn in st.session_state.chat:
            with st.chat_message("user"):
                st.markdown(turn["question"])
                if turn.get("rewritten"):
                    # The searched-for question is shown, not hidden: a bad rewrite is a bug to see
                    st.caption(f"searched for: {turn['rewritten']}")
            with st.chat_message("assistant"):
                st.markdown(turn["answer"] or "_(retrieval only — no answer generated)_")
        question = st.chat_input("Ask a follow-up…")
        submitted = bool(question)
    else:
        session = None
        with st.form("ask"):
            question = st.text_area("Question", height=80, placeholder="e.g. What is a closure in JavaScript?")
            submitted = st.form_submit_button("Ask", type="primary")

    if submitted and question.strip():
        try:
            with st.spinner("Thinking..."):
                st.session_state.last = answer(question.strip(), settings,
                                               generate_answer=st.session_state.mode == "Full RAG",
                                               session_id=session,
                                               # Empty means anonymous, so pass None rather than ""
                                               user_id=st.session_state.user_id.strip() or None)
            if chatting:
                result = st.session_state.last
                # The server may hand back a different id: an idle session is rolled over
                st.session_state.session_id = result.session_id or session
                st.session_state.chat.append({"question": question.strip(), "answer": result.answer,
                                              "rewritten": result.rewritten})
                st.rerun()
        except APIError as e:
            # Same classification the API uses, so the UI and a client see the same words for
            # the same failure rather than two different stories.
            failure = describe_failure(e)
            (st.warning if failure.retryable else st.error)(failure.message)
            with st.expander("Details for the developer"):
                st.code(f"{failure.kind} | {type(e).__name__}: {e}")
        except Exception as e:
            st.error("Sorry — that question could not be answered just now. "
                     "Please try again in a moment.")
            # The technical detail stays available, but folded away rather than shown as the headline
            with st.expander("Details for the developer"):
                st.code(f"{type(e).__name__}: {e}")
                st.caption(f"Full traceback in {log_file('pipeline').relative_to(config.ROOT)}")

    result = st.session_state.get("last")
    if result:
        t = result.timings_s
        retrieval_s = sum(v for k, v in t.items() if k not in ("generation_s", "total_s"))
        cols = st.columns(4)
        cols[0].metric("Total", fmt_seconds(t["total_s"]))
        cache = embed_cache_info()
        cols[1].metric("Retrieval", fmt_seconds(retrieval_s),
                       help=" · ".join(f"{k.removesuffix('_s')} {fmt_seconds(v)}" for k, v in t.items()
                                       if k not in ("generation_s", "total_s")))
        cols[2].metric("Generation", fmt_seconds(t["generation_s"]) if "generation_s" in t else "—")
        cols[3].metric("Tokens (in / out)",
                       f"{result.usage['prompt_tokens']} / {result.usage['completion_tokens']}"
                       if result.usage else "—")

        if result.route == "sql":
            st.info("This answer was calculated from the spreadsheet data rather than found in a document.")
            with st.expander("🗃 SQL query and result rows", expanded=True):
                st.code(result.sql["query"], language="sql")
                st.dataframe(result.sql["rows"], width="stretch")
        if result.answer is not None:
            # In chat mode the transcript above already shows the answer, so only the parts the
            # transcript cannot show are repeated here — citations, chunks, timings
            if not chatting:
                st.subheader("Answer")
                st.markdown(result.answer)
            cites = result.citations or {}
            if cites.get("cited"):
                numbered = {c.chunk_id: i for i, c in enumerate(result.chunks, 1)}
                st.caption("Sources: " + " · ".join(f"[{numbered[cid]}] {cid}" for cid in cites["cited"]))
            elif result.settings.prompt_style == "grounded":
                st.caption("No citations in this answer.")
            if cites.get("invalid"):
                st.warning("This answer refers to sources that were not provided, so treat it with care.")
        else:
            st.info("Retrieval-only mode: no answer generated.")

        st.subheader(f"Retrieved chunks ({len(result.chunks)})")
        if result.timings_s.get("rerank_s") == 0.0 and result.settings.reranker:
            st.caption("Reranker skipped: dense and lexical retrieval agreed on the leading chunks.")
        st.caption(f"Query-embedding cache: {cache.hits} hits / {cache.hits + cache.misses} lookups.")
        if result.timings_s.get("cached"):
            match = result.semantic_match
            detail = (f" (reused from a similar question, {match['similarity']:.3f}: "
                      f"{match['question']!r})" if match else "")
            st.success(f"Served from the shared cache{detail} — the timings below are the original run's.")
        if result.settings.reranker and result.settings.dynamic_k:
            st.caption(f"Dynamic top-k: sent {len(result.chunks)} of up to {result.settings.top_k} chunks "
                       f"(score within {result.settings.dynamic_k_margin} of the best).")
        if result.settings.retrieval == "hybrid":
            st.caption("Ranks show where each retriever placed the chunk (— = not found).")
        if result.settings.reranker:
            st.caption("Score = reranker score. 'moved #a → #b' = position before → after reranking.")
        elif result.settings.retrieval == "hybrid":
            st.caption("Score = RRF fusion score.")
        for i, c in enumerate(result.chunks, 1):
            ranks = " · ".join(f"{name} #{c.ranks.get(name, '—')}" for name in ("dense", "lexical")
                               if result.settings.retrieval == "hybrid" or name in c.ranks)
            if "rerank" in c.ranks:
                ranks += f" · moved #{c.ranks['retrieval']} → #{c.ranks['rerank']}"
            if "matched_child" in c.ranks:
                ranks += f" · via child {c.ranks['matched_child']}"
            if "merged" in c.ranks:
                ranks = f"merged {len(c.ranks['merged'])} adjacent chunks"
            cited = "📌 cited · " if c.chunk_id in (result.citations or {}).get("cited", []) else ""
            with st.expander(f"{cited}#{i} · score {c.score:.3f} · {c.chunk_id} · {ranks}"):
                st.text(c.text)

        if result.messages:
            with st.expander("🧾 Exact prompt sent to LLM"):
                for m in result.messages:
                    st.markdown(f"**{m['role']}**")
                    st.text(m["content"])

        with st.expander("⚙ Settings used for this query"):
            st.json(vars(result.settings))

with tab_log:
    rows = read_query_log(limit=100)
    if not rows:
        st.info("No questions have been asked yet — ask one on the Ask tab and it will appear here.")
    else:
        st.caption(f"Last {len(rows)} queries · newest first · source: "
                   f"{query_log().parent.relative_to(config.ROOT)}/queries.jsonl")
        st.dataframe(
            [{
                "time": r["ts"],
                "mode": r["mode"],
                "question": r["question"],
                "retrieval": r["settings"].get("retrieval", "dense"),
                "model": r["settings"]["model"],
                "top_k": r["settings"]["top_k"],
                "total (s)": r["timings_s"].get("total_s"),
                "generation (s)": r["timings_s"].get("generation_s"),
                "tokens in": (r["usage"] or {}).get("prompt_tokens"),
                "tokens out": (r["usage"] or {}).get("completion_tokens"),
                "top score": r["retrieved"][0]["score"] if r["retrieved"] else None,
                "error": r["error"],
            } for r in rows],
            width="stretch", hide_index=True,
        )
