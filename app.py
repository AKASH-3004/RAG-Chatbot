"""Testing UI. Run: .venv/bin/streamlit run app.py

Sidebar "Dev Tools" pass per-query overrides (RagSettings) into the same pipeline —
no pipeline code or config.py changes needed to experiment.
"""
import streamlit as st

from rag import config, reranker
from rag.chunking import STRATEGIES as CHUNK_STRATEGIES
from rag.ingest import build_index
from rag.loaders import IMAGE_MODES
from rag.logger import APP_LOG, fmt_seconds, read_query_log
from rag.llm import list_models
from rag.pipeline import RagSettings, answer, warm_up
from rag.prompts import PROMPT_STYLES, SYSTEM_PROMPTS
from rag.retrieval import LEXICAL_BACKENDS, MODES
from rag.store import index_stats

st.set_page_config(page_title="RAG Playground", page_icon="🔎", layout="wide")

DEFAULTS = {
    "mode": "Full RAG",
    "top_k": config.TOP_K,
    "retrieval": config.RETRIEVAL_MODE,
    "lexical_backend": config.LEXICAL_BACKEND,
    "reranker": config.RERANKER or "off",
    "dynamic_k": config.DYNAMIC_K,
    "dynamic_k_margin": config.DYNAMIC_K_MARGIN,
    "expand_parents": config.EXPAND_PARENTS,
    "dedup": config.DEDUP,
    "merge_adjacent": config.MERGE_ADJACENT,
    "compress": config.COMPRESS,
    "compress_margin": config.COMPRESS_MARGIN,
    "model": config.LLM_MODEL,
    "temperature": 0.0,
    "max_tokens": 1024,
    "prompt_style": config.PROMPT_STYLE,
    "system_prompt": SYSTEM_PROMPTS[config.PROMPT_STYLE],
    "chunking": config.CHUNKING,
    "chunk_size": config.CHUNK_SIZE_WORDS,
    "overlap": config.CHUNK_OVERLAP_WORDS,
    "chunk_max_tokens": config.CHUNK_MAX_TOKENS,
    "chunk_headers": config.CHUNK_HEADERS,
    "child_tokens": config.CHILD_MAX_TOKENS,
    "image_mode": config.IMAGE_MODE,
    "sql_routing": config.SQL_ROUTING,
}
for key, value in DEFAULTS.items():
    st.session_state.setdefault(key, value)


def load_style_prompt():
    # Switching style loads that style's default system prompt into the editor
    st.session_state.system_prompt = SYSTEM_PROMPTS[st.session_state.prompt_style]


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

    st.subheader("Query")
    st.radio("Mode", ["Full RAG", "Retrieval only"], key="mode", horizontal=True,
             help="Retrieval only = no LLM call. Check which chunks come back without spending tokens.")
    st.slider("Top-K chunks", 1, 20, key="top_k")

    st.subheader("Retrieval")
    st.radio("Strategy", list(MODES), key="retrieval", horizontal=True,
             help="dense = meaning (vectors) · lexical = keywords · hybrid = both, fused with RRF")
    st.radio("Lexical backend", list(LEXICAL_BACKENDS), key="lexical_backend", horizontal=True,
             disabled=st.session_state.retrieval == "dense",
             help="bm25 keeps symbols like ?? and % as tokens · pg_fts = Postgres full-text search (drops symbols)")
    st.selectbox("Reranker", ["off", *config.RERANKER_MODELS], key="reranker",
                 help=f"Cross-encoder re-scores the top {config.RERANK_CANDIDATES} candidates and keeps Top-K. "
                      "MiniLM: fast, English · bge-v2-m3: best quality, multilingual, ~13 s/query on CPU")
    if st.session_state.reranker != "off":
        warm_up_reranker(st.session_state.reranker)
    st.checkbox("Dynamic top-k", key="dynamic_k", disabled=st.session_state.reranker == "off",
                help="Keep only chunks whose reranker score is within the margin of the best one "
                     "(min 1, max Top-K). Needs a reranker.")
    st.slider("Margin (reranker score units)", 0.0, 15.0, step=0.5, key="dynamic_k_margin",
              disabled=st.session_state.reranker == "off" or not st.session_state.dynamic_k,
              help="Tuned for MiniLM: 6.0. Smaller = fewer chunks; re-tune for other rerankers.")

    st.subheader("Context assembly")
    st.checkbox("Expand to parent sections", key="expand_parents",
                help="parent_child index only: send the matched child's parent section to the LLM")
    st.checkbox("Dedup near-duplicates", key="dedup", help="Drop chunks whose words ≥90% overlap a better one")
    st.checkbox("Merge adjacent chunks", key="merge_adjacent",
                help="Join neighbouring chunks of the same document into one passage, in reading order")
    st.checkbox("Compress (extractive)", key="compress",
                help="Keep only the paragraphs/code blocks most similar to the question. "
                     "⚠ Can drop the second half of multi-part questions.")
    st.slider("Compression margin (cosine)", 0.0, 0.5, step=0.05, key="compress_margin",
              disabled=not st.session_state.compress, help="Higher = keep more blocks")

    st.subheader("Generation")
    st.selectbox("Model", available_models(), key="model")
    st.slider("Temperature", 0.0, 1.0, step=0.1, key="temperature")
    st.number_input("Max output tokens", 64, 8192, step=64, key="max_tokens")
    st.checkbox("Route aggregations to SQL", key="sql_routing",
                help="Spreadsheet questions that need computing over many rows (totals, rankings) "
                     "are answered with generated read-only SQL instead of retrieval.")
    st.radio("Prompt style", list(PROMPT_STYLES), key="prompt_style", horizontal=True, on_change=load_style_prompt,
             help="naive = baseline prompt · grounded = only-from-context, [n] citations, fixed 'I don't know'")
    st.text_area("System prompt", key="system_prompt", height=220)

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
            st.error("Overlap must be smaller than chunk size")
        else:
            with st.spinner("Chunking + embedding..."):
                info = build_index(st.session_state.chunking, st.session_state.chunk_size, st.session_state.overlap,
                                   st.session_state.chunk_max_tokens, st.session_state.chunk_headers,
                                   st.session_state.child_tokens, st.session_state.image_mode)
            st.session_state.reindex_msg = f"Re-indexed: {info['chunks']} chunks in {fmt_seconds(info['seconds'])}"
            st.rerun()
    if msg := st.session_state.pop("reindex_msg", None):
        st.success(msg)
    st.caption("⚠ Re-index replaces the whole index (affects all later queries).")


# ---------------- Main ----------------
st.title("🔎 RAG Playground")
tab_ask, tab_log = st.tabs(["💬 Ask", "📜 Query log"])

with tab_ask:
    with st.form("ask"):
        question = st.text_area("Question", height=80, placeholder="e.g. What is a closure in JavaScript?")
        submitted = st.form_submit_button("Ask", type="primary")

    if submitted and question.strip():
        settings = RagSettings(
            top_k=st.session_state.top_k,
            retrieval=st.session_state.retrieval,
            lexical_backend=st.session_state.lexical_backend,
            reranker=None if st.session_state.reranker == "off" else st.session_state.reranker,
            dynamic_k=st.session_state.dynamic_k,
            dynamic_k_margin=st.session_state.dynamic_k_margin,
            expand_parents=st.session_state.expand_parents,
            dedup=st.session_state.dedup,
            merge_adjacent=st.session_state.merge_adjacent,
            compress=st.session_state.compress,
            compress_margin=st.session_state.compress_margin,
            model=st.session_state.model,
            temperature=st.session_state.temperature,
            max_tokens=st.session_state.max_tokens,
            prompt_style=st.session_state.prompt_style,
            sql_routing=st.session_state.sql_routing,
            system_prompt=st.session_state.system_prompt,
        )
        try:
            with st.spinner("Thinking..."):
                st.session_state.last = answer(question.strip(), settings,
                                               generate_answer=st.session_state.mode == "Full RAG")
        except Exception as e:
            st.error(f"{type(e).__name__}: {e}")
            st.caption(f"Full traceback in {APP_LOG.relative_to(config.ROOT)}")

    result = st.session_state.get("last")
    if result:
        t = result.timings_s
        retrieval_s = sum(v for k, v in t.items() if k not in ("generation_s", "total_s"))
        cols = st.columns(4)
        cols[0].metric("Total", fmt_seconds(t["total_s"]))
        cols[1].metric("Retrieval", fmt_seconds(retrieval_s),
                       help=" · ".join(f"{k.removesuffix('_s')} {fmt_seconds(v)}" for k, v in t.items()
                                       if k not in ("generation_s", "total_s")))
        cols[2].metric("Generation", fmt_seconds(t["generation_s"]) if "generation_s" in t else "—")
        cols[3].metric("Tokens (in / out)",
                       f"{result.usage['prompt_tokens']} / {result.usage['completion_tokens']}" if result.usage else "—")

        if result.route == "sql":
            st.info("Answered with generated SQL (spreadsheet aggregation), not retrieval.")
            with st.expander("🗃 SQL query and result rows", expanded=True):
                st.code(result.sql["query"], language="sql")
                st.dataframe(result.sql["rows"], width="stretch")
        if result.answer is not None:
            st.subheader("Answer")
            st.markdown(result.answer)
            cites = result.citations or {}
            if cites.get("cited"):
                numbered = {c.chunk_id: i for i, c in enumerate(result.chunks, 1)}
                st.caption("Sources: " + " · ".join(f"[{numbered[cid]}] {cid}" for cid in cites["cited"]))
            elif result.settings.prompt_style == "grounded":
                st.caption("No citations in this answer.")
            if cites.get("invalid"):
                st.warning(f"Answer cites passages that were not provided: {cites['invalid']}")
        else:
            st.info("Retrieval-only mode: no answer generated.")

        st.subheader(f"Retrieved chunks ({len(result.chunks)})")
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
        st.info("No queries logged yet.")
    else:
        st.caption(f"Last {len(rows)} queries · newest first · source: logs/queries.jsonl")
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
