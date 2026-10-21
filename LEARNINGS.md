# RAG in Production — Learning Journal

**Goal:** Learn production RAG hands-on (Retrieval → Context → Generation → Eval) in 1–2 days
**Started:** 2026-10-14
**Final format:** Convert to .docx once the program is complete

## Setup Decisions
- **LLM:** Groq (free API); model configurable via `.env`
- **Embeddings:** `BAAI/bge-small-en-v1.5` (local, CPU) — Groq does not provide embeddings
- **Vector DB:** Postgres 16 + pgvector (switched from Qdrant: familiar SQL, metadata filtering and full-text search in the same DB)
- **Documents:** `Javascript.md` (JavaScript notes, 8 chunks) + `_smoke_test.md`
- **Testing UI:** Streamlit (`app.py`) with a Dev Tools sidebar — change top-k, model, temperature, prompt and chunk size at runtime
- **Logging:** `logs/rag.log` (human-readable) + `logs/queries.jsonl` (structured trace per query)
- **Observation — cold start:** the first query's embed step took ~4.2 s (model loading); once warm it takes ~0.015 s. Keep cold start separate when measuring latency.

---

## ⭐ IMPORTANT — Production Best Practices

### Normalize every document format before chunking ("convert → then chunk")
- **Practice:** convert every input format (PDF, DOCX, HTML, MD…) into one common, structure-preserving format — usually **Markdown** — and run a single chunking/embedding pipeline on it.
  ```
  PDF / DOCX / MD → converter → Markdown (+ metadata) → structure chunker → embed → vector DB
  ```
- **Why Markdown:** headings, lists, tables and code blocks survive as plain text; LLMs read it well; one chunker works for every format.
- **Alternative:** some tools (`unstructured`, `docling`) produce structured *elements* (Title, Paragraph, Table, Image + page number) instead. Same principle — normalize first — with richer metadata (page numbers for citations).
- **Where the structure lives per format:**
  - Markdown: in the text (`#`, code fences) — easy.
  - DOCX: in paragraph styles (Heading 1/2), tables, lists — readable with the right library.
  - PDF: **nowhere** — only positioned text and fonts. Headings must be inferred from font size/weight; watch out for multi-column layouts, repeated headers/footers, broken tables, sentences split across pages, and scanned pages with no text layer.
- **Converters:** DOCX → `markitdown`, `mammoth`, `pandoc`. PDF → `docling`, `pymupdf4llm`, `marker`, `unstructured`.
- **Conversion quality caps retrieval quality** — include questions about converted documents in the eval set.
- **No headings?** The structure chunker falls back to packing paragraphs into token-sized chunks.

### Images inside documents are lost by default
Converters drop images or leave a placeholder (`![image](img1.png)`), so diagrams, charts, screenshots and scanned pages become invisible to search. Options:

| Approach | What it does | Use for | Watch out |
|---|---|---|---|
| OCR (Tesseract, EasyOCR, docling OCR) | Extracts text written *in* the image | Scanned pages, text screenshots | Reads labels, not the meaning of a chart/diagram |
| Vision-LLM description | A vision model describes the image; the description replaces the placeholder | Charts, diagrams, flowcharts | Cost/latency per image; descriptions can hallucinate — evaluate them |
| Multimodal retrieval (e.g. ColPali) | Embeds page images directly, no text extraction | Slide decks, visual reports | Heavy; needs a GPU |
| Keep a reference | Store image path + page number in chunk metadata | Always, alongside the above | Doesn't help search by itself |

---

## TODO
- [x] **Dynamic top-k** — done (Session 7): keep chunks within a reranker-score margin of the best one.
- [ ] **Document ingestion for PDF/DOCX with images, using production practices** — converter (`docling`/`markitdown`) → Markdown, OCR for scanned pages, vision-LLM descriptions for diagrams, page-number + image metadata for citations, and eval questions on the converted documents. **(Next.)** Test documents ready: `data/make_sample_docs.py` → `data/raw/acmecart_*.pdf/.docx`.
- [x] Context optimization: dedup, merge adjacent, parent-child, compression — tried (Session 8).
- [ ] Latency & cost: caching, parallel retrieval.
- [ ] Generation: answer verification, confidence routing.

---

## Experiment Results

Golden set: 28 questions (`evals/golden.jsonl`). Full history: `evals/results/history.csv`.

| Config | Hit@1 | Recall@5 | MRR | Faithful | Correct | Abstain (unans.) | P95 total | tokens/q | Notes |
|---|---|---|---|---|---|---|---|---|---|
| naive baseline (300w/50 overlap, top-5, dense only) | 0.56 | 0.92 | 0.671 | 0.929 | 1.00 | 1.00 | 0.991 s | 2480 | exact_term recall only 0.50 |
| lexical — pg_fts (retrieval only) | 0.64 | 0.96 | 0.783 | — | — | — | 0.40 ms | — | `%` still missed: Postgres parser drops symbols |
| lexical — bm25 (retrieval only) | **0.84** | **1.00** | **0.913** | — | — | — | 0.20 ms | — | best on this golden set (see caveat) |
| hybrid — dense + pg_fts, RRF (retrieval only) | 0.68 | 0.96 | 0.788 | — | — | — | 0.012 s | — | |
| hybrid — dense + bm25, RRF (retrieval only) | 0.64 | **1.00** | 0.790 | — | — | — | 0.012 s | — | full recall, weak ranking → rerank next |
| hybrid — dense + bm25, RRF (full) | 0.64 | 1.00 | 0.790 | 0.929 | 1.00 | 1.00 | 12.57 s ⚠ | 2471 | `??` now faithful; P95 inflated by a flaky network |
| hybrid + rerank MiniLM-L6 (retrieval only) | 0.76 | 0.96 | 0.821 | — | — | — | 0.733 s | — | +0.12 Hit@1; lost the vague question |
| hybrid + rerank MiniLM-L6 (full) | 0.76 | 0.96 | 0.821 | 0.929 | 0.98 | 0.67* | 2.02 s | 2500 | *judge error: q28 did abstain |
| hybrid + MiniLM + **grounded prompt** (full) | 0.76 | 0.96 | 0.821 | 0.893* | 0.96 | **1.00** | 1.76 s | 2685 in / **50 out** | citations 100%, citation support 0.958; *1 judge error |
| + **structure chunking** (retrieval only, no headers) | **0.92** | **1.00** | **0.943** | — | — | — | 1.36 s | ctx 758 | 31 chunks of ~144 tokens, none over 512 |
| + structure chunking + headers (full) | **0.92** | **1.00** | **0.943** | **0.929** | 0.96 | **1.00** | 6.62 s ⚠ | **1005 in** / 52 out | citation support 1.00, false abstention 0; P95 = Groq variance |
| + **dynamic top-k** (margin 6, full) | **0.92** | **1.00** | **0.943** | **0.964** | **0.98** | **1.00** | 1.72 s | **605 in** / 49 out | avg 2.43 chunks sent; best run so far |
| + dedup + merge adjacent (full) | 0.96† | 1.00 | 0.973† | 0.964 | 0.98 | 1.00 | 2.74 s | 603 in / 46 out | no token saving; †merged passages, not a real ranking gain |
| + compression, margin 0.15 (retrieval only) | 0.92 | 0.97 ❌ | — | — | — | — | — | ctx 322 (−24%) | lost evidence on both multi-hop questions |
| parent-child, 128-token children (retrieval only) | 0.92 | 0.95 ❌ | — | — | — | — | — | ctx 368 (−13%) | children-only: Hit@1 0.80 |
| hybrid + rerank bge-reranker-v2-m3 (retrieval only) | **0.84** | **1.00** | **0.898** | — | — | — | 14.64 s ⚠ | — | best quality, far too slow on CPU |

---

## Day 1

### Session 1 — Naive RAG baseline
- **What I did:** Built a naive pipeline — fixed 300-word chunks, dense top-5 search in pgvector, one simple prompt to Groq. Added a Streamlit testing UI with dev tools and file logging.
- **What I learned:**
- **Problems faced / how I solved them:** First query embed took ~4.2 s (model load) → warm up the model at startup.
- **Results (numbers):** see the baseline row above.
- **Key takeaway (1 line):**

### Session 2 — Eval harness
- **What I did:** Built a 28-question golden set across 7 types (factual, paraphrase, exact_term, multi_hop, hinglish, vague, unanswerable). Metrics: Hit@1/3/5, Recall@5, MRR, P50/P95 latency, tokens, plus an LLM judge (faithfulness, correctness, abstention).
- **Design decisions:**
  - Ground truth = **evidence text**, not chunk IDs → the golden set stays valid when chunking changes.
  - The judge uses a **different model** (`openai/gpt-oss-120b`) than generation (`qwen/qwen3.8-27b`) → less self-grading bias, and Groq rate limits are per model.
  - 429 waits happen **outside** the timed call → latency numbers stay honest.
- **Findings from the baseline:**
  - **Exact terms / symbols fail in dense retrieval:** `??` and `%` questions were never retrieved (exact_term recall 0.50). → Fix: hybrid search (BM25).
  - **Correct ≠ faithful:** for `??`, retrieval failed but the LLM answered correctly from its *own knowledge* → judged unfaithful. In production this is a hallucination risk. → Fix: grounded prompting.
  - **The judge can be lenient:** for `%`, the right chunk was missed; the LLM *inferred* the answer from a `filter()` example and the judge still marked it correct. Always read the failures, not just averages.
  - **Ranking is weak even when recall is fine:** Recall@5 = 0.92 but Hit@1 = 0.56 → reranking has room to help.
  - **Small corpus inflates recall:** top-5 of only 9 chunks ≈ 55% of the corpus. Hit@1 is the more honest metric here.
  - **Context is the token cost:** ~2480 prompt tokens/query vs ~155 output → context optimization will cut cost.
  - Unanswerable questions: 3/3 correctly answered "not in the context".
- **Problems faced / how I solved them:** The eval looked stuck → Groq free tier = 8000 tokens/min per model (~5.5k tokens per question with the judge) and stdout was buffered. Fixed with live output, a separate judge model, and waiting on 429s outside the timed call.
- **Key takeaway (1 line):**

### Session 3 — Hybrid search (dense + lexical, RRF)
- **What I did:** Added a lexical retriever with two backends — `pg_fts` (Postgres full-text search) and `bm25` (Python BM25 with a code-aware tokenizer) — and fused it with dense search using Reciprocal Rank Fusion (RRF). Strategy is switchable in the UI and via `--retrieval` in evals.
- **Findings:**
  - **The tokenizer decides what keyword search can find.** Postgres' `english` parser drops `??` and `%` on both the query and the document side, so `pg_fts` still missed the `%` question. BM25 with a tokenizer that keeps operator runs (`??`, `%`, `?.`, `===`) fixed exact_term recall: 0.50 → 1.00.
  - **Lexical search is ~50× faster than dense here** (0.2 ms vs ~12 ms) — the cost of dense is mostly embedding the query.
  - **Lexical-only BM25 beat hybrid on Hit@1 (0.84 vs 0.64).** Equal-weight RRF lets a confident-but-wrong dense #1 win. Example: for `??`, BM25 ranked the right chunk #1, dense ranked a wrong chunk #1, and fusion kept the wrong one on top.
  - **Caveat — golden-set bias:** I wrote the questions while reading the document, so they share its exact vocabulary, which favours keyword search. Real users paraphrase more. Hybrid is the safer default; its weak ranking is exactly what a reranker is for.
  - **Better retrieval fixed one hallucination:** with dense-only, `??` was answered from the LLM's own knowledge (unfaithful). With hybrid the right chunk is retrieved and the answer is grounded.
  - **Faithfulness stayed at 0.929 — but for different reasons.** The remaining failures are now *generation* problems, not retrieval: the LLM adds true-but-unsupported extras ("`find()` returns undefined if nothing matches", "handle async errors to avoid unhandled rejections"). → Fix: grounded prompting (answer only from the context).
  - **Latency comparisons across runs are unreliable with an external API.** Generation P50 went from ~0.5 s to ~1.8 s and P95 to 12.6 s with *no* code change on the generation side — the network was flaky (two runs crashed on timeouts / DNS failures). Compare latency only within the same session, or repeat runs.
  - **Eval runs must survive failures:** added exponential backoff on network errors and skip-and-continue per question, so one outage no longer wipes out a 15-minute run.
- **Decision:** default = hybrid (dense + BM25) for full recall; fix ranking next with a cross-encoder reranker.
- **Key takeaway (1 line):**


### Session 4 — Reranking (cross-encoder)
- **What I did:** Added a cross-encoder reranker stage: retrieval returns 20 candidates, the reranker reads each (question, chunk) pair together, re-scores them and keeps the top 5. Compared `cross-encoder/ms-marco-MiniLM-L-6-v2` (~90MB, English) and `BAAI/bge-reranker-v2-m3` (~2.2GB, multilingual). Switchable in the UI (`Reranker`) and evals (`--reranker`).
- **Concept:** retrievers are *bi-encoders* (question and chunk encoded separately → fast, approximate); a reranker is a *cross-encoder* (both read together → slow, precise). So: retrieve wide, rerank narrow.
- **Findings:**
  - **Reranking fixes ranking:** Hit@1 0.64 → 0.76 (MiniLM) → 0.84 (bge-v2-m3). Recall is already 1.00 from hybrid; the reranker decides what ends up on top.
  - **Quality costs latency — a lot on CPU:** retrieval went 12 ms → ~0.7 s (MiniLM) → ~13.5 s (bge-v2-m3) per query. bge-v2-m3 is unusable on CPU for interactive use; it would need a GPU, ONNX/quantization, fewer candidates or selective reranking.
  - **A small reranker can hurt some query types:** MiniLM (trained on English web search) pushed the right chunk for the vague "how to write clean code" out of the top 5, and it doesn't understand `??` (ranked that chunk #3). Its scores were all negative (~-7), i.e. it found nothing convincingly relevant.
  - **Caveat — tiny corpus:** with only 9 chunks, the 20-candidate pool is the *whole* corpus, so the reranker is effectively ranking everything. With a real corpus, retrieval recall matters more.
  - **Full eval with MiniLM:** faithfulness unchanged (0.929), correctness 0.98 (the vague question became "partial" because its best chunk was dropped). Remaining unfaithful answers are the LLM adding inferred details (e.g. explaining `??` beyond the single code example) → a generation problem, not retrieval.
  - **The judge makes mistakes too:** abstention dropped to 0.67, but reading q28 shows the model *did* say "the context does not include information about WeakMap/WeakSet". The judge mislabelled it. With 28 questions, one judge error moves a metric by 3–33 points → small differences between runs are noise. Always read the failures before trusting a metric change.
- **Decision:** default reranker = MiniLM (best quality/latency trade-off on CPU). bge-v2-m3 stays available for quality comparisons.
- **Key takeaway (1 line):**


### Session 5 — Grounded prompting + citations
- **What I did:** Added a `grounded` prompt style next to the original `naive` one. Context passages are numbered `[1]…[n]` with their source; the system prompt says: use only the passages, cite `[n]` for every statement, reply with an exact "I don't know based on the provided documents." when the answer isn't there, flag partial answers, and reply in the question's language. Citations are parsed from the answer (code blocks stripped first so `numbers[0]` isn't a citation) and mapped to chunk IDs. New eval metrics: citation rate, citation support (a cited chunk really contains the golden evidence), invalid citations.
- **Findings:**
  - **Answers got 3× shorter:** ~156 → ~50 output tokens per answer — the "extra helpful details" were exactly the unsupported claims. Fewer tokens = lower cost and latency.
  - **Abstention became reliable and machine-checkable:** 3/3 unanswerable questions got the exact "I don't know" sentence, so code can detect it without trusting the judge.
  - **Every answer is now verifiable:** citation rate 100%, 0 invalid citations, 95.8% of citations point to a chunk containing the evidence.
  - **Citation checks catch what the judge misses:** for `%` the answer was right but cited the wrong passage (`[4]`); the judge called it correct and faithful, while the citation-support metric flagged it.
  - **Faithfulness did not go up (0.929 → 0.893), and the number is misleading:** one "unfaithful" verdict was the judge flagging the "I don't know" sentence itself (judge error #2). The real remaining issue is the model *explaining code examples* (`??`, `?.`) beyond what the text states — a reasonable inference, but not grounded. Prompting reduces this; it doesn't eliminate it.
  - **Grounding exposes retrieval failures instead of hiding them:** for the vague question the reranker had dropped the right chunk, so the model said "I don't know" (false abstention 4%) instead of making something up. That's the correct behaviour — the fix belongs in retrieval.
- **Decision:** default prompt = grounded.
- **Key takeaway (1 line):**


### Session 6 — Context optimization, step 1: structure-aware chunking
- **Why:** measuring the context showed the LLM got 5 chunks but cited only ~1.08 on average (max 2), adjacent chunks repeated ~50 overlap words 2.5× per query — and a bug: fixed 300-word chunks were **601–811 tokens** (code tokenizes into many tokens), so 7 of 9 chunks exceeded the 512-token window and their tails were silently truncated by the embedder and the reranker. My earlier "300 words ≈ 400 tokens" estimate came from prose and was wrong for code.
- **What I did:** New `structure` chunker: one chunk per markdown section, sub-sections packed with their parent, code blocks and paragraphs never cut, sized in **tokens** (budget 400, measured with the embedder's tokenizer). Optional contextual header `Section: Doc > Heading`. Heading-only sections are skipped. Ingest now reports tokens per chunk and how many exceed 512. New eval metric `avg_context_tokens` (works in retrieval-only runs).
- **Findings:**
  - **One change improved quality *and* cost:** Hit@1 0.76 → 0.92, Recall@5 0.96 → 1.00, MRR 0.82 → 0.94, and prompt tokens 2685 → 1005 (−63%). One topic per chunk = sharper matches and no unrelated text sent to the LLM.
  - **Better context → better answers:** faithfulness 0.893 → 0.929, citation support 0.958 → 1.00, false abstention 4% → 0. The vague "clean code" question now works because "Best Practices" is its own chunk.
  - **Contextual headers: no measurable retrieval gain on a single-document corpus** (+8% tokens). They matter when many documents/sections look alike; kept on for the LLM's benefit (it sees which section a code snippet belongs to).
  - **More chunks made reranking slower:** with 9 chunks the reranker scored 9 pairs; with 31 it scores the full 20 candidates (retrieval p50 0.69 s → 0.98 s). Reranker cost scales with the candidate count.
  - **Remaining judge "failures" are mostly strictness:** e.g. "throw an error when response.ok is false" is literally in the document's code example, yet flagged as unsupported.
- **Decision:** default chunking = structure, 400-token budget, headers on.
- **Key takeaway (1 line):**


### Session 7 — Context optimization, step 2: dynamic top-k
- **What I did:** Instead of always sending 5 chunks, keep only those whose reranker score is within a **margin** of the best chunk's score (min 1, max top-k). Picked the rule and margin from an offline simulation on the golden set, comparing fixed k, absolute thresholds and relative margins by "evidence kept" vs "chunks sent".
- **Findings:**
  - **Absolute score thresholds don't work with this reranker:** MiniLM scores aren't calibrated across queries — the *relevant* chunk scored anywhere from +9.96 to −10.87 (the Hinglish question: an English-only model gives everything low scores). A fixed cutoff drops good chunks.
  - **Relative margins do:** when one chunk clearly wins, the gap to #2 is huge (e.g. 0.14 vs −9.29) → send 1 chunk; when the reranker is unsure, scores are close → send more. Margin 6 kept the evidence for 100% of questions with 2.43 chunks on average (fixed k=3 already lost some evidence).
  - **Fewer chunks, better answers:** prompt tokens 1005 → 605 (−40%), faithfulness 0.929 → **0.964** (best so far), correctness 0.96 → 0.98, citation support stays 1.00, no false abstentions. Less irrelevant text = less material for the LLM to extrapolate from.
  - **Caveat — tuned on the test set:** the margin was chosen on the same 28 questions it was evaluated on, and it is in MiniLM's score units. Re-tune on new data and for any other reranker (ideally on a separate dev set).
- **Overall since the naive baseline:** Hit@1 0.56 → 0.92, faithfulness 0.929 → 0.964, prompt tokens 2480 → 605 (−76%), output tokens 155 → 49.
- **Key takeaway (1 line):**


### Session 8 — Context optimization, step 3: dedup, merge adjacent, parent-child, compression
- **What I did:** Added a *context assembly* stage between retrieval and the prompt (`rag/context.py`), each step switchable in the UI and evals: **expand to parents** (parent-child index: search small children, send their parent section), **dedup** (drop chunks whose word sets overlap ≥ 90%), **merge adjacent** (neighbouring chunks of a document become one passage in reading order), **compress** (keep only the paragraphs/code blocks whose embedding similarity to the question is within a margin of the best block; mark gaps with `[...]`).
- **Findings:**
  - **Dedup + merge saved nothing here** (421 → 421 context tokens) — structure chunks have no overlap and the single document has no duplicate text. Faithfulness/correctness unchanged (0.964 / 0.98). These techniques pay off with overlapping fixed-size chunks or many documents repeating the same text. The Hit@1 bump (0.92 → 0.96) is an artifact: a merged passage contains its neighbour's evidence.
  - **Compression trades evidence for tokens, and multi-hop questions pay:** margin 0.05 → 0.15 saved 57% → 24% of tokens but lost evidence (recall 0.77 → 0.97). At 0.15 both losses were multi-hop questions — similarity keeps the half that looks like the question ("for...of") and drops the other half ("for...in"). Extractive compression is risky for comparison questions.
  - **Parent-child didn't help with already-small sections:** recall 1.00 → 0.95 for −13% tokens. It shines when parents are long (thousands of tokens) so small children give precise matches. Also, the dynamic-k margin was tuned on structure-chunk scores; children score differently and would need re-tuning.
  - **Children-only is clearly worse (Hit@1 0.80):** small chunks are good for *matching* but too little *context* — that's exactly why parent-child sends the parent.
  - Ops lesson: a bug made the eval skip *every* error (including a DB schema mismatch), producing 7 empty runs. Now only API/network errors are skipped; anything else stops the run, and an all-failed run saves nothing.
- **Decision:** structure chunking + dynamic top-k remains the sweet spot. Dedup + merge are on by default (cheap, neutral here, protective for multi-document corpora); compression and parent-child stay off but available for larger/longer documents (e.g. after PDF ingestion).
- **Key takeaway (1 line):**


### Session 9 — Production engineering: providers, migrations, warm-up, API
- **What I did:**
  - **Swappable LLM provider:** one OpenAI-compatible client (`rag/llm.py`) for Groq / OpenAI / Ollama / vLLM; switch with `LLM_PROVIDER` in `.env`. Removed the Groq SDK.
  - **Swappable vector store:** `rag/store.py` has one interface with two backends, `PgVectorStore` and `PineconeStore`; switch with `VECTOR_STORE`. Retrieval and ingest only talk to the interface. Tested Pinecone with **Pinecone Local** (docker), no account needed — same metrics as pgvector.
  - **Alembic migrations** for the pgvector schema; ingest now only replaces data (`TRUNCATE` + insert in one transaction) instead of dropping/creating tables.
  - **One `warm_up()`** used by the UI, the API, the CLI and the evals (vector store, embedding model, reranker, BM25 index, LLM client).
  - **FastAPI + Swagger** (`api.py`): `/ask`, `/retrieve`, `/index`, `/ingest`, `/models`, `/health`. The request-settings schema is generated from `RagSettings`, so the API, UI and evals share one definition and its docs.
- **Findings:**
  - **Model loading time was mostly network, not compute:** loading cached Hugging Face models still pinged the Hub for updates — 8 s per model normally, **~62 s** on a slow network. Loading from the local cache first (download only if missing) cut warm-up from ~69 s to **~0.7 s**. Production rule: pin and pre-cache models; no network calls at startup.
  - **`null` vs "not sent" matters in APIs:** `exclude_none` silently ignored `{"reranker": null}` (meant "turn reranking off"). `exclude_unset` keeps explicit nulls and still drops omitted fields.
  - **SDK versions vs emulators:** Pinecone SDK 10 sends a newer index-creation payload that Pinecone Local rejects (`missing field dimension`); pinned `pinecone>=7,<8`. Test tooling can lag behind cloud APIs.
  - **Backends differ in features, not just speed:** Pinecone has no full-text search, so `pg_fts` raises a clear error there and BM25 (in-memory) is the lexical option.
  - **Writing migrations for an existing DB:** `IF NOT EXISTS` + matching index names let the first migration adopt the tables created before migrations existed; then downgrade/upgrade was tested from scratch.
- **Framework decision — LangChain / LlamaIndex:** not adopted for the core pipeline. Every stage here was tuned against evals (tokenizer, RRF, reranker, dynamic-k margin, context assembly), and that needs full control and visibility; a framework would hide exactly what this project is for. Industry picture (2026): LangChain/LangGraph leads for agent orchestration and has the larger ecosystem; LlamaIndex is preferred for retrieval-heavy/document pipelines; many teams combine them. Revisit LlamaIndex/LlamaParse-style readers for the PDF/DOCX ingestion step, and LangGraph if this grows into an agent.
- **Key takeaway (1 line):**

---

## Day 2

---

## Final Summary
- Technique with the biggest impact:
- What didn't work and why:
- What I would use in production:
