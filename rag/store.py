"""Vector-store backends behind one interface. Pick one with VECTOR_STORE in .env.

pgvector — Postgres + pgvector. Schema comes from Alembic migrations (`alembic upgrade head`).
           Also supports Postgres full-text search (the `pg_fts` lexical backend).
pinecone — Pinecone (cloud, or Pinecone Local via PINECONE_HOST). Dense search only.

A row is (chunk_id, source, content, parent_id, parent_content). Index metadata (how it was
built, doc/chunk counts, built_at) is stored alongside the vectors in each backend.
"""
import json
from functools import lru_cache

import hashlib

import numpy as np

from rag import config
from rag.logger import get_logger

log = get_logger("store")

Row = tuple[str, str, str, str | None, str | None]


class PgVectorStore:
    COLUMNS = "chunk_id, source, content, parent_id, parent_content"

    def __init__(self):
        import psycopg
        from pgvector.psycopg import register_vector
        from psycopg.types.json import Jsonb

        if not config.DATABASE_URL:
            raise SystemExit("DATABASE_URL missing — copy .env.example to .env and set it")
        self.errors, self.Jsonb = psycopg.errors, Jsonb
        self.conn = psycopg.connect(config.DATABASE_URL, autocommit=True)
        register_vector(self.conn)  # send/receive numpy arrays as pgvector `vector` values

    def dim(self) -> int | None:
        """Declared size of the embedding column (atttypmod), or None if it isn't set."""
        row = self.conn.execute("""
            SELECT atttypmod FROM pg_attribute
            WHERE attrelid = to_regclass(%s) AND attname = 'embedding' AND NOT attisdropped
        """, (config.TABLE,)).fetchone()
        return int(row[0]) if row and row[0] and row[0] > 0 else None

    def ready(self) -> None:
        if self.conn.execute("SELECT to_regclass(%s)", (config.TABLE,)).fetchone()[0] is None:
            raise SystemExit(f"Table '{config.TABLE}' missing — run migrations: .venv/bin/alembic upgrade head")
        check_embedding_match(self.dim(), self.meta())

    def resize(self, dim: int) -> None:
        """Re-type the embedding column (and rebuild its index) for a new embedding model.

        Only called from ingest, which replaces every row anyway: old vectors are meaningless
        under a new model, so there is nothing to preserve. The HNSW index is tied to the column
        type, so it has to be dropped and rebuilt around the ALTER.
        """
        log.warning("resizing %s.embedding: vector(%s) -> vector(%s) for %s",
                    config.TABLE, self.dim(), dim, config.EMBED_MODEL)
        with self.conn.transaction():
            self.conn.execute("DROP INDEX IF EXISTS chunks_embedding_idx")
            self.conn.execute(f"TRUNCATE {config.TABLE}")
            self.conn.execute(f"ALTER TABLE {config.TABLE} ALTER COLUMN embedding TYPE vector({dim})")
            self.conn.execute("CREATE INDEX chunks_embedding_idx ON "
                              f"{config.TABLE} USING hnsw (embedding vector_cosine_ops)")

    def replace_all(self, rows: list[Row], vectors: np.ndarray, meta: dict) -> None:
        if self.conn.execute("SELECT to_regclass(%s)", (config.TABLE,)).fetchone()[0] is None:
            raise SystemExit(f"Table '{config.TABLE}' missing — run migrations: .venv/bin/alembic upgrade head")
        dim = int(vectors.shape[1])
        if self.dim() != dim:
            self.resize(dim)
        with self.conn.transaction(), self.conn.cursor() as cur:
            cur.execute(f"TRUNCATE {config.TABLE}")
            cur.executemany(
                f"INSERT INTO {config.TABLE} ({self.COLUMNS}, embedding) VALUES (%s, %s, %s, %s, %s, %s)",
                [(*row, vec) for row, vec in zip(rows, vectors, strict=True)],
            )
            cur.execute("""INSERT INTO index_meta (id, meta) VALUES (1, %s)
                           ON CONFLICT (id) DO UPDATE SET meta = EXCLUDED.meta""", (self.Jsonb(meta),))

    def add_documents(self, rows: list[Row], vectors: np.ndarray, meta: dict) -> None:
        """Add or replace the chunks of the documents in `rows`, leaving every other document alone.

        Replace, not append: re-ingesting a changed document must not leave its old chunks behind,
        and a document's chunk ids are only unique within that document.
        """
        self.ready()
        dim = int(vectors.shape[1])
        if (existing := self.dim()) is not None and existing != dim:
            raise SystemExit(
                f"Vector store is {existing}-dimensional but EMBED_MODEL={config.EMBED_MODEL} produces {dim}.\n"
                f"  Changing the embedding model invalidates every stored vector — rebuild the index:\n"
                f"    .venv/bin/python -m rag.ingest")
        sources = sorted({row[1] for row in rows})
        with self.conn.transaction(), self.conn.cursor() as cur:
            cur.execute(f"DELETE FROM {config.TABLE} WHERE source = ANY(%s)", (sources,))
            cur.executemany(
                f"INSERT INTO {config.TABLE} ({self.COLUMNS}, embedding) VALUES (%s, %s, %s, %s, %s, %s)",
                [(*row, vec) for row, vec in zip(rows, vectors, strict=True)],
            )
            cur.execute("""INSERT INTO index_meta (id, meta) VALUES (1, %s)
                           ON CONFLICT (id) DO UPDATE SET meta = EXCLUDED.meta""", (self.Jsonb(meta),))
        log.info("store | added %d chunks for %s", len(rows), sources)

    def delete_documents(self, sources: list[str]) -> int:
        """Remove every chunk of the named documents. Returns how many chunks went."""
        self.ready()
        with self.conn.transaction():
            removed = self.conn.execute(
                f"DELETE FROM {config.TABLE} WHERE source = ANY(%s)", (sources,)).rowcount
            # Recount both from the table rather than subtracting: `docs` drifted otherwise, and
            # these numbers are what `/index` reports and what the cache key is built from.
            self.conn.execute(f"""UPDATE index_meta SET meta = jsonb_set(jsonb_set(jsonb_set(
                                     meta, '{{built_at}}', to_jsonb(now()::text)),
                                     '{{chunks}}', to_jsonb((SELECT count(*) FROM {config.TABLE}))),
                                     '{{docs}}', to_jsonb((SELECT count(DISTINCT source) FROM {config.TABLE})))
                                 WHERE id = 1""")
        log.info("store | removed %d chunks for %s", removed, sources)
        return removed

    def sources(self) -> dict[str, int]:
        """Indexed documents and their chunk counts."""
        self.ready()
        return dict(self.conn.execute(
            f"SELECT source, count(*) FROM {config.TABLE} GROUP BY source ORDER BY source").fetchall())

    def content_digests(self) -> dict[str, str]:
        """{source: digest of its chunks}, for spotting the same document under another name.

        Hashed from the stored chunk text rather than the original file, so a PDF and a Markdown
        export of it that convert identically are still recognised as the same content.
        """
        rows = self.conn.execute(
            f"SELECT source, string_agg(content, E'\\n' ORDER BY chunk_id) "
            f"FROM {config.TABLE} GROUP BY source").fetchall()
        return {source: _digest(text) for source, text in rows}

    def dense_search(self, query_vec: np.ndarray, k: int) -> list[tuple[Row, float]]:
        # <=> is pgvector's cosine distance (0 = identical); similarity = 1 - distance
        rows = self.conn.execute(
            f"""SELECT {self.COLUMNS}, 1 - (embedding <=> %(q)s) FROM {config.TABLE}
                ORDER BY embedding <=> %(q)s LIMIT %(k)s""",
            {"q": query_vec, "k": k},
        ).fetchall()
        return [(row[:5], float(row[5])) for row in rows]

    def fts_search(self, question: str, k: int) -> list[tuple[Row, float]]:
        # plainto_tsquery ANDs every word (too strict for natural questions), so OR the terms instead.
        # Note: the 'english' parser drops symbols like ?? and %, and ts_rank_cd has no IDF.
        rows = self.conn.execute(
            f"""WITH q AS (SELECT to_tsquery('english',
                           replace(plainto_tsquery('english', %(q)s)::text, ' & ', ' | ')) AS query)
                SELECT {self.COLUMNS}, ts_rank_cd(tsv, q.query) AS score
                FROM {config.TABLE}, q WHERE tsv @@ q.query
                ORDER BY score DESC LIMIT %(k)s""",
            {"q": question, "k": k},
        ).fetchall()
        return [(row[:5], float(row[5])) for row in rows]

    def all_rows(self) -> list[Row]:
        return self.conn.execute(f"SELECT {self.COLUMNS} FROM {config.TABLE} ORDER BY id").fetchall()

    def meta(self) -> dict:
        try:
            row = self.conn.execute("SELECT meta FROM index_meta WHERE id = 1").fetchone()
        except self.errors.UndefinedTable:
            return {}
        return row[0] if row else {}


class PineconeStore:
    META_NAMESPACE = "__meta__"   # keeps the index-metadata record out of search results
    META_ID = "index_meta"
    BATCH = 100

    def __init__(self):
        from pinecone import Pinecone

        if not config.PINECONE_API_KEY:
            raise SystemExit("PINECONE_API_KEY missing — set it in .env (any value for Pinecone Local)")
        kwargs = {"host": config.PINECONE_HOST} if config.PINECONE_HOST else {}
        self.pc = Pinecone(api_key=config.PINECONE_API_KEY, **kwargs)
        self._index = None

    @property
    def index(self):
        if self._index is None:
            if not self.pc.has_index(config.PINECONE_INDEX):
                raise SystemExit(f"Pinecone index '{config.PINECONE_INDEX}' missing — run ingest first")
            host = self.pc.describe_index(config.PINECONE_INDEX).host
            # Pinecone Local serves plain http; the cloud returns a bare https host
            if config.PINECONE_HOST and not host.startswith("http"):
                host = "http://" + host
            self._index = self.pc.Index(host=host)
        return self._index

    def dim(self) -> int | None:
        return self.pc.describe_index(config.PINECONE_INDEX).dimension if self.pc.has_index(
            config.PINECONE_INDEX) else None

    def ready(self) -> None:
        self.index.describe_index_stats()
        check_embedding_match(self.dim(), self.meta())

    def replace_all(self, rows: list[Row], vectors: np.ndarray, meta: dict) -> None:
        from pinecone import ServerlessSpec

        dim = vectors.shape[1]
        existing = self.dim()
        if existing is not None and existing != dim:
            # Pinecone index dimension is fixed at creation, so this one has to be replaced
            raise SystemExit(
                f"Pinecone index '{config.PINECONE_INDEX}' is {existing}-dimensional but "
                f"{config.EMBED_MODEL} produces {dim}. A Pinecone index cannot be resized — either\n"
                f"  pinecone delete-index {config.PINECONE_INDEX}   (loses the vectors), or\n"
                f"  set PINECONE_INDEX to a new name in .env, then re-ingest.")
        if not self.pc.has_index(config.PINECONE_INDEX):
            self.pc.create_index(name=config.PINECONE_INDEX, dimension=dim, metric="cosine",
                                 spec=ServerlessSpec(cloud=config.PINECONE_CLOUD, region=config.PINECONE_REGION))
        for ns in ("", self.META_NAMESPACE):
            try:
                self.index.delete(delete_all=True, namespace=ns)
            except Exception:  # namespace doesn't exist yet
                pass
        self._upsert(rows, vectors)
        self._write_meta(meta, dim)

    def _upsert(self, rows: list[Row], vectors: np.ndarray) -> None:
        records = [{"id": r[0], "values": v.tolist(),
                    # Pinecone metadata can't hold None
                    "metadata": {k: val for k, val in
                                 zip(("source", "content", "parent_id", "parent_content"), r[1:], strict=True)
                                 if val is not None}}
                   for r, v in zip(rows, vectors, strict=True)]
        for i in range(0, len(records), self.BATCH):
            self.index.upsert(vectors=records[i:i + self.BATCH])

    def _write_meta(self, meta: dict, dim: int) -> None:
        # Pinecone has no side tables: keep index metadata as one record in its own namespace
        self.index.upsert(vectors=[{"id": self.META_ID, "values": [1.0] + [0.0] * (dim - 1),
                                    "metadata": {"json": json.dumps(meta)}}], namespace=self.META_NAMESPACE)

    def add_documents(self, rows: list[Row], vectors: np.ndarray, meta: dict) -> None:
        self.ready()
        sources = sorted({row[1] for row in rows})
        # Pinecone has no "delete where metadata matches" on serverless, so remove by id:
        # a document's chunk ids are derived from its name, which is how we find them again.
        existing = [cid for cid in self._all_ids() if cid.split("::")[0] in sources]
        for i in range(0, len(existing), self.BATCH):
            self.index.delete(ids=existing[i:i + self.BATCH])
        self._upsert(rows, vectors)
        self._write_meta(meta, int(vectors.shape[1]))
        log.info("store | added %d chunks for %s", len(rows), sources)

    def delete_documents(self, sources: list[str]) -> int:
        self.ready()
        ids = [cid for cid in self._all_ids() if cid.split("::")[0] in sources]
        for i in range(0, len(ids), self.BATCH):
            self.index.delete(ids=ids[i:i + self.BATCH])
        log.info("store | removed %d chunks for %s", len(ids), sources)
        return len(ids)

    def content_digests(self) -> dict[str, str]:
        """Same contract as PgVectorStore, built from the rows Pinecone can list."""
        texts: dict[str, list[str]] = {}
        for _chunk_id, source, content, *_rest in self.all_rows():
            texts.setdefault(source, []).append(content)
        return {source: _digest("\n".join(parts)) for source, parts in texts.items()}

    def sources(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for cid in self._all_ids():
            source = cid.split("::")[0]
            counts[source] = counts.get(source, 0) + 1
        return dict(sorted(counts.items()))

    def _all_ids(self) -> list[str]:
        return [i for page in self.index.list() for i in page]

    @staticmethod
    def _row(chunk_id: str, md: dict) -> Row:
        return chunk_id, md["source"], md["content"], md.get("parent_id"), md.get("parent_content")

    def dense_search(self, query_vec: np.ndarray, k: int) -> list[tuple[Row, float]]:
        res = self.index.query(vector=query_vec.tolist(), top_k=k, include_metadata=True)
        return [(self._row(m.id, m.metadata), float(m.score)) for m in res.matches]

    def fts_search(self, question: str, k: int) -> list[tuple[Row, float]]:
        raise ValueError("Keyword search through the database is only available with the pgvector "
                     "store. Switch LEXICAL_BACKEND to bm25, or VECTOR_STORE to pgvector.")

    def all_rows(self) -> list[Row]:
        ids = [i for page in self.index.list() for i in page]
        rows = []
        for i in range(0, len(ids), self.BATCH):
            fetched = self.index.fetch(ids=ids[i:i + self.BATCH]).vectors
            rows.extend(self._row(vid, v.metadata) for vid, v in fetched.items())
        return sorted(rows, key=lambda r: r[0])

    def meta(self) -> dict:
        if not self.pc.has_index(config.PINECONE_INDEX):
            return {}
        rec = self.index.fetch(ids=[self.META_ID], namespace=self.META_NAMESPACE).vectors.get(self.META_ID)
        return json.loads(rec.metadata["json"]) if rec else {}


def _digest(text: str) -> str:
    """A content fingerprint. Whitespace-normalised, so a reflowed copy of the same document still
    matches — the question is "is this the same content", not "are the bytes identical"."""
    return hashlib.sha256(" ".join((text or "").split()).encode("utf-8")).hexdigest()


def check_embedding_match(store_dim: int | None, meta: dict) -> None:
    """Fail loudly when the store and the configured embedding model disagree.

    Two different failures are possible, and only the first one is visible to the database:
      - size mismatch: inserts/queries would error out (or the index is simply unusable);
      - same size, different model: everything "works", but the stored vectors and the query
        vector come from different semantic spaces, so recall quietly collapses. That one can
        only be caught by recording which model wrote the index (index_meta.embed_model).
    """
    from rag.embedder import embedding_dim

    want = embedding_dim()
    if store_dim is not None and store_dim != want:
        raise SystemExit(
            f"Vector store is {store_dim}-dimensional but EMBED_MODEL={config.EMBED_MODEL} produces "
            f"{want}.\n  Re-ingest to resize the store and rebuild the vectors:\n"
            f"    .venv/bin/python -m rag.ingest")
    indexed_with = meta.get("embed_model")
    if indexed_with and indexed_with != config.EMBED_MODEL:
        raise SystemExit(
            f"The index was built with {indexed_with}, but EMBED_MODEL is now {config.EMBED_MODEL}.\n"
            f"  Vectors from different models are not comparable even at the same size — re-ingest:\n"
            f"    .venv/bin/python -m rag.ingest")


BACKENDS = {"pgvector": PgVectorStore, "pinecone": PineconeStore}


@lru_cache(maxsize=1)
def get_store() -> PgVectorStore | PineconeStore:
    if config.VECTOR_STORE not in BACKENDS:
        raise SystemExit(f"VECTOR_STORE={config.VECTOR_STORE!r} — expected one of {list(BACKENDS)}")
    return BACKENDS[config.VECTOR_STORE]()


def index_meta() -> dict:
    """How the current index was built (chunking, counts, built_at...). Empty if never built."""
    return get_store().meta()


def index_stats() -> dict:
    meta = index_meta()
    return {"docs": meta.get("docs", 0), "chunks": meta.get("chunks", 0), "meta": meta}
