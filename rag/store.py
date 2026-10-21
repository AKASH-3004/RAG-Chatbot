"""Vector-store backends behind one interface. Pick one with VECTOR_STORE in .env.

pgvector — Postgres + pgvector. Schema comes from Alembic migrations (`alembic upgrade head`).
           Also supports Postgres full-text search (the `pg_fts` lexical backend).
pinecone — Pinecone (cloud, or Pinecone Local via PINECONE_HOST). Dense search only.

A row is (chunk_id, source, content, parent_id, parent_content). Index metadata (how it was
built, doc/chunk counts, built_at) is stored alongside the vectors in each backend.
"""
import json
from functools import lru_cache

import numpy as np

from rag import config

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

    def ready(self) -> None:
        if self.conn.execute("SELECT to_regclass(%s)", (config.TABLE,)).fetchone()[0] is None:
            raise SystemExit(f"Table '{config.TABLE}' missing — run migrations: .venv/bin/alembic upgrade head")

    def replace_all(self, rows: list[Row], vectors: np.ndarray, meta: dict) -> None:
        self.ready()
        with self.conn.transaction(), self.conn.cursor() as cur:
            cur.execute(f"TRUNCATE {config.TABLE}")
            cur.executemany(
                f"INSERT INTO {config.TABLE} ({self.COLUMNS}, embedding) VALUES (%s, %s, %s, %s, %s, %s)",
                [(*row, vec) for row, vec in zip(rows, vectors)],
            )
            cur.execute("""INSERT INTO index_meta (id, meta) VALUES (1, %s)
                           ON CONFLICT (id) DO UPDATE SET meta = EXCLUDED.meta""", (self.Jsonb(meta),))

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

    def ready(self) -> None:
        self.index.describe_index_stats()

    def replace_all(self, rows: list[Row], vectors: np.ndarray, meta: dict) -> None:
        from pinecone import ServerlessSpec

        dim = vectors.shape[1]
        if self.pc.has_index(config.PINECONE_INDEX) and \
                self.pc.describe_index(config.PINECONE_INDEX).dimension != dim:
            raise SystemExit(f"Pinecone index '{config.PINECONE_INDEX}' has a different dimension than "
                             f"the embedding model ({dim}) — delete it or use another PINECONE_INDEX")
        if not self.pc.has_index(config.PINECONE_INDEX):
            self.pc.create_index(name=config.PINECONE_INDEX, dimension=dim, metric="cosine",
                                 spec=ServerlessSpec(cloud=config.PINECONE_CLOUD, region=config.PINECONE_REGION))
        for ns in ("", self.META_NAMESPACE):
            try:
                self.index.delete(delete_all=True, namespace=ns)
            except Exception:  # namespace doesn't exist yet
                pass
        records = [{"id": r[0], "values": v.tolist(),
                    # Pinecone metadata can't hold None
                    "metadata": {k: val for k, val in zip(("source", "content", "parent_id", "parent_content"), r[1:])
                                 if val is not None}}
                   for r, v in zip(rows, vectors)]
        for i in range(0, len(records), self.BATCH):
            self.index.upsert(vectors=records[i:i + self.BATCH])
        # Pinecone has no side tables: keep index metadata as one record in its own namespace
        self.index.upsert(vectors=[{"id": self.META_ID, "values": [1.0] + [0.0] * (dim - 1),
                                    "metadata": {"json": json.dumps(meta)}}], namespace=self.META_NAMESPACE)

    @staticmethod
    def _row(chunk_id: str, md: dict) -> Row:
        return chunk_id, md["source"], md["content"], md.get("parent_id"), md.get("parent_content")

    def dense_search(self, query_vec: np.ndarray, k: int) -> list[tuple[Row, float]]:
        res = self.index.query(vector=query_vec.tolist(), top_k=k, include_metadata=True)
        return [(self._row(m.id, m.metadata), float(m.score)) for m in res.matches]

    def fts_search(self, question: str, k: int) -> list[tuple[Row, float]]:
        raise ValueError("The pg_fts lexical backend needs VECTOR_STORE=pgvector — use bm25 with Pinecone")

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
