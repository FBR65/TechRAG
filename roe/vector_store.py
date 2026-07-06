"""Vektorspeicher auf Basis LanceDB.

Tabelle `chunks`: id, doc_id, chunk_idx, text, source, page, vector.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import lancedb
import numpy as np
import pyarrow as pa

from .clients import EmbeddingClient


@dataclass
class ChunkHit:
    id: int
    doc_id: str
    chunk_idx: int
    text: str
    source: str
    page: Optional[int]
    score: float  # cosine similarity [0,1]


_SCHEMA = pa.schema(
    [
        pa.field("id", pa.int64()),
        pa.field("doc_id", pa.string()),
        pa.field("chunk_idx", pa.int32()),
        pa.field("text", pa.string()),
        pa.field("source", pa.string()),
        pa.field("page", pa.int32()),
        pa.field("vector", pa.list_(pa.float32(), -1)),
    ]
)


def _normalize(v: "np.ndarray") -> "np.ndarray":
    n = float(np.linalg.norm(v))
    if n == 0.0:
        return v
    return (v / n).astype(np.float32)


class VectorStore:
    """LanceDB-Wrapper fuer Text-Chunk-Embeddings."""

    def __init__(self, uri: str, embedder: EmbeddingClient):
        self._uri = uri
        self._embedder = embedder
        self._db = lancedb.connect(uri)
        self._tbl = None
        self._next_id = 1
        self._open_or_create()

    def _open_or_create(self) -> None:
        names = self._db.table_names()
        if "chunks" in names:
            self._tbl = self._db.open_table("chunks")
            try:
                df = self._tbl.to_pandas()
                if len(df) > 0:
                    self._next_id = int(df["id"].max()) + 1
            except Exception:
                pass
        else:
            dim = self._embedder.dim()
            schema = pa.schema(
                [
                    pa.field("id", pa.int64()),
                    pa.field("doc_id", pa.string()),
                    pa.field("chunk_idx", pa.int32()),
                    pa.field("text", pa.string()),
                    pa.field("source", pa.string()),
                    pa.field("page", pa.int32()),
                    pa.field("vector", pa.list_(pa.float32(), dim)),
                ]
            )
            self._tbl = self._db.create_table("chunks", schema=schema)

    # --- Schreiben -----------------------------------------------------------------
    def add_chunks(self, doc_id: str, source: str, chunks: Sequence[dict]) -> int:
        """chunks: Liste {"text","page","chunk_idx"}."""
        if not chunks:
            return 0
        texts = [c["text"] for c in chunks]
        vectors = self._embedder.embed_batch(texts)
        rows = []
        for c, v in zip(chunks, vectors):
            rows.append(
                {
                    "id": self._next_id,
                    "doc_id": doc_id,
                    "chunk_idx": int(c.get("chunk_idx", 0)),
                    "text": c["text"],
                    "source": source,
                    "page": int(c.get("page") or 0),
                    "vector": _normalize(np.asarray(v, dtype=np.float32)),
                }
            )
            self._next_id += 1
        self._tbl.add(rows)
        return len(rows)

    # --- Suche ---------------------------------------------------------------------
    def search(self, query: str, k: int = 4) -> List[ChunkHit]:
        qv = _normalize(np.asarray(self._embedder.embed(query), dtype=np.float32))
        res = self._tbl.search(qv).metric("cosine").limit(k).to_pandas()
        hits: List[ChunkHit] = []
        if res is None or len(res) == 0:
            return hits
        for _, r in res.iterrows():
            # Vektoren sind L2-normalisiert -> L2^2 = 2(1-cos), cos = 1 - dist/2.
            # LanceDB liefert _distance als quadrierte L2-Distanz bei Faiss-Index,
            # als L2 bei linearer Suche. Beide decken wir ab.
            dist = float(r.get("_distance", 0.0))
            # dist kann (1) quadrierte L2 (Faiss) oder (2) L2 (linear) sein.
            # Mit normierten Vektoren: cos = 1 - dist/2  (fuer quadrierte L2)
            #                         cos = 1 - dist^2/2 (fuer L2)
            cos = 1.0 - dist / 2.0  # quadrierte-L2-Annahme (Faiss default)
            if cos < -1.0 or cos > 1.0:
                cos = 1.0 - (dist * dist) / 2.0  # Fallback: lineare L2
            score = float(np.clip(cos, 0.0, 1.0))
            hits.append(
                ChunkHit(
                    id=int(r["id"]),
                    doc_id=str(r["doc_id"]),
                    chunk_idx=int(r["chunk_idx"]),
                    text=str(r["text"]),
                    source=str(r["source"]),
                    page=int(r["page"]) if r["page"] is not None else None,
                    score=score,
                )
            )
        return hits

    def count(self) -> int:
        try:
            return self._tbl.count_rows()
        except Exception:
            return 0