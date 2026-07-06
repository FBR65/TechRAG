"""Ingestion: Parsing (PDF/Markdown/Plain) + Chunking + Embedding + Graph-Extraktion."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import List

from .clients import EmbeddingClient, LLMClient
from .knowledge_store import KnowledgeStore
from .ontology import OntologyEngine
from .vector_store import VectorStore

SUPPORTED = {".pdf", ".md", ".markdown", ".txt"}


def _parse(path: Path) -> List[str]:
    """Liefert eine Liste von Seitentexten (1 Eintrag pro Seite). PDF via pypdf."""
    suffix = path.suffix.lower()
    if suffix in (".md", ".markdown", ".txt"):
        return [path.read_text(encoding="utf-8", errors="replace")]
    if suffix == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(str(path))
        pages: List[str] = []
        for p in reader.pages:
            try:
                pages.append(p.extract_text() or "")
            except Exception:
                pages.append("")
        return pages
    raise ValueError(f"Unsupported file type: {suffix}")


def _chunk_text(text: str, size: int, overlap: int) -> List[str]:
    if len(text) <= size:
        return [text] if text.strip() else []
    out: List[str] = []
    step = max(1, size - overlap)
    i = 0
    while i < len(text):
        out.append(text[i : i + size])
        i += step
    return out


def ingest_file(path: str, settings, store: KnowledgeStore, vs: VectorStore,
                embedder: EmbeddingClient, llm: LLMClient) -> int:
    """Ingestiert eine Datei. Liefert Anzahl Chunks."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)
    if p.suffix.lower() not in SUPPORTED:
        raise ValueError(f"Unsupported: {p.suffix}")

    doc_id = hashlib.sha1(p.read_bytes()).hexdigest()[:16]
    pages = _parse(p)
    engine = OntologyEngine(llm, store)

    # 1. Chunking + Vektorstore
    all_chunks: List[dict] = []
    chunk_idx = 0
    for page_no, txt in enumerate(pages, start=1):
        for c in _chunk_text(txt, settings.chunk_size, settings.chunk_overlap):
            if not c.strip():
                continue
            cid = store.add_chunk(doc_id, chunk_idx, page_no, c)
            all_chunks.append({"text": c, "page": page_no, "chunk_idx": chunk_idx, "db_id": cid})
            chunk_idx += 1

    vs.add_chunks(doc_id, p.name, [{"text": c["text"], "page": c["page"], "chunk_idx": c["chunk_idx"]} for c in all_chunks])
    store.upsert_document(doc_id, p.name, p.name, n_chunks=len(all_chunks))

    # 2. Ontologie-Bootstrap ueber verteilte Stichprobe
    sample_texts = [c["text"] for c in all_chunks[:: max(1, len(all_chunks) // 8)]][:8]
    if sample_texts:
        engine.bootstrap(sample_texts)
        store.store_ontology(doc_id, engine.ontology.to_dict() if engine.ontology else {})

    # 3. Graph-Extraktion pro Chunk
    for c in all_chunks:
        engine.extract_chunk(c["chunk_idx"], c["text"], chunk_id=c["db_id"])

    return len(all_chunks)