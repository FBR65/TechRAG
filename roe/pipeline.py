"""ROE Pipeline: fasst Ingestion, Retrieval, Answer zusammen."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Optional

from .clients import EmbeddingClient, LLMClient
from .config import ROESettings
from .ingestion import ingest_file
from .knowledge_store import KnowledgeStore
from .retrieval import AnswerEngine, Retriever
from .vector_store import VectorStore


class ROEPipeline:
    """Fassade fuer die gesamte Engine."""

    def __init__(self, settings: Optional[ROESettings] = None):
        self.settings = settings or ROESettings.from_env()
        self.llm = LLMClient(**self.settings.llm_kwargs())
        self.embedder = EmbeddingClient(**self.settings.embed_kwargs())
        self.store = KnowledgeStore(self.settings.sqlite_url or "sqlite:///roe.db")
        self.vs = VectorStore(self.settings.lancedb_uri, self.embedder)
        self.retriever = Retriever(self.vs, self.store, self.llm, self.settings)
        self.answer_engine = AnswerEngine(self.llm, self.retriever)

    # --- Ingestion -----------------------------------------------------------------
    def ingest(self, path: str) -> int:
        n = ingest_file(path, self.settings, self.store, self.vs, self.embedder, self.llm)
        return n

    # --- Query --------------------------------------------------------------------
    def query(self, question: str) -> dict:
        response, audit = self.answer_engine.answer(question)
        return {"answer": response, "audit": asdict(audit)}

    # --- Stats --------------------------------------------------------------------
    def stats(self) -> dict:
        return {
            "chunks_vectors": self.vs.count(),
            "documents": self._count_docs(),
            "entities": self._count_entities(),
            "facts": len(self.store.all_facts()),
            "paths": len(self.store.all_paths(1000)),
        }

    def _count_docs(self) -> int:
        from sqlalchemy import select, func
        from .knowledge_store import DocumentRow
        with self.store.Session() as s:
            return s.execute(select(func.count()).select_from(DocumentRow)).scalar() or 0

    def _count_entities(self) -> int:
        from sqlalchemy import select, func
        from .knowledge_store import EntityRow
        with self.store.Session() as s:
            return s.execute(select(func.count()).select_from(EntityRow)).scalar() or 0