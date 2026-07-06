"""Wissensspeicher (Knowledge Graph) auf Basis SQLAlchemy.

Ersatz fuer die MongoDB-Komponente der Originalspec. Nutzt den SQLGraph-Ansatz,
Beziehungen als explizite Entities in SQL abzulegen, hier konkret:
  - documents   : Originale Metadaten
  - chunks      : Text-Chunks (Spiegel fuer Quellrueckverweis)
  - entities    : Graph-Knoten (typisiert ueber Domain-Ontologie)
  - facts       : Atomic Facts = Triple (subject_id, predicate, object_id) + source
  - paths       : Semantic Paths (kompakte, serialisierte Kausalketten)
  - ontology    : Serialisierte Domain-Ontologie (JSON) pro Dokumentensammlung

OpenAI-kompatibel bleibt auf Engine-Ebene unberuehrt; SQLGraph liefert das
Ontologie-Datenmodell, wir persistieren es selbst in SQLAlchemy (sqlite default).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from sqlalchemy import (
    Column,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
    select,
)
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    mapped_column,
    relationship,
    sessionmaker,
)


class Base(DeclarativeBase):
    pass


class DocumentRow(Base):
    __tablename__ = "documents"
    id: Mapped[str] = mapped_column(String, primary_key=True)
    source: Mapped[str] = mapped_column(String)
    title: Mapped[str] = mapped_column(String, default="")
    n_chunks: Mapped[int] = mapped_column(Integer, default=0)
    ontology_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)


class ChunkRow(Base):
    __tablename__ = "chunks"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    doc_id: Mapped[str] = mapped_column(ForeignKey("documents.id"))
    chunk_idx: Mapped[int] = mapped_column(Integer, default=0)
    page: Mapped[int] = mapped_column(Integer, default=0)
    text: Mapped[str] = mapped_column(Text)
    # Quellrueckverweis zu VectorStore via (doc_id, chunk_idx)


class EntityRow(Base):
    __tablename__ = "entities"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String, index=True)
    entity_type: Mapped[str] = mapped_column(String, default="Entity")
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    doc_id: Mapped[Optional[str]] = mapped_column(String, nullable=True)


class FactRow(Base):
    __tablename__ = "facts"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    subject_id: Mapped[int] = mapped_column(ForeignKey("entities.id"), index=True)
    predicate: Mapped[str] = mapped_column(String, index=True)  # PART_OF, REQUIRES, ...
    object_id: Mapped[int] = mapped_column(ForeignKey("entities.id"))
    chunk_id: Mapped[Optional[int]] = mapped_column(ForeignKey("chunks.id"), nullable=True)
    source_text: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    confidence: Mapped[float] = mapped_column(Float, default=1.0)


class PathRow(Base):
    __tablename__ = "paths"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    node_names: Mapped[str] = mapped_column(Text, default="")  # JSON list of names
    edge_labels: Mapped[str] = mapped_column(Text, default="")  # JSON list of labels


@dataclass
class FactView:
    subject: str
    predicate: str
    object: str
    source_text: Optional[str]
    confidence: float


@dataclass
class NodeView:
    id: int
    name: str
    entity_type: str
    description: Optional[str]


@dataclass
class EdgeView:
    source: str
    predicate: str
    target: str


@dataclass
class PathView:
    nodes: List[str]
    edges: List[str]
    description: Optional[str] = None


class KnowledgeStore:
    """SQLAlchemy-Persistenz fuer Originale, Ontologie, Fakten, Graph."""

    def __init__(self, sqlite_url: str):
        self.engine = create_engine(sqlite_url)
        Base.metadata.create_all(self.engine)
        self.Session = sessionmaker(self.engine, expire_on_commit=False)

    # --- Documents / Chunks --------------------------------------------------------
    def upsert_document(self, doc_id: str, source: str, title: str = "", n_chunks: int = 0) -> None:
        with self.Session() as s:
            doc = s.get(DocumentRow, doc_id)
            if doc is None:
                doc = DocumentRow(id=doc_id, source=source, title=title, n_chunks=n_chunks)
                s.add(doc)
            else:
                doc.source = source
                doc.title = title
                doc.n_chunks = n_chunks
            s.commit()

    def store_ontology(self, doc_id: str, ontology_dict: Dict[str, Any]) -> None:
        with self.Session() as s:
            doc = s.get(DocumentRow, doc_id)
            if doc is not None:
                doc.ontology_json = json.dumps(ontology_dict, ensure_ascii=False)
                s.commit()

    def add_chunk(self, doc_id: str, chunk_idx: int, page: int, text: str) -> int:
        with self.Session() as s:
            row = ChunkRow(doc_id=doc_id, chunk_idx=chunk_idx, page=page, text=text)
            s.add(row)
            s.commit()
            return row.id

    def get_chunk_text(self, chunk_id: int) -> Optional[str]:
        with self.Session() as s:
            row = s.get(ChunkRow, chunk_id)
            return row.text if row else None

    def find_chunk(self, doc_id: str, chunk_idx: int) -> Optional[int]:
        with self.Session() as s:
            row = s.execute(
                select(ChunkRow).where(ChunkRow.doc_id == doc_id, ChunkRow.chunk_idx == chunk_idx)
            ).scalar_one_or_none()
            return row.id if row else None

    # --- Entities / Facts ----------------------------------------------------------
    def upsert_entity(self, name: str, entity_type: str = "Entity", description: Optional[str] = None,
                       doc_id: Optional[str] = None) -> int:
        with self.Session() as s:
            row = s.execute(
                select(EntityRow).where(EntityRow.name == name)
            ).scalar_one_or_none()
            if row is None:
                row = EntityRow(name=name, entity_type=entity_type, description=description, doc_id=doc_id)
                s.add(row)
                s.commit()
                s.refresh(row)
            else:
                changed = False
                if description and not row.description:
                    row.description = description
                    changed = True
                if doc_id and not row.doc_id:
                    row.doc_id = doc_id
                    changed = True
                if changed:
                    s.commit()
            return row.id

    def add_fact(self, subject: str, predicate: str, object_: str,
                 chunk_id: Optional[int] = None, source_text: Optional[str] = None,
                 confidence: float = 1.0) -> None:
        sid = self.upsert_entity(subject)
        oid = self.upsert_entity(object_)
        with self.Session() as s:
            s.add(FactRow(subject_id=sid, predicate=predicate, object_id=oid,
                          chunk_id=chunk_id, source_text=source_text, confidence=confidence))
            s.commit()

    def all_facts(self) -> List[FactView]:
        with self.Session() as s:
            rows = s.execute(
                select(FactRow).order_by(FactRow.id)
            ).scalars().all()
            out: List[FactView] = []
            for f in rows:
                sub = s.get(EntityRow, f.subject_id)
                obj = s.get(EntityRow, f.object_id)
                out.append(FactView(subject=sub.name if sub else "?",
                                    predicate=f.predicate,
                                    object=obj.name if obj else "?",
                                    source_text=f.source_text,
                                    confidence=f.confidence))
            return out

    # --- Graph-Kontext-Selektion ---------------------------------------------------
    def graph_context_for(self, seed_names: List[str], max_nodes: int, max_edges: int) -> tuple:
        """Liefert (nodes, edges) ausgehend von seed_names (BFS)."""
        if not seed_names:
            return [], []
        with self.Session() as s:
            name_to_id: Dict[str, int] = {}
            for nm in seed_names:
                e = s.execute(select(EntityRow).where(EntityRow.name == nm)).scalar_one_or_none()
                if e:
                    name_to_id[e.name] = e.id
            if not name_to_id:
                return [], []
            # BFS
            visited_ids: set[int] = set(name_to_id.values())
            frontier = list(visited_ids)
            edges: List[EdgeView] = []
            edge_keys: set[tuple] = set()
            while frontier and len(visited_ids) < max_nodes:
                next_frontier: List[int] = []
                for sid in frontier:
                    facts = s.execute(
                        select(FactRow).where(FactRow.subject_id == sid)
                    ).scalars().all()
                    for f in facts:
                        if len(edges) >= max_edges:
                            break
                        sub = s.get(EntityRow, f.subject_id)
                        obj = s.get(EntityRow, f.object_id)
                        if not sub or not obj:
                            continue
                        key = (sub.name, f.predicate, obj.name)
                        if key in edge_keys:
                            continue
                        edge_keys.add(key)
                        edges.append(EdgeView(sub.name, f.predicate, obj.name))
                        if f.object_id not in visited_ids:
                            visited_ids.add(f.object_id)
                            next_frontier.append(f.object_id)
                    if len(edges) >= max_edges or len(visited_ids) >= max_nodes:
                        break
                frontier = next_frontier
            # inbound edges von seeds
            for sid in list(name_to_id.values()):
                facts = s.execute(
                    select(FactRow).where(FactRow.object_id == sid)
                ).scalars().all()
                for f in facts:
                    if len(edges) >= max_edges:
                        break
                    sub = s.get(EntityRow, f.subject_id)
                    obj = s.get(EntityRow, f.object_id)
                    if not sub or not obj:
                        continue
                    key = (sub.name, f.predicate, obj.name)
                    if key in edge_keys:
                        continue
                    edge_keys.add(key)
                    edges.append(EdgeView(sub.name, f.predicate, obj.name))
                    if f.subject_id not in visited_ids:
                        visited_ids.add(f.subject_id)
            nodes: List[NodeView] = []
            for eid in visited_ids:
                e = s.get(EntityRow, eid)
                if e:
                    nodes.append(NodeView(e.id, e.name, e.entity_type, e.description))
            return nodes[:max_nodes], edges[:max_edges]

    # --- Paths ---------------------------------------------------------------------
    def add_path(self, nodes: List[str], edges: List[str], description: Optional[str] = None) -> None:
        with self.Session() as s:
            s.add(PathRow(description=description,
                            node_names=json.dumps(nodes, ensure_ascii=False),
                            edge_labels=json.dumps(edges, ensure_ascii=False)))
            s.commit()

    def all_paths(self, max_paths: int) -> List[PathView]:
        with self.Session() as s:
            rows = s.execute(select(PathRow).order_by(PathRow.id)).scalars().all()
            out: List[PathView] = []
            for r in rows[:max_paths]:
                out.append(PathView(json.loads(r.node_names or "[]"),
                                    json.loads(r.edge_labels or "[]"),
                                    r.description))
            return out

    # --- Facts for prompt ---------------------------------------------------------
    def facts_about(self, names: List[str], max_facts: int) -> List[FactView]:
        if not names:
            return []
        with self.Session() as s:
            ids = []
            for nm in names:
                e = s.execute(select(EntityRow).where(EntityRow.name == nm)).scalar_one_or_none()
                if e:
                    ids.append(e.id)
            if not ids:
                return []
            rows = s.execute(
                select(FactRow).where(FactRow.subject_id.in_(ids))
            ).scalars().all()
            out: List[FactView] = []
            seen: set[tuple] = set()
            for f in rows:
                sub = s.get(EntityRow, f.subject_id)
                obj = s.get(EntityRow, f.object_id)
                if not sub or not obj:
                    continue
                key = (sub.name, f.predicate, obj.name)
                if key in seen:
                    continue
                seen.add(key)
                out.append(FactView(sub.name, f.predicate, obj.name, f.source_text, f.confidence))
                if len(out) >= max_facts:
                    break
            return out