"""Retrieval + Antwort-Assembly mit Audit-Metadaten und Recovery-Zyklus."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import List, Optional

from .clients import LLMClient
from .knowledge_store import EdgeView, FactView, KnowledgeStore, NodeView, PathView
from .vector_store import ChunkHit, VectorStore


@dataclass
class AuditMeta:
    chunks: List[dict] = field(default_factory=list)
    facts: List[dict] = field(default_factory=list)
    nodes: List[dict] = field(default_factory=list)
    edges: List[dict] = field(default_factory=list)
    paths: List[dict] = field(default_factory=list)
    evidence_coverage: float = 0.0
    reasoning_score: float = 0.0
    recovered: bool = False
    rounds: int = 0


ANSWER_PROMPT = """Du bist ein praeziser Assistent fuer technische Dokumentation.
Antworte AUSSCHLIESSLICH aus dem gelieferten Beweis. Wenn etwas nicht im Beweis steht,
sage "Kein Beweis vorhanden". Klassifiziere jede Aussage am Ende als
[Verified] / [Contradicted] / [Unsupported].

## Beweis - Chunks
{chunks}

## Beweis - Atomic Facts
{facts}

## Beweis - Semantic Paths
{paths}

## Frage
{question}

Antworte strukturiert:
1. Antwort (nur aus Beweis)
2. Verifizierte Aussagen mit Verweis auf Chunk/Fakt
3. Luecken / Nicht belegbar
"""


REWRITE_PROMPT = """Die Vektorsuche lieferte schwache Treffer (aehnlichkeit < {thr}).
Schreibe die Frage um in 2 alternative Suchanfragen, die dieselbe Intention haben,
aber andere Terminologie verwenden. Gebe NUR JSON zurueck: {{"queries": ["...", "..."]}}

Originalfrage: {question}
"""


COVERAGE_PROMPT = """Bewerte, wieviel Prozent der Aussagen in der folgenden Antwort
durch den gelieferten Beweis tatsaechlich gedeckt sind. Gebe NUR eine Zahl 0-100.

Beweis-Chunks:
{chunks}

Antwort:
{answer}
"""


def _strip_fences(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        t = re.sub(r"^```(?:json)?", "", t).strip()
        if t.endswith("```"):
            t = t[:-3].strip()
    return t


def _safe_json(text: str) -> dict:
    try:
        return json.loads(_strip_fences(text))
    except Exception:
        m = re.search(r"\{[\s\S]*\}", text)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                return {}
    return {}


class Retriever:
    def __init__(self, vs: VectorStore, store: KnowledgeStore, llm: LLMClient, settings):
        self.vs = vs
        self.store = store
        self.llm = llm
        self.s = settings

    def retrieve(self, question: str) -> tuple:
        """Liefert (chunks, facts, nodes, edges, paths, audit) nach adaptiver Strategie."""
        audit = AuditMeta()
        hits = self.vs.search(question, k=self.s.max_chunks)
        recovered = False
        rounds = 0

        # Adaptive Expansion: wenn Top-Score < Threshold -> Rewrite + zweiter Durchlauf
        if hits and hits[0].score < self.s.expand_threshold:
            rounds += 1
            rq = self.llm.chat(
                [{"role": "user", "content": REWRITE_PROMPT.format(thr=self.s.expand_threshold, question=question)}],
                temperature=0.2, max_tokens=200,
            )
            data = _safe_json(rq)
            extra_q = data.get("queries", [])[:2]
            for q in extra_q:
                hits2 = self.vs.search(q, k=self.s.max_chunks)
                seen = {h.id for h in hits}
                for h in hits2:
                    if h.id not in seen:
                        hits.append(h)
                        seen.add(h.id)
                if len(hits) >= self.s.expand_max_chunks:
                    break
            hits = hits[: self.s.expand_max_chunks]
            recovered = True

        audit.recovered = recovered
        audit.rounds = rounds

        # Graph-Kontext: Seeds aus Top-Hits (Entitaetennamen aus Text via Fakten)
        seed_names = self._seed_entities_from_chunks(hits)
        nodes, edges = self.store.graph_context_for(seed_names, self.s.max_nodes, self.s.max_edges)
        facts = self.store.facts_about([n.name for n in nodes], self.s.max_facts)
        paths = self.store.all_paths(self.s.max_paths)

        # Audit fuellen
        audit.chunks = [{"id": h.id, "doc_id": h.doc_id, "chunk_idx": h.chunk_idx,
                          "score": round(h.score, 3), "text": h.text[:200],
                          "page": h.page} for h in hits]
        audit.facts = [{"subject": f.subject, "predicate": f.predicate, "object": f.object,
                        "source": (f.source_text or "")[:150]} for f in facts]
        audit.nodes = [{"name": n.name, "type": n.entity_type} for n in nodes]
        audit.edges = [{"source": e.source, "predicate": e.predicate, "target": e.target} for e in edges]
        audit.paths = [{"nodes": p.nodes, "edges": p.edges} for p in paths]

        return hits, facts, nodes, edges, paths, audit

    def _seed_entities_from_chunks(self, hits: List[ChunkHit]) -> List[str]:
        """Namen aus KnowledgeStore, die in Chunk-Texten vorkommen (einfaches Matching)."""
        if not hits:
            return []
        all_facts = self.store.all_facts()
        names = set()
        for f in all_facts:
            names.add(f.subject)
            names.add(f.object)
        corpus = " ".join(h.text for h in hits).lower()
        return [n for n in names if n.lower() in corpus][:20]


class AnswerEngine:
    def __init__(self, llm: LLMClient, retriever: Retriever):
        self.llm = llm
        self.r = retriever

    def answer(self, question: str) -> tuple:
        hits, facts, nodes, edges, paths, audit = self.r.retrieve(question)

        def _chunks_block() -> str:
            return "\n\n".join(f"[Chunk {i}] (doc={h.doc_id}, p.{h.page}, sim={h.score:.2f})\n{h.text}"
                               for i, h in enumerate(hits, 1))

        def _facts_block() -> str:
            return "\n".join(f"- ({f.subject}) -[{f.predicate}]-> ({f.object})"
                             + (f"  // {f.source_text}" if f.source_text else "")
                             for f in facts) or "(keine Fakten)"

        def _paths_block() -> str:
            return "\n".join(" -> ".join(p.nodes) for p in paths) or "(keine Pfade)"

        prompt = ANSWER_PROMPT.format(
            chunks=_chunks_block(),
            facts=_facts_block(),
            paths=_paths_block(),
            question=question,
        )
        response = self.llm.chat(
            [{"role": "user", "content": prompt}],
            temperature=self.r.s.llm_temperature,
            max_tokens=self.r.s.llm_max_tokens,
        )

        # Coverage + Reasoning Score
        audit.evidence_coverage, audit.reasoning_score = self._score(_chunks_block(), response, len(facts), len(hits))

        # Recovery-Zyklus: Coverage < min_coverage
        if audit.evidence_coverage < self.r.s.min_coverage and self.r.s.max_recovery_rounds > 0:
            hits, facts, nodes, edges, paths, audit2 = self.r.retrieve(question + " (detailreichere Beweise)")
            audit.chunks += [{"id": h.id, "doc_id": h.doc_id, "chunk_idx": h.chunk_idx,
                               "score": round(h.score, 3), "text": h.text[:200]} for h in hits]
            audit.facts += [{"subject": f.subject, "predicate": f.predicate, "object": f.object,
                              "source": (f.source_text or "")[:150]} for f in facts]
            audit.recovered = True
            audit.rounds += 1
            cov2, rs2 = self._score(_chunks_block(), response, len(facts), len(hits))
            audit.evidence_coverage = max(audit.evidence_coverage, cov2)
            audit.reasoning_score = max(audit.reasoning_score, rs2)

        return response, audit

    def _score(self, chunks_block: str, answer: str, n_facts: int, n_hits: int) -> tuple:
        # Reasoning Score: Anteil verifizierter Aussagen (DE + EN Token, case-insensitiv)
        ans_low = answer.lower()
        verified = len(re.findall(r"verified|verifiziert", ans_low))
        contradicted = len(re.findall(r"contradicted|widerspr", ans_low))
        unsupported = len(re.findall(r"unsupported|nicht belegbar|kein beweis vorhanden|lücke", ans_low))
        total = max(1, verified + contradicted + unsupported)
        reasoning = round(verified / total, 3)
        # Coverage via LLM-Bewertung; nur ueberspringen wenn ueberhaupt keine Beweis-Chunks
        if not chunks_block.strip():
            coverage = 0.0
        else:
            try:
                cov = self.llm.chat(
                    [{"role": "user", "content": COVERAGE_PROMPT.format(chunks=chunks_block[:3000], answer=answer[:2000])}],
                    temperature=0.0, max_tokens=20,
                ).strip()
                m = re.search(r"\d+", cov)
                coverage = min(1.0, max(0.0, int(m.group(0)) / 100.0)) if m else (0.5 if n_facts > 0 else 0.0)
            except Exception:
                coverage = 0.5 if n_facts > 0 else 0.0
        return round(coverage, 3), reasoning