"""Domain-Ontologie + Graph-Extraktion via LLM.

Die Ontologie ist generisch (Entity, Component, Process, Requirement, Rule, Risk, ...)
mit Relationen (PART_OF, REQUIRES, CAUSES, MITIGATES, ...). SQLGraph liefert das
Datenmodell-Vorbild (Beziehungen als First-Class-Entities); wir nutzen hier eine
einfache Triple-Repraesentation, die wir direkt in KnowledgeStore.facts schreiben.

Die Extraktion erfolgt OpenAI-kompatibel via LLMClient: ein strukturierter Prompt
fordert den LLM auf, aus einem Chunk Fakten als JSON-Tripel zu extrahieren.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .clients import LLMClient
from .knowledge_store import KnowledgeStore

# Generische Domänen-Typen/Relationen (aus der Spec)
ENTITY_TYPES = [
    "Entity", "Component", "Process", "Requirement", "Rule", "Risk", "Alarm",
    "Condition", "Procedure", "Document", "Tool", "Material", "Symptom",
]
RELATIONS = [
    "PART_OF", "REQUIRES", "CAUSES", "MITIGATES", "TRIGGERS", "PRECEDES",
    "FOLLOWS", "DEPENDS_ON", "DESCRIBES", "SUPERSEDES", "IS_A", "HAS_PROPERTY",
]

ONTOLOGY_BOOTSTRAP_PROMPT = """Du bist ein Ontologie-Experte. Analysiere die folgenden Text-Chunks aus einer technischen Dokumentation und schlage eine kompakte Domain-Ontologie vor.

Gebe NUR gueltiges JSON zurueck (kein Markdown), Schema:
{{
  "entity_types": ["..."],
  "relations": ["..."],
  "notes": "kurze Erklaerung"
}}

Nutze diese vorgegebenen Typen/Relationen als Basis, ergaenze falls noetig:
Basis-Typen: {ent_types}
Basis-Relationen: {relations}

Text-Chunks:
{chunks}
"""

EXTRACT_PROMPT = """Du extrahierst Atomic Facts (Tripel) aus einem technischen Text.
Nutze ausschliesslich diese Relationen: {relations} (oder "RELATED_TO" falls nichts passt).
Jedes Fakten-Subjekt/-Objekt muss ein konkreter Begriff aus dem Text sein.

Gebe NUR gueltiges JSON zurueck (kein Markdown), Schema:
{{
  "facts": [
    {{"subject": "...", "predicate": "...", "object": "...", "source": "kurzes Zitat aus dem Text"}}
  ]
}}

Text (Chunk {chunk_idx}):
{text}
"""


@dataclass
class OntologySpec:
    entity_types: List[str]
    relations: List[str]
    notes: str = ""

    def to_dict(self) -> dict:
        return {"entity_types": self.entity_types, "relations": self.relations, "notes": self.notes}


def _strip_code_fences(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        t = re.sub(r"^```(?:json)?", "", t).strip()
        if t.endswith("```"):
            t = t[:-3].strip()
    return t


def _safe_json_loads(text: str) -> Optional[dict]:
    try:
        return json.loads(_strip_code_fences(text))
    except Exception:
        # versuche ersten JSON-Block zu finden
        m = re.search(r"\{[\s\S]*\}", text)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                return None
        return None


class OntologyEngine:
    """Erzeugt und haelt die Domain-Ontologie und extrahiert den Graphen."""

    def __init__(self, llm: LLMClient, store: KnowledgeStore):
        self.llm = llm
        self.store = store
        self.ontology: Optional[OntologySpec] = None

    def bootstrap(self, chunk_texts: List[str]) -> OntologySpec:
        sample = "\n\n".join(chunk_texts[:8])  # verteilt ueber Chunks
        prompt = ONTOLOGY_BOOTSTRAP_PROMPT.format(
            ent_types=", ".join(ENTITY_TYPES),
            relations=", ".join(RELATIONS),
            chunks=sample[:8000],
        )
        out = self.llm.chat(
            [{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=800,
        )
        data = _safe_json_loads(out) or {}
        ent = list(dict.fromkeys(ENTITY_TYPES + data.get("entity_types", [])))
        rel = list(dict.fromkeys(RELATIONS + data.get("relations", [])))
        self.ontology = OntologySpec(ent, rel, data.get("notes", ""))
        return self.ontology

    def extract_chunk(self, chunk_idx: int, text: str, chunk_id: Optional[int] = None) -> int:
        rels = ", ".join((self.ontology.relations if self.ontology else RELATIONS))
        prompt = EXTRACT_PROMPT.format(relations=rels, chunk_idx=chunk_idx, text=text[:6000])
        out = self.llm.chat(
            [{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=1500,
        )
        data = _safe_json_loads(out) or {}
        facts = data.get("facts", []) if isinstance(data, dict) else []
        n = 0
        for f in facts:
            sub = (f.get("subject") or "").strip()
            obj = (f.get("object") or "").strip()
            pred = (f.get("predicate") or "RELATED_TO").strip().upper().replace(" ", "_")
            src = (f.get("source") or "").strip()
            if not sub or not obj:
                continue
            if pred not in RELATIONS:
                pred = "RELATED_TO"
            self.store.add_fact(sub, pred, obj, chunk_id=chunk_id,
                                source_text=src[:500] if src else None,
                                confidence=0.9)
            n += 1
        return n