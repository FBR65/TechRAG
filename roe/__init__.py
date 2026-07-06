"""ROE - RAGraph Ontological Engine.

Hybride, ontologiegetriebene Retrieval-Engine:
Vektorembeddings (LanceDB) + Domain-Ontologie + Knowledge Graph (SQLGraph-basiert).
"""

from .config import ROESettings
from .pipeline import ROEPipeline

__all__ = ["ROESettings", "ROEPipeline"]