"""Zentrale Konfiguration fuer ROE.

Alle Endpunkte werden OpenAI-kompatibel angesprochen (Ollama, OpenAI, vLLM ...).
Prioritaet: Konstruktor > Umgebungsvariablen > .env > Defaults.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

_ENV_LOADED = False


def _ensure_env() -> None:
    global _ENV_LOADED
    if _ENV_LOADED:
        return
    for env_path in (Path.cwd() / ".env", Path(__file__).resolve().parent.parent / ".env"):
        if env_path.exists():
            load_dotenv(dotenv_path=env_path, override=False)
    _ENV_LOADED = True


@dataclass
class ROESettings:
    """Laufzeit-Konfiguration der Engine."""

    # OpenAI-kompatibler LLM-Endpunkt (Reasoning)
    llm_base_url: str = field(default_factory=lambda: os.getenv("ROE_LLM_BASE_URL", "http://localhost:11434/v1"))
    llm_api_key: str = field(default_factory=lambda: os.getenv("ROE_LLM_API_KEY", "ohne"))
    llm_model: str = field(default_factory=lambda: os.getenv("ROE_LLM_MODEL", "qwen2.5:7b"))

    # OpenAI-kompatibler Embedding-Endpunkt
    embed_base_url: str = field(default_factory=lambda: os.getenv("ROE_EMBED_BASE_URL", "http://localhost:11434/v1"))
    embed_api_key: str = field(default_factory=lambda: os.getenv("ROE_EMBED_API_KEY", "ohne"))
    embed_model: str = field(default_factory=lambda: os.getenv("ROE_EMBED_MODEL", "bge-m3:latest"))

    # Speicherorte
    data_dir: Path = field(default_factory=lambda: Path(os.getenv("ROE_DATA_DIR", "./roe_data")))
    lancedb_uri: Optional[str] = field(default=None)  # default: data_dir/lancedb
    sqlite_url: Optional[str] = field(default=None)  # default: sqlite:///<data_dir>/roe.db

    # Chunking
    chunk_size: int = 1000
    chunk_overlap: int = 200

    # Retrieval-Limits (laut Spec)
    max_chunks: int = 4
    expand_threshold: float = 0.45
    expand_max_chunks: int = 8
    max_facts: int = 10
    max_nodes: int = 24
    max_edges: int = 18
    max_paths: int = 12

    # Antwort / Audit
    min_coverage: float = 0.40  # unterhalb -> Recovery-Zyklus
    max_recovery_rounds: int = 1

    # LLM-Parameter
    llm_temperature: float = 0.2
    llm_max_tokens: int = 4000
    graph_temperature: float = 0.1

    def __post_init__(self) -> None:
        _ensure_env()
        self.data_dir = Path(self.data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        if self.lancedb_uri is None:
            self.lancedb_uri = str(self.data_dir / "lancedb")
        if self.sqlite_url is None:
            self.sqlite_url = f"sqlite:///{(self.data_dir / 'roe.db').as_posix()}"

    # --- Hilfsfabriken fuer Clients -------------------------------------------------
    def llm_kwargs(self) -> dict:
        return {"api_key": self.llm_api_key, "base_url": self.llm_base_url, "model": self.llm_model}

    def embed_kwargs(self) -> dict:
        return {"api_key": self.embed_api_key, "base_url": self.embed_base_url, "model": self.embed_model}

    @classmethod
    def from_env(cls) -> "ROESettings":
        return cls()