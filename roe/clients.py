"""Thin OpenAI-kompatibler Client fuer Chat + Embeddings.

Spricht jeden OpenAI-kompatiblen Endpunkt an (Ollama /v1, OpenAI, vLLM ...).
Keine SDK-Magie: nur `openai.OpenAI` mit `embeddings` und `chat.completions`.
"""

from __future__ import annotations

from typing import Iterable, List, Optional

from openai import OpenAI


class LLMClient:
    """Chat-Completion-Client (OpenAI-kompatibel)."""

    def __init__(self, *, api_key: str, base_url: str, model: str):
        self.api_key = api_key
        self.base_url = base_url
        self.model = model
        self._client: Optional[OpenAI] = None

    def _get(self) -> OpenAI:
        if self._client is None:
            self._client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        return self._client

    def chat(self, messages: List[dict], temperature: float = 0.2, max_tokens: int = 4000) -> str:
        resp = self._get().chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return resp.choices[0].message.content or ""


class EmbeddingClient:
    """Embedding-Client (OpenAI-kompatibel)."""

    def __init__(self, *, api_key: str, base_url: str, model: str):
        self.api_key = api_key
        self.base_url = base_url
        self.model = model
        self._client: Optional[OpenAI] = None
        self._dim: Optional[int] = None

    def _get(self) -> OpenAI:
        if self._client is None:
            self._client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        return self._client

    def dim(self) -> int:
        if self._dim is None:
            self._dim = len(self.embed("probe"))
        return self._dim

    def embed(self, text: str) -> List[float]:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: Iterable[str]) -> List[List[float]]:
        texts = list(texts)
        if not texts:
            return []
        resp = self._get().embeddings.create(model=self.model, input=texts)
        # sortiere nach index, falls Endpunkt umsortiert
        data = sorted(resp.data, key=lambda d: d.index)
        return [d.embedding for d in data]