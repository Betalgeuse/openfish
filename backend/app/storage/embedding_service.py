"""
EmbeddingService — generates embeddings via OpenAI-compatible API.
Works with LM Studio, litellm proxy, or any OpenAI-format embedding endpoint.
"""

import logging
import time
from typing import List, Optional

from openai import OpenAI

from ..config import Config

logger = logging.getLogger('mirofish.embedding')


class EmbeddingService:
    """Generate text embeddings using an OpenAI-compatible API."""

    def __init__(
        self,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        max_retries: int = 3,
    ):
        self.model = model or Config.EMBEDDING_MODEL_NAME
        self.max_retries = max_retries
        self.client = OpenAI(
            api_key=api_key or Config.EMBEDDING_API_KEY,
            base_url=base_url or Config.EMBEDDING_BASE_URL,
        )
        self._cache: dict = {}

    def embed(self, text: str) -> List[float]:
        """Generate embedding for a single text string."""
        text = text.strip() if text else ""
        if not text:
            return [0.0] * 768
        if text in self._cache:
            return self._cache[text]
        vecs = self._request([text])
        self._cache[text] = vecs[0]
        return vecs[0]

    def embed_batch(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        """Generate embeddings for a list of texts."""
        if not texts:
            return []

        results: List[Optional[List[float]]] = [None] * len(texts)
        uncached_indices: List[int] = []
        uncached_texts: List[str] = []

        for i, text in enumerate(texts):
            t = text.strip() if text else ""
            if t in self._cache:
                results[i] = self._cache[t]
            elif t:
                uncached_indices.append(i)
                uncached_texts.append(t)
            else:
                results[i] = [0.0] * 768

        if uncached_texts:
            all_vecs: List[List[float]] = []
            for start in range(0, len(uncached_texts), batch_size):
                batch = uncached_texts[start:start + batch_size]
                vecs = self._request(batch)
                all_vecs.extend(vecs)
            for idx, vec, t in zip(uncached_indices, all_vecs, uncached_texts):
                results[idx] = vec
                self._cache[t] = vec

        return results  # type: ignore

    def _request(self, texts: List[str]) -> List[List[float]]:
        last_err = None
        for attempt in range(self.max_retries):
            try:
                resp = self.client.embeddings.create(model=self.model, input=texts)
                return [item.embedding for item in resp.data]
            except Exception as e:
                last_err = e
                logger.warning(f"Embedding attempt {attempt + 1}/{self.max_retries} failed: {e}")
                if attempt < self.max_retries - 1:
                    time.sleep(2 ** attempt)
        raise RuntimeError(f"Embedding failed after {self.max_retries} retries: {last_err}")
