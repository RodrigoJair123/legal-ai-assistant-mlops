from __future__ import annotations

import hashlib
import logging
from typing import Iterable

import numpy as np

from app.config import Settings, get_settings
from app.utils.text import tokenize

logger = logging.getLogger(__name__)


class EmbeddingService:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.backend = "hashing"
        self._model = None

        requested = self.settings.embedding_backend.lower()
        if requested in {"auto", "sentence-transformers", "sentence_transformers"}:
            try:
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(self.settings.embedding_model_name)
                self.backend = "sentence-transformers"
                logger.info("Loaded embedding model %s", self.settings.embedding_model_name)
            except Exception as exc:
                if requested != "auto":
                    raise
                logger.warning(
                    "sentence-transformers is unavailable; using deterministic hashing embeddings. Reason: %s",
                    exc,
                )

    @property
    def dimensions(self) -> int:
        if self.backend == "sentence-transformers" and self._model is not None:
            return int(self._model.get_sentence_embedding_dimension())
        return self.settings.hashing_embedding_dimensions

    def embed_documents(self, texts: Iterable[str]) -> np.ndarray:
        texts = list(texts)
        if self.backend == "sentence-transformers" and self._model is not None:
            vectors = self._model.encode(texts, normalize_embeddings=True)
            return np.asarray(vectors, dtype=np.float32)
        return np.asarray([self._hashing_embedding(text) for text in texts], dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]

    def _hashing_embedding(self, text: str) -> np.ndarray:
        vector = np.zeros(self.settings.hashing_embedding_dimensions, dtype=np.float32)
        for token in tokenize(text):
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % len(vector)
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign
        norm = np.linalg.norm(vector)
        if norm > 0:
            vector = vector / norm
        return vector

