from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from app.models.domain import DocumentChunk, RetrievedChunk

logger = logging.getLogger(__name__)


@dataclass
class VectorRecord:
    chunk: DocumentChunk
    embedding: np.ndarray


class VectorStore:
    def __init__(self, dimensions: int) -> None:
        self.dimensions = dimensions
        self.records: list[VectorRecord] = []
        self.backend = "numpy"
        self._faiss_index = None
        self._faiss_ids: list[int] = []

        try:
            import faiss

            self._faiss = faiss
            self._faiss_index = faiss.IndexFlatIP(dimensions)
            self.backend = "faiss"
            logger.info("Using FAISS vector store.")
        except Exception as exc:
            self._faiss = None
            logger.warning("FAISS is unavailable; using numpy vector search. Reason: %s", exc)

    @property
    def count(self) -> int:
        return len(self.records)

    def add(self, chunks: list[DocumentChunk], embeddings: np.ndarray) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("Chunks and embeddings must have the same length.")
        if embeddings.ndim != 2 or embeddings.shape[1] != self.dimensions:
            raise ValueError("Embedding matrix has unexpected dimensions.")

        start_index = len(self.records)
        for chunk, embedding in zip(chunks, embeddings, strict=False):
            self.records.append(VectorRecord(chunk=chunk, embedding=embedding.astype(np.float32)))

        if self._faiss_index is not None:
            normalized = self._normalize(embeddings.astype(np.float32))
            self._faiss_index.add(normalized)
            self._faiss_ids.extend(range(start_index, start_index + len(chunks)))

        logger.info("Indexed %s chunks; total=%s", len(chunks), len(self.records))

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int,
        document_id: str | None = None,
    ) -> list[RetrievedChunk]:
        if not self.records:
            return []

        query = query_embedding.astype(np.float32)
        query = self._normalize(query.reshape(1, -1))[0]

        if self._faiss_index is not None and document_id is None:
            scores, indices = self._faiss_index.search(query.reshape(1, -1), min(top_k, len(self.records)))
            return [
                RetrievedChunk(chunk=self.records[int(index)].chunk, score=float(max(score, 0.0)))
                for score, index in zip(scores[0], indices[0], strict=False)
                if int(index) >= 0
            ]

        candidates = [
            record
            for record in self.records
            if document_id is None or record.chunk.document_id == document_id
        ]
        scored = [
            RetrievedChunk(
                chunk=record.chunk,
                score=float(max(np.dot(query, self._normalize(record.embedding.reshape(1, -1))[0]), 0.0)),
            )
            for record in candidates
        ]
        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:top_k]

    def reset(self) -> None:
        self.records.clear()
        if self._faiss is not None:
            self._faiss_index = self._faiss.IndexFlatIP(self.dimensions)
            self._faiss_ids.clear()

    @staticmethod
    def _normalize(vectors: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vectors / norms
