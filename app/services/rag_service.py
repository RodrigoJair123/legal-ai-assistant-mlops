from __future__ import annotations

import logging
import time
from functools import lru_cache
from pathlib import Path

from app.config import Settings, get_settings
from app.models.domain import ProcessedDocument, RetrievedChunk
from app.models.schemas import SourceChunk
from app.services.document_service import DocumentService
from app.services.embedding_service import EmbeddingService
from app.services.generation_service import GenerationService
from app.services.vector_store import VectorStore

logger = logging.getLogger(__name__)


class RAGService:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.document_service = DocumentService(self.settings)
        self.embedding_service = EmbeddingService(self.settings)
        self.generation_service = GenerationService(self.settings)
        self.vector_store = VectorStore(self.embedding_service.dimensions)
        self.documents: dict[str, ProcessedDocument] = {}

    def ingest_pdf(self, file_path: Path, filename: str | None = None) -> ProcessedDocument:
        document = self.document_service.process_pdf(file_path, filename=filename)
        embeddings = self.embedding_service.embed_documents([chunk.text for chunk in document.chunks])
        self.vector_store.add(document.chunks, embeddings)
        self.documents[document.document_id] = document
        logger.info("Document %s ingested and indexed", document.document_id)
        return document

    def ingest_upload(self, filename: str, content: bytes) -> ProcessedDocument:
        saved_path = self.document_service.save_upload(filename, content)
        return self.ingest_pdf(saved_path, filename=filename)

    def summarize(self, document_id: str) -> tuple[str, list[SourceChunk]]:
        self._ensure_document(document_id)
        chunks = self._document_chunks_as_retrieved(document_id)
        summary = self.generation_service.summarize(chunks)
        return summary, self._to_sources(chunks[: self.settings.top_k])

    def ask(self, document_id: str, question: str, top_k: int | None = None) -> tuple[str, list[SourceChunk], float]:
        self._ensure_document(document_id)
        started = time.perf_counter()
        query_embedding = self.embedding_service.embed_query(question)
        retrieved = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=top_k or self.settings.top_k,
            document_id=document_id,
        )
        generated = self.generation_service.answer(question, retrieved)
        latency = time.perf_counter() - started
        logger.info(
            "Answered question for document=%s top_k=%s latency=%.4f",
            document_id,
            top_k or self.settings.top_k,
            latency,
        )
        return generated.text, self._to_sources(retrieved), latency

    def metrics(self) -> dict[str, str | int]:
        return {
            "documents_indexed": len(self.documents),
            "chunks_indexed": self.vector_store.count,
            "embedding_backend": self.embedding_service.backend,
            "vector_store_backend": self.vector_store.backend,
            "generation_backend": self.generation_service.backend,
        }

    def reset(self) -> None:
        self.documents.clear()
        self.vector_store.reset()

    def _ensure_document(self, document_id: str) -> None:
        if document_id not in self.documents:
            raise KeyError(f"Document not found: {document_id}")

    def _document_chunks_as_retrieved(self, document_id: str) -> list[RetrievedChunk]:
        document = self.documents[document_id]
        return [RetrievedChunk(chunk=chunk, score=1.0) for chunk in document.chunks]

    @staticmethod
    def _to_sources(retrieved: list[RetrievedChunk]) -> list[SourceChunk]:
        return [
            SourceChunk(
                document_id=item.chunk.document_id,
                chunk_id=item.chunk.chunk_id,
                score=round(float(item.score), 4),
                text=item.chunk.text[:900],
            )
            for item in retrieved
        ]


@lru_cache
def get_rag_service() -> RAGService:
    return RAGService()

