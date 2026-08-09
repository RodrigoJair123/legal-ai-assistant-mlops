from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class DocumentChunk:
    document_id: str
    chunk_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ProcessedDocument:
    document_id: str
    filename: str
    text: str
    chunks: list[DocumentChunk]


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: DocumentChunk
    score: float

