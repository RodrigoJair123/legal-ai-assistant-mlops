from __future__ import annotations

from pydantic import BaseModel, Field


class SourceChunk(BaseModel):
    document_id: str
    chunk_id: str
    score: float = Field(ge=0.0, le=1.0)
    text: str


class HealthResponse(BaseModel):
    status: str
    app_name: str
    version: str


class UploadResponse(BaseModel):
    document_id: str
    filename: str
    chunks: int
    characters: int


class SummaryRequest(BaseModel):
    document_id: str


class SummaryResponse(BaseModel):
    document_id: str
    summary: str
    sources: list[SourceChunk]


class AskRequest(BaseModel):
    document_id: str
    question: str = Field(min_length=3)
    top_k: int | None = Field(default=None, ge=1, le=10)


class AskResponse(BaseModel):
    document_id: str
    question: str
    answer: str
    sources: list[SourceChunk]
    latency_seconds: float


class MetricsResponse(BaseModel):
    documents_indexed: int
    chunks_indexed: int
    embedding_backend: str
    vector_store_backend: str
    generation_backend: str

