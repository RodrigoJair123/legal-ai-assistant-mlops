from __future__ import annotations

import logging
from typing import Annotated

from fastapi import APIRouter, File, HTTPException, UploadFile

from app.config import get_settings
from app.models.schemas import (
    AskRequest,
    AskResponse,
    HealthResponse,
    MetricsResponse,
    SummaryRequest,
    SummaryResponse,
    UploadResponse,
)
from app.services.rag_service import get_rag_service

router = APIRouter()
logger = logging.getLogger(__name__)


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    settings = get_settings()
    return HealthResponse(status="ok", app_name=settings.app_name, version=settings.app_version)


@router.post("/documents/upload", response_model=UploadResponse)
async def upload_document(file: Annotated[UploadFile, File(...)]) -> UploadResponse:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    try:
        content = await file.read()
        document = get_rag_service().ingest_upload(file.filename, content)
        return UploadResponse(
            document_id=document.document_id,
            filename=document.filename,
            chunks=len(document.chunks),
            characters=len(document.text),
        )
    except ValueError as exc:
        logger.exception("Invalid upload: %s", file.filename)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Unexpected upload error: %s", file.filename)
        raise HTTPException(status_code=500, detail="Unexpected upload error.") from exc


@router.post("/documents/summarize", response_model=SummaryResponse)
def summarize_document(payload: SummaryRequest) -> SummaryResponse:
    try:
        summary, sources = get_rag_service().summarize(payload.document_id)
        return SummaryResponse(document_id=payload.document_id, summary=summary, sources=sources)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/ask", response_model=AskResponse)
def ask_document(payload: AskRequest) -> AskResponse:
    try:
        answer, sources, latency = get_rag_service().ask(
            payload.document_id,
            payload.question,
            top_k=payload.top_k,
        )
        return AskResponse(
            document_id=payload.document_id,
            question=payload.question,
            answer=answer,
            sources=sources,
            latency_seconds=round(latency, 6),
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/metrics", response_model=MetricsResponse)
def metrics() -> MetricsResponse:
    return MetricsResponse(**get_rag_service().metrics())
